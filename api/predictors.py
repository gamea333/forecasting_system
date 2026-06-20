
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pickle
import warnings
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import holidays as hol

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

BASE_DIR = Path(__file__).parent.parent
CLEAN_PATH = BASE_DIR / "data/processed/sales_clean.csv"
FINAL_DIR = BASE_DIR / "models/final"
REGISTRY_PATH = FINAL_DIR / "registry.csv"

HORIZON = 8
LSTM_WINDOW = 12
XGB_FEATURE_COLS = [
    "lag_1", "lag_4", "lag_52",
    "rolling_mean_4", "rolling_std_4",
    "rolling_mean_12", "rolling_std_12",
    "month", "quarter", "week_of_year", "year", "is_holiday_week",
]

# In-memory cache so each model/state is only loaded from disk once
# per server process, not on every request.
_CACHE = {}


def load_registry() -> pd.DataFrame:
    return pd.read_csv(REGISTRY_PATH)


def load_clean_data() -> pd.DataFrame:
    if "clean_df" not in _CACHE:
        _CACHE["clean_df"] = pd.read_csv(CLEAN_PATH, parse_dates=["Date"])
    return _CACHE["clean_df"]


def _holiday_checker():
    if "holiday_checker" not in _CACHE:
        df = load_clean_data()
        years = range(df["Date"].dt.year.min() - 1, df["Date"].dt.year.max() + 3)
        holiday_dates = set(hol.US(years=years).keys())

        def week_has_holiday(date) -> int:
            week_start = date - pd.Timedelta(days=6)
            return int(any((week_start + pd.Timedelta(days=i)).date() in holiday_dates for i in range(7)))

        _CACHE["holiday_checker"] = week_has_holiday
    return _CACHE["holiday_checker"]


def get_model_for_state(state: str) -> str:
    registry = load_registry()
    row = registry[registry["State"] == state]
    if row.empty:
        raise ValueError(f"Unknown state: '{state}'. Check /states for valid options.")
    return row["Best_Model"].iloc[0]


def forecast_arima(state: str) -> np.ndarray:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    df = load_clean_data()
    s = df[df["State"] == state].set_index("Date")["Total"].sort_index()

    with open(FINAL_DIR / "arima" / f"{state}.pkl", "rb") as f:
        art = pickle.load(f)

    model = SARIMAX(
        s, order=tuple(art["order"]), seasonal_order=tuple(art["seasonal_order"]),
        enforce_stationarity=False, enforce_invertibility=False,
    )
    res = model.filter(art["params"])
    return res.get_forecast(steps=HORIZON).predicted_mean.values


def forecast_prophet(state: str) -> np.ndarray:
    from prophet.serialize import model_from_json

    cache_key = f"prophet_{state}"
    if cache_key not in _CACHE:
        with open(FINAL_DIR / "prophet" / f"{state}.json") as f:
            _CACHE[cache_key] = model_from_json(f.read())
    model = _CACHE[cache_key]

    future = model.make_future_dataframe(periods=HORIZON, freq="W")
    forecast = model.predict(future)
    return forecast.tail(HORIZON)["yhat"].values


def forecast_xgboost(state: str) -> np.ndarray:
    import xgboost as xgb

    if "xgb_model" not in _CACHE:
        model = xgb.XGBRegressor()
        model.load_model(FINAL_DIR / "xgboost_model.json")
        _CACHE["xgb_model"] = model
        with open(FINAL_DIR / "xgboost_state_categories.pkl", "rb") as f:
            _CACHE["xgb_categories"] = pickle.load(f)

    model = _CACHE["xgb_model"]
    categories = _CACHE["xgb_categories"]
    week_has_holiday = _holiday_checker()

    df = load_clean_data()
    hist = df[df["State"] == state].sort_values("Date")
    series = list(hist["Total"].values)
    dates = list(hist["Date"].values)

    preds = []
    for _ in range(HORIZON):
        next_date = pd.Timestamp(dates[-1]) + pd.Timedelta(weeks=1)
        row = {
            "lag_1": series[-1], "lag_4": series[-4], "lag_52": series[-52],
            "rolling_mean_4": np.mean(series[-4:]), "rolling_std_4": np.std(series[-4:], ddof=1),
            "rolling_mean_12": np.mean(series[-12:]), "rolling_std_12": np.std(series[-12:], ddof=1),
            "month": next_date.month, "quarter": next_date.quarter,
            "week_of_year": int(next_date.isocalendar()[1]), "year": next_date.year,
            "is_holiday_week": week_has_holiday(next_date), "State": state,
        }
        X = pd.DataFrame([row])
        X["State"] = X["State"].astype(categories)
        pred = float(model.predict(X[XGB_FEATURE_COLS + ["State"]])[0])
        preds.append(pred)
        series.append(pred)
        dates.append(next_date)

    return np.array(preds)


def forecast_lstm(state: str) -> np.ndarray:
    from tensorflow import keras

    if "lstm_model" not in _CACHE:
        _CACHE["lstm_model"] = keras.models.load_model(FINAL_DIR / "lstm_model.keras")
        with open(FINAL_DIR / "lstm_scalers.pkl", "rb") as f:
            _CACHE["lstm_scalers"] = pickle.load(f)

    model = _CACHE["lstm_model"]
    scaler = _CACHE["lstm_scalers"][state]

    df = load_clean_data()
    hist = df[df["State"] == state].sort_values("Date")
    vals = hist["Total"].values.reshape(-1, 1)
    scaled = scaler.transform(vals).flatten()
    window_vals = list(scaled[-LSTM_WINDOW:])

    preds_scaled = []
    for _ in range(HORIZON):
        x = np.array(window_vals[-LSTM_WINDOW:]).reshape(1, LSTM_WINDOW, 1)
        p = float(model.predict(x, verbose=0)[0, 0])
        preds_scaled.append(p)
        window_vals.append(p)

    return scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()


FORECASTERS = {
    "arima": forecast_arima,
    "prophet": forecast_prophet,
    "xgboost": forecast_xgboost,
    "lstm": forecast_lstm,
}


def get_forecast(state: str) -> dict:
    """Main entry point used by the API. Returns dates + predicted values."""
    model_name = get_model_for_state(state)
    values = FORECASTERS[model_name](state)

    df = load_clean_data()
    last_date = df["Date"].max()
    future_dates = [last_date + pd.Timedelta(weeks=i + 1) for i in range(HORIZON)]

    return {
        "state": state,
        "model_used": model_name,
        "forecast": [
            {"date": d.strftime("%Y-%m-%d"), "predicted_sales": round(float(v), 2)}
            for d, v in zip(future_dates, values)
        ],
    }