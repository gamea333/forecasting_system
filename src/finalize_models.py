
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import holidays as hol
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, str(Path(__file__).parent))

warnings.filterwarnings("ignore")

CLEAN_PATH = Path("data/processed/sales_clean.csv")
FEATURES_PATH = Path("data/processed/sales_features.csv")
SELECTION_PATH = Path("models/best_model_selection.csv")
FINAL_DIR = Path("models/final")

ARIMA_ORDER = (1, 1, 1)
ARIMA_SEASONAL_ORDER = (1, 1, 1, 52)

XGB_FEATURE_COLS = [
    "lag_1", "lag_4", "lag_52",
    "rolling_mean_4", "rolling_std_4",
    "rolling_mean_12", "rolling_std_12",
    "month", "quarter", "week_of_year", "year", "is_holiday_week",
]
LSTM_WINDOW = 12
LSTM_EPOCHS = 20
LSTM_BATCH_SIZE = 64


def finalize_arima(states: list[str], clean_df: pd.DataFrame):
    out_dir = FINAL_DIR / "arima"
    out_dir.mkdir(parents=True, exist_ok=True)
    for state in states:
        s = clean_df[clean_df["State"] == state].set_index("Date")["Total"].sort_index()
        try:
            model = SARIMAX(
                s, order=ARIMA_ORDER, seasonal_order=ARIMA_SEASONAL_ORDER,
                enforce_stationarity=False, enforce_invertibility=False,
            )
            res = model.fit(disp=False)
            order, seasonal_order = ARIMA_ORDER, ARIMA_SEASONAL_ORDER
        except Exception:
            model = SARIMAX(s, order=ARIMA_ORDER, enforce_stationarity=False, enforce_invertibility=False)
            res = model.fit(disp=False)
            order, seasonal_order = ARIMA_ORDER, (0, 0, 0, 0)

        with open(out_dir / f"{state}.pkl", "wb") as f:
            pickle.dump({"params": res.params, "order": order, "seasonal_order": seasonal_order}, f)
        print(f"  [arima] finalized {state}")


def finalize_prophet(states: list[str], clean_df: pd.DataFrame):
    from prophet import Prophet
    from prophet.serialize import model_to_json
    import logging
    logging.getLogger("prophet").setLevel(logging.WARNING)
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

    out_dir = FINAL_DIR / "prophet"
    out_dir.mkdir(parents=True, exist_ok=True)
    for state in states:
        s = (
            clean_df[clean_df["State"] == state][["Date", "Total"]]
            .rename(columns={"Date": "ds", "Total": "y"})
            .sort_values("ds")
        )
        model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        model.add_country_holidays(country_name="US")
        model.fit(s)
        with open(out_dir / f"{state}.json", "w") as f:
            f.write(model_to_json(model))
        print(f"  [prophet] finalized {state}")


def finalize_xgboost(clean_df: pd.DataFrame, feat_df: pd.DataFrame):
    import xgboost as xgb

    out_dir = FINAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    all_states = sorted(clean_df["State"].unique())
    state_categories = pd.CategoricalDtype(categories=all_states)

    df = feat_df.dropna(subset=["lag_52"]).copy()
    df["State"] = df["State"].astype(state_categories)
    X = df[XGB_FEATURE_COLS + ["State"]]
    y = df["Total"]

    model = xgb.XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        enable_categorical=True, random_state=42,
    )
    model.fit(X, y)
    model.save_model(out_dir / "xgboost_model.json")
    with open(out_dir / "xgboost_state_categories.pkl", "wb") as f:
        pickle.dump(state_categories, f)
    print("  [xgboost] finalized pooled model on full data")


def finalize_lstm(clean_df: pd.DataFrame):
    from sklearn.preprocessing import MinMaxScaler
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    from tensorflow import keras
    from tensorflow.keras import layers

    out_dir = FINAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    X_all, y_all = [], []
    scalers = {}
    for state, g in clean_df.groupby("State"):
        g = g.sort_values("Date")
        vals = g["Total"].values.reshape(-1, 1)
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(vals).flatten()
        scalers[state] = scaler
        for i in range(len(scaled) - LSTM_WINDOW):
            X_all.append(scaled[i : i + LSTM_WINDOW])
            y_all.append(scaled[i + LSTM_WINDOW])

    X_all = np.array(X_all).reshape(-1, LSTM_WINDOW, 1)
    y_all = np.array(y_all)

    model = keras.Sequential([
        layers.Input(shape=(LSTM_WINDOW, 1)),
        layers.LSTM(64, return_sequences=False),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X_all, y_all, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH_SIZE, verbose=0)

    model.save(out_dir / "lstm_model.keras")
    with open(out_dir / "lstm_scalers.pkl", "wb") as f:
        pickle.dump(scalers, f)
    print("  [lstm] finalized pooled model on full data")


def main():
    print(f"Loading selection table from {SELECTION_PATH} ...")
    selection = pd.read_csv(SELECTION_PATH)
    clean_df = pd.read_csv(CLEAN_PATH, parse_dates=["Date"])

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    selection[["State", "Best_Model"]].to_csv(FINAL_DIR / "registry.csv", index=False)

    arima_states = selection.loc[selection["Best_Model"] == "arima", "State"].tolist()
    prophet_states = selection.loc[selection["Best_Model"] == "prophet", "State"].tolist()
    needs_xgboost = (selection["Best_Model"] == "xgboost").any()
    needs_lstm = (selection["Best_Model"] == "lstm").any()

    if arima_states:
        print(f"Retraining ARIMA on full data for {len(arima_states)} state(s) ...")
        finalize_arima(arima_states, clean_df)

    if prophet_states:
        print(f"Retraining Prophet on full data for {len(prophet_states)} state(s) ...")
        finalize_prophet(prophet_states, clean_df)

    if needs_xgboost:
        print("Retraining pooled XGBoost on full data ...")
        feat_df = pd.read_csv(FEATURES_PATH, parse_dates=["Date"])
        finalize_xgboost(clean_df, feat_df)

    if needs_lstm:
        print("Retraining pooled LSTM on full data ...")
        finalize_lstm(clean_df)

    print(f"\nDone. Production models saved under {FINAL_DIR}/")


if __name__ == "__main__":
    main()