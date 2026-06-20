

import sys
import time
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, str(Path(__file__).parent))
from split import split_train_val

warnings.filterwarnings("ignore")

CLEAN_PATH = Path("data/processed/sales_clean.csv")
MODEL_DIR = Path("models/arima")
METRICS_PATH = Path("models/arima_metrics.csv")
HORIZON = 8
ORDER = (1, 1, 1)
SEASONAL_ORDER = (1, 1, 1, 52)


def mape(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    return float(np.mean(np.abs((actual - pred) / actual)) * 100)


def rmse(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def train_one_state(state: str, s_train: pd.Series, s_val: pd.Series):
    """
    Fit SARIMA on s_train, forecast HORIZON steps, score vs s_val.
    Returns the fitted params, the (order, seasonal_order) actually used,
    the forecast, and the validation metrics -- NOT the full results
    object (see module docstring for why).
    """
    order, seasonal_order = ORDER, SEASONAL_ORDER
    try:
        model = SARIMAX(
            s_train,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        res = model.fit(disp=False)
        pred = res.get_forecast(steps=HORIZON).predicted_mean.values
    except Exception as e:
        # Fallback: simpler non-seasonal ARIMA if the seasonal fit fails
        # to converge for this state's series.
        print(f"  [{state}] seasonal fit failed ({e}); falling back to ARIMA(1,1,1)")
        seasonal_order = (0, 0, 0, 0)
        model = SARIMAX(s_train, order=order, enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False)
        pred = res.get_forecast(steps=HORIZON).predicted_mean.values

    actual = s_val.values
    return res.params, order, seasonal_order, pred, mape(actual, pred), rmse(actual, pred)


def main():
    print(f"Loading {CLEAN_PATH} ...")
    df = pd.read_csv(CLEAN_PATH, parse_dates=["Date"])
    train, val = split_train_val(df, horizon=HORIZON)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    metrics = []
    states = sorted(df["State"].unique())
    t_start = time.time()

    for i, state in enumerate(states, 1):
        s_train = train[train["State"] == state].set_index("Date")["Total"]
        s_val = val[val["State"] == state].set_index("Date")["Total"]

        params, order, seasonal_order, pred, m, r = train_one_state(state, s_train, s_val)

        with open(MODEL_DIR / f"{state}.pkl", "wb") as f:
            pickle.dump(
                {"params": params, "order": order, "seasonal_order": seasonal_order},
                f,
            )

        metrics.append({"State": state, "MAPE": m, "RMSE": r})
        print(f"[{i}/{len(states)}] {state}: MAPE={m:.2f}%  RMSE={r:,.0f}")

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(METRICS_PATH, index=False)

    print(f"\nDone in {time.time()-t_start:.1f}s")
    print(f"Average MAPE across states: {metrics_df['MAPE'].mean():.2f}%")
    print(f"Saved metrics to {METRICS_PATH}")
    print(f"Saved {len(states)} models to {MODEL_DIR}/")


if __name__ == "__main__":
    main()