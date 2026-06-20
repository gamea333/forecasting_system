

import sys
import time
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json

sys.path.insert(0, str(Path(__file__).parent))
from split import split_train_val

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

CLEAN_PATH = Path("data/processed/sales_clean.csv")
MODEL_DIR = Path("models/prophet")
METRICS_PATH = Path("models/prophet_metrics.csv")
HORIZON = 8


def mape(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    return float(np.mean(np.abs((actual - pred) / actual)) * 100)


def rmse(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def train_one_state(s_train: pd.DataFrame, s_val: pd.DataFrame):
    """s_train/s_val are DataFrames with columns ['ds', 'y']."""
    model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    model.add_country_holidays(country_name="US")
    model.fit(s_train)

    future = model.make_future_dataframe(periods=HORIZON, freq="W")
    forecast = model.predict(future)
    pred = forecast.tail(HORIZON)["yhat"].values

    actual = s_val["y"].values
    return model, pred, mape(actual, pred), rmse(actual, pred)


def main():
    print(f"Loading {CLEAN_PATH} ...")
    df = pd.read_csv(CLEAN_PATH, parse_dates=["Date"])
    train, val = split_train_val(df, horizon=HORIZON)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    metrics = []
    states = sorted(df["State"].unique())
    t_start = time.time()

    for i, state in enumerate(states, 1):
        s_train = (
            train[train["State"] == state][["Date", "Total"]]
            .rename(columns={"Date": "ds", "Total": "y"})
        )
        s_val = (
            val[val["State"] == state][["Date", "Total"]]
            .rename(columns={"Date": "ds", "Total": "y"})
        )

        model, pred, m, r = train_one_state(s_train, s_val)

        with open(MODEL_DIR / f"{state}.json", "w") as f:
            f.write(model_to_json(model))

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