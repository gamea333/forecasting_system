
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # silence TF's verbose startup logs

import sys
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).parent))
from split import split_train_val

import tensorflow as tf

tf.get_logger().setLevel("ERROR")
from tensorflow import keras
from tensorflow.keras import layers

CLEAN_PATH = Path("data/processed/sales_clean.csv")
MODEL_PATH = Path("models/lstm_model.keras")
SCALERS_PATH = Path("models/lstm_scalers.pkl")
METRICS_PATH = Path("models/lstm_metrics.csv")
HORIZON = 8
WINDOW = 12
EPOCHS = 20
BATCH_SIZE = 64


def mape(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    return float(np.mean(np.abs((actual - pred) / actual)) * 100)


def rmse(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def build_training_sequences(train_df: pd.DataFrame, window: int = WINDOW):
    """Fit one scaler per state on its training data, and build pooled
    windowed (X, y) sequences across all states for model fitting."""
    X_all, y_all = [], []
    scalers = {}

    for state, g in train_df.groupby("State"):
        g = g.sort_values("Date")
        vals = g["Total"].values.reshape(-1, 1)

        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(vals).flatten()
        scalers[state] = scaler

        for i in range(len(scaled) - window):
            X_all.append(scaled[i : i + window])
            y_all.append(scaled[i + window])

    X_all = np.array(X_all).reshape(-1, window, 1)
    y_all = np.array(y_all)
    return X_all, y_all, scalers


def build_model(window: int = WINDOW):
    model = keras.Sequential(
        [
            layers.Input(shape=(window, 1)),
            layers.LSTM(64, return_sequences=False),
            layers.Dense(16, activation="relu"),
            layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def recursive_forecast(model, scaler: MinMaxScaler, hist_train: pd.DataFrame, window: int = WINDOW, horizon: int = HORIZON):
    """hist_train: one state's training rows (Date, Total), ascending order."""
    vals = hist_train["Total"].values.reshape(-1, 1)
    scaled = scaler.transform(vals).flatten()
    window_vals = list(scaled[-window:])

    preds_scaled = []
    for _ in range(horizon):
        x = np.array(window_vals[-window:]).reshape(1, window, 1)
        p = float(model.predict(x, verbose=0)[0, 0])
        preds_scaled.append(p)
        window_vals.append(p)

    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    return preds


def main():
    print(f"Loading {CLEAN_PATH} ...")
    df = pd.read_csv(CLEAN_PATH, parse_dates=["Date"])
    train, val = split_train_val(df, horizon=HORIZON)

    print(f"Building pooled training sequences (window={WINDOW}) ...")
    X_train, y_train, scalers = build_training_sequences(train)
    print(f"  Training sequences: {X_train.shape}")

    print(f"Training LSTM for {EPOCHS} epochs ...")
    model = build_model()
    model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    with open(SCALERS_PATH, "wb") as f:
        pickle.dump(scalers, f)

    print("Scoring each state with recursive 8-week forecasting ...")
    states = sorted(df["State"].unique())
    metrics = []
    for i, state in enumerate(states, 1):
        hist_train = train[train["State"] == state][["Date", "Total"]].sort_values("Date")
        actual = val[val["State"] == state].sort_values("Date")["Total"].values

        preds = recursive_forecast(model, scalers[state], hist_train)
        m, r = mape(actual, preds), rmse(actual, preds)
        metrics.append({"State": state, "MAPE": m, "RMSE": r})
        print(f"[{i}/{len(states)}] {state}: MAPE={m:.2f}%  RMSE={r:,.0f}")

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(METRICS_PATH, index=False)

    print(f"\nAverage MAPE across states: {metrics_df['MAPE'].mean():.2f}%")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved scalers to {SCALERS_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()