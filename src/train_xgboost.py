

import sys
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import holidays as hol

sys.path.insert(0, str(Path(__file__).parent))
from split import split_train_val

FEATURES_PATH = Path("data/processed/sales_features.csv")
CLEAN_PATH = Path("data/processed/sales_clean.csv")
MODEL_PATH = Path("models/xgboost_model.json")
CATEGORIES_PATH = Path("models/xgboost_state_categories.pkl")
METRICS_PATH = Path("models/xgboost_metrics.csv")
HORIZON = 8

FEATURE_COLS = [
    "lag_1", "lag_4", "lag_52",
    "rolling_mean_4", "rolling_std_4",
    "rolling_mean_12", "rolling_std_12",
    "month", "quarter", "week_of_year", "year", "is_holiday_week",
]


def mape(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    return float(np.mean(np.abs((actual - pred) / actual)) * 100)


def rmse(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def build_holiday_checker(min_year: int, max_year: int):
    us_holidays = hol.US(years=range(min_year - 1, max_year + 2))
    holiday_dates = set(us_holidays.keys())

    def week_has_holiday(date) -> int:
        week_start = date - pd.Timedelta(days=6)
        return int(
            any((week_start + pd.Timedelta(days=i)).date() in holiday_dates for i in range(7))
        )

    return week_has_holiday


def train_pooled_model(train_df: pd.DataFrame, state_categories: pd.CategoricalDtype):
    df = train_df.dropna(subset=["lag_52"]).copy()
    df["State"] = df["State"].astype(state_categories)
    X = df[FEATURE_COLS + ["State"]]
    y = df["Total"]

    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        enable_categorical=True,
        random_state=42,
    )
    model.fit(X, y)
    return model


def recursive_forecast(model, state: str, hist_train: pd.DataFrame, state_categories, week_has_holiday, horizon=HORIZON):
    """
    hist_train: that state's training rows from sales_clean.csv (Date, Total),
    sorted ascending, ending right before the validation period.
    Returns an array of `horizon` forecasted values.
    """
    series = list(hist_train["Total"].values)
    dates = list(pd.to_datetime(hist_train["Date"]).values)
    preds = []

    for _ in range(horizon):
        next_date = pd.Timestamp(dates[-1]) + pd.Timedelta(weeks=1)
        row = {
            "lag_1": series[-1],
            "lag_4": series[-4],
            "lag_52": series[-52],
            "rolling_mean_4": np.mean(series[-4:]),
            "rolling_std_4": np.std(series[-4:], ddof=1),
            "rolling_mean_12": np.mean(series[-12:]),
            "rolling_std_12": np.std(series[-12:], ddof=1),
            "month": next_date.month,
            "quarter": next_date.quarter,
            "week_of_year": int(next_date.isocalendar()[1]),
            "year": next_date.year,
            "is_holiday_week": week_has_holiday(next_date),
            "State": state,
        }
        X_row = pd.DataFrame([row])
        X_row["State"] = X_row["State"].astype(state_categories)
        pred = float(model.predict(X_row[FEATURE_COLS + ["State"]])[0])

        preds.append(pred)
        series.append(pred)
        dates.append(next_date)

    return np.array(preds)


def main():
    print(f"Loading {FEATURES_PATH} and {CLEAN_PATH} ...")
    feat_df = pd.read_csv(FEATURES_PATH, parse_dates=["Date"])
    clean_df = pd.read_csv(CLEAN_PATH, parse_dates=["Date"])

    train_feat, _ = split_train_val(feat_df, horizon=HORIZON)
    train_clean, val_clean = split_train_val(clean_df, horizon=HORIZON)

    states = sorted(clean_df["State"].unique())
    state_categories = pd.CategoricalDtype(categories=states)

    print(f"Training pooled XGBoost on {len(states)} states ...")
    model = train_pooled_model(train_feat, state_categories)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(MODEL_PATH)
    with open(CATEGORIES_PATH, "wb") as f:
        pickle.dump(state_categories, f)

    week_has_holiday = build_holiday_checker(
        clean_df["Date"].dt.year.min(), clean_df["Date"].dt.year.max()
    )

    print("Scoring each state with recursive 8-week forecasting ...")
    metrics = []
    for i, state in enumerate(states, 1):
        hist_train = train_clean[train_clean["State"] == state][["Date", "Total"]].sort_values("Date")
        actual = val_clean[val_clean["State"] == state].sort_values("Date")["Total"].values

        preds = recursive_forecast(model, state, hist_train, state_categories, week_has_holiday)
        m, r = mape(actual, preds), rmse(actual, preds)
        metrics.append({"State": state, "MAPE": m, "RMSE": r})
        print(f"[{i}/{len(states)}] {state}: MAPE={m:.2f}%  RMSE={r:,.0f}")

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(METRICS_PATH, index=False)

    print(f"\nAverage MAPE across states: {metrics_df['MAPE'].mean():.2f}%")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()