

import pandas as pd
import holidays as hol
from pathlib import Path

IN_PATH = Path("data/processed/sales_clean.csv")
OUT_PATH = Path("data/processed/sales_features.csv")

LAGS = [1, 4, 52]
ROLLING_WINDOWS = [4, 12]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df["month"] = df["Date"].dt.month
    df["quarter"] = df["Date"].dt.quarter
    df["week_of_year"] = df["Date"].dt.isocalendar().week.astype(int)
    df["year"] = df["Date"].dt.year
    return df


def add_holiday_flag(df: pd.DataFrame) -> pd.DataFrame:
    years = range(df["Date"].dt.year.min() - 1, df["Date"].dt.year.max() + 2)
    us_holidays = hol.US(years=years)
    holiday_dates = set(us_holidays.keys())

    def week_has_holiday(week_end_date) -> int:
        week_start = week_end_date - pd.Timedelta(days=6)
        return int(
            any(
                (week_start + pd.Timedelta(days=i)).date() in holiday_dates
                for i in range(7)
            )
        )

    df["is_holiday_week"] = df["Date"].apply(week_has_holiday)
    return df


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for state, g in df.groupby("State"):
        g = g.sort_values("Date").copy()
        for lag in LAGS:
            g[f"lag_{lag}"] = g["Total"].shift(lag)
        for win in ROLLING_WINDOWS:
            # shift(1) first so the current week's own value never
            # leaks into its own rolling stats
            g[f"rolling_mean_{win}"] = g["Total"].shift(1).rolling(win).mean()
            g[f"rolling_std_{win}"] = g["Total"].shift(1).rolling(win).std()
        out.append(g)
    return pd.concat(out, ignore_index=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["State", "Date"]).reset_index(drop=True)
    df = add_calendar_features(df)
    df = add_holiday_flag(df)
    df = add_lag_and_rolling_features(df)
    return df


def main():
    print(f"Loading cleaned data from {IN_PATH} ...")
    df = pd.read_csv(IN_PATH, parse_dates=["Date"])
    print(f"  Rows: {len(df)} | States: {df['State'].nunique()}")

    print("Building calendar, holiday, lag, and rolling features ...")
    feat = build_features(df)

    warmup_rows = feat["lag_52"].isna().sum()
    print(f"  Output rows: {len(feat)} | columns: {list(feat.columns)}")
    print(f"  Warm-up rows with NaN lag_52 (expected, not a bug): {warmup_rows}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feat.to_csv(OUT_PATH, index=False)
    print(f"Saved feature-engineered data to {OUT_PATH}")


if __name__ == "__main__":
    main()