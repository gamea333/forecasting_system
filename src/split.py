

import pandas as pd
from pathlib import Path

DEFAULT_HORIZON = 8


def split_train_val(df: pd.DataFrame, horizon: int = DEFAULT_HORIZON, date_col: str = "Date", state_col: str = "State"):
    """
    Split a long-format dataframe (one row per State, Date) into
    train/validation sets, holding out the last `horizon` rows per
    state as validation.

    Returns (train_df, val_df), both sorted by [state_col, date_col].
    """
    train_parts, val_parts = [], []
    for state, g in df.groupby(state_col):
        g = g.sort_values(date_col)
        if len(g) <= horizon:
            raise ValueError(
                f"State '{state}' has only {len(g)} rows, not enough for a "
                f"{horizon}-week holdout."
            )
        train_parts.append(g.iloc[:-horizon])
        val_parts.append(g.iloc[-horizon:])

    train_df = pd.concat(train_parts, ignore_index=True).sort_values([state_col, date_col]).reset_index(drop=True)
    val_df = pd.concat(val_parts, ignore_index=True).sort_values([state_col, date_col]).reset_index(drop=True)
    return train_df, val_df


def get_state_series(df: pd.DataFrame, state: str, date_col: str = "Date", state_col: str = "State") -> pd.DataFrame:
    """Convenience helper: return one state's rows, sorted by date."""
    return df[df[state_col] == state].sort_values(date_col).reset_index(drop=True)


if __name__ == "__main__":
    # Quick self-check when run directly: python src/split.py
    feat_path = Path("data/processed/sales_features.csv")
    df = pd.read_csv(feat_path, parse_dates=["Date"])
    train, val = split_train_val(df)
    print(f"Train rows: {len(train)} | Val rows: {len(val)}")
    print(f"States in train: {train['State'].nunique()} | states in val: {val['State'].nunique()}")
    sample_state = train["State"].iloc[0]
    print(f"\nSample check for '{sample_state}':")
    print(f"  train last date: {train[train['State']==sample_state]['Date'].max()}")
    print(f"  val first date:  {val[val['State']==sample_state]['Date'].min()}")