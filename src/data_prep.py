
import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/sales_data.xlsx")
OUT_PATH = Path("data/processed/sales_clean.csv")


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_excel(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def clean_state_series(g: pd.DataFrame) -> pd.DataFrame:
    """Resample one state's records to a complete weekly series."""
    s = g.set_index("Date")["Total"].sort_index()

    # Bucket into calendar weeks (week ending Sunday). If a state somehow
    # has two readings in the same week, average them.
    weekly = s.resample("W").mean()

    # Mark which weeks had no original reading at all.
    is_imputed = weekly.isna()

    # Fill gaps: linear interpolation handles internal gaps; ffill/bfill
    # mop up any gap at the very start or end of the series.
    weekly = weekly.interpolate(method="linear").ffill().bfill()

    return pd.DataFrame(
        {
            "Date": weekly.index,
            "Total": weekly.values,
            "is_imputed": is_imputed.values,
        }
    )


def clean_all(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = []
    for state, g in df.groupby("State"):
        out = clean_state_series(g)
        out.insert(0, "State", state)
        cleaned.append(out)
    result = pd.concat(cleaned, ignore_index=True)
    result = result.sort_values(["State", "Date"]).reset_index(drop=True)
    return result


def main():
    print(f"Loading raw data from {RAW_PATH} ...")
    df = load_raw()
    print(f"  Raw rows: {len(df)} | States: {df['State'].nunique()}")

    print("Resampling to regular weekly series per state and interpolating gaps ...")
    clean = clean_all(df)
    print(f"  Clean rows: {len(clean)}")
    print(f"  Imputed share: {clean['is_imputed'].mean():.1%}")
    print(f"  Remaining NaNs: {clean['Total'].isna().sum()}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUT_PATH, index=False)
    print(f"Saved cleaned data to {OUT_PATH}")


if __name__ == "__main__":
    main()