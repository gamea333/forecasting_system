

from pathlib import Path

import pandas as pd

METRICS_FILES = {
    "arima": Path("models/arima_metrics.csv"),
    "prophet": Path("models/prophet_metrics.csv"),
    "xgboost": Path("models/xgboost_metrics.csv"),
    "lstm": Path("models/lstm_metrics.csv"),
}

SELECTION_PATH = Path("models/best_model_selection.csv")
SUMMARY_PATH = Path("models/model_comparison_summary.csv")


def load_all_metrics() -> pd.DataFrame:
    frames = []
    for model_name, path in METRICS_FILES.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path} -- run train_{model_name}.py before model_selector.py"
            )
        df = pd.read_csv(path)
        df["Model"] = model_name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def select_best_per_state(all_metrics: pd.DataFrame) -> pd.DataFrame:
    best_idx = all_metrics.groupby("State")["MAPE"].idxmin()
    best = all_metrics.loc[best_idx].reset_index(drop=True)
    best = best.rename(columns={"MAPE": "Best_MAPE", "RMSE": "Best_RMSE", "Model": "Best_Model"})
    return best.sort_values("State").reset_index(drop=True)


def build_summary(all_metrics: pd.DataFrame, best: pd.DataFrame) -> pd.DataFrame:
    win_counts = best["Best_Model"].value_counts().rename_axis("Model").reset_index(name="States_Won")
    avg_mape = all_metrics.groupby("Model")["MAPE"].mean().rename("Avg_MAPE_All_States").reset_index()
    summary = win_counts.merge(avg_mape, on="Model", how="outer").fillna(0)
    summary["States_Won"] = summary["States_Won"].astype(int)
    return summary.sort_values("States_Won", ascending=False).reset_index(drop=True)


def main():
    print("Loading metrics from all four models ...")
    all_metrics = load_all_metrics()
    print(f"  Total rows: {len(all_metrics)} (4 models x 43 states)")

    print("Selecting best model per state (lowest validation MAPE) ...")
    best = select_best_per_state(all_metrics)

    summary = build_summary(all_metrics, best)

    SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    best.to_csv(SELECTION_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)

    print("\nModel comparison summary:")
    print(summary.to_string(index=False))
    print(f"\nSaved per-state selection to {SELECTION_PATH}")
    print(f"Saved summary to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()