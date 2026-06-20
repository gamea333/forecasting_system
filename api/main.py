

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import predictors

app = FastAPI(
    title="State Sales Forecasting API",
    description="Forecasts the next 8 weeks of sales for each US state, "
                 "automatically using whichever model (ARIMA, Prophet, "
                 "XGBoost, or LSTM) performed best for that state.",
    version="1.0.0",
)

SUMMARY_PATH = Path(__file__).parent.parent / "models/model_comparison_summary.csv"


@app.get("/")
def root():
    return {
        "message": "State Sales Forecasting API",
        "endpoints": ["/health", "/states", "/forecast/{state}", "/models/summary"],
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/states")
def list_states():
    registry = predictors.load_registry()
    return {
        "count": len(registry),
        "states": registry.to_dict(orient="records"),
    }


@app.get("/forecast/{state}")
def forecast(state: str):
    try:
        return predictors.get_forecast(state)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast failed: {e}")


@app.get("/models/summary")
def model_summary():
    if not SUMMARY_PATH.exists():
        raise HTTPException(status_code=404, detail="Run model_selector.py first.")
    df = pd.read_csv(SUMMARY_PATH)
    return df.to_dict(orient="records")