# State-Level Sales Forecasting System

End-to-end forecasting pipeline that predicts the next 8 weeks of sales for each of 43 US states, automatically selects the best-performing model per state, and serves forecasts via a REST API.

## Architecture

```
data/raw/sales_data.xlsx        Raw weekly sales by state
        |
src/data_prep.py                Clean missing/irregular dates -> regular weekly series
        |
src/features.py                 Lag, rolling, calendar, holiday features
        |
src/split.py                    Shared time-based train/val split (last 8 weeks held out)
        |
src/train_arima.py              \
src/train_prophet.py             |  4 models, scored on the same validation split
src/train_xgboost.py             |
src/train_lstm.py               /
        |
src/model_selector.py           Picks best model per state (lowest validation MAPE)
        |
src/finalize_models.py          Retrains winning models on FULL data (production)
        |
api/main.py + api/predictors.py FastAPI service serving live forecasts
```

## Setup

```bash
conda create -n forecasting python=3.11 -y
conda activate forecasting
conda install -c conda-forge prophet -y
pip install -r requirements.txt
```
(Prophet is installed via conda specifically to avoid Windows compiler issues with its Stan backend.)

## Running the pipeline

Run in order from the project root:
```bash
python src/data_prep.py
python src/features.py
python src/train_arima.py
python src/train_prophet.py
python src/train_xgboost.py
python src/train_lstm.py
python src/model_selector.py
python src/finalize_models.py
uvicorn api.main:app --reload
```
Then open `http://127.0.0.1:8000/docs` for interactive API docs.

## Key design decisions

**Missing/irregular dates**: raw data has gaps from days to months between readings. Each state's series is bucketed into calendar weeks and linearly interpolated; imputed rows are flagged (`is_imputed`) rather than silently filled.

**Weekly, not daily, granularity**: the assignment's "lag t-1/t-7/t-30" and "day of week" features are written for daily data. Adapted for weekly data as `lag_1` (prior week), `lag_4` (~1 month), `lag_52` (same week last year, capturing yearly seasonality), and calendar features `month`/`quarter`/`week_of_year` instead of day-of-week (which is constant for weekly data).

**Per-state vs. pooled models**: SARIMA and Prophet are trained per state (43 models each) since they're single-series methods. XGBoost and LSTM are trained as one pooled model across all states (with per-state scaling for LSTM, "State" as a categorical feature for XGBoost) since tree/deep models benefit from more data and learn shared cross-state patterns.

**Model selection**: lowest validation MAPE per state wins, since MAPE is scale-independent across states ranging from ~$1M to ~$400M/week (RMSE alone would bias toward whichever model does best on the largest states).

**Two-stage training**: models are first trained with the last 8 weeks held out (for honest validation/selection), then the winning model type per state is retrained on the full dataset (`finalize_models.py`) before serving — otherwise the API would forecast weeks already in the dataset rather than genuinely new ones.

**Recursive multi-step forecasting**: XGBoost and LSTM use lag/window features, so forecasting 8 weeks ahead means each step's input includes prior *predictions*, not real values — matching how the model would actually be used in production, and avoiding leakage that would make validation look artificially good.

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Health check |
| `GET /states` | List of states and which model serves each |
| `GET /forecast/{state}` | 8-week forecast for one state |
| `GET /models/summary` | Win count and average MAPE per model type |

Example:
```bash
curl http://127.0.0.1:8000/forecast/California
```
```json
{
  "state": "California",
  "model_used": "lstm",
  "forecast": [
    {"date": "2023-12-10", "predicted_sales": 868324708.34},
    ...
  ]
}
```

## Results

Run `python src/model_selector.py` to regenerate `models/model_comparison_summary.csv` with per-model win counts and average MAPE across all 43 states. Exact numbers vary slightly by machine (XGBoost/LSTM training isn't perfectly bit-reproducible across hardware due to floating-point summation order in parallel computation), but all four models typically land in the 1.5%-4% average MAPE range.

## Project structure

```
forecasting-system/
├── data/{raw,processed}/
├── src/                  Pipeline scripts (see Architecture above)
├── models/                Per-model artifacts, metrics, and final production models
├── api/                   FastAPI service
└── requirements.txt
```