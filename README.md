# Market Demand Forecasting

An end-to-end retail demand forecasting web application built with **Python, Scikit-learn, and Flask**. It combines two complementary forecasting approaches in a single clean interface:

1. **Historical Sales Forecast:** Predicts next-week unit demand using leak-free positive lag features (previous 4 weeks of sales + 4-week rolling mean), grouped by store and SKU.
2. **Price-Based Demand Prediction:** Estimates expected unit demand from store ID, total price, and base price with strict feature-order alignment between training and inference.

## Key Engineering Fixes

- **Eliminated Data Leakage:** Replaced negative shifts with strictly positive lag features (`lag_1`–`lag_4`) and a 4-week rolling mean, sorted chronologically and grouped by store/SKU.
- **Time-Based Evaluation:** Replaced random splits and R²-only evaluation with chronological train/test splits and retail planning metrics: **MAE, RMSE, WMAPE, and Forecast Bias**.
- **Feature-Order Safety:** Serialized each `RandomForestRegressor` together with its exact feature list using `joblib` inside a shared `src/` pipeline so training and Flask inference stay in sync.
- **Clean Architecture:** Consolidated multiple Flask apps and missing templates into one unified `app.py` with matching routes (`/`, `/predict-history`, `/predict-price`, `/health`).

## How to Run Locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows (use: source venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
python -m src.train            # Trains both models, prints metrics, saves to models/
python app.py                  # Starts Flask app at [http://127.0.0.1:5000](http://127.0.0.1:5000)
