from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.preprocessing import (
    DATE_COL,
    HISTORY_FEATURES,
    PRICE_FEATURES,
    TARGET_COL,
    build_lag_features,
    load_and_clean,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "data.csv"
MODELS_DIR = BASE_DIR / "models"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    total_actual = float(np.sum(np.abs(y_true)))
    wmape = float(np.sum(np.abs(y_true - y_pred)) / total_actual * 100) if total_actual else 0.0
    bias = float(np.mean(y_pred - y_true))
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "WMAPE_%": round(wmape, 2), "Bias": round(bias, 2)}


def time_based_split(df: pd.DataFrame, test_ratio: float = 0.2):
    if DATE_COL in df.columns:
        df = df.sort_values(DATE_COL).reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_ratio))
    return df.iloc[:split_idx], df.iloc[split_idx:]


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    df = load_and_clean(str(DATA_PATH))

    # --- Model A: Historical Lag-Based Weekly Demand Model ---
    lag_df = build_lag_features(df)
    train_a, test_a = time_based_split(lag_df)

    model_history = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model_history.fit(train_a[HISTORY_FEATURES], train_a[TARGET_COL])
    preds_a = model_history.predict(test_a[HISTORY_FEATURES])
    print("Model A (Historical Lags) Metrics:", compute_metrics(test_a[TARGET_COL].values, preds_a))

    joblib.dump(
        {"model": model_history, "features": HISTORY_FEATURES},
        MODELS_DIR / "history_demand_model.joblib",
    )

    # --- Model B: Price-Based Demand Model ---
    price_df = df.dropna(subset=PRICE_FEATURES + [TARGET_COL])
    train_b, test_b = time_based_split(price_df)

    model_price = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model_price.fit(train_b[PRICE_FEATURES], train_b[TARGET_COL])
    preds_b = model_price.predict(test_b[PRICE_FEATURES])
    print("Model B (Price-Based) Metrics:", compute_metrics(test_b[TARGET_COL].values, preds_b))

    joblib.dump(
        {"model": model_price, "features": PRICE_FEATURES},
        MODELS_DIR / "price_demand_model.joblib",
    )
    print(f"Saved both models to {MODELS_DIR}")


if __name__ == "__main__":
    main()
