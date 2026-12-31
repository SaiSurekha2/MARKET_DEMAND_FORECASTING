from pathlib import Path
import joblib
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

_history_bundle = joblib.load(MODELS_DIR / "history_demand_model.joblib")
_price_bundle = joblib.load(MODELS_DIR / "price_demand_model.joblib")


def predict_from_history(lag_1: float, lag_2: float, lag_3: float, lag_4: float) -> float:
    rolling_mean_4 = (lag_1 + lag_2 + lag_3 + lag_4) / 4.0
    row = pd.DataFrame(
        [[lag_1, lag_2, lag_3, lag_4, rolling_mean_4]],
        columns=_history_bundle["features"],
    )
    pred = float(_history_bundle["model"].predict(row)[0])
    return round(max(0.0, pred), 2)


def predict_from_price(store_id: float, total_price: float, base_price: float) -> float:
    row = pd.DataFrame(
        [[store_id, total_price, base_price]],
        columns=_price_bundle["features"],
    )
    pred = float(_price_bundle["model"].predict(row)[0])
    return round(max(0.0, pred), 2)
