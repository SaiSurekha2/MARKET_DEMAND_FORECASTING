import pandas as pd

# Update these if your data.csv uses slightly different column names
DATE_COL = "week"
STORE_COL = "store_id"
SKU_COL = "sku_id"
TARGET_COL = "units_sold"
TOTAL_PRICE_COL = "total_price"
BASE_PRICE_COL = "base_price"

HISTORY_FEATURES = ["lag_1", "lag_2", "lag_3", "lag_4", "rolling_mean_4"]
PRICE_FEATURES = [STORE_COL, TOTAL_PRICE_COL, BASE_PRICE_COL]


def load_and_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    if DATE_COL in df.columns:
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="mixed", dayfirst=True, errors="coerce")

    for col in [TARGET_COL, TOTAL_PRICE_COL, BASE_PRICE_COL]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[TARGET_COL])
    return df


def build_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free positive lag features grouped by store & SKU."""
    group_cols = [c for c in [STORE_COL, SKU_COL] if c in df.columns]
    sort_cols = group_cols + ([DATE_COL] if DATE_COL in df.columns else [])

    out = df.sort_values(sort_cols).copy()

    if group_cols:
        grouped = out.groupby(group_cols)[TARGET_COL]
        for lag in range(1, 5):
            out[f"lag_{lag}"] = grouped.shift(lag)
        out["rolling_mean_4"] = out.groupby(group_cols)["lag_1"].transform(
            lambda s: s.rolling(window=4).mean()
        )
    else:
        for lag in range(1, 5):
            out[f"lag_{lag}"] = out[TARGET_COL].shift(lag)
        out["rolling_mean_4"] = out["lag_1"].rolling(window=4).mean()

    return out.dropna(subset=HISTORY_FEATURES).reset_index(drop=True)
