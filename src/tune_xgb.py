"""Dò lưới siêu tham số XGBoost trên Validation (KHÔNG chạm tập Test) và lưu kết quả tái lập.

Chạy từ thư mục gốc của repo:
    python -m src.tune_xgb
"""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.data_processing import (
    EMPTY_WEEK_COLUMN,
    EOW_COLUMNS,
    EXOG_COLUMNS,
    TARGET_COLUMN,
    clean_data,
    drop_duplicates,
    fill_missing,
    find_dataset,
    load_dataset,
    split_by_time,
    to_weekly,
)
from src.evaluation import evaluate
from src.stl_xgboost import build_diff_causal_dataset, make_diff_stl_features


PARAM_GRID = {
    "n_estimators": [30, 50, 80],
    "max_depth": [2, 3],
    "learning_rate": [0.03, 0.05, 0.1],
    "min_child_weight": [5, 10],
    "colsample_bytree": [0.6, 0.85],
    "subsample": [0.85],
    "reg_alpha": [0.1, 0.5],
    "reg_lambda": [1.0],
}


def build_val_feature_matrix(train_df, val_df, stl_exog_cols, period=52):
    """Tạo sẵn vector đặc trưng nhân quả cho Validation để không phải chạy lại STL ở mỗi tổ hợp."""
    hist_y = train_df[TARGET_COLUMN].copy()
    hist_exog = train_df[stl_exog_cols].copy()
    rows = []
    for timestamp, row in val_df.iterrows():
        rows.append(make_diff_stl_features(hist_y, hist_exog, period=period))
        hist_y.loc[timestamp] = float(row[TARGET_COLUMN])
        hist_exog.loc[timestamp] = row[stl_exog_cols]
    return pd.DataFrame(rows, index=val_df.index)


def run_grid_search(save_csv=True):
    df = load_dataset(find_dataset())
    df = drop_duplicates(fill_missing(clean_data(df, TARGET_COLUMN), TARGET_COLUMN))
    weekly = to_weekly(df, TARGET_COLUMN, EXOG_COLUMNS, eow_cols=EOW_COLUMNS)
    train, val, _ = split_by_time(weekly)  # Tuyệt đối KHÔNG chạm tập Test

    stl_exog_cols = EXOG_COLUMNS + [f"eow_{c}" for c in EOW_COLUMNS]
    X_train, dy_train = build_diff_causal_dataset(
        train[TARGET_COLUMN],
        train[stl_exog_cols],
        start_pos=104,
        period=52,
        empty_weeks=train[EMPTY_WEEK_COLUMN],
    )
    X_val = build_val_feature_matrix(train, val, stl_exog_cols, period=52)
    prev_val_y = np.concatenate([[train[TARGET_COLUMN].iloc[-1]], val[TARGET_COLUMN].to_numpy()[:-1]])
    y_val = val[TARGET_COLUMN].to_numpy(dtype=float)
    empty_val = val[EMPTY_WEEK_COLUMN].to_numpy(dtype=bool)

    keys = list(PARAM_GRID.keys())
    combos = list(product(*(PARAM_GRID[k] for k in keys)))
    print(f"Đang dò {len(combos)} tổ hợp siêu tham số (Train={len(X_train)} mẫu, Val={int((~empty_val).sum())} tuần chấm)...")

    results = []
    for values in combos:
        params = dict(zip(keys, values))
        model = XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            **params,
        )
        model.fit(X_train, dy_train)
        pred_val = prev_val_y + model.predict(X_val)
        metrics = evaluate(y_val, pred_val, "STL-XGBoost", empty_weeks=empty_val)
        results.append({
            **params,
            "MAE (val)": metrics["MAE (VNĐ/kg)"],
            "RMSE (val)": metrics["RMSE (VNĐ/kg)"],
            "MAPE (val %)": metrics["MAPE (%)"],
        })

    table = pd.DataFrame(results).sort_values("RMSE (val)").reset_index(drop=True)
    if save_csv:
        out_path = Path(__file__).resolve().parent.parent / "DOC" / "xgb_grid_results.csv"
        table.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"Đã lưu kết quả dò lưới: {out_path}")

    print("\nTop 10 tổ hợp tốt nhất trên Validation:")
    print(table.head(10).round(3).to_string(index=False))
    return table


if __name__ == "__main__":
    run_grid_search()