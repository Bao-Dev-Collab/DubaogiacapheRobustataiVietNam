"""Hàm đánh giá dự báo: MAE, RMSE, MAPE và kiểm định Diebold-Mariano."""

import numpy as np
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _clean_pair(y_true, y_pred, empty_weeks=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) != len(y_pred):
        raise ValueError(f"Độ dài không khớp: y_true={len(y_true)}, y_pred={len(y_pred)}")
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if empty_weeks is not None:
        empty = np.asarray(empty_weeks, dtype=bool)
        if len(empty) != len(y_true):
            raise ValueError(f"Độ dài empty_weeks ({len(empty)}) khác y_true ({len(y_true)})")
        mask &= ~empty
    if not mask.any():
        raise ValueError("Không còn quan sát hợp lệ nào để đánh giá sau khi lọc.")
    return y_true[mask], y_pred[mask]


def evaluate(y_true, y_pred, model_name, empty_weeks=None):
    """Tính MAE, RMSE, MAPE; bỏ các tuần có cờ True trong `empty_weeks` (tuần không có giá thật)."""
    yt, yp = _clean_pair(y_true, y_pred, empty_weeks=empty_weeks)
    mae = mean_absolute_error(yt, yp)
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mape = np.mean(np.abs((yt - yp) / np.maximum(np.abs(yt), 1e-8))) * 100
    return {
        "Model": model_name,
        "MAE (VNĐ/kg)": mae,
        "RMSE (VNĐ/kg)": rmse,
        "MAPE (%)": mape,
    }


def diebold_mariano_test(y_true, pred_a, pred_b, loss="sq", empty_weeks=None, hln=True):
    """Kiểm định Diebold-Mariano (h=1) so sánh sai số dự báo giữa mô hình A và B.

    - `loss`: "sq" (sai số bình phương, ứng với RMSE) hoặc "abs" (tuyệt đối, ứng với MAE).
    - `empty_weeks`: cờ True cho tuần không có giá thật (bị bỏ khi kiểm định).
    - `hln=True`: áp dụng hiệu chỉnh Harvey-Leybourne-Newbold cho mẫu nhỏ (h=1: sqrt((n-1)/n)).

    Trả về (dm_stat, p_value); dm_stat < 0 nghĩa là mô hình A có sai số thấp hơn B.
    """
    y_true = np.asarray(y_true, dtype=float)
    pred_a = np.asarray(pred_a, dtype=float)
    pred_b = np.asarray(pred_b, dtype=float)
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("y_true, pred_a và pred_b phải có cùng độ dài.")

    mask = np.isfinite(y_true) & np.isfinite(pred_a) & np.isfinite(pred_b)
    if empty_weeks is not None:
        empty = np.asarray(empty_weeks, dtype=bool)
        if len(empty) != len(y_true):
            raise ValueError(f"Độ dài empty_weeks ({len(empty)}) khác y_true ({len(y_true)})")
        mask &= ~empty

    e_a = y_true[mask] - pred_a[mask]
    e_b = y_true[mask] - pred_b[mask]
    d = (e_a ** 2 - e_b ** 2) if loss == "sq" else (np.abs(e_a) - np.abs(e_b))
    n = len(d)
    if n < 2 or np.std(d, ddof=1) == 0:
        return 0.0, 1.0
    dm_stat = float(np.mean(d) / (np.std(d, ddof=1) / np.sqrt(n)))
    if hln:
        dm_stat *= float(np.sqrt((n - 1) / n))
    p_val = float(2.0 * stats.t.sf(np.abs(dm_stat), df=n - 1))
    return dm_stat, p_val