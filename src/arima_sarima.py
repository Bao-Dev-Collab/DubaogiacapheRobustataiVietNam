"""ARIMA và SARIMA: kiểm định tính dừng, dự báo một bước và nhiều bước, dò lưới cấu hình trên Validation."""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller


# ---------- Kiểm định tính dừng ----------
def choose_d(y_train, alpha=0.05):
    """Kiểm định ADF trên tập Train để chọn bậc sai phân d (0 hoặc 1)."""
    adf_level = adfuller(y_train, autolag="AIC")[1]
    adf_diff = adfuller(np.diff(y_train), autolag="AIC")[1]
    d_order = 0 if adf_level < alpha else 1
    return d_order, adf_level, adf_diff


# ---------- Dự báo một bước ----------
def one_step_ahead(res_train, y_new):
    """Dự báo một bước cho từng điểm của y_new.

    Tham số của mô hình được giữ nguyên (đã ước lượng trên Train).
    Giá thực tế của các tuần trước được đưa dần vào trạng thái mô hình.
    """
    y_arr = np.asarray(y_new, dtype=float)
    extended = res_train.append(y_arr, refit=False)
    start = int(res_train.nobs)
    pred = extended.get_prediction(start=start, end=start + len(y_arr) - 1)
    return np.asarray(pred.predicted_mean, dtype=float)


# ---------- Dự báo nhiều bước ----------
def multi_step_forecast(res_train, y_known, steps, alpha=0.05):
    """Dự báo liền `steps` tuần từ một mốc, không dùng giá thực tế nào sau mốc đó.

    `y_known`: giá thực tế sau Train nhưng trước mốc dự báo (mảng rỗng nếu mốc là cuối Train).
    Tham số giữ nguyên như đã ước lượng trên Train.
    Trả về (dự báo, cận dưới, cận trên) của khoảng dự báo 1 - alpha.
    """
    y_k = np.asarray(y_known, dtype=float)
    res = res_train.append(y_k, refit=False) if len(y_k) else res_train
    forecast = res.get_forecast(steps=steps)
    interval = np.asarray(forecast.conf_int(alpha=alpha), dtype=float)
    return np.asarray(forecast.predicted_mean, dtype=float), interval[:, 0], interval[:, 1]


def rolling_h_step(res_train, y_new, horizons):
    """Dự báo trước h tuần cho từng điểm của y_new, với mỗi h trong `horizons`.

    Dự báo cho tuần t chỉ dùng giá thực tế đến hết tuần t-h. Các tuần đầu chưa đủ h tuần
    kể từ cuối Train để NaN, vì tham số đã được ước lượng trên toàn bộ Train.
    Với h = 1, kết quả trùng với `one_step_ahead`.
    """
    y_arr = np.asarray(y_new, dtype=float)
    preds = {h: np.full(len(y_arr), np.nan) for h in horizons}
    for origin in range(len(y_arr)):
        res = res_train.append(y_arr[:origin], refit=False) if origin else res_train
        path = np.asarray(res.forecast(max(horizons)), dtype=float)
        for h in horizons:
            if origin + h <= len(y_arr):
                preds[h][origin + h - 1] = path[h - 1]
    return preds


# ---------- ARIMA ----------
def build_arima(y_train, order):
    trend = "n" if order[1] > 0 else "c"
    return ARIMA(np.asarray(y_train, dtype=float), order=order, trend=trend)


def fit_arima_grid(y_train, y_val, candidates, empty_weeks=None):
    """Ước lượng từng cấu hình trên Train, chấm điểm bằng dự báo một bước CHỈ trên Validation.

    Không nhận dữ liệu Test để đảm bảo tách biệt hoàn toàn quá trình chọn siêu tham số.
    Trả về bảng kết quả (sắp theo RMSE trên Validation) và dict các mô hình đã fit.
    """
    y_val = np.asarray(y_val, dtype=float)
    keep = slice(None) if empty_weeks is None else ~np.asarray(empty_weeks, dtype=bool)
    rows, fits = [], {}
    for order in candidates:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                res = build_arima(y_train, order).fit()
                converged = bool(getattr(res, "mle_retvals", {}).get("converged", True))
                if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                    converged = False
                p_val = one_step_ahead(res, y_val)
        except Exception as exc:
            print(f"Bỏ qua ARIMA{order}: {type(exc).__name__}: {exc}")
            continue

        fits[order] = res
        rows.append({
            "order": order,
            "AIC (train)": res.aic,
            "MAE (val)": mean_absolute_error(y_val[keep], p_val[keep]),
            "RMSE (val)": np.sqrt(mean_squared_error(y_val[keep], p_val[keep])),
            "converged": converged,
        })

    if not rows:
        raise RuntimeError("Không có cấu hình ARIMA nào ước lượng thành công.")
    grid = pd.DataFrame(rows).sort_values("RMSE (val)").reset_index(drop=True)
    return grid, fits


# ---------- SARIMA ----------
def build_sarima(y_train, order, seasonal, period):
    trend = "n" if order[1] > 0 or seasonal[1] > 0 else "c"
    return SARIMAX(
        np.asarray(y_train, dtype=float),
        order=order,
        seasonal_order=(*seasonal, period),
        trend=trend,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )


def fit_sarima_grid(y_train, y_val, order, seasonal_candidates, period, maxiter=200,
                    empty_weeks=None):
    """Giữ (p, d, q) của ARIMA tốt nhất, dò cấu hình mùa vụ (P, D, Q) CHỈ trên Validation.

    Không nhận dữ liệu Test để đảm bảo tách biệt hoàn toàn quá trình chọn siêu tham số.
    """
    y_val = np.asarray(y_val, dtype=float)
    keep = slice(None) if empty_weeks is None else ~np.asarray(empty_weeks, dtype=bool)
    rows, fits = [], {}
    for seasonal in seasonal_candidates:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                res = build_sarima(y_train, order, seasonal, period).fit(disp=False, maxiter=maxiter)
                converged = bool(getattr(res, "mle_retvals", {}).get("converged", True))
                if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                    converged = False
                p_val = one_step_ahead(res, y_val)
        except Exception as exc:
            print(f"Bỏ qua seasonal {seasonal}: {type(exc).__name__}: {exc}")
            continue

        fits[seasonal] = res
        rows.append({
            "seasonal (P,D,Q)": seasonal,
            "AIC (train)": res.aic,
            "MAE (val)": mean_absolute_error(y_val[keep], p_val[keep]),
            "RMSE (val)": np.sqrt(mean_squared_error(y_val[keep], p_val[keep])),
            "converged": converged,
        })

    if not rows:
        raise RuntimeError("Không có cấu hình SARIMA nào ước lượng thành công.")
    grid = pd.DataFrame(rows).sort_values("RMSE (val)").reset_index(drop=True)
    return grid, fits
