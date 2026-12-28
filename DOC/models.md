# Các mô hình dự báo

Ba mô hình cùng dự báo giá cà phê Robusta tuần kế tiếp (VND/kg) trên chuỗi tuần trung bình các tỉnh có dữ liệu. Cơ sở lý thuyết đầy đủ xem `baseTheory_STL-XGBoost.docx`.

| Mô hình | Loại | Dữ liệu vào | Vai trò |
|---|---|---|---|
| Naive | Quy tắc | Giá tuần trước | Mốc tối thiểu |
| ARIMA | Thống kê, đơn biến | Lịch sử giá | Baseline |
| SARIMA | Thống kê, đơn biến, có mùa vụ | Lịch sử giá | Baseline |
| STL-XGBoost | Học máy, đa biến | Lịch sử giá + biến ngoại sinh, đều đến hết tuần t−1 | Mô hình đề xuất |

---

## 1. Naive

Dự báo tuần t bằng giá thực tế tuần t−1. Không có tham số. Mọi mô hình phải vượt mốc này mới có giá trị.

---

## 2. ARIMA(p, d, q)

**Ý tưởng.** Mô hình hóa chuỗi sau khi lấy sai phân d lần bằng tổ hợp p giá trị trễ (AR) và q sai số trễ (MA).

**Chọn d.** Kiểm định ADF trên Train: chuỗi gốc p = 0,997 (không dừng), sai phân bậc 1 p < 0,001 (dừng) → d = 1.

**Dò (p, q).** 16 cấu hình (p, q) ∈ {0,1,2,3}², mỗi cấu hình ước lượng trên Train và chấm bằng RMSE dự báo một bước trên Validation.

| Hạng | (p, d, q) | AIC train | MAE val | RMSE val |
|---:|---|---:|---:|---:|
| 1 | **(1, 1, 0)** | 4.903,6 | 3.683,3 | **4.877,5** |
| 2 | (0, 1, 1) | 4.902,7 | 3.710,7 | 4.894,0 |
| 3 | (0, 1, 0) | 4.905,1 | 3.679,3 | 4.908,3 |
| 4 | (2, 1, 1) | 4.906,1 | 3.719,4 | 4.915,7 |

**Cấu hình chọn: ARIMA(1, 1, 0)**, trend = "n" (vì d > 0).

| Tham số | Ước lượng | Sai số chuẩn | p-value |
|---|---:|---:|---:|
| ar.L1 | 0,099 | 0,028 | 0,001 |
| σ² | 8,93 × 10⁶ | 1,33 × 10⁵ | < 0,001 |

Hệ số AR nhỏ nên mô hình gần với bước ngẫu nhiên, tức là gần Naive.

![ARIMA](../NoteBook/images/04_arima.png)

---

## 3. SARIMA(p, d, q)(P, D, Q, s)

**Ý tưởng.** ARIMA cộng thêm thành phần tự hồi quy, sai phân và trung bình trượt theo mùa với chu kỳ s. Dữ liệu tuần nên s = 52 (xấp xỉ một năm), trùng `period` của STL.

**Dò (P, D, Q).** Giữ (1, 1, 0) từ ARIMA; thử 5 cấu hình mùa vụ nhỏ vì Train chỉ có khoảng 5 chu kỳ năm. Dùng `enforce_stationarity=False`, `enforce_invertibility=False` để ước lượng ổn định với chu kỳ dài.

| Hạng | (P, D, Q, 52) | AIC train | MAE val | RMSE val |
|---:|---|---:|---:|---:|
| 1 | **(0, 0, 1)** | 3.956,2 | 3.853,7 | **4.962,4** |
| 2 | (1, 0, 0) | 3.950,2 | 4.182,4 | 5.303,6 |
| 3 | (1, 1, 0) | 2.998,8 | 4.330,6 | 5.378,9 |
| 4 | (1, 0, 1) | 3.951,8 | 4.315,2 | 5.451,0 |
| 5 | (0, 1, 0) | 3.955,1 | 5.923,0 | 8.181,5 |

**Cấu hình chọn: SARIMA(1, 1, 0)(0, 0, 1, 52).**

| Tham số | Ước lượng | Sai số chuẩn | p-value |
|---|---:|---:|---:|
| ar.L1 | 0,126 | 0,029 | < 0,001 |
| ma.S.L52 | 0,160 | 0,184 | 0,385 |
| σ² | 8,93 × 10⁶ | 2,29 × 10⁵ | < 0,001 |

Hệ số mùa vụ không có ý nghĩa thống kê (p = 0,385): chu kỳ 52 tuần đóng góp rất ít vào giá cà phê trong giai đoạn này.

![SARIMA](../NoteBook/images/05_sarima.png)

---

## 4. STL-XGBoost

**Ý tưởng.** STL tách chuỗi giá thành xu hướng, mùa vụ, phần dư. Các thành phần này cùng biến động giá gần đây và biến động của biến ngoại sinh tạo thành vector đặc trưng cho XGBoost, một mô hình gradient boosting trên cây quyết định học được quan hệ phi tuyến.

**Nhãn là mức thay đổi giá**, không phải mức giá: mô hình học Δy_t = y_t − y_{t−1}, dự báo giá = y_{t−1} + Δŷ_t. Cây quyết định không ngoại suy được ra ngoài khoảng giá đã thấy khi huấn luyện, nên học mức thay đổi giúp mô hình theo kịp khi giá sang vùng mới.

### 4.1 Phân rã STL

`STL(log(y), period=52, seasonal=35, seasonal_deg=0, robust=True)`, viết trong hàm `fit_log_stl` dùng chung cho biểu đồ và đặc trưng.

- **Log giá:** biên độ dao động lớn dần theo mặt bằng giá, lấy log giúp biên độ ổn định hơn.
- **`seasonal=35`, `seasonal_deg=0`:** mùa vụ gần như cố định qua các năm, vì Train chỉ có khoảng 5 chu kỳ năm.
- **`robust=True`:** giảm ảnh hưởng của giá trị bất thường (như cú sốc 4–5/2024) lên trend và seasonal.

Trên Train, mùa vụ dao động từ −8,1 % đến +8,0 % quanh xu hướng; phần dư lên tới +45,1 % ở tuần 03/05/2024. Mùa vụ không đo hướng đi của giá, nên có lúc giá tăng mà mùa vụ giảm.

![STL](../NoteBook/images/03_phan_ra_stl.png)

### 4.2 Đặc trưng (25 chiều)

| Nhóm | Đặc trưng | Cách tính |
|---|---|---|
| STL trên log giá (6) | `trend_slope_13` | Độ dốc hồi quy tuyến tính trên 13 điểm cuối của trend |
| | `trend_chg_4` | trend[t−1] − trend[t−5] |
| | `seasonal_diff` | seasonal[t−52] − seasonal[t−53] |
| | `resid_lag_1`, `resid_lag_4`, `resid_lag_52` | Phần dư trễ 1, 4, 52 tuần |
| Biến động giá (4) | `price_diff_lag_{1,2,4,13}` | Δy tại 1, 2, 4, 13 tuần trước |
| Giá so với trung bình trượt (3) | `price_minus_ma_{4,13,52}` | y[t−1] − trung bình 4, 13, 52 tuần gần nhất |
| Ngoại sinh (7) | `london_vnd_chg_1w_lag1`, `london_vnd_chg_4w_lag1` | Giá London (VND/kg) tuần t−1 trừ tuần t−2, t−5 |
| | `usd_vnd_chg_1w_lag1`, `brent_chg_1w_lag1` | Tỷ giá, dầu Brent tuần t−1 trừ tuần t−2 |
| | `spread_lag_1` | y[t−1] − giá London (VND/kg) tuần t−1 |
| | `temp_mean_lag1`, `precip_sum_lag1` | Nhiệt độ trung bình, tổng lượng mưa tuần t−1 |
| Cuối tuần t−1 (5) | `spread_eow_lag1` | y[t−1] − giá London ngày cuối tuần t−1 |
| | `london_eow_chg_1w_lag1` | Giá London ngày cuối tuần t−1 trừ ngày cuối tuần t−2 |
| | `london_eow_minus_mean_lag1`, `usd_eow_minus_mean_lag1`, `brent_eow_minus_mean_lag1` | Giá trị ngày cuối tuần t−1 trừ trung bình tuần t−1 |

Mọi đặc trưng tại tuần t, kể cả biến ngoại sinh, chỉ dùng dữ liệu **đến hết tuần t−1**: STL được phân rã lại trên `y[:t]` cho từng mẫu (`make_diff_stl_features`, `build_diff_causal_dataset`). Xem [validation.md](validation.md) mục 4.

### 4.3 Tập huấn luyện

- Bắt đầu từ tuần thứ 104 của Train (cần ≥ 2 chu kỳ để STL ổn định) → 152 mẫu, từ 31/12/2021 đến 20/12/2024. Đã bỏ 5 mẫu mà tuần t hoặc t−1 không có giá thật, để mô hình không học nhãn Δy giả.
- Nhãn: Δy_t = y_t − y_{t−1} (VND/kg).

### 4.4 Siêu tham số XGBoost

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `n_estimators` | 80 | Số cây, vừa đủ tránh quá khớp với 152 mẫu |
| `max_depth` | 3 | Cây độ sâu 3 (tối đa 8 lá) |
| `min_child_weight` | 5 | Mỗi lá phải có đủ mẫu |
| `learning_rate` | 0,05 | Bước học |
| `subsample` | 0,85 | Tỷ lệ mẫu cho mỗi cây |
| `colsample_bytree` | 0,85 | Tỷ lệ đặc trưng cho mỗi cây, giảm lệ thuộc vào một biến |
| `reg_alpha` | 0,1 | Điều chuẩn L1 |
| `reg_lambda` | 1,0 | Điều chuẩn L2 |
| `objective` | reg:squarederror | Hàm mất mát bình phương (RMSE) |
| `random_state` | 42 | Cố định để tái lập |

Các giá trị này được **dò lưới 144 tổ hợp trên Validation** (chọn RMSE thấp nhất). Chạy lại bằng `python -m src.tune_xgb`.

### 4.5 Tầm quan trọng đặc trưng sau huấn luyện

| Đặc trưng | Tỷ trọng |
|---|---:|
| `spread_eow_lag1` | 0,140 |
| `temp_mean_lag1` | 0,093 |
| `london_eow_minus_mean_lag1` | 0,071 |
| `london_eow_chg_1w_lag1` | 0,063 |
| `spread_lag_1` | 0,056 |
| `london_vnd_chg_1w_lag1` | 0,055 |
| `usd_vnd_chg_1w_lag1` | 0,052 |
| `price_minus_ma_52` | 0,047 |
| 16 đặc trưng khác | 0,005–0,047 |
| `usd_eow_minus_mean_lag1` | 0 (không được dùng) |

Theo nhóm: 6 đặc trưng liên quan giá London chiếm khoảng 39 %, biến động giá nội địa khoảng 29 %, 6 đặc trưng STL khoảng 14 %, thời tiết khoảng 11 %, tỷ giá và dầu khoảng 7 %.

Tỷ trọng của nhiệt độ có thể chỉ là trùng hợp: các tuần nóng nhất trong Train gần như trùng với cú sốc giá tháng 4–5/2024 (mục 15.4 của notebook).

### 4.6 Dự báo rolling

```
history = Train (giá và ngoại sinh)
for mỗi tuần t trong Validation + Test:
    features = make_diff_stl_features(history_y, history_exog)      # chỉ đến hết tuần t−1
    Δŷ[t]    = model.predict(features)
    pred[t]  = y[t−1] + Δŷ[t]
    history  = history + giá thực tế[t], ngoại sinh[t]      # tham số XGBoost không đổi
```

![STL-XGBoost](../NoteBook/images/06_stl_xgboost.png)

---

## 5. So sánh nhanh

| | ARIMA | SARIMA | STL-XGBoost |
|---|---|---|---|
| Số tham số ước lượng | 2 | 3 | 80 cây × ≤ 8 lá, không huấn luyện lại khi rolling |
| Dùng biến ngoại sinh | Không | Không | Có (12 đặc trưng trễ t−1 + cuối tuần t−1) |
| Mùa vụ | Không | Có, không có ý nghĩa | Có qua STL |
| Chọn siêu tham số | Trên Validation | Trên Validation | Dò lưới trên Validation |
| MAPE Test | 1,70 % | 1,78 % | **1,41 %** |

Kết quả chi tiết xem [evaluation.md](evaluation.md).
