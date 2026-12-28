# Tham số, siêu tham số và ngưỡng trong bài

Ba loại "con số" xuất hiện trong ba mô hình, khác nhau về ai quyết định và khi nào:

| Loại | Ai quyết định | Khi nào | Ví dụ trong bài |
|---|---|---|---|
| **Tham số (trọng số)** | Mô hình tự học từ Train | Trong lúc huấn luyện | Hệ số AR của ARIMA; ngưỡng chia và giá trị lá của cây XGBoost |
| **Siêu tham số** | Người làm chọn trước | Trước khi huấn luyện | Bậc (p, d, q); số cây, độ sâu của XGBoost |
| **Ngưỡng quyết định** | Người làm đặt | Khi chọn cấu hình, kiểm định | p-value < 0,05 trong ADF; chọn RMSE Validation thấp nhất |

---

## 1. Ngưỡng dùng chung

| Ngưỡng | Giá trị | Dùng ở đâu | Kết quả |
|---|---|---|---|
| Mức ý nghĩa ADF | α = 0,05 | Chọn bậc sai phân d | p chuỗi gốc = 0,997 > 0,05 → không dừng; p sai phân < 0,001 → dừng → **d = 1** |
| Tiêu chí chọn cấu hình | RMSE trên Validation thấp nhất | ARIMA, SARIMA, STL-XGBoost | Chọn (1,1,0), (0,0,1,52) và cấu hình XGBoost 80 cây |
| Mức ý nghĩa hệ số | p < 0,05 | Đọc summary ARIMA, SARIMA | `ma.S.L52` p = 0,385 → không có ý nghĩa |
| Số tuần lịch sử tối thiểu cho STL | 2 × period = 104 | `make_diff_stl_features` | Tập huấn luyện XGBoost bắt đầu từ tuần 104, bỏ 5 mẫu dính tuần trống → 152 mẫu |
| Điền tuần không có giá | ≤ 2 tuần liên tiếp | `to_weekly` | Lấy giá tuần trước (cùng giới hạn cho `eow_*`), không nội suy; 8 tuần được gắn cờ `is_empty_week`, loại khỏi tập huấn luyện `Δy` và không dùng để chấm điểm |
| Mốc chia tập | 01/01/2025 và 01/01/2026 | `split_by_time` | 261 / 52 / 21 tuần (chấm 48 tuần Validation, 20 tuần Test) |

---

## 2. ARIMA(1, 1, 0)

### 2.1 Siêu tham số (chọn trước)

| Siêu tham số | Giá trị | Cách chọn |
|---|---:|---|
| d (bậc sai phân) | 1 | Kiểm định ADF trên Train |
| p (bậc AR) | 1 | Dò 0–3, chọn RMSE Validation thấp nhất |
| q (bậc MA) | 0 | Dò 0–3, chọn RMSE Validation thấp nhất |
| trend | "n" | Không có hằng số vì d > 0 |

Lưới dò: 16 cấu hình (p, q) ∈ {0,1,2,3}². Bốn cấu hình tốt nhất:

| (p, d, q) | AIC train | MAE val | RMSE val |
|---|---:|---:|---:|
| **(1, 1, 0)** | 4.903,6 | 3.683,3 | **4.877,5** |
| (0, 1, 1) | 4.902,7 | 3.710,7 | 4.894,0 |
| (0, 1, 0) | 4.905,1 | 3.679,3 | 4.908,3 |
| (2, 1, 1) | 4.906,1 | 3.719,4 | 4.915,7 |

### 2.2 Tham số (mô hình học được trên Train)

Phương trình: Δy_t = φ₁ · Δy_{t−1} + ε_t, với ε_t ~ N(0, σ²)

| Tham số | Ước lượng | Sai số chuẩn | z | p-value | Khoảng tin cậy 95 % |
|---|---:|---:|---:|---:|---|
| φ₁ (`ar.L1`) | 0,0988 | 0,028 | 3,47 | 0,001 | [0,043 ; 0,155] |
| σ² (`sigma2`) | 8,935 × 10⁶ | 1,33 × 10⁵ | 67,0 | < 0,001 | [8,67 × 10⁶ ; 9,20 × 10⁶] |

Đọc: chỉ khoảng 10 % mức thay đổi của tuần trước được mang sang tuần sau. Mô hình gần với bước ngẫu nhiên, nên kết quả gần Naive.

Chẩn đoán phần dư: Ljung-Box Q = 0,52 (p = 0,47, không còn tự tương quan ở độ trễ 1, nhưng kiểm tra 4 và 8 tuần trên Train thì vẫn còn, xem mục 15.3 của notebook); Jarque-Bera p < 0,001, độ lệch −5,98, độ nhọn 83,5 (phần dư không chuẩn, có đuôi rất dày do cú sốc giá).

---

## 3. SARIMA(1, 1, 0)(0, 0, 1, 52)

### 3.1 Siêu tham số

| Siêu tham số | Giá trị | Cách chọn |
|---|---:|---|
| (p, d, q) | (1, 1, 0) | Giữ từ ARIMA tốt nhất |
| s (chu kỳ mùa vụ) | 52 | Dữ liệu tuần, một năm ≈ 52 tuần, trùng `period` của STL |
| P (AR mùa vụ) | 0 | Dò 5 cấu hình, chọn RMSE Validation thấp nhất |
| D (sai phân mùa vụ) | 0 | như trên |
| Q (MA mùa vụ) | 1 | như trên |
| `enforce_stationarity` | False | Ước lượng ổn định với chu kỳ dài |
| `enforce_invertibility` | False | như trên |
| `maxiter` | 200 | Số vòng tối ưu tối đa |

Lưới dò 5 cấu hình (P, D, Q):

| (P, D, Q, 52) | AIC train | MAE val | RMSE val |
|---|---:|---:|---:|
| **(0, 0, 1)** | 3.956,2 | 3.853,7 | **4.962,4** |
| (1, 0, 0) | 3.950,2 | 4.182,4 | 5.303,6 |
| (1, 1, 0) | 2.998,8 | 4.330,6 | 5.378,9 |
| (1, 0, 1) | 3.951,8 | 4.315,2 | 5.451,0 |
| (0, 1, 0) | 3.955,1 | 5.923,0 | 8.181,5 |

Lưu ý (1, 1, 0) có AIC thấp nhất nhưng RMSE Validation kém hơn; đây là lý do chọn theo Validation chứ không theo AIC.

### 3.2 Tham số

Phương trình: Δy_t = φ₁ · Δy_{t−1} + ε_t + Θ₁ · ε_{t−52}

| Tham số | Ước lượng | Sai số chuẩn | z | p-value | Khoảng tin cậy 95 % |
|---|---:|---:|---:|---:|---|
| φ₁ (`ar.L1`) | 0,1262 | 0,029 | 4,39 | < 0,001 | [0,070 ; 0,183] |
| Θ₁ (`ma.S.L52`) | 0,1598 | 0,184 | 0,87 | **0,385** | [−0,201 ; 0,520] |
| σ² (`sigma2`) | 8,935 × 10⁶ | 2,29 × 10⁵ | 39,0 | < 0,001 | [8,49 × 10⁶ ; 9,38 × 10⁶] |

Đọc: Θ₁ có khoảng tin cậy chứa 0, nghĩa là thành phần mùa vụ 52 tuần không đóng góp có ý nghĩa. SARIMA về bản chất là ARIMA cộng thêm nhiễu.

---

## 4. STL-XGBoost

Mô hình dự báo **mức thay đổi giá** Δy_t = y_t − y_{t−1} rồi cộng vào giá tuần trước.

### 4.1 Siêu tham số của STL và đặc trưng

| Siêu tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `period` | 52 | Chu kỳ mùa vụ (tuần) |
| Thang đo | log(giá) | Biên độ dao động tăng theo mặt bằng giá. Đổi từ giá gốc sang log cùng hai dòng dưới: RMSE Validation trung bình 12 seed giảm từ 3.824 xuống 3.576 (đo với cấu hình 50 cây trước đây) |
| `seasonal` | 35 | Mùa vụ gần như giống nhau giữa các năm (trước đây để mặc định 7) |
| `seasonal_deg` | 0 | Làm trơn mùa vụ bằng trung bình, không bám theo xu hướng riêng của từng năm (trước đây để mặc định 1) |
| `robust` | True | Dùng trọng số robustness, giảm ảnh hưởng của điểm bất thường lên trend và seasonal |
| Số điểm tính độ dốc trend | 13 | Hồi quy tuyến tính trên 13 tuần cuối của trend để lấy `trend_slope_13` |
| Cửa sổ thay đổi trend | 4 | `trend_chg_4` = trend[t−1] − trend[t−5] |
| Độ trễ phần dư | 1, 4, 52 | `resid_lag_*` |
| Độ trễ thay đổi giá | 1, 2, 4, 13 | `price_diff_lag_*` |
| Cửa sổ trung bình trượt | 4, 13, 52 | `price_minus_ma_*` = y[t−1] − trung bình cửa sổ |
| Cửa sổ thay đổi giá London (trễ t−1) | 1, 4 | `london_vnd_chg_1w_lag1`, `london_vnd_chg_4w_lag1` |
| Tín hiệu giá đóng cửa cuối tuần t−1 (`eow_*`) | — | `london_eow_minus_mean_lag1`, `london_eow_chg_1w_lag1`, `spread_eow_lag1`, `usd_eow_minus_mean_lag1`, `brent_eow_minus_mean_lag1` |
| `start_pos` | 104 | Mẫu huấn luyện đầu tiên, cần ≥ 2 chu kỳ lịch sử |

### 4.2 Siêu tham số của XGBoost

| Siêu tham số | Giá trị | Vai trò | Tác dụng chống quá khớp |
|---|---:|---|---|
| `n_estimators` | 80 | Số cây (số vòng boosting) | Ít cây → mô hình đơn giản |
| `max_depth` | 3 | Độ sâu tối đa mỗi cây (≤ 8 lá) | Giới hạn tương tác sâu |
| `min_child_weight` | 5 | Tổng Hessian tối thiểu ở một lá | Lá phải có đủ mẫu, không bám vài điểm lẻ |
| `learning_rate` (η) | 0,05 | Hệ số co mỗi cây đóng góp | Cân bằng tốc độ học với 80 cây |
| `subsample` | 0,85 | Tỷ lệ mẫu ngẫu nhiên cho mỗi cây | < 1 giảm phương sai |
| `colsample_bytree` | 0,85 | Tỷ lệ đặc trưng cho mỗi cây | Giảm lệ thuộc vào một biến đơn lẻ |
| `reg_alpha` (α) | 0,1 | Điều chuẩn L1 trên giá trị lá | Kéo giá trị lá về 0 |
| `reg_lambda` (λ) | 1,0 | Điều chuẩn L2 trên giá trị lá | Làm trơn giá trị lá |
| `gamma` (γ) | 0 (mặc định) | Độ lợi tối thiểu để tách một nút | |
| `objective` | reg:squarederror | Hàm mất mát bình phương | Tối ưu trực tiếp theo RMSE trên Validation |
| `refit_every` | None | Không huấn luyện lại khi rolling (trước đây 13 tuần) | Chọn trên Validation: RMSE 3.470 so với 3.832 khi huấn luyện lại mỗi 13 tuần |
| `random_state` | 42 | Hạt giống ngẫu nhiên | Tái lập kết quả |

Các giá trị này được **chọn qua dò lưới 144 tổ hợp trên Validation** bằng `src/tune_xgb.py` (tiêu chí RMSE thấp nhất với bộ đặc trưng nhân quả trễ t−1 + cuối tuần t−1). Vì 80 là số cây lớn nhất trong lưới, nhóm đã thử thêm 100–200 cây với bước học 0,03, 0,05 và 0,1, cũng chỉ trên Validation: không cấu hình nào tốt hơn (RMSE thấp nhất 3.476 so với 3.470).

Hàm mục tiêu mà XGBoost tối thiểu hoá (xem chương lý thuyết 2.3.2):

Obj = Σ loss(y_i, ŷ_i) + Σ_k [ γ·T_k + ½·λ·‖w_k‖² + α·‖w_k‖₁ ]

với T_k số lá và w_k giá trị lá của cây k; loss ở đây là (Δy − Δŷ)².

### 4.3 Tham số (mô hình học được)

XGBoost không có vài hệ số như ARIMA mà có **80 cây**, mỗi cây tối đa 8 lá (độ sâu 3) trên **25 đặc trưng** (chỉ dùng dữ liệu đến hết tuần t−1). Tham số học được gồm:

| Thành phần | Mô tả | Số lượng |
|---|---|---|
| Đặc trưng chia tại mỗi nút | Biến nào được dùng để rẽ nhánh | ≤ 7 nút × 80 cây |
| **Ngưỡng chia** (split threshold) | Giá trị so sánh tại nút, ví dụ `spread_eow_lag1 ≤ −12.000` | ≤ 7 × 80 |
| Giá trị lá (leaf weight) | Số cộng vào dự báo Δŷ khi mẫu rơi vào lá đó, nhân với η | ≤ 8 × 80 |

Dự báo Δŷ = giá trị khởi tạo + η · Σ (giá trị lá mà mẫu rơi vào ở mỗi cây); giá dự báo = y_{t−1} + Δŷ.

Tóm tắt bằng **tầm quan trọng đặc trưng** (trên tập Train 2020–2024):

| Đặc trưng | Tầm quan trọng |
|---|---:|
| `spread_eow_lag1` | 0,1401 |
| `temp_mean_lag1` | 0,0930 |
| `london_eow_minus_mean_lag1` | 0,0709 |
| `london_eow_chg_1w_lag1` | 0,0631 |
| `spread_lag_1` | 0,0561 |
| `london_vnd_chg_1w_lag1` | 0,0553 |
| `usd_vnd_chg_1w_lag1` | 0,0516 |
| `price_minus_ma_52` | 0,0474 |
| `price_diff_lag_4` | 0,0473 |
| `price_diff_lag_2` | 0,0445 |
| `price_diff_lag_1` | 0,0441 |
| `resid_lag_4` | 0,0436 |
| `price_minus_ma_4` | 0,0377 |
| 11 đặc trưng khác (`price_diff_lag_13`, `price_minus_ma_13`, `trend_slope_13`, `trend_chg_4`, `resid_lag_1`, `seasonal_diff`, `precip_sum_lag1`, `resid_lag_52`, `brent_eow_minus_mean_lag1`, `london_vnd_chg_4w_lag1`, `brent_chg_1w_lag1`) | 0,0045–0,0344 |
| 1 đặc trưng không được dùng (`usd_eow_minus_mean_lag1`) | 0,0000 |

Đọc: chênh lệch giữa giá nội địa và giá London cuối tuần trước (`spread_eow_lag1`) quan trọng nhất, khoảng 14 %. Nhóm 5 đặc trưng cuối tuần t−1 chiếm tổng cộng khoảng 29 %, nhóm 6 đặc trưng STL khoảng 14 %. Nhiệt độ đứng thứ hai nhưng có thể chỉ là trùng hợp với cú sốc giá tháng 4–5/2024 (mục 15.4 của notebook).

---

## 5. Tham số nào đang gây vấn đề

| Mô hình | Vấn đề quan sát được | Tham số liên quan | Nên làm |
|---|---|---|---|
| ARIMA | ≈ Naive | φ₁ nhỏ (0,099) | Chuỗi gần bước ngẫu nhiên, ARIMA đơn biến không cải thiện được nhiều; chấp nhận làm baseline |
| SARIMA | Kém ARIMA | Θ₁ không có ý nghĩa (p = 0,385) | Bỏ thành phần mùa vụ, hoặc thử s khác 52 |
| STL-XGBoost | Chỉ có 152 mẫu huấn luyện khi gộp trung bình các tỉnh | `start_pos` = 104, tổng hợp trung bình vùng | Thử mô hình Global Panel theo từng tỉnh để tăng lên ~600–700 mẫu |
| STL-XGBoost | `usd_eow_minus_mean_lag1` không được dùng | Bộ 25 đặc trưng | Có thể thử bỏ đặc trưng này, so trên Validation |
| STL-XGBoost | Lưới dò còn nhỏ (144 tổ hợp) | Bảng 4.2 | Mở rộng `PARAM_GRID` trong `src/tune_xgb.py`, so trên Validation (không chạm Test) |

Nguyên tắc tinh chỉnh: thay đổi siêu tham số → huấn luyện lại trên Train → đo trên Validation → chọn cấu hình tốt nhất → báo cáo một lần duy nhất trên Test.
