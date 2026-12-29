# Báo cáo rà soát kỹ thuật & hướng dẫn đồng bộ toàn bộ đồ án

*Cập nhật: 29/12/2026 — Áp dụng cho phiên bản cuối cùng của repository `DubaogiacapheRobustataiVietNam`.*

---

## 1. Tổng hợp các lỗi đã khắc phục hoàn tất trong repository

| Nhóm | Hạng mục đã sửa | Trạng thái |
|---|---|---|
| **Xử lý dữ liệu (`src/data_processing.py`)** | Bỏ nội suy hai phía (tránh leakage), đổi sang `ffill(limit=2)` áp dụng đồng nhất cho cả `eow_*`; cộng tổng `precipitation_sum` theo tuần (đổi tuần rỗng từ `0` về `NaN` trước khi `ffill`); sắp xếp trước khi `drop_duplicates`; thêm hàm `detect_daily_anomalies()`; ghi rõ "trung bình các tỉnh có dữ liệu" | ✅ Đã xong |
| **Đánh giá & kiểm định (`src/evaluation.py`)** | Thêm kiểm tra độ dài mảng, lọc `NaN`/`inf`; bổ sung tham số `empty_weeks` và hiệu chỉnh **Harvey-Leybourne-Newbold** (`hln=True`) cho kiểm định Diebold-Mariano | ✅ Đã xong |
| **ARIMA / SARIMA (`src/arima_sarima.py`)** | Bỏ `y_future` khỏi `fit_arima_grid` / `fit_sarima_grid` (chỉ nhận `y_val`, tách biệt hoàn toàn khỏi Test); bắt `ConvergenceWarning` và xuất cột `converged` | ✅ Đã xong |
| **STL-XGBoost (`src/stl_xgboost.py`)** | Phân rã STL trên `log(y)` (`period=52, seasonal=35, seasonal_deg=0, robust=True`); dự báo sai phân `Δy_t` nhân quả với 25 đặc trưng (đến hết tuần `t−1`); loại mẫu dính tuần trống khỏi `dy_train` (**152 mẫu**); giữ nguyên siêu tham số khi `refit_every` chạy | ✅ Đã xong |
| **Dò lưới tái lập (`src/tune_xgb.py`)** | Dò lưới 144 tổ hợp siêu tham số XGBoost chỉ trên Validation (không chạm Test); tìm được bộ tốt nhất `n_estimators=80, learning_rate=0,05` | ✅ Đã xong |
| **Notebook (`NoteBook/Agriculture_Prediction.ipynb`)** | Đánh số liên tục `1 → 15.5`, ẩn đường dẫn máy cá nhân, đánh dấu 8 tuần trống trên biểu đồ `02_chia_tap.png`, đổi `y_train → dy_train`, chạy trực tiếp `diebold_mariano_test` & xuất CSV tại mục `15.5`; chạy lại `Restart & Run All` (72 cells, `In [1]..In [34]`, khớp 100% MD5 với 9 ảnh trong `NoteBook/images/`) | ✅ Đã xong |
| **Tài liệu Markdown & cấu hình** | Đồng bộ `README.md`, `DOC/*.md`, `contribution.md`, `requirements.txt`, `src/__init__.py`, `.gitignore`; xóa `NoteBook/bao_cao.html` bản cũ (v2) và bản trùng `PhamQuocBao_AI_prompting_Log.md` ở gốc repo | ✅ Đã xong |
| **Cơ sở lý thuyết (`DOC/baseTheory_STL-XGBoost.docx`)** | Bổ sung mục **2.4.4** giải thích điều chỉnh thực nghiệm sang **log-STL** và dự báo sai phân `Δy_t` với 25 đặc trưng nhân quả | ✅ Đã xong |
| **Slide (`presentation/Đồ Án Thực Tế Khoa Học Dữ Liệu.pptx`)** | Cập nhật toàn bộ số liệu, bảng kết quả, 5 biểu đồ mới, sửa `T.S. → TS.`, sửa `Trần Quốc Bảo → Phạm Quốc Bảo` (Slide 24), bỏ toàn bộ hướng dẫn animation Canva ở speaker notes | ✅ Đã xong |
| **Tiểu luận (`N7_TieuLuan.pdf`)** | Chưa có file Word nguồn trong repo → xem hướng dẫn sửa chi tiết từng trang ở **Mục 3** bên dưới để xuất lại PDF | ⚠️ Cần sửa từ file Word nguồn |

---

## 2. Bảng số liệu chuẩn cuối cùng (dùng duy nhất bộ số này)

Tất cả các con số lấy trực tiếp từ kết quả chạy `NoteBook/Agriculture_Prediction.ipynb` (dự báo rolling một bước; **Train**: 261 tuần `2020–2024`, **Validation**: 52 tuần — chấm **48**, **Test**: 21 tuần — chấm **20**).

### 2.1. Sai số dự báo một bước

| Mô hình | MAE Val | RMSE Val | MAPE Val | MAE Test | RMSE Test | MAPE Test |
|---|---:|---:|---:|---:|---:|---:|
| **STL-XGBoost** | **2.782** | **3.470** | **2,44 %** | **1.298** | **1.630** | **1,41 %** |
| Naive (giá tuần trước) | 3.679 | 4.908 | 3,28 % | 1.559 | 1.998 | 1,68 % |
| ARIMA(1,1,0) | 3.683 | 4.877 | 3,28 % | 1.579 | 2.021 | 1,70 % |
| SARIMA(1,1,0)(0,0,1,52) | 3.854 | 4.962 | 3,42 % | 1.662 | 2.244 | 1,78 % |

*(Đơn vị MAE, RMSE: VNĐ/kg. So với Naive, STL-XGBoost giảm MAE **~24 %** trên Validation và **~17 %** trên Test.)*

### 2.2. Kiểm định Diebold-Mariano (h = 1, có hiệu chỉnh Harvey-Leybourne-Newbold, so với Naive)

| Tập | Mô hình | DM (bình phương) | p (bình phương) | DM (tuyệt đối) | p (tuyệt đối) |
|---|---|---:|---:|---:|---:|
| Validation (n = 48) | ARIMA(1,1,0) | −0,398 | 0,693 | 0,062 | 0,951 |
| Validation (n = 48) | SARIMA(1,1,0)(0,0,1,52) | 0,557 | 0,580 | 1,465 | 0,150 |
| Validation (n = 48) | **STL-XGBoost** | **−2,348** | **0,023** | **−2,103** | **0,041** |
| Test (n = 20) | ARIMA(1,1,0) | 0,500 | 0,623 | 0,498 | 0,625 |
| Test (n = 20) | SARIMA(1,1,0)(0,0,1,52) | 1,126 | 0,274 | 0,578 | 0,570 |
| Test (n = 20) | STL-XGBoost | −1,184 | 0,251 | −0,902 | 0,378 |

*(Quy ước: `DM < 0` nghĩa là mô hình có sai số thấp hơn Naive. Trên Test, `p = 0,251 > 0,05` nên **chưa có ý nghĩa thống kê** ở mức 5 %.)*

### 2.3. Tham số & kiểm tra chính

- **ADF trên chuỗi tuần Train:** mức gốc `p = 0,9968` (không dừng), sai phân bậc 1 `p < 0,0001` (dừng) → `d = 1`.
- **ARIMA(1,1,0):** `ar.L1 = 0,0988 (p = 0,001)`, `σ² = 8,935 × 10⁶`, `AIC = 4.903,61`.
- **SARIMA(1,1,0)(0,0,1,52):** `ar.L1 = 0,1262 (p < 0,001)`, `ma.S.L52 = 0,1598 (p = 0,385, không có ý nghĩa)`, `AIC = 3.956,22`.
- **STL trên `log(y)` (Train):** `period = 52`, `seasonal = 35`, `seasonal_deg = 0`, `robust = True`. Mùa vụ dao động `−8,1 %` đến `+8,0 %`; phần dư đỉnh `+45,1 %` tại tuần `03/05/2024` (giá `132.771` VNĐ/kg, giảm `−35.095` VNĐ/kg ở tuần `10/05/2024`).
- **XGBoost (`src/tune_xgb.py`, 144 tổ hợp, 152 mẫu Train × 25 đặc trưng):** `n_estimators = 80`, `max_depth = 3`, `learning_rate = 0,05`, `min_child_weight = 5`, `subsample = 0,85`, `colsample_bytree = 0,85`, `reg_alpha = 0,1`, `reg_lambda = 1,0`, `objective = reg:squarederror`, `random_state = 42`, `refit_every = None` (RMSE Val `3.470` so với `3.832` khi refit mỗi 13 tuần).
- **Top 5 đặc trưng quan trọng:** `spread_eow_lag1` (`0,140`), `temp_mean_lag1` (`0,093`), `london_eow_minus_mean_lag1` (`0,071`), `london_eow_chg_1w_lag1` (`0,063`), `spread_lag_1` (`0,056`).
- **Tự tương quan phần dư STL-XGBoost (Val + Test, 68 tuần):** lag-1 = `−0,205` (nằm trong ngưỡng `±0,238`, Ljung-Box `p(4) = 0,089`, `p(8) = 0,202`).

---

## 3. Hướng dẫn sửa từng trang trong file Word nguồn để xuất lại `N7_TieuLuan.pdf`

Vì repository chỉ chứa file PDF xuất ra (`N7_TieuLuan.pdf`) mà chưa có file `.docx` gốc của tiểu luận, thành viên phụ trách (Nguyễn Hữu Hiệp) mở file Word gốc, cập nhật đúng 10 vị trí dưới đây rồi xuất lại đè lên `N7_TieuLuan.pdf`:

1. **Trang bìa (trang 1):** Thống nhất tên GVHD với slide (`TS. Trần Thế Vinh` và `TS. Nguyễn Thị Khánh Tiên` nếu có đồng hướng dẫn).
2. **Tóm tắt (trang 5):**
   - Đổi `ARIMA/Naive/STL-XGBoost` sang bộ số Mục 2.1 (`STL-XGBoost: MAE Test 1.298, RMSE 1.630, MAPE 1,41 %`, giảm `17 %` so với Naive `1.559`; Validation chấm 48 tuần, Test chấm 20 tuần).
   - Bỏ câu *"dùng biến ngoại sinh cùng tuần / nowcasting"*, thay bằng *"mô hình dùng 25 đặc trưng nhân quả trễ đến hết tuần t−1; mức cải thiện trên 20 tuần Test chưa đạt ý nghĩa thống kê (Diebold-Mariano p = 0,251)"*.
3. **Mục 3.7 (trang 20):**
   - Đổi *"Nội suy theo thời gian tối đa 2 tuần liên tiếp"* → *"Điền tiến từ quá khứ (`ffill`) tối đa 2 tuần liên tiếp, gắn cờ `is_empty_week` (8 tuần) để loại khỏi huấn luyện `Δy` và chấm điểm"*.
   - Ghi rõ lượng mưa `precipitation_sum` lấy **tổng tuần**, và ghi rõ chuỗi là **"trung bình các tỉnh có dữ liệu trong ngày"** (2 tỉnh giai đoạn 2020/2022, 5 tỉnh giai đoạn 2024–2025, 3 tỉnh từ sau `16/01/2026`).
   - Cập nhật ADF chuỗi tuần Train: `p = 0,9968` (mức gốc) và `p < 0,0001` (sai phân bậc 1).
4. **Mục 3.8 & Hình 3.2 (trang 21):** Thay bằng `NoteBook/images/02_chia_tap.png` (có chấm tròn rỗng đánh dấu 8 tuần trống). Ghi chú 261 (chấm 258) / 52 (chấm 48) / 21 (chấm 20).
5. **Mục 4.3 & 4.4 — Bảng 4.1, 4.2 (trang 22–23):** Cập nhật từ output Cell 44 & 47 của notebook (`ARIMA(1,1,0)`: `AIC = 4.903,61`, `MAE Val = 3.683,31`, `RMSE Val = 4.877,45`, `ar.L1 = 0,099`; `SARIMA(1,1,0)(0,0,1,52)`: `AIC = 3.956,22`, `MAE Val = 3.853,71`, `RMSE Val = 4.962,41`, `ma.S.L52 = 0,160, p = 0,385`).
6. **Mục 4.5 — Hình 4.1 & Bảng 4.5 (trang 24–31):**
   - Thay Hình 4.1 bằng `NoteBook/images/03_phan_ra_stl.png` (log-STL, đơn vị `%`, phần dư đỉnh `+45,1 %` ngày `03/05/2024`).
   - Cập nhật số mẫu huấn luyện: `157 → 152 mẫu` (đã loại 5 mẫu dính tuần trống), `20 → 25 đặc trưng nhân quả`.
   - Cập nhật **Bảng 4.5** theo thông số cuối ở Mục 2.3 (`n_estimators = 80`, `learning_rate = 0,05`, `colsample_bytree = 0,85`, dò lưới **144 tổ hợp** bằng `src/tune_xgb.py`).
   - Viết lại **Mục 4.5.6**: bỏ đoạn *"biến ngoại sinh tính từ cùng tuần (nowcasting)"*, xác nhận toàn bộ đặc trưng đều trễ đến hết tuần `t−1`.
   - Bổ sung phiên bản 4 trong **Mục 4.5.7** (chuyển sang log-STL, nhân quả `t−1` + 5 biến `eow_*`, lọc tuần trống, dò lưới `src/tune_xgb.py`).
7. **Chương 5 — Bảng 5.1, 5.2, 5.3 & Hình 5.1–5.4 (trang 32–37):**
   - Thay toàn bộ bảng số bằng Mục 2.1 và Mục 2.2 ở trên.
   - Thay Hình 5.1–5.4 bằng `04_arima.png`, `05_sarima.png`, `06_stl_xgboost.png`, `07_so_sanh_3_mo_hinh.png`; khuyến nghị chèn thêm `08_phan_du.png` (chẩn đoán phần dư) và `09_du_bao_nhieu_buoc.png` (dự báo nhiều bước ARIMA/SARIMA).
   - Cập nhật **Mục 5.4 & 5.7**: bỏ cảnh báo *nowcasting* (đã xử lý), thay bằng hạn chế **nhiệt độ tuần trước có thể trùng hợp cú sốc giá 04–05/2024** và **cỡ mẫu Test nhỏ (20 tuần chấm điểm, DM `p = 0,251`)**.
8. **Chương 6 — Kết luận (trang 42–43):** Cập nhật CH1–CH4 khớp số Mục 2.1 & 2.2.
9. **Phụ lục A & Phụ lục C (trang 45–46):**
   - Phụ lục A: cập nhật cấu trúc repo mới (thêm `src/tune_xgb.py`, các file CSV `all_model_forecasts.csv`, `all_model_metrics.csv`, `diebold_mariano_results.csv`, `DOC/xgb_grid_results.csv`).
   - Phụ lục C: đổi *"Danh sách 20 đặc trưng"* → **Danh sách 25 đặc trưng** (6 log-STL + 4 `price_diff_lag_{1,2,4,13}` + 3 `price_minus_ma_{4,13,52}` + 7 ngoại sinh trễ `t−1` + 5 biến cuối tuần `t−1`: `london_eow_minus_mean_lag1`, `london_eow_chg_1w_lag1`, `spread_eow_lag1`, `usd_eow_minus_mean_lag1`, `brent_eow_minus_mean_lag1`).
10. **Phụ lục D — Khai báo sử dụng AI (trang 46–47):** **Xóa sạch câu nháp** `"Nội dung dự kiến:"` và `"[Điều chỉnh đoạn này theo quy định khai báo sử dụng AI của trường và giảng viên.]"`, hoàn thiện thành đoạn khai báo chính thức.

---

## 4. Lưu ý dữ liệu gốc phục vụ bảo vệ (không tự ý xóa khi chưa đối chiếu)

Chạy `detect_daily_anomalies(df)` trong `src/data_processing.py` cho thấy một số điểm cần nắm để trả lời hội đồng:

- **7 ngày biến động giá ngày rất mạnh** (cần đối chiếu nguồn ngoài nếu muốn làm sạch lại): `2024-12-04` (`−19.220`), `2024-12-06` (`+10.783`), `2025-02-09` (`−9.360`), `2025-03-09` (`−16.960`), `2025-07-10` (`+13.387`), `2025-07-11` (`−17.467`), `2025-08-09` (`+11.400`).
- **33 dòng dữ liệu rơi vào cuối tuần** (9 ngày Thứ Bảy / Chủ Nhật).
- **1 outlier lượng mưa:** `2020-10-16` tại Đắk Lắk có `precipitation_sum = 340,0 mm`.
- **Số tỉnh thay đổi theo giai đoạn:** 2 tỉnh (2020, 2022) → 5 tỉnh (2024–2025) → 3 tỉnh (sau `16/01/2026`). Có thể dùng `to_weekly(..., provinces=["Dak Lak", "Lam Dong"])` để kiểm tra độ bền.
