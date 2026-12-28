# Quy trình thực hiện (Workflow)

Tài liệu mô tả toàn bộ đường đi từ dữ liệu thô đến bảng kết quả, ứng với các mục trong `NoteBook/Agriculture_Prediction.ipynb` và các hàm trong `src/`.

## 1. Sơ đồ tổng thể

```mermaid
flowchart TD
    A[(vietnam_coffee_price_dataset.csv<br>5.445 dòng × 25 cột, theo ngày)] --> B[Nạp dữ liệu<br>find_dataset · load_dataset]
    B --> C[EDA<br>thống kê theo tỉnh · biểu đồ giá · tương quan]
    C --> D[Tiền xử lý<br>clean_data · fill_missing · drop_duplicates]
    D --> E[Chuẩn hóa chuỗi thời gian<br>to_weekly: trung bình các tỉnh có dữ liệu · W-FRI · đánh dấu tuần trống]
    E --> F[Chia tập theo thời gian<br>split_by_time]
    F --> G[Train 2020–2024<br>261 tuần]
    F --> H[Validation 2025<br>52 tuần]
    F --> I[Test 01–05/2026<br>21 tuần]
    G --> J[Phân rã STL trên Train, log giá<br>trend · seasonal · residual]
    J --> K[Phân tích cú sốc giá 4–5/2024]
    G --> L[ARIMA<br>choose_d · fit_arima_grid]
    G --> M[SARIMA<br>fit_sarima_grid]
    G --> N[STL-XGBoost<br>build_diff_causal_dataset · build_diff_stl_xgb_model]
    H -. chọn cấu hình .-> L
    H -. chọn cấu hình .-> M
    L & M & N --> O[Dự báo một bước rolling<br>one_step_ahead · predict_diff_stl_xgb_rolling]
    H & I --> O
    O --> P[Đánh giá<br>evaluate: MAE · RMSE · MAPE]
    P --> Q[Bảng so sánh · biểu đồ · kiểm tra phần dư · nhận xét]
```

## 2. Các bước và vị trí trong mã nguồn

| # | Bước | Mục trong notebook | Hàm trong `src/` | Đầu ra |
|---|---|---|---|---|
| 1 | Nạp dữ liệu | 3 | `data_processing.find_dataset`, `load_dataset` | DataFrame 5.445 × 25 |
| 2 | Mô tả và EDA | 4, 5 | (trong notebook) | Thống kê theo tỉnh, biểu đồ giá, tương quan |
| 3 | Làm sạch | 6.1 | `data_processing.clean_data` | 0 dòng bị loại |
| 4 | Điền khuyết | 6.2 | `data_processing.fill_missing` | 0 ô thiếu |
| 5 | Loại trùng | 6.3 | `data_processing.drop_duplicates` | 0 dòng trùng |
| 6 | Chuỗi tuần | 7 | `data_processing.to_weekly` | 334 tuần × 14 cột, 8 tuần trống |
| 7 | Chia tập | 8 | `data_processing.split_by_time` | 261 / 52 / 21 tuần |
| 8 | Phân rã STL | 9 | `stl_xgboost.fit_log_stl` | Trend, seasonal, residual (trên log giá) |
| 9 | Hàm đánh giá | 10 | `evaluation.evaluate` | MAE, RMSE, MAPE (bỏ tuần không có giá) |
| 10 | ARIMA | 11 | `arima_sarima.choose_d`, `fit_arima_grid`, `one_step_ahead` | ARIMA(1,1,0) |
| 11 | SARIMA | 12 | `arima_sarima.fit_sarima_grid`, `one_step_ahead` | SARIMA(1,1,0)(0,0,1,52) |
| 12 | STL-XGBoost | 13, 14 | `stl_xgboost.build_diff_causal_dataset`, `build_diff_stl_xgb_model`, `predict_diff_stl_xgb_rolling` | Mô hình dự báo Δy, dự báo giá |
| 13 | So sánh | 15 | `evaluation.diebold_mariano_test` | Bảng chỉ số, biểu đồ, kiểm tra phần dư, nhận xét, kiểm định Diebold-Mariano |

## 3. Chi tiết từng giai đoạn

### 3.1 Tiền xử lý (bước 3–5)

| Bước | Quy tắc |
|---|---|
| Làm sạch | Bỏ khoảng trắng tên cột; `date` về datetime; các cột số về numeric; `split` về chữ thường; loại dòng thiếu ngày, tỉnh, mặt hàng, giá, hoặc giá ≤ 0, hoặc nhãn tập không thuộc {train, val, test} |
| Điền khuyết | Không điền biến mục tiêu (loại dòng nếu thiếu). Biến đầu vào: điền trung vị **của tập train** theo tỉnh; nếu tỉnh không có thì dùng trung vị train toàn cục. Chỉ dùng thống kê train để không rò rỉ tương lai |
| Loại trùng | Loại dòng trùng hoàn toàn, rồi trùng khóa `(date, province)` giữ bản ghi đầu |

Trên bộ dữ liệu này cả ba bước đều không loại dòng nào, nhưng vẫn giữ để pipeline chạy được với dữ liệu mới.

### 3.2 Chuẩn hóa chuỗi thời gian (bước 6)

1. Lấy trung bình các tỉnh có dữ liệu theo ngày cho giá và 9 biến ngoại sinh.
2. Resample sang tuần, mốc thứ Sáu (`W-FRI`), giá trị tuần = trung bình các ngày trong tuần; riêng lượng mưa `precipitation_sum` cộng tổng. Thêm giá trị ngày cuối tuần của giá London, tỷ giá và dầu Brent (`eow_*`).
3. Tuần không có giá lấy giá tuần trước, tối đa 2 tuần liên tiếp, và được gắn cờ `is_empty_week` (8 tuần) để không dùng khi huấn luyện XGBoost và chấm điểm. Không nội suy, vì nội suy dùng cả giá tuần sau (rò rỉ dữ liệu tương lai).
4. Không đưa `domestic_london_price_gap_vnd_kg` vào vì biến này tính trực tiếp từ giá mục tiêu.

Lý do chuyển sang tuần: ARIMA, SARIMA, STL cần tần suất đều; dữ liệu ngày có ngày nghỉ và ngày thiếu.

### 3.3 Chia tập (bước 7)

Theo thứ tự thời gian, không xáo trộn. Xem [validation.md](validation.md).

### 3.4 Huấn luyện ba mô hình (bước 10–12)

Xem [models.md](models.md).

### 3.5 Dự báo và đánh giá (bước 12–13)

Cả ba mô hình dự báo **một bước theo kiểu rolling** trên Validation rồi Test: dự báo tuần t, sau đó đưa giá thực tế tuần t vào lịch sử để dự báo tuần t+1, tham số mô hình giữ nguyên. Riêng ARIMA và SARIMA có thêm dự báo nhiều bước (`multi_step_forecast`, `rolling_h_step`, mục 12.2 của notebook). Mọi đặc trưng chỉ dùng dữ liệu đến hết tuần t−1. STL-XGBoost dự báo mức thay đổi Δy_t rồi cộng vào giá tuần t−1. Kết quả được gom vào bảng `model_results` và tính chỉ số bằng `evaluate`, bỏ các tuần không có giá thật. Xem [evaluation.md](evaluation.md).

## 4. Chạy lại toàn bộ

```bash
jupyter nbconvert --to notebook --execute --inplace NoteBook/Agriculture_Prediction.ipynb
```

Thời gian tuỳ máy: khoảng nửa phút trên máy Mac đã chạy bản hiện tại, máy khác có thể mất vài phút. Phần lớn thời gian nằm ở dò lưới SARIMA và dự báo rolling STL-XGBoost.
