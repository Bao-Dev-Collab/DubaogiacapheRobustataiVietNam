# Chiến lược kiểm chứng (Validation)

Tài liệu mô tả cách chia dữ liệu, cách chọn mô hình và các biện pháp tránh rò rỉ thông tin tương lai, để kết quả trên Test phản ánh đúng khả năng dự báo thực tế.

## 1. Chia dữ liệu theo thời gian

Không dùng `train_test_split` xáo trộn, vì với chuỗi thời gian việc xáo trộn đưa thông tin tương lai vào tập huấn luyện.

| Tập | Thời gian | Số tuần | Dùng để |
|---|---|---:|---|
| Train | 03/01/2020 → 27/12/2024 | 261 | Ước lượng tham số; phân rã STL; xây tập huấn luyện XGBoost |
| Validation | 03/01/2025 → 26/12/2025 | 52 (chấm 48) | Chọn cấu hình ARIMA, SARIMA, STL-XGBoost |
| Test | 02/01/2026 → 22/05/2026 | 21 (chấm 20) | Báo cáo kết quả cuối, **không** dùng để chọn bất cứ thứ gì |

Tuần không có giá thật (4 tuần ở Validation, 1 tuần ở Test) không dùng để chấm điểm và được đánh dấu bằng chấm tròn rỗng trên các hình dự báo. Train cũng có 3 tuần như vậy. Tất cả vẫn giữ trong chuỗi để các tuần cách đều nhau.

![Chia tập](../NoteBook/images/02_chia_tap.png)

Ba tập ứng với ba tình huống thị trường khác nhau:

| Tập | Tình huống | Ý nghĩa kiểm chứng |
|---|---|---|
| Train | Giá tăng dài hạn 2020–2024, có cú sốc 4–5/2024 | Mô hình học được xu hướng và nhìn thấy một cú sốc |
| Validation | Dao động mạnh quanh đỉnh 90.000–135.000 | Chọn cấu hình trên giai đoạn khó |
| Test | Giảm dần từ 101.000 về 86.000 | Kiểm tra khả năng theo kịp xu hướng đổi chiều |

## 2. Quy tắc chọn mô hình

| Mô hình | Siêu tham số | Cách chọn |
|---|---|---|
| ARIMA | d | Kiểm định ADF trên **Train** |
| | (p, q) | Dò 16 cấu hình, fit trên Train, chọn RMSE thấp nhất trên **Validation** |
| SARIMA | (P, D, Q) | Dò 5 cấu hình, fit trên Train, chọn RMSE thấp nhất trên **Validation** |
| STL-XGBoost | 8 siêu tham số chính | Dò lưới 144 cấu hình trên **Validation** bằng `src/tune_xgb.py` (chọn RMSE thấp nhất); Test chỉ báo cáo |
| | `refit_every` | So hai cách trên **Validation**: không huấn luyện lại (RMSE 3.470) và huấn luyện lại mỗi 13 tuần (RMSE 3.832) → chọn không huấn luyện lại |

AIC trên Train chỉ để tham khảo, không dùng để chọn, vì AIC đo độ khớp trong mẫu còn mục tiêu là sai số ngoài mẫu.

## 3. Dự báo một bước rolling

Mô phỏng đúng tình huống sử dụng thực tế: cuối mỗi tuần đã biết giá tuần đó, cần dự báo tuần sau.

```mermaid
sequenceDiagram
    participant H as Lịch sử
    participant M as Mô hình (tham số cố định)
    loop mỗi tuần t trong Validation + Test
        H->>M: lịch sử đến t−1 (giá, và ngoại sinh với STL-XGBoost)
        M-->>M: dự báo ŷ(t)
        Note over H: quan sát giá thực tế y(t)
        H->>H: thêm y(t) vào lịch sử
    end
```

| Mô hình | Cách cập nhật lịch sử | Huấn luyện lại? |
|---|---|---|
| ARIMA, SARIMA | `res.append(y_new, refit=False)`: cập nhật trạng thái, giữ nguyên hệ số | Không |
| STL-XGBoost | Thêm giá và ngoại sinh thực tế vào lịch sử, phân rã STL lại, tính đặc trưng mới, dự báo Δy rồi cộng giá tuần trước | Không (đã thử `refit_every = 13` trên Validation, kém hơn) |

Cả ba mô hình dùng cùng cơ chế nên chỉ số so sánh được với nhau.

Riêng ARIMA và SARIMA có thêm dự báo nhiều bước (mục 12.2 của notebook): mô hình không được biết giá thực tế nào sau mốc dự báo, tham số vẫn giữ như ước lượng trên Train. Kết quả xem [evaluation.md](evaluation.md) mục 2.

## 4. Biện pháp tránh rò rỉ dữ liệu

| Nguy cơ | Biện pháp |
|---|---|
| Nội suy tuần trống lấy cả giá của tuần sau | Lấy giá tuần trước (`ffill`, tối đa 2 tuần), gắn cờ `is_empty_week` và bỏ khi chấm điểm |
| Biến ngoại sinh cùng tuần t chưa biết khi dự báo | Mọi biến ngoại sinh chỉ lấy đến hết tuần t−1 (trung bình tuần và giá trị ngày cuối tuần) |
| Thống kê điền khuyết lấy từ toàn bộ dữ liệu | Chỉ dùng trung vị của tập Train |
| Biến `domestic_london_price_gap_vnd_kg` tính từ giá mục tiêu | Loại khỏi tập biến đầu vào |
| STL dùng LOESS hai phía, nhìn được cả tương lai | STL cho mẫu tuần t chỉ chạy trên `y[:t]` (`build_diff_causal_dataset`, `make_diff_stl_features`) |
| Thay đổi giá trễ, giá trừ trung bình trượt dùng dữ liệu tuần t | Tất cả tính trên lịch sử đến t−1; nhãn Δy_t chỉ dùng để huấn luyện |
| Tuần trống tạo nhãn giả `Δy = 0` và cú nhảy 2 tuần giả dạng 1 tuần | Loại các mẫu mà tuần `pos` hoặc `pos−1` là `is_empty_week` khỏi `build_diff_causal_dataset` và quá trình refit |
| Chọn cấu hình bằng Test | Mọi lựa chọn chỉ dựa vào Train và Validation (`fit_arima_grid`, `fit_sarima_grid`, `tune_xgb.py` không nhận Test) |
| Kết quả phụ thuộc ngẫu nhiên | `random_state = 42` cho XGBoost |

**Cách kiểm tra:** chọn nhiều mốc thời gian, thay đổi toàn bộ dữ liệu sau mốc đó rồi chạy lại. Chuỗi tuần và dự báo trước mốc không đổi, tức là không dùng thông tin tương lai.

**Điểm còn mở:** nhiệt độ tuần trước là đặc trưng quan trọng thứ hai, nhưng có thể chỉ trùng hợp với cú sốc giá tháng 4–5/2024. Validation không có tuần nào nóng đến mức đó nên không phát hiện được (mục 15.4 của notebook).

## 5. Tái lập kết quả

- `src/tune_xgb.py` dò lại siêu tham số XGBoost; mục 15.5 của notebook chạy kiểm định Diebold-Mariano kèm hiệu chỉnh HLN.
- Bản hiện tại đã chạy lại toàn bộ notebook trên macOS (Python 3.13, statsmodels 0.15, xgboost 3.4); chưa chạy lại trên Google Colab.
- ARIMA, SARIMA tái lập chính xác. STL-XGBoost có thể lệch nhỏ giữa máy do phiên bản `xgboost`; Test MAE trên máy này là 1.298. Mỗi khi sửa `src/`, cần chạy lại `Restart & Run All` để số trong notebook khớp với code.
