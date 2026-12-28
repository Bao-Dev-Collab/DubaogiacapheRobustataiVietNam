# Đánh giá mô hình (Evaluation)

## 1. Chỉ số

| Chỉ số | Công thức | Đơn vị | Đặc điểm |
|---|---|---|---|
| MAE | mean(\|y − ŷ\|) | VND/kg | Dễ hiểu: lệch trung bình bao nhiêu đồng mỗi kg |
| RMSE | √mean((y − ŷ)²) | VND/kg | Phạt nặng sai số lớn; RMSE ≫ MAE nghĩa là có vài tuần lệch rất xa |
| MAPE | mean(\|y − ŷ\| / \|y\|) × 100 | % | So sánh được giữa các giai đoạn giá cao thấp khác nhau |

Hàm `src/evaluation.py::evaluate(y_true, y_pred, model_name, empty_weeks)` trả về cả ba. Tuần không có giá thật (`is_empty_week`) bị bỏ khi chấm điểm.

Thiết lập: dự báo một bước rolling, tham số ước lượng chỉ trên Train. Xem [validation.md](validation.md).

Số có dấu † được tính thêm từ dự báo của notebook, không in sẵn trong output.

## 2. Kết quả

### Validation (2025, chấm 48 trong 52 tuần)

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| **STL-XGBoost** | **2.782** | **3.470** | **2,44 %** |
| Naive | 3.679 | 4.908 | 3,28 % |
| ARIMA(1,1,0) | 3.683 | 4.877 | 3,28 % |
| SARIMA(1,1,0)(0,0,1,52) | 3.854 | 4.962 | 3,42 % |

### Test (01–05/2026, chấm 20 trong 21 tuần)

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| **STL-XGBoost** | **1.298** | **1.630** | **1,41 %** |
| Naive | 1.559 | 1.998 | 1,68 % |
| ARIMA(1,1,0) | 1.579 | 2.021 | 1,70 % |
| SARIMA(1,1,0)(0,0,1,52) | 1.662 | 2.244 | 1,78 % |

Kiểm định Diebold-Mariano, STL-XGBoost so với Naive (hàm `diebold_mariano_test`, mục 15.5 của notebook):

| Tập | Theo sai số bình phương | Theo sai số tuyệt đối | Kết luận ở mức 5 % |
|---|---|---|---|
| Validation | DM = −2,348 (p = 0,023) | DM = −2,103 (p = 0,041) | Khác biệt có ý nghĩa, nhưng cấu hình được chọn trên chính tập này nên kết quả lạc quan |
| Test | DM = −1,184 (p = 0,251) | DM = −0,902 (p = 0,378) | **Chưa có ý nghĩa thống kê** |

MAE, RMSE theo VND/kg. In đậm: tốt nhất mỗi cột. Số của STL-XGBoost có thể lệch nhỏ giữa máy do phiên bản `xgboost`.

XGBoost có yếu tố ngẫu nhiên nên kết quả thay đổi theo seed. Bảng trên dùng seed 42; chạy lại với 30 seed khác, MAE trung bình là 2.795 (độ lệch chuẩn 55) trên Validation và 1.342 (độ lệch chuẩn 49) trên Test †. Chênh lệch vài chục VND/kg giữa hai phiên bản mô hình vì vậy không nên coi là cải thiện thật.

![So sánh 3 mô hình](../NoteBook/images/07_so_sanh_3_mo_hinh.png)

### Dự báo trước nhiều tuần (ARIMA, SARIMA)

MAE (VND/kg) khi dự báo tuần t chỉ từ dữ liệu đến hết tuần t−h. Dòng 1 tuần là dự báo một bước ở trên.

| Tập | Dự báo trước | Số tuần chấm | Naive | ARIMA | SARIMA |
|---|---:|---:|---:|---:|---:|
| Validation | 1 tuần | 48 | 3.679 | 3.683 | 3.854 |
| | 2 tuần | 47 | 5.584 | 5.536 | 5.854 |
| | 4 tuần | 46 | 8.595 | 8.556 | 9.138 |
| | 8 tuần | 43 | 12.818 | 12.875 | 13.646 |
| Test | 1 tuần | 20 | 1.559 | 1.579 | 1.662 |
| | 2 tuần | 20 | 1.910 | 1.881 | 1.976 |
| | 4 tuần | 20 | 3.802 | 3.712 | 3.749 |
| | 8 tuần | 20 | 8.174 | 8.078 | 8.056 |

Càng dự báo xa sai số càng lớn, và không mô hình nào hơn Naive rõ rệt. Khi dự báo liền nhiều tuần từ một mốc, ARIMA cho đường gần như nằm ngang vì giá tuần gần với bước ngẫu nhiên.

![Dự báo nhiều bước ARIMA và SARIMA](../NoteBook/images/09_du_bao_nhieu_buoc.png)

## 3. Nhận xét

**Naive là mốc rất khó vượt.** Giá cà phê tuần có tính bước ngẫu nhiên mạnh: giá tuần này chủ yếu bằng giá tuần trước cộng một cú nhảy khó đoán. MAPE 1,68 % trên Test nghĩa là chỉ cần lấy giá tuần trước làm dự báo cũng chỉ lệch trung bình khoảng 1.559 VND/kg.

**ARIMA ≈ Naive.** Hệ số ar.L1 = 0,099, tức là chỉ 10 % mức thay đổi tuần trước được mang sang tuần sau. Mô hình gần như trùng Naive trên cả hai tập.

**SARIMA hơi kém ARIMA.** Hệ số mùa vụ ma.S.L52 không có ý nghĩa (p = 0,385). Thêm thành phần mùa vụ chỉ thêm nhiễu. Giá cà phê giai đoạn 2020–2026 bị chi phối bởi xu hướng và cú sốc hơn là chu kỳ năm.

**STL-XGBoost có sai số thấp nhất trên cả hai tập.** MAE thấp hơn Naive khoảng 24 % trên Validation (2.782 so với 3.679) và khoảng 17 % trên Test (1.298 so với 1.559). Trên Test, mô hình đoán đúng chiều ở 17/20 tuần † và dự báo thấp hơn thực tế trung bình 53 VND/kg †. Mức cải thiện khoảng 260 VND/kg trên Test chưa đủ để khẳng định về mặt thống kê.

**Phần cải thiện chủ yếu đến từ giá London, không phải từ mùa vụ.** Đặc trưng quan trọng nhất là chênh lệch giữa giá nội địa và giá London cuối tuần trước (14 %). Không có đặc trưng STL nào trong 8 đặc trưng đứng đầu.

**Phần dư không còn chu kỳ rõ** trên Validation và Test ở cả ba mô hình. Phần dư STL-XGBoost không còn tương quan rõ rệt (độ trễ 1 tuần là −0,2, trong ngưỡng ±0,24); dấu âm cho thấy mô hình vẫn hơi có xu hướng điều chỉnh quá tay.

![Phần dư của 3 mô hình](../NoteBook/images/08_phan_du.png)

## 4. Các mô hình có đạt mục tiêu chưa?

**Mục tiêu đặt ra:** dự báo giá tuần kế tiếp với sai số thấp hơn mốc Naive và hai baseline ARIMA, SARIMA, để doanh nghiệp và nông hộ có căn cứ quyết định mua, bán, giữ hàng.

### 4.1 Từng mô hình so với mục tiêu

| Mô hình | Kỳ vọng ban đầu | MAPE Test | Kết quả |
|---|---|---:|---|
| Naive | Mốc tối thiểu để so sánh | 1,68 % | Là mốc, không đánh giá |
| ARIMA(1,1,0) | Baseline thống kê, mong vượt Naive | 1,70 % | **Chưa vượt Naive.** Hệ số AR nhỏ (0,10) nên dự báo gần như bằng giá tuần trước |
| SARIMA(1,1,0)(0,0,1,52) | Kiểm tra giá có chu kỳ năm hay không | 1,78 % | **Chưa vượt Naive.** Mùa vụ không có ý nghĩa thống kê (p = 0,385), chưa thấy chu kỳ năm rõ |
| STL-XGBoost | Mô hình đề xuất, phải vượt cả ba | 1,41 % | **Đạt.** Thấp hơn cả ba ở mọi chỉ số, trên cả Validation và Test |

### 4.2 Đã đạt được gì

- Mục tiêu chính đạt: STL-XGBoost có sai số thấp hơn cả ba mô hình so sánh. Trên Validation, MAE giảm từ 3.679 (Naive) xuống 2.782 VND/kg (~24 %); trên Test, MAE 1.298 so với 1.559 của Naive (~17 %), RMSE giảm từ 1.998 xuống 1.630 VND/kg.
- Với người dùng: sai số trung bình 1,41 %, khoảng 1.298 VND/kg trên Test. Phù hợp để tham khảo cho tuần tới, không nên là căn cứ duy nhất khi quyết định mua bán.
- Về phương pháp: ARIMA, SARIMA cho thấy chuỗi giá tuần gần như bước ngẫu nhiên và chưa thấy mùa vụ năm có ý nghĩa. Vì vậy cần mô hình kết hợp có biến ngoại sinh (giá London, tỷ giá, dầu) mới vượt được Naive.

### 4.3 Chưa đạt được gì

- Mức cải thiện MAE so với Naive trên Test còn vừa phải (khoảng 260 VND/kg) và chưa có ý nghĩa thống kê (p = 0,251), nên chưa khẳng định chắc chắn mô hình luôn tốt hơn.
- Chưa cảnh báo sớm được cú sốc giá, vì chỉ có dữ liệu đến tuần trước. Trên Test có 4 tuần giá đổi hơn 3.000 VND/kg: MAE của mô hình là 2.408 (Naive 3.574), so với 1.021 ở 16 tuần còn lại (Naive 1.055) †.
- Ảnh hưởng của nhiệt độ có thể chỉ là trùng hợp: các tuần nóng nhất trong Train gần như trùng với cú sốc giá tháng 4–5/2024 (mục 15.4 của notebook).
- STL-XGBoost mới chỉ dự báo một tuần kế tiếp. Dự báo 2–4 tuần, là nhu cầu thực tế hơn của doanh nghiệp, mới thử với ARIMA và SARIMA.
- Test chỉ có 21 tuần (chấm 20 tuần) và nằm trong một giai đoạn giá giảm; kết quả cần được kiểm tra thêm ở giai đoạn giá tăng và trên từng tỉnh.

### 4.4 Kết luận

Đề tài đạt mục tiêu đặt ra. STL-XGBoost là mô hình tốt nhất trong bốn mô hình so sánh, nhưng mức vượt trội còn khiêm tốn và chưa dự báo được các cú sốc giá.

### 4.5 Hướng cải thiện (chưa thực hiện)

| Hướng | Kỳ vọng |
|---|---|
| Dò siêu tham số trên lưới rộng hơn 144 tổ hợp hiện tại (có thể dùng Optuna/Bayesian optimization) | Tìm cấu hình tốt hơn trên Validation |
| Kiểm định lại Diebold-Mariano khi có Test dài hơn | Xác nhận mức cải thiện không phải ngẫu nhiên |
| Huấn luyện trên chuỗi từng tỉnh (5 chuỗi) | Nhiều mẫu hơn |
| Dự báo nhiều bước (2–4 tuần) với STL-XGBoost | Gần nhu cầu thực tế của doanh nghiệp hơn |

## 5. Giới hạn chung của đánh giá

- So sánh ba mô hình chỉ dựa trên dự báo một bước. STL-XGBoost chưa có dự báo nhiều tuần, vì cần biết trước giá London, tỷ giá và thời tiết của các tuần đó.
- Test chỉ có 21 tuần (chấm 20 tuần) và nằm trọn trong một pha giảm giá; kết luận có thể khác ở pha tăng.
- Đánh giá trên giá trung bình các tỉnh có dữ liệu, chưa đo sai số theo từng tỉnh.
- Kiểm định Diebold-Mariano trên Test chỉ có 20 tuần nên khó phát hiện khác biệt nhỏ.
