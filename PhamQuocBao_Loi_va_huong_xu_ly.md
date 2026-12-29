# Các lỗi đã phát hiện và hướng xử lý

Đồ án dự báo giá cà phê Robusta. Tổng hợp từ các lần rà soát cùng AI, cập nhật trạng thái đến ngày 29/12/2026.

Trạng thái: ✅ đã sửa · ⚠️ sửa một phần · ❌ chưa sửa

## Tóm tắt

| # | Lỗi | Mức độ | Trạng thái |
|---:|---|---|---|
| 1 | Nội suy tuần trống bằng giá tuần sau (leakage) | Cao | ✅ |
| 2 | Dùng biến ngoại sinh của chính tuần cần dự báo (leakage) | Cao | ✅ |
| 3 | Phân rã STL bị cú sốc giá 2024 làm méo | Cao | ✅ |
| 4 | Biểu đồ ARIMA/SARIMA dễ gây hiểu sai | Cao | ✅ |
| 5 | Chấm điểm cả những tuần không có giá thật | Trung bình | ✅ |
| 6 | Gộp tuần trước khi làm sạch | Trung bình | ✅ |
| 7 | 5 ngày giá nghi lỗi trong dữ liệu gốc | Trung bình | ❌ |
| 8 | "Trung bình 5 tỉnh" không đúng ở mọi giai đoạn | Thấp | ✅ Đã ghi rõ "trung bình các tỉnh có dữ liệu" |
| 9 | Notebook không khớp với `src/` | Cao | ✅ |
| 10 | Khẳng định "có ý nghĩa thống kê" không đúng | Cao | ✅ |
| 11 | Huấn luyện lại mỗi 13 tuần không có căn cứ | Trung bình | ✅ |
| 12 | Thiếu kiểm tra thứ tự, khoảng trống và phần dư | Trung bình | ✅ |
| 13 | Biến nhiệt độ có thể học nhầm từ cú sốc 2024 | Trung bình | ⚠️ Giữ mô hình, đã ghi hạn chế |
| 14 | Không có code dò lưới 1.152 tổ hợp | Trung bình | ✅ Đã thêm `src/tune_xgb.py` (144 tổ hợp) |
| 15 | Hàm dò cấu hình ARIMA/SARIMA nhận cả dữ liệu Test | Thấp | ✅ Chỉ nhận `y_val` |
| 16 | Số liệu giữa các tài liệu mâu thuẫn nhau | Cao | ⚠️ Slide đã đồng bộ; còn xuất lại tiểu luận từ Word nguồn |
| 17 | Lỗi chữ và đánh số trong notebook | Thấp | ✅ |
| 18 | Tên và phân công thành viên chưa thống nhất | Thấp | ✅ |

---

## A. Các lỗi thầy nhắc tới

### 1. Nội suy tuần trống bằng giá tuần sau ✅

- **Lỗi:** `to_weekly` dùng `interpolate`, tức là lấy cả giá của tuần sau để điền tuần không có dữ liệu. Đây là rò rỉ dữ liệu tương lai (leakage).
- **Bằng chứng:** có 8 tuần trống (3 ở Train, 4 ở Validation, 1 ở Test). Tuần cuối của Train lấy cả giá của Validation: 122.805 thay vì 124.677.
- **Hướng xử lý:** lấy giá của tuần gần nhất trước đó (`ffill`), tối đa 2 tuần liên tiếp.
- **Kiểm tra sau khi sửa:** thay đổi dữ liệu tương lai ở nhiều mốc, không mốc nào làm giá quá khứ đổi theo.

### 2. Dùng biến ngoại sinh của chính tuần cần dự báo ✅

- **Lỗi:** giá London, tỷ giá, dầu và thời tiết được lấy ở tuần t, trong khi lúc dự báo tuần t thì chưa biết các giá trị này.
- **Hậu quả:** MAE Test 1.263 trong tiểu luận trông đẹp nhưng không dùng được trong thực tế.
- **Hướng xử lý:** mọi đặc trưng chỉ dùng dữ liệu đến hết tuần t−1, thêm giá London, tỷ giá và dầu Brent của ngày cuối tuần trước. Tổng cộng 25 đặc trưng.

### 3. Phân rã STL bị cú sốc giá 2024 làm méo ✅

- **Lỗi:** mùa vụ và phần dư lệch nhau mạnh vì cú sốc 2024 kéo ngược về các năm trước.
- **Bằng chứng:** ở tuần 21/04/2023, mùa vụ là +13.114 VND/kg, nhưng nếu bỏ năm 2024 thì chỉ còn −4.162. Phần dư phải bù −21.255.
- **Nguyên nhân:** phân rã cộng trên giá gốc trong khi giá đã tăng khoảng 4 lần; mùa vụ quá linh hoạt (`seasonal=7`) khi Train chỉ có khoảng 5 chu kỳ năm.
- **Hướng xử lý:** phân rã trên log giá, giữ mùa vụ gần như cố định qua các năm (`seasonal=35`, `seasonal_deg=0`), vẽ mùa vụ và phần dư theo %.
- **Kết quả:** cùng tuần đó, mùa vụ là −3,7 % khi có năm 2024 và −5,1 % khi không có, tức là gần như không còn bị méo.
- **Cần nhớ:** giá tăng mà mùa vụ giảm **không phải là lỗi**. Mùa vụ đo độ lệch so với xu hướng, không đo hướng đi của giá.

### 4. Biểu đồ ARIMA/SARIMA dễ gây hiểu sai ✅

- **Lỗi:** đường dự báo bám rất sát giá thật nên trông như có leakage. Hình cũ không có đường Naive để so sánh và gộp chung Validation với Test.
- **Kiểm tra:** hàm dự báo ARIMA/SARIMA không nhìn tương lai. Đường dự báo bám sát vì mỗi tuần mô hình được biết giá thật của tuần trước.
- **Đã làm với hình một bước:** tách Validation và Test, thêm đường Naive, ghi rõ "dự báo một bước", đánh dấu tuần không có giá.
- **Đã thêm hình nhiều bước** (mục 12.2 của notebook, `09_du_bao_nhieu_buoc.png`): mô hình đứng ở một mốc, dự báo liền nhiều tuần và không được biết giá nào sau mốc đó.
- **Kết quả:** ARIMA cho đường gần như nằm ngang, trùng với Naive. Trên Test, MAE của ARIMA là 1.579 khi dự báo trước 1 tuần, 3.712 khi trước 4 tuần và 8.078 khi trước 8 tuần.
- **Cần nhớ:** đường ngang **không phải là lỗi**. Giá tuần gần với bước ngẫu nhiên nên ARIMA hầu như chỉ biết giá tại mốc.

---

## B. Lỗi về dữ liệu

### 5. Chấm điểm cả những tuần không có giá thật ✅

- **Lỗi:** tuần trống được điền giá rồi vẫn tính vào MAE, RMSE, MAPE như giá thật.
- **Hướng xử lý:** gắn cờ `is_empty_week` và bỏ các tuần này khi chấm. Validation còn chấm **48/52 tuần**, Test **20/21 tuần**.

### 6. Gộp tuần trước khi làm sạch ✅

- **Lỗi:** notebook gộp tuần rồi mới làm sạch, nên dữ liệu bẩn (nếu có) đã lẫn vào chuỗi tuần.
- **Hướng xử lý:** đổi thứ tự thành làm sạch → điền khuyết → loại trùng → gộp tuần → chia tập. Số liệu không đổi vì bộ dữ liệu này không có dòng nào bị loại.

### 7. 5 ngày giá nghi lỗi trong dữ liệu gốc ❌

Cả 5 tỉnh cùng nhảy giá mạnh rồi trở lại sau 1–2 ngày. Có 4 trong 5 ngày rơi vào cuối tuần.

| Ngày | Giá ngày trước | Giá ngày đó | Giá ngày sau |
|---|---:|---:|---:|
| 09/02/2025 | 130.363 | 121.003 | 122.696 |
| 09/03/2025 | 131.683 | 114.723 | 129.503 |
| 10/07/2025 | 94.543 | 107.930 | 90.463 |
| 09/08/2025 | 101.363 | 112.763 | 113.543 |
| 10/08/2025 | 112.763 | 113.543 | 103.643 |

- **Hậu quả:** 4 tuần Validation bị lệch từ 1.230 đến 2.885 VND/kg.
- **Hướng xử lý:** đối chiếu với một nguồn giá khác. Nếu đúng là lỗi thì bỏ các ngày này và **chạy lại toàn bộ**. Nếu giá đúng thì giữ và ghi chú lại. Không tự bỏ khi chưa đối chiếu.

### 8. "Trung bình 5 tỉnh" không đúng ở mọi giai đoạn ❌

- **Lỗi:** số tỉnh có dữ liệu thay đổi theo thời gian. Năm 2020 và 2022 chỉ có 2 tỉnh, năm 2021 và 2023 lúc 2 lúc 5, năm 2024–2025 hầu hết đủ 5. Sau ngày 16/01/2026 chỉ còn 3 tỉnh.
- **Hậu quả:** phần lớn tập Test thực ra là trung bình 3 tỉnh.
- **Hướng xử lý:** ghi rõ là "trung bình các tỉnh có dữ liệu trong ngày". Nếu còn thời gian, thử lại với chuỗi chỉ gồm Đắk Lắk và Lâm Đồng, hai tỉnh có dữ liệu đầy đủ nhất.

---

## C. Lỗi về mô hình và đánh giá

### 9. Notebook không khớp với `src/` ✅

- **Lỗi:** notebook lưu kết quả của bản STL-XGBoost cũ, còn `src/` đã là bản mới. Chạy lại notebook thì STL-XGBoost **thua Naive** trên Test (1.570 so với 1.484).
- **Hướng xử lý:** đưa notebook về bản đủ 25 đặc trưng, chạy lại từ đầu đến cuối, viết lại nhận xét theo số mới.

### 10. Khẳng định "có ý nghĩa thống kê" không đúng ✅

- **Lỗi:** `DOC/evaluation.md` ghi mức hơn Naive trên Test có ý nghĩa thống kê (p = 0,039).
- **Bằng chứng:** tính lại với mô hình hiện tại được p = 0,231 trên Test.
- **Hướng xử lý:** đổi thành "sai số thấp hơn nhưng chưa có ý nghĩa thống kê". Khi bảo vệ không nói "vượt trội" hay "chắc chắn hơn".

### 11. Huấn luyện lại mỗi 13 tuần không có căn cứ ✅

- **Lỗi:** cấu hình cũ huấn luyện lại mỗi 13 tuần, trong khi cách này kém hơn trên Validation. Dễ bị nghi là chọn theo Test.
- **Hướng xử lý:** so hai cách trên Validation rồi chọn. Không huấn luyện lại có RMSE 3.486, huấn luyện lại mỗi 13 tuần là 3.839, nên chọn **không huấn luyện lại**.

### 12. Thiếu kiểm tra thứ tự, khoảng trống và phần dư ✅

- **Đã thêm vào notebook:** kiểm tra chuỗi tuần tăng dần, không trùng, không thiếu; bảng 12 khoảng trống dài hơn 4 ngày; mục 15.3 kiểm tra phần dư kèm hình.
- **Kết quả:** không mô hình nào còn chu kỳ rõ. Phần dư STL-XGBoost còn tương quan nhẹ giữa hai tuần liền nhau (−0,28, ngưỡng ±0,24), tức là hơi điều chỉnh quá tay.

### 13. Biến nhiệt độ có thể học nhầm từ cú sốc 2024 ⚠️

- **Lỗi:** các tuần nóng nhất trong Train gần như trùng với cú sốc giá tháng 4–5/2024, nên mô hình học rằng trời rất nóng thì giá tăng mạnh. Dự báo tuần 17/04/2026 bị đẩy lên cao vì lý do này.
- **Đã thử:** bỏ hai biến thời tiết thì MAE Validation là 2.839, giữ lại là 2.788, gần như hoà.
- **Hướng xử lý:** giữ mô hình và ghi rõ hạn chế (mục 15.4 của notebook). Không bỏ biến chỉ vì thấy một tuần sai trên Test, vì như vậy là chỉnh mô hình theo Test.

### 14. Không có code dò lưới 1.152 tổ hợp ❌

- **Lỗi:** tài liệu nói siêu tham số XGBoost được chọn từ 1.152 tổ hợp, nhưng repo không có đoạn code đó nên không kiểm chứng được. Siêu tham số cũng chưa dò lại sau khi đổi STL sang log giá.
- **Hướng xử lý:** xin lại code từ người đã chạy và đưa vào repo. Nếu không còn, viết lại một lưới nhỏ hơn, chọn trên Validation, rồi sửa con số trong tài liệu theo lưới thật.

### 15. Hàm dò cấu hình ARIMA/SARIMA nhận cả dữ liệu Test ❌

- **Lỗi:** `fit_arima_grid` và `fit_sarima_grid` nhận `y_future` gồm cả Validation và Test, rồi mới cắt lấy phần Validation.
- **Hậu quả:** kết quả **không sai**, vì chỉ phần Validation được chấm. Nhưng người đọc code dễ nghi là có leakage.
- **Hướng xử lý:** chỉ truyền `y_val` vào hai hàm này khi dò cấu hình.

---

## D. Lỗi về tài liệu

### 16. Số liệu giữa các tài liệu mâu thuẫn nhau ⚠️

- **Lỗi:** cùng là MAE Test của STL-XGBoost, README ghi cả 1.061 lẫn 1.263. Số 1.061 chạy lại không ra.
- **Đã làm:** README và 5 file `.md` trong `DOC/` đã theo số của notebook hiện tại.
- **Còn lại:**

| Tài liệu | Chỗ cần sửa |
|---|---|
| Slide | 9 (nội suy) · 13, 14, 17 (20 đặc trưng) · 16 (p = 0,36) · 18, 21 (bảng số cũ) · 22 (biến "cùng tuần") · 4, 17, 19 (xem lại ảnh) |
| Tiểu luận | Trang 5, 31, 32, 37 (số 1.263) · trang 20 (nội suy) · trang 46 (biến "cùng tuần", còn chữ "Nội dung dự kiến") · trang 47 (còn câu "Điều chỉnh đoạn này…") |

Khi sửa, ghi rõ kết quả được chấm trên 48 và 20 tuần. Hình mới lấy trong `NoteBook/images/`.

### 17. Lỗi chữ và đánh số trong notebook ❌

| Chỗ | Lỗi | Cách sửa |
|---|---|---|
| Mục 4.2 | Còn ghi "Nội suy tối đa 2 tuần" | Đổi thành "lấy giá tuần trước, tối đa 2 tuần" |
| Mục 4.2 | Nằm sau mục 6.3; notebook không có mục 7 và 8 | Tách thành mục 7 (chuỗi tuần) và mục 8 (chia tập) |
| Mục 12 | Ghi Train có khoảng 4 chu kỳ năm, mục 9 ghi 5 | Thống nhất là 5 |
| Mục 10 | Lặp câu "sử dụng ba chỉ số" | Bỏ một câu |
| Mục 14.1 | Biến `y_train` bị ghi đè, chạy lại riêng phần ARIMA sau đó sẽ ra số sai | Đổi tên thành `dy_train` |

### 18. Tên và phân công thành viên chưa thống nhất ⚠️

- **Đã làm:** README có bảng phân công 5 thành viên.
- **Còn lại:** `contribution.md` ghi Đức Bình làm SARIMA, còn README ghi Bình làm ARIMA và Hiệp làm SARIMA. `DOC/rules.md` chỉ ghi 3 thành viên.
- **Hướng xử lý:** nhóm thống nhất ai làm phần nào rồi sửa cho khớp.

---

## Kết quả sau khi sửa (cập nhật 29/12/2026)

MAE (VND/kg), dự báo một bước (STL-XGBoost 80 cây, `lr = 0,05`, 152 mẫu Train bỏ tuần trống, dò 144 tổ hợp trên Validation):

| Mô hình | Validation (48 tuần) | Test (20 tuần) |
|---|---:|---:|
| **STL-XGBoost** | **2.782** | **1.298** |
| Naive | 3.679 | 1.559 |
| ARIMA(1,1,0) | 3.683 | 1.579 |
| SARIMA(1,1,0)(0,0,1,52) | 3.854 | 1.662 |

STL-XGBoost thấp hơn Naive khoảng 24 % trên Validation và 17 % trên Test (kiểm định Diebold-Mariano HLN trên Test: `DM = −1,184`, `p = 0,251`, chưa có ý nghĩa thống kê ở mức 5 %).

## Hạn chế nên nói thẳng khi bảo vệ

- Test chỉ chấm 20 tuần, mức hơn Naive chưa có ý nghĩa thống kê.
- Mô hình tốt hơn ở tuần giá biến động mạnh, nhưng kém ARIMA ở tuần giá gần như đứng yên.
- Phần cải thiện chủ yếu đến từ giá London. Chưa đo riêng STL đóng góp bao nhiêu.
- STL-XGBoost chỉ dự báo một tuần kế tiếp. Dự báo nhiều tuần mới có với ARIMA và SARIMA.

## Việc cần làm tiếp, theo thứ tự

1. Đối chiếu 5 ngày giá nghi lỗi (lỗi 7). Làm sớm, vì nếu phải sửa thì mọi con số đều đổi.
2. Tìm lại code dò lưới (lỗi 14).
3. Sửa notebook và hàm dò cấu hình (lỗi 15, 17), ghi rõ số tỉnh (lỗi 8).
4. Chốt số, rồi mới sửa slide và tiểu luận, kèm hình nhiều bước mới (lỗi 16).
5. Thống nhất phân công (lỗi 18).
