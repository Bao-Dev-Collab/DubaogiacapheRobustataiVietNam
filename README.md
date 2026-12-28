<div align="center">

# ☕ Dự báo giá cà phê Robusta tại Việt Nam

**Ứng dụng các mô hình học máy kết hợp trong dự báo biến động giá cà phê Robusta<br>hỗ trợ ra quyết định kinh doanh tại Việt Nam**

Hướng chính: **AI dự đoán** · Dữ liệu 2020–2026 · 5 tỉnh Tây Nguyên · ARIMA · SARIMA · STL-XGBoost

<img src="NoteBook/images/01_gia_theo_tinh.png" width="820" alt="Giá cà phê Robusta theo tỉnh 2020–2026">

</div>

---

## 1. Bài toán

|                         |                                                                                                                                                                                                                                               |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Vấn đề**     | Giá cà phê Robusta biến động mạnh (đỉnh hơn 130.000 VND/kg tháng 4/2024, giảm hơn 35.000 VND/kg trong một tuần). Doanh nghiệp thu mua, nông hộ thiếu công cụ dự báo định lượng để quyết định mua, bán, giữ hàng |
| **Người dùng** | Doanh nghiệp và đại lý thu mua, bộ phận tồn kho và xuất khẩu, nông hộ và hợp tác xã                                                                                                                                          |
| **Mục tiêu**    | Dự báo giá tuần kế tiếp với sai số thấp hơn mốc Naive và hai baseline ARIMA, SARIMA                                                                                                                                               |

### Input / Output

```mermaid
flowchart LR
    I["<b>INPUT</b><br>Lịch sử giá tuần (trung bình các tỉnh có dữ liệu)<br>+ biến ngoại sinh đến hết tuần trước<br>London · tỷ giá · dầu Brent · thời tiết"] --> M["<b>MÔ HÌNH</b><br>ARIMA / SARIMA / STL-XGBoost"] --> O["<b>OUTPUT</b><br>Giá cà phê Robusta<br>tuần kế tiếp (VND/kg)"]
```

---

## 2. Dữ liệu

**Nguồn:** bộ dữ liệu **VNCoffeePrice** trên Mendeley Data (Đại học Yersin Đà Lạt, kèm bài báo ISDS 2026)
🔗 https://data.mendeley.com/datasets/p8fhcw59b7/3 · DOI [10.17632/p8fhcw59b7.1](https://doi.org/10.17632/p8fhcw59b7.1) · giấy phép CC BY 4.0

| Hạng mục       | Giá trị                                                                       |
| ---------------- | ------------------------------------------------------------------------------- |
| Kích thước    | 5.445 bản ghi theo ngày × 25 trường, không có giá trị thiếu           |
| Thời gian       | 01/01/2020 → 22/05/2026                                                        |
| Địa điểm     | Đắk Lắk, Lâm Đồng (từ 2020); Đắk Nông, Gia Lai, Kon Tum (từ 03/2021) |
| Biến mục tiêu | `coffee_price_vnd_kg` – giá cà phê Robusta nhân trong nước (VND/kg)    |
| File dùng       | `VNCoffeePrice_mendeley_package_EN_v5 2/vietnam_coffee_price_dataset.csv`     |

**Các trường dữ liệu**

| Nhóm                        | Trường                                                                                                         | Đơn vị            |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------- | -------------------- |
| Thời gian, khu vực         | `date`, `split` (train/val/test), `province`, `commodity`                                                |                      |
| Giá nội địa (mục tiêu) | `coffee_price_vnd_kg`                                                                                          | VND/kg               |
| Thị trường quốc tế      | `london_price_usd_ton`, `london_price_vnd_kg`, `domestic_london_price_gap_vnd_kg`                          | USD/tấn, VND/kg     |
| Tỷ giá                     | `usd_vnd_rate`                                                                                                 | VND/USD              |
| Dầu thế giới              | `brent_price_usd_barrel`, `wti_price_usd_barrel`, `*_vnd_liter_converted`                                  | USD/thùng, VND/lít |
| Xăng dầu nội địa        | `ron95_price_vnd_liter`, `e5ron92_price_vnd_liter`, `diesel_price_vnd_liter`, `kerosene_price_vnd_liter` | VND/lít             |
| Thời tiết                  | `temperature_2m_mean/min/max`, `precipitation_sum`, `rain_sum`                                             | °C, mm              |
| Toạ độ                    | `lat`, `lon`, `coord_source`                                                                               | độ                 |

**Mẫu dữ liệu** (2 dòng đầu, một số cột)

| date       | province | coffee_price_vnd_kg | london_price_usd_ton | usd_vnd_rate | temperature_2m_mean | precipitation_sum |
| ---------- | -------- | ------------------: | -------------------: | -----------: | ------------------: | ----------------: |
| 2020-01-01 | Dak Lak  |              32.639 |                1.380 |       23.171 |                21,6 |               3,7 |
| 2020-01-02 | Dak Lak  |              32.639 |                1.380 |       23.168 |                21,7 |               0,6 |

**Tương quan với giá cà phê:** London quy đổi 0,977 · London USD 0,973 · tỷ giá 0,872 · dầu và xăng 0,23–0,31 · thời tiết dưới 0,11.

---

## 3. Xử lý dữ liệu

```mermaid
flowchart LR
    A[(CSV ngày<br>5.445 × 25)] --> B[Làm sạch<br>kiểu dữ liệu, nhãn, giá > 0]
    B --> C[Điền khuyết<br>trung vị train theo tỉnh]
    C --> D[Loại trùng<br>khóa date + province]
    D --> E[Chuỗi tuần<br>trung bình các tỉnh có dữ liệu · W-FRI<br>đánh dấu tuần trống]
    E --> F[(334 tuần × 14 cột)]
    F --> G[Train 261 tuần<br>2020–2024]
    F --> H[Validation 52 tuần<br>2025]
    F --> I[Test 21 tuần<br>01–05/2026]
```

| Bước           | Cách làm                                                                                                 | Kết quả                    |
| ---------------- | ---------------------------------------------------------------------------------------------------------- | ---------------------------- |
| Làm sạch       | Chuẩn kiểu ngày, số; nhãn tập về chữ thường; loại dòng thiếu ngày/tỉnh/giá hoặc giá ≤ 0 | 0 dòng bị loại            |
| Điền khuyết   | Không điền biến mục tiêu; biến đầu vào điền trung vị của tập train theo tỉnh               | 0 ô thiếu                  |
| Loại trùng     | Trùng hoàn toàn và trùng khóa (date, province)                                                       | 0 dòng trùng               |
| Chuỗi tuần     | Trung bình các tỉnh có dữ liệu theo ngày → resample tuần (thứ Sáu; lượng mưa `precipitation_sum` cộng tổng, các biến khác lấy trung bình). Tuần không có giá lấy giá tuần trước (tối đa 2 tuần), được gắn cờ `is_empty_week` và **không dùng để huấn luyện XGBoost hay chấm điểm** | 334 tuần, trong đó 8 tuần trống |
| Kiểm tra thời gian | Mốc tuần tăng dần, không trùng, không thiếu; dữ liệu ngày có 12 khoảng trống dài hơn 4 ngày | Đạt |
| Chọn biến vào | 9 biến ngoại sinh và 3 giá trị cuối tuần (London, tỷ giá, Brent); bỏ `domestic_london_price_gap_vnd_kg` vì tính từ giá mục tiêu (rò rỉ) | 1 mục tiêu + 12 biến + 1 cờ |
| Chia tập        | Theo thời gian, không xáo trộn | 261 / 52 / 21 tuần (chấm điểm 48 tuần Validation, 20 tuần Test) |

Không dùng nội suy, vì nội suy lấy cả giá của tuần sau để điền tuần trước (rò rỉ dữ liệu tương lai).

<div align="center"><img src="NoteBook/images/02_chia_tap.png" width="820" alt="Chia Train / Validation / Test"></div>

---

## 4. Lựa chọn thuật toán

| Mô hình             | Vai trò              | Lý do chọn                                                                                                         |
| --------------------- | --------------------- | -------------------------------------------------------------------------------------------------------------------- |
| **Naive**       | Mốc tối thiểu      | Giá tuần này = giá tuần trước; mọi mô hình phải vượt mốc này                                          |
| **ARIMA**       | Baseline thống kê   | Chuỗi không dừng (ADF p = 0,997), sai phân bậc 1 dừng (p < 0,001) → phù hợp ARIMA d = 1                     |
| **SARIMA**      | Baseline có mùa vụ | Kiểm tra giả thuyết giá có chu kỳ năm (52 tuần)                                                              |
| **STL-XGBoost** | Mô hình đề xuất  | STL tách xu hướng, mùa vụ, phần dư làm đặc trưng; XGBoost học quan hệ phi tuyến với biến ngoại sinh |

**Phân rã STL trên tập Train** (trên log giá, chu kỳ 52, robust, mùa vụ gần như cố định qua các năm). Dùng log vì biên độ dao động lớn dần theo mặt bằng giá.

- Mùa vụ dao động từ −8,1 % đến +8,0 % quanh xu hướng. Nó không đo hướng đi của giá, nên có lúc giá tăng mà mùa vụ giảm.
- Phần dư lên tới +45,1 % ở tuần 03/05/2024, trùng cú sốc giá thực tế.
- Train chỉ có khoảng 5 chu kỳ năm, chưa đủ để khẳng định giá có mùa vụ năm rõ rệt.

<div align="center"><img src="NoteBook/images/03_phan_ra_stl.png" width="820" alt="Phân rã STL"></div>

---

## 5. Huấn luyện và chọn siêu tham số

Nguyên tắc chung: **ước lượng tham số chỉ trên Train**, **chọn siêu tham số trên Validation**, **Test chỉ dùng để báo cáo**. Cả ba mô hình dự báo một bước theo kiểu rolling: sau mỗi tuần, giá thực tế được đưa vào lịch sử, tham số mô hình giữ nguyên.

### 5.1 ARIMA

|                            |                                                                   |
| -------------------------- | ----------------------------------------------------------------- |
| Siêu tham số dò         | d = 1 (từ ADF); (p, q) ∈ {0,1,2,3}² → 16 cấu hình           |
| Tiêu chí chọn           | RMSE thấp nhất trên Validation                                 |
| **Cấu hình chọn** | **ARIMA(1, 1, 0)**                                          |
| Trọng số ước lượng   | ar.L1 = 0,099 (p = 0,001) · σ² = 8,93 × 10⁶ · AIC = 4.903,6 |

### 5.2 SARIMA

|                            |                                                                                                 |
| -------------------------- | ----------------------------------------------------------------------------------------------- |
| Siêu tham số dò         | Giữ (1, 1, 0); (P, D, Q, 52) ∈ {(1,0,0), (0,0,1), (1,0,1), (0,1,0), (1,1,0)}                  |
| Tiêu chí chọn           | RMSE thấp nhất trên Validation                                                               |
| **Cấu hình chọn** | **SARIMA(1, 1, 0)(0, 0, 1, 52)**                                                          |
| Trọng số ước lượng   | ar.L1 = 0,126 (p < 0,001) · ma.S.L52 = 0,160 (p = 0,385, không có ý nghĩa) · AIC = 3.956,2 |

<table>
<tr>
<td align="center" width="50%"><img src="NoteBook/images/04_arima.png" alt="ARIMA"><br><sub>ARIMA(1,1,0)</sub></td>
<td align="center" width="50%"><img src="NoteBook/images/05_sarima.png" alt="SARIMA"><br><sub>SARIMA(1,1,0)(0,0,1,52)</sub></td>
</tr>
</table>

Mỗi điểm dự báo xuất phát từ giá thực tế của tuần liền trước, nên đường dự báo luôn nằm sát và trễ khoảng một tuần. Cần so với đường Naive để biết mô hình có thêm thông tin hay không. Chấm tròn rỗng là tuần không có giá thật.

**Dự báo nhiều bước (ARIMA, SARIMA).** Để kiểm tra khắt khe hơn, mô hình đứng ở một mốc, dự báo liền nhiều tuần và không được biết giá thực tế nào sau mốc đó. ARIMA cho đường gần như nằm ngang, trùng với Naive; SARIMA kém Naive trên Validation. MAE của ARIMA trên Test tăng từ 1.579 khi dự báo trước 1 tuần lên 3.712 khi trước 4 tuần và 8.078 khi trước 8 tuần, chỉ chênh Naive dưới 3 %.

<div align="center"><img src="NoteBook/images/09_du_bao_nhieu_buoc.png" width="880" alt="Dự báo nhiều bước ARIMA và SARIMA"></div>

### 5.3 STL-XGBoost

Mô hình dự báo **mức thay đổi giá** Δy<sub>t</sub> = y<sub>t</sub> − y<sub>t−1</sub> rồi cộng vào giá tuần trước, thay vì dự báo trực tiếp mức giá. Cây quyết định không ngoại suy được ra ngoài khoảng giá đã thấy khi huấn luyện, nên học mức thay đổi giúp mô hình theo kịp khi giá sang vùng mới.

```mermaid
flowchart LR
    H[Lịch sử giá<br>trước tuần t] --> S[STL trên log giá<br>period 52 · robust]
    S --> T[trend_slope_13 · trend_chg_4<br>seasonal_diff]
    S --> R[resid_lag 1 · 4 · 52]
    H --> D[price_diff_lag 1 · 2 · 4 · 13]
    H --> Mv[price − MA 4 · 13 · 52]
    X[Ngoại sinh dạng thay đổi<br>London 1w · 4w · tỷ giá · Brent<br>spread · nhiệt độ · mưa<br>đều đến hết tuần t−1] --> F
    E[Tín hiệu cuối tuần t−1<br>London · tỷ giá · Brent] --> F
    T & R & D & Mv --> F[Vector đặc trưng 25 chiều]
    F --> G[XGBoost] --> P[Δŷ_t]
    P --> Y[ŷ_t = y_t−1 + Δŷ_t]
    Y -. giá thực tế tuần t<br>thêm vào lịch sử .-> H
```

|                         |                                                                                                                                       |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Đặc trưng đầu vào | 25 chiều: 6 từ STL, 4 thay đổi giá trễ, 3 giá trừ trung bình trượt, 7 từ biến ngoại sinh, 5 từ tín hiệu cuối tuần trước. Tất cả chỉ dùng dữ liệu đến hết tuần t−1 |
| Tập huấn luyện       | 152 mẫu (từ tuần thứ 104 của Train, bỏ 5 mẫu dính tuần trống), mỗi mẫu chỉ dùng lịch sử trước nó (tránh rò rỉ) |
| Nhãn                   | Mức thay đổi giá Δy<sub>t</sub> (VND/kg); dự báo giá = giá tuần trước + Δŷ<sub>t</sub>                                  |

**Siêu tham số XGBoost** (dò lưới 144 tổ hợp trên Validation bằng `src/tune_xgb.py`, chọn RMSE thấp nhất)

| Tham số             |          Giá trị | Tham số             | Giá trị |
| -------------------- | -----------------: | -------------------- | --------: |
| `n_estimators`     |                 80 | `subsample`        |      0,85 |
| `max_depth`        |                  3 | `colsample_bytree` |      0,85 |
| `learning_rate`    |               0,05 | `reg_alpha` (L1)   |       0,1 |
| `min_child_weight` |                  5 | `reg_lambda` (L2)  |       1,0 |
| `objective`        | `reg:squarederror` | `refit_every`      |    không |

Tín hiệu cuối tuần gồm giá London, tỷ giá và dầu Brent của ngày cuối cùng trong tuần trước (`eow_london_price_vnd_kg`, `eow_usd_vnd_rate`, `eow_brent_price_usd_barrel`). Mô hình không huấn luyện lại khi rolling, vì cách này có RMSE thấp hơn trên Validation (3.470 so với 3.832 khi huấn luyện lại mỗi 13 tuần).

<div align="center"><img src="NoteBook/images/06_stl_xgboost.png" width="820" alt="STL-XGBoost"></div>

---

## 6. Kết quả

**Chỉ số:** MAE và RMSE (VND/kg), MAPE (%). Dự báo một bước rolling trên Validation và Test. Giá trị tốt nhất mỗi cột in đậm.

<table>
<tr>
<td valign="top" width="50%">

**Validation** (2025, chấm 48 tuần)

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| **STL-XGBoost** | **2.782** | **3.470** | **2,44 %** |
| Naive | 3.679 | 4.908 | 3,28 % |
| ARIMA(1,1,0) | 3.683 | 4.877 | 3,28 % |
| SARIMA(1,1,0)(0,0,1,52) | 3.854 | 4.962 | 3,42 % |

</td>
<td valign="top" width="50%">

**Test** (01–05/2026, chấm 20 tuần)

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| **STL-XGBoost** | **1.298** | **1.630** | **1,41 %** |
| Naive | 1.559 | 1.998 | 1,68 % |
| ARIMA(1,1,0) | 1.579 | 2.021 | 1,70 % |
| SARIMA(1,1,0)(0,0,1,52) | 1.662 | 2.244 | 1,78 % |

</td>
</tr>
</table>

<div align="center"><img src="NoteBook/images/07_so_sanh_3_mo_hinh.png" width="880" alt="So sánh 3 mô hình"></div>

**Nhận xét**

- **STL-XGBoost có sai số thấp nhất trên cả hai tập**: MAE thấp hơn Naive khoảng 24 % trên Validation (2.782 so với 3.679 VND/kg) và khoảng 17 % trên Test (1.298 so với 1.559 VND/kg).
- Đặc trưng quan trọng nhất là chênh lệch giữa giá nội địa và giá London cuối tuần trước (14 %). Không có đặc trưng STL nào trong 8 đặc trưng đứng đầu, nên phần cải thiện chủ yếu đến từ tín hiệu giá London.
- ARIMA và SARIMA gần bằng Naive: hệ số AR nhỏ, hệ số mùa vụ không có ý nghĩa thống kê → về bản chất vẫn là "giá tuần này ≈ giá tuần trước". Với giá tuần, Naive đã là mốc khó vượt.
- Mức cải thiện so với Naive khoảng 260 VND/kg trên Test, nhưng Test chỉ có 20 tuần nên chưa đủ cơ sở để khẳng định khác biệt về mặt thống kê (kiểm định Diebold-Mariano, p = 0,25). Đúng với lưu ý ở chương lý thuyết: mô hình kết hợp phải được kiểm chứng, không mặc nhiên tốt hơn mô hình đơn.

**Kiểm tra phần dư:** không mô hình nào còn chu kỳ rõ trên Validation và Test. Phần dư STL-XGBoost không còn tương quan rõ rệt (độ trễ 1 tuần là −0,2, trong ngưỡng ±0,24); dấu âm cho thấy mô hình vẫn hơi có xu hướng điều chỉnh quá tay.

<div align="center"><img src="NoteBook/images/08_phan_du.png" width="880" alt="Phần dư của 3 mô hình"></div>

---

## 7. Đánh giá và giới hạn

**Mục tiêu đặt ra ở mục 1:** dự báo giá tuần kế tiếp với sai số thấp hơn mốc Naive và hai baseline ARIMA, SARIMA.

| Mô hình               | Kỳ vọng ban đầu                        | MAPE Test | Kết quả                                                                                             |
| ----------------------- | ------------------------------------------ | --------: | ----------------------------------------------------------------------------------------------------- |
| Naive                   | Mốc tối thiểu để so sánh             |    1,68 % | Là mốc, không đánh giá                                                                          |
| ARIMA(1,1,0)            | Baseline thống kê, mong vượt Naive     |    1,70 % | **Chưa vượt Naive.** Hệ số AR nhỏ (0,10) nên dự báo gần như bằng giá tuần trước |
| SARIMA(1,1,0)(0,0,1,52) | Kiểm tra giá có chu kỳ năm hay không |    1,78 % | **Chưa vượt Naive.** Mùa vụ không có ý nghĩa thống kê (p = 0,385)                    |
| STL-XGBoost             | Mô hình đề xuất, phải vượt cả ba  |    1,41 % | **Đạt.** Thấp hơn cả ba ở mọi chỉ số, trên cả Validation và Test                    |

**Đã đạt được**

- Mục tiêu chính đạt: STL-XGBoost có sai số thấp hơn cả ba mô hình so sánh. Trên Validation, MAE giảm từ 3.679 (Naive) xuống 2.782 VND/kg (~24 %); trên Test, MAE 1.298 so với 1.559 của Naive (~17 %), RMSE giảm từ 1.998 xuống 1.630 VND/kg.
- Với người dùng: sai số trung bình 1,41 %, khoảng 1.298 VND/kg trên Test. Phù hợp để tham khảo cho tuần tới, không nên là căn cứ duy nhất khi quyết định mua bán.
- Về phương pháp: ARIMA, SARIMA cho thấy chuỗi giá tuần gần như bước ngẫu nhiên và chưa thấy mùa vụ năm có ý nghĩa, nên cần mô hình kết hợp có biến ngoại sinh mới vượt được Naive.

**Chưa đạt được**

- Mức cải thiện so với Naive còn vừa phải (khoảng 260 VND/kg trên Test), chưa đủ cơ sở để khẳng định về mặt thống kê.
- Chưa cảnh báo sớm được cú sốc giá. Mô hình phản ứng mạnh theo giá London nên có tuần dự báo quá tay, nhất là khi giá nội địa đi ngang.
- Ảnh hưởng của nhiệt độ có thể chỉ là trùng hợp: các tuần nóng nhất trong Train gần như trùng với cú sốc giá tháng 4–5/2024 (xem mục 15.4 của notebook).
- STL-XGBoost mới chỉ dự báo một tuần kế tiếp. Dự báo trước 2–8 tuần đã thử với ARIMA và SARIMA, nhưng sai số tăng nhanh và không hơn Naive rõ rệt.
- Test chỉ có 21 tuần (chấm 20 tuần), nằm trong một giai đoạn giá giảm; chưa thử trên từng tỉnh.

**Kết luận:** đề tài đạt mục tiêu đặt ra. STL-XGBoost là mô hình tốt nhất trong bốn mô hình so sánh, nhưng mức vượt trội còn khiêm tốn và chưa dự báo được các cú sốc giá.

**Hướng tiếp theo:** dò siêu tham số trên lưới rộng hơn (có thể dùng Optuna/Bayesian optimization); kiểm định lại khác biệt với Naive (Diebold-Mariano) khi có Test dài hơn; thử dự báo nhiều bước (2–4 tuần) với STL-XGBoost; thử huấn luyện trên chuỗi từng tỉnh.

---

## 8. Mã nguồn và cách chạy

**Tài liệu chi tiết:** [Quy trình](DOC/workflow.md) · [Mô hình](DOC/models.md) · [Tham số](DOC/parameters.md) · [Kiểm chứng](DOC/validation.md) · [Đánh giá](DOC/evaluation.md) · [Quy tắc nhóm và AI](DOC/rules.md) · [Cơ sở lý thuyết](DOC/baseTheory_STL-XGBoost.docx)

```
DubaogiacapheRobustataiVietNam/
├── README.md
├── requirements.txt                    Danh sách thư viện cần cài đặt
├── NoteBook/
│   ├── Agriculture_Prediction.ipynb      Notebook chính, đã chạy sẵn kèm output (demo)
│   └── images/                           Biểu đồ trích từ notebook, dùng trong README và DOC/
├── DOC/
│   ├── baseTheory_STL-XGBoost.docx       Chương cơ sở lý thuyết
│   ├── workflow.md                       Quy trình từ dữ liệu thô đến kết quả, ánh xạ sang src/
│   ├── models.md                         Chi tiết 3 mô hình: cấu hình, tham số, siêu tham số
│   ├── parameters.md                     Bảng tham số, siêu tham số, ngưỡng của từng mô hình và cách tinh chỉnh
│   ├── validation.md                     Chia tập, chọn mô hình, rolling, chống rò rỉ dữ liệu
│   ├── evaluation.md                     Chỉ số, kết quả, đánh giá theo mục tiêu, hướng cải thiện
│   └── rules.md                          Nguyên tắc làm việc nhóm và quy tắc sử dụng AI
├── src/
│   ├── data_processing.py                Nạp, làm sạch, điền khuyết, loại trùng, chuỗi tuần, chia tập
│   ├── evaluation.py                     MAE, RMSE, MAPE (bỏ tuần không có giá), kiểm định Diebold-Mariano
│   ├── arima_sarima.py                   ADF, dự báo một bước và nhiều bước, dò lưới ARIMA / SARIMA
│   ├── stl_xgboost.py                    Đặc trưng STL, tập huấn luyện, XGBoost, dự báo rolling
│   └── tune_xgb.py                       Dò lưới siêu tham số XGBoost tái lập trên Validation
└── VNCoffeePrice_mendeley_package_EN_v5 2/
    └── vietnam_coffee_price_dataset.csv  Dữ liệu đầu vào
```

**Cài đặt** (Python 3.10+)

```bash
pip install -r requirements.txt
```

macOS cần thêm OpenMP cho `xgboost`:

```bash
brew install libomp
```

**Chạy notebook**

```bash
jupyter notebook NoteBook/Agriculture_Prediction.ipynb
```

Chạy tuần tự từ cell đầu. Cả notebook chạy khoảng nửa phút trên máy Mac đã thử, máy khác có thể mất vài phút. Notebook tự tìm `src/` và file dữ liệu ở thư mục gốc.

---

## 9. Bảng phân công

| Tên | Nhiệm vụ |
| --- | --- |
| Phạm Quốc Bảo | Dữ liệu, xử lý dữ liệu |
| Lê Thế Anh (Leader) | Model STL-XGBoost, quản lý tiến độ |
| Nguyễn Đức Bình | Làm slide, tìm tài liệu báo cáo, model ARIMA |
| Nguyễn Hữu Hiệp | Làm DOCX, model SARIMA |
| Trần Ngọc Thiện | Làm slide, đánh giá 3 model |
