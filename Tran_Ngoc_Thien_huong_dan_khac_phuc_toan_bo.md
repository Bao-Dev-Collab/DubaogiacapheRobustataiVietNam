# Hướng dẫn khắc phục toàn bộ lỗi & Script tự động sửa repository

> [!TIP]
> Script [auto_fix_repo.py](file:///C:/Users/Thiện%20Trần/.gemini/antigravity/brain/9ff5eb1b-0cf9-406f-8c33-1821a85c299f/scratch/auto_fix_repo.py) đã được kiểm thử thực tế trên bản sao của repository ở cả 3 chế độ: `--dry-run`, `--apply --cleanup` lần 1 (**0 cảnh báo, pass `ast.parse` toàn bộ code Python & notebook**) và chạy lại lần 2 (**100% idempotent — tự bỏ qua mọi mục đã sửa**), đồng thời kiểm thử chạy thật các hàm `data_processing` và `evaluation` trên CSV gốc.

---

## Phần 1. Cách chạy script tự động (3 lệnh đơn giản)

Mở PowerShell tại thư mục gốc repository (`D:\Code\DubaogiacapheRobustataiVietNam\DubaogiacapheRobustataiVietNam`):

```powershell
# 1. Xem trước toàn bộ thay đổi (an toàn, KHÔNG sửa bất kỳ file nào)
python "C:\Users\Thiện Trần\.gemini\antigravity\brain\9ff5eb1b-0cf9-406f-8c33-1821a85c299f\scratch\auto_fix_repo.py" --dry-run --cleanup

# 2. Thực thi sửa thật + tự động dọn file trùng/đổi tên + tự tạo thư mục backup _backup_autofix_<timestamp>
python "C:\Users\Thiện Trần\.gemini\antigravity\brain\9ff5eb1b-0cf9-406f-8c33-1821a85c299f\scratch\auto_fix_repo.py" --apply --cleanup

# 3. Cài đủ thư viện (nếu môi trường chưa có statsmodels / xgboost / jupyter)
pip install -r requirements.txt
```

> [!NOTE]
> Nếu không muốn dọn/đổi tên thư mục `AI_promting_log/`, bỏ cờ `--cleanup`. Nếu muốn khôi phục file cũ bất kỳ lúc nào, chỉ cần chép lại từ thư mục `_backup_autofix_<timestamp>` hoặc chạy `git restore .`. **Nhớ xóa thư mục `_backup_autofix_*` trước khi commit Git!**

---

## Phần 2. Script tự động làm gì & giải thích kỹ lưỡng từng lỗi

### 2.1. `src/data_processing.py` — 4 lỗi xử lý dữ liệu thời gian

| Lỗi gốc | Hậu quả | Cách script đã sửa & lý do |
|---|---|---|
| `eow = ...ffill()` **thiếu `limit=limit`** | Nếu có khoảng trống > 2 tuần, giá chính bị loại còn cột `eow_*` vẫn điền kéo dài từ quá khứ xa | Sửa thành `.ffill(limit=limit)` và kiểm tra không còn `NaN` để nhất quán với `weekly` |
| `precipitation_sum` dùng **`.mean()`** thay vì **`.sum()`** | Tuần có 3 ngày báo cáo vs 5 ngày báo cáo không còn ý nghĩa "tổng lượng mưa tuần", dù đặc trưng tên là `precip_sum_lag1` | Tách `SUM_AGG_COLUMNS = {"precipitation_sum"}` để cộng tổng theo tuần; **lưu ý kỹ thuật**: `resample().agg("sum")` trên tuần không có dòng nào sẽ trả `0.0` thay vì `NaN` → script tự đặt lại thành `NaN` trước khi `ffill` để tránh bịa ra `0 mm` mưa |
| `drop_duplicates()` chỉ sắp xếp **sau** khi `keep="first"` | Nếu ai gọi hàm độc lập không qua `clean_data()`, bản ghi được giữ có thể không xác định | Sắp xếp `["province", "date"]` ngay đầu hàm trước khi `drop_duplicates` |
| Thiếu công cụ rà nhanh **ngày nhảy giá & cuối tuần** và thiếu kiểm tra độ bền cố định tỉnh | Khó đối chiếu 7 ngày nghi lỗi giá, 33 dòng cuối tuần, và ảnh hưởng của việc số tỉnh đổi `2 → 5 → 3` | Bổ sung hàm `detect_daily_anomalies()` và tham số tùy chọn `provinces=[...]` + `drop_weekends=True` trong `to_weekly()` để nhóm dễ chạy kiểm tra độ bền |

> [!IMPORTANT]
> **Ranh giới năm trong `split_by_time()`:** Với tần suất `W-FRI`, tuần kết thúc `2025-01-03` gộp 3 ngày của `2024` (`train`) và 3 ngày của `2025` (`val`); tuần `2026-01-02` gộp 3 ngày của `2025` (`val`) và 2 ngày của `2026` (`test`). Script giữ nguyên mặc định (`2025-01-01`, `2026-01-01`) để không làm xáo trộn so sánh cũ, nhưng ghi rõ docstring: nếu muốn mọi ngày của `val`/`test` nằm trọn trong năm tương ứng, hãy gọi `split_by_time(weekly, val_start="2025-01-04", test_start="2026-01-03")` (sẽ ra 262 / 52 / 20 tuần).

---

### 2.2. `src/stl_xgboost.py` — 2 lỗi mô hình rất tinh vi

1. **Mất siêu tham số tùy chỉnh khi `refit_every` chạy:**
   - **Trước đây:** `active_model = build_diff_stl_xgb_model()` luôn tạo model với tham số **mặc định** (`n_estimators=50`, `max_depth=3`, ...), bỏ qua hoàn toàn `overrides` của `model` truyền vào.
   - **Đã sửa:** Lưu `base_params = dict(model.get_params())` trước vòng lặp rolling và tạo `XGBRegressor(**base_params)` khi refit.
2. **Học nhầm nhãn giả `Δy = 0` và cú nhảy 2 tuần ở tuần trống:**
   - **Trước đây:** 3 tuần trống trong Train (`2024-09-20`, `2024-11-08`, `2024-12-27`) được `ffill` từ tuần trước → `build_diff_causal_dataset` vẫn lấy chúng làm mẫu train với `Δy = 0` giả tạo, còn tuần thực ngay sau tuần trống lại mang **chênh lệch cộng dồn 2 tuần** giả dạng 1 tuần (`+7.999` ngày `2025-02-07`, `-7.757` ngày `2025-09-12`).
   - **Đã sửa:** Thêm tham số `empty_weeks` vào `build_diff_causal_dataset` (và `history_empty_weeks` vào `predict_diff_stl_xgb_rolling`). Bỏ qua mẫu huấn luyện nếu tuần `pos` hoặc `pos - 1` là tuần trống, đồng thời vẫn giữ nguyên toàn bộ mốc tuần đều đặn để STL chạy đúng tần suất 52 tuần.

---

### 2.3. `src/arima_sarima.py` — tách bạch hoàn toàn tập Test & hiện lỗi hội tụ

1. **Bỏ `y_future` (gồm cả Test) khỏi `fit_arima_grid` và `fit_sarima_grid`:**
   - Dù trước đây chỉ cắt `p_val[:n_val]`, truyền Test vào hàm dò cấu hình dễ gây nghi ngờ leakage khi bảo vệ đồ án. Nay hai hàm **chỉ nhận `y_val`**.
2. **Không còn nuốt `ConvergenceWarning`:**
   - Trước đây dùng `warnings.simplefilter("ignore")` và `except Exception:` nên không biết cấu hình nào chưa hội tụ. Nay bắt riêng `ConvergenceWarning` và thêm cột `converged` (`True`/`False`) ngay trong bảng kết quả grid search.

---

### 2.4. `src/evaluation.py` — chuẩn hóa hàm đánh giá & Diebold-Mariano HLN

1. Thêm hàm `_clean_pair()` kiểm tra độ dài mảng bằng nhau, lọc `NaN`/`inf`, kiểm tra mảng không rỗng sau khi loại `empty_weeks`.
2. Cập nhật `diebold_mariano_test(..., empty_weeks=None, hln=True)`:
   - Hỗ trợ trực tiếp `empty_weeks` để bỏ đúng các tuần không có giá thật.
   - Bổ sung hiệu chỉnh mẫu nhỏ **Harvey-Leybourne-Newbold** (`sqrt((n - 1) / n)` với `h = 1`), khớp chính xác với công thức mô tả trong tiểu luận!

---

### 2.5. `src/tune_xgb.py` — script dò lưới tái lập (mới)

- Giải quyết triệt để lỗi **"repo nói dò lưới 1.152 tổ hợp nhưng không có code kiểm chứng"**.
- Chạy `python -m src.tune_xgb`:
  - **Chỉ dùng `Train` → `Validation`**, tuyệt đối không nạp `Test`.
  - Tiền xử lý đặc trưng Validation 1 lần (tránh chạy lại STL lặp đi lặp lại).
  - Dùng `empty_weeks` đúng chuẩn mới cho cả `Train` lẫn `Validation`.
  - Xuất toàn bộ bảng xếp hạng ra `DOC/xgb_grid_results.csv` (144 tổ hợp gọn, phù hợp 150–160 mẫu; muốn mở rộng lưới chỉ cần sửa `PARAM_GRID`).

---

### 2.6. `NoteBook/Agriculture_Prediction.ipynb` — 14 chỉnh sửa tự động

Script xác định cell bằng **marker nội dung** (không phụ thuộc cứng số thứ tự cell nên chạy lại bao nhiêu lần vẫn an toàn):

1. **Cell 6:** Ẩn đường dẫn tuyệt đối máy cá nhân (`D:\Desktop\...`), thay bằng đường dẫn tương đối `DATASET_PATH.relative_to(ROOT)`.
2. **Cell 9:** Đổi `4.3. Biến mục tiêu` → `4.2. Biến mục tiêu`.
3. **Cell 23:** Đổi `### 4.2. Phân chia dữ liệu` (đặt nhầm sau 6.3) → `## 7. Chuẩn hóa chuỗi thời gian`; sửa *"Nội suy tối đa 2 tuần"* → *"`ffill` tối đa 2 tuần, `precipitation_sum` cộng tổng, ghi rõ số tỉnh thay đổi 2 → 5 → 3"*.
4. **Trước Cell chia tập:** Chèn mới `## 8. Chia tập dữ liệu Train / Validation / Test` để đánh số liên tục `1 → 15`.
5. **Cell chia tập (`02_chia_tap.png`):** Nối liền đường nền xám, kẻ 2 đường nét đứt tại ranh giới Train/Val và Val/Test, vẽ **chấm tròn rỗng đánh dấu đủ 8 tuần trống**.
6. **Cell 39:** Xóa câu lặp *"sử dụng ba chỉ số đánh giá chính:"*.
7. **Cell 40:** Import thêm `diebold_mariano_test`.
8. **Cell 43 & 46:** Bỏ `y_future` khỏi lời gọi `fit_arima_grid` và `fit_sarima_grid`.
9. **Cell 45:** Thống nhất *"khoảng 4 chu kỳ năm"* → *"khoảng 5 chu kỳ năm"*.
10. **Cell 57:** Đổi `y_train` → `dy_train` (tránh ghi đè `y_train` của ARIMA/SARIMA!) và truyền `empty_weeks=train[EMPTY_WEEK_COLUMN]`.
11. **Cell 59:** Truyền `history_empty_weeks=train[EMPTY_WEEK_COLUMN]` khi gọi `predict_diff_stl_xgb_rolling`.
12. **Cuối notebook (Mục 15.5 mới):** Chạy trực tiếp `diebold_mariano_test` (có HLN) cho cả 3 mô hình so với Naive và xuất ra `all_model_forecasts.csv`, `all_model_metrics.csv`, `diebold_mariano_results.csv`.

---

### 2.7. `requirements.txt`, `README.md`, `DOC/*.md` và dọn vệ sinh (`--cleanup`)

- `requirements.txt`: bổ sung `jupyter>=1.0` và `ipykernel>=6.0`.
- `README.md`: đổi cây thư mục `VegetableStock/` → `DubaogiacapheRobustataiVietNam/`, thêm dòng `requirements.txt`, đổi lệnh cài sang `pip install -r requirements.txt`, đổi `"trung bình 5 tỉnh"` → `"trung bình các tỉnh có dữ liệu"`.
- `DOC/models.md`: ghi rõ `(tổng 101 % do làm tròn)`.
- `DOC/rules.md`: cập nhật đủ 5 thành viên nhóm.
- `--cleanup`:
  - Xóa bản trùng lặp `PhamQuocBao_AI_prompting_Log.md` ở thư mục gốc (chỉ khi xác nhận giống hệt từng byte với bản trong thư mục log).
  - Chuyển `NoteBook/images/y.png` và `delta_y.png` (ảnh chụp EViews) sang `DOC/images_eviews/`.
  - Đổi tên `AI_promting_log/` → `AI_prompting_log/` và `LeTheAnh_ai_promting_log.xlsx` → `LeTheAnh_AI_prompting_log.xlsx`.

---

## Phần 3. Toàn bộ quy trình chạy lại sau khi áp script (bắt buộc)

Sau khi chạy `auto_fix_repo.py --apply --cleanup`:

```powershell
# Bước 1: Kiểm tra 7 ngày nghi lỗi giá & 33 dòng cuối tuần
python -c "import src.data_processing as dp; df=dp.drop_duplicates(dp.fill_missing(dp.clean_data(dp.load_dataset(dp.find_dataset())))); print(dp.detect_daily_anomalies(df).to_string())"

# Bước 2 (tùy chọn nhưng rất nên làm): Chạy dò lưới XGBoost tái lập trên Validation
python -m src.tune_xgb

# Bước 3: Nếu muốn áp bộ tham số tốt nhất mới vào src/stl_xgboost.py -> sửa dict params trong build_diff_stl_xgb_model()
#         và ghi rõ vào DOC/parameters.md số tổ hợp thực tế từ DOC/xgb_grid_results.csv

# Bước 4: Chạy lại toàn bộ notebook từ đầu đến cuối và lưu kèm output
jupyter nbconvert --to notebook --execute --inplace NoteBook/Agriculture_Prediction.ipynb
```

> [!TIP]
> Bước 4 chạy xong sẽ tự cập nhật lại toàn bộ output số liệu và biểu đồ nhúng trong notebook. Hãy trích lại 9 ảnh `01_`..`09_` vào `NoteBook/images/` (hoặc mở notebook và chạy `Restart & Run All` trong VS Code / Jupyter rồi lưu ảnh mới).

Nếu muốn xuất nhanh 9 ảnh PNG từ các cell notebook ra `NoteBook/images/` tự động, chạy thêm đoạn Python ngắn này:

```python
import base64, json, pathlib

nb = json.loads(pathlib.Path("NoteBook/Agriculture_Prediction.ipynb").read_text(encoding="utf-8"))
out_dir = pathlib.Path("NoteBook/images")
out_dir.mkdir(parents=True, exist_ok=True)

# Ánh xạ tên file ảnh theo chuỗi nhận diện nằm trong source của code cell
targets = [
    ("price_by_date.plot", "01_gia_theo_tinh.png"),
    ("split_by_time(weekly)", "02_chia_tap.png"),
    ("fit_log_stl(train[target_col]", "03_phan_ra_stl.png"),
    ('plot_one_step(arima_name', "04_arima.png"),
    ('plot_one_step(sarima_name', "05_sarima.png"),
    ("multi_step_forecast(", "09_du_bao_nhieu_buoc.png"),
    ('plot_one_step(stl_xgb_name', "06_stl_xgboost.png"),
    ("model_lines = [", "07_so_sanh_3_mo_hinh.png"),
    ("residual_summary(", "08_phan_du.png"),
]

for marker, filename in targets:
    found = False
    for c in nb["cells"]:
        if c["cell_type"] == "code" and marker in "".join(c["source"]):
            for o in c.get("outputs", []):
                png = o.get("data", {}).get("image/png")
                if png:
                    raw = base64.b64decode("".join(png) if isinstance(png, list) else png)
                    (out_dir / filename).write_bytes(raw)
                    print(f"[SAVED] {filename} ({len(raw):,} bytes)")
                    found = True
                    break
        if found:
            break
    if not found:
        print(f"[MISS] Không tìm thấy ảnh cho {filename} (marker={marker!r})")
```

### Kiểm tra nhanh độ bền (Sensitivity check — rất ghi điểm khi bảo vệ)

Chạy thử lệnh sau để biết khi chỉ dùng 2 tỉnh đủ dữ liệu nhất (`Dak Lak`, `Lam Dong`) hoặc bỏ cuối tuần thì sai số/chuỗi thay đổi bao nhiêu — đưa bảng này vào phần **Hạn chế / Phân tích độ bền** của tiểu luận:

```python
import src.data_processing as dp
df = dp.drop_duplicates(dp.fill_missing(dp.clean_data(dp.load_dataset(dp.find_dataset()))))
w_all = dp.to_weekly(df, eow_cols=dp.EOW_COLUMNS)
w_2p = dp.to_weekly(df, eow_cols=dp.EOW_COLUMNS, provinces=["Dak Lak", "Lam Dong"])
w_noweekend = dp.to_weekly(df, eow_cols=dp.EOW_COLUMNS, drop_weekends=True)
for label, w in [("Tất cả tỉnh có dữ liệu", w_all), ("Chỉ Dak Lak & Lam Dong", w_2p), ("Bỏ ngày cuối tuần", w_noweekend)]:
    tr, va, te = dp.split_by_time(w)
    print(f"{label:26s} -> {len(w)} tuần | Val MAE Naive={(va['coffee_price_vnd_kg'].diff().abs()[~va['is_empty_week']]).mean():.1f} | Test MAE Naive={(te['coffee_price_vnd_kg'].diff().abs()[~te['is_empty_week']]).mean():.1f}")
```

---

## Phần 4. Những file **không thể sửa bằng Python** — checklist sửa tay bắt buộc

Đây là các file văn bản nhị phân / Canva / Word / PDF mà script cố tình **không tự động ghi đè** để tránh làm hỏng định dạng hoặc sai lệch học thuật:

| File | Các chỗ bắt buộc sửa tay sau khi chốt số liệu notebook mới |
|---|---|
| **[N7_TieuLuan.pdf](file:///D:/Code/DubaogiacapheRobustataiVietNam/DubaogiacapheRobustataiVietNam/N7_TieuLuan.pdf)** (sửa từ file Word nguồn rồi xuất lại PDF) | 1. Thống nhất số lượng & tên GVHD (`TS. Trần Thế Vinh` / `TS. Nguyễn Thị Khánh Tiên`).<br>2. Cập nhật **Chương 3** (bỏ *"nội suy 2 tuần"* → `ffill` + `is_empty_week`; ghi rõ số tỉnh thay đổi `2 → 5 → 3`; giải thích thêm `precipitation_sum` cộng tổng và 7 ngày nghi lỗi nếu đã xử lý).<br>3. Cập nhật **Chương 4** & **Phụ lục C** (từ 20 → **25 đặc trưng**, log-STL, ngoại sinh trễ `t-1`, bỏ chữ *"nowcasting / cùng tuần"*, cập nhật bảng siêu tham số từ `DOC/xgb_grid_results.csv`).<br>4. Cập nhật **Chương 5 & 6** (toàn bộ bảng MAE/RMSE/MAPE mới + bảng **Diebold-Mariano HLN** lấy thẳng từ `diebold_mariano_results.csv` + hình `01_`..`09_` mới).<br>5. Sửa **Phụ lục A** (khớp tên file thực tế `all_model_forecasts.csv`, `all_model_metrics.csv`, `diebold_mariano_results.csv`).<br>6. **Xóa sạch câu nháp ở Phụ lục D** (`"Nội dung dự kiến:"` và `"[Điều chỉnh đoạn này theo quy định khai báo sử dụng AI...]"`). |
| **[Đồ Án Thực Tế Khoa Học Dữ Liệu.pptx](file:///D:/Code/DubaogiacapheRobustataiVietNam/DubaogiacapheRobustataiVietNam/presentation/Đồ%20Án%20Thực%20Tế%20Khoa%20Học%20Dữ%20Liệu.pptx)** & bản PDF | 1. **Slide 1:** sửa `T.S.` → `TS.` và thống nhất danh sách GVHD.<br>2. **Slide 9:** sửa *"nội suy tối đa 2 tuần"* → *"`ffill` tối đa 2 tuần, bỏ tuần trống khi chấm điểm"*.<br>3. **Slide 11–12:** thay ảnh STL log-scale mới (`03_phan_ra_stl.png`), đổi số phần dư từ `VND/kg` → `%`.<br>4. **Slide 13–14:** sửa `20 đặc trưng` → **`25 đặc trưng`** (hiện Slide 14 đang trộn lẫn `50 cây` của v4 với `20 đặc trưng` của v3!). Cập nhật đúng số tổ hợp dò lưới thực tế.<br>5. **Slide 16–21:** cập nhật lại bảng MAE/RMSE/MAPE, `ADF p`, `ma.S.L52 p`, feature importance, kết quả **Diebold-Mariano**, và chèn thêm ảnh `08_phan_du.png`, `09_du_bao_nhieu_buoc.png`.<br>6. **Slide 22:** bỏ ý *"biến cùng tuần / nowcasting"* vì đã sửa sang trễ `t-1` (thay bằng hạn chế *"nhiệt độ trùng hợp cú sốc 2024"* và *"Test ngắn"*).<br>7. **Slide 24:** sửa **`Trần Quốc Bảo` → `Phạm Quốc Bảo`**.<br>8. **Speaker Notes slide 1–14:** xóa toàn bộ `HƯỚNG DẪN ANIMATION (Canva > chọn phần tử > Animate)`.<br>9. **Xuất lại PDF** đè lên `Đồ Án Thực Tế Khoa Học Dữ Liệu.pdf`. |
| **[NoteBook/bao_cao.html](file:///D:/Code/DubaogiacapheRobustataiVietNam/DubaogiacapheRobustataiVietNam/NoteBook/bao_cao.html)** | Đây là bản HTML rất cũ (v2: `MAE Test = 1.249`, `n_estimators=52`, link repo cũ `tanhlee2603/VegetableStock`). **Xóa hẳn** hoặc tạo lại từ kết quả mới nhất để tránh người chấm mở nhầm. |
| **[DOC/baseTheory_STL-XGBoost.docx](file:///D:/Code/DubaogiacapheRobustataiVietNam/DubaogiacapheRobustataiVietNam/DOC/baseTheory_STL-XGBoost.docx)** | Bổ sung 1 đoạn ngắn ở cuối mục 2.4 giải thích: vì chuỗi giá không dừng & biên độ dao động tăng theo mặt bằng giá nên thực nghiệm dùng **STL trên `log(y)`** và XGBoost dự báo **sai phân `Δy_t = y_t - y_{t-1}`** thay vì `y_{t+h}` trực tiếp. |
| **[contribution.md](file:///D:/Code/DubaogiacapheRobustataiVietNam/DubaogiacapheRobustataiVietNam/contribution.md)** | Thống nhất lại ai làm ARIMA / SARIMA khớp với `README.md`, và sửa lỗi chính tả (`Hưu Hiệp` → `Hữu Hiệp`, `distrubutor` → `distributor`, `silde` → `slide`, `trôi 1 tuần` → `trễ 1 tuần`, viết hoa tên riêng `Quốc Bảo`, `Đức Bình`, `Thiện`). |
| **`DOC/evaluation.md`, `DOC/models.md`, `DOC/parameters.md`, `DOC/validation.md`, `DOC/workflow.md`, `README.md`** | Sau khi chạy lại notebook ở Phần 3, cập nhật toàn bộ con số mới (nếu thay đổi sau khi sửa `precipitation_sum` & lọc tuần trống khỏi `dy_train`), **bỏ toàn bộ dấu `†`**, cập nhật đúng phiên bản Python / thư viện thực tế (`python --version` và `pip show statsmodels xgboost scikit-learn pandas scipy`). |

---

## Phần 5. Kiểm tra cuối cùng trước khi `git commit` & `git push`

```powershell
# 1. Xóa thư mục backup do script tạo (nếu đã hài lòng với kết quả mới)
#    Remove-Item -Recurse -Force _backup_autofix_*

# 2. Kiểm tra lại không còn file rác hay đường dẫn cá nhân
git status
git diff --stat

# 3. Kiểm tra không còn số liệu cũ bị sót trong file .md
Select-String -Path README.md,DOC\*.md -Pattern "VegetableStock|1\.263|1\.249|2\.357|3\.055|1\.061|nội suy tối đa"
```

Nếu bước 3 không in ra kết quả nào, repository của nhóm đã sạch và đồng bộ hoàn toàn ở phần code, notebook và tài liệu Markdown!

---

## Phần 6. Mã nguồn đầy đủ của `auto_fix_repo.py`

Nếu bạn muốn tự lưu vào máy hoặc gửi cho thành viên nhóm chạy chung (thay vì dùng bản trong thư mục scratch), đây là toàn bộ mã nguồn:

> Đường dẫn bản đã tạo sẵn & kiểm thử: [auto_fix_repo.py](file:///C:/Users/Thiện%20Trần/.gemini/antigravity/brain/9ff5eb1b-0cf9-406f-8c33-1821a85c299f/scratch/auto_fix_repo.py)

```python
# Xem toàn bộ mã nguồn trực tiếp trong file auto_fix_repo.py ở link trên
# Chạy bằng:
#   python auto_fix_repo.py --dry-run --cleanup   (xem trước)
#   python auto_fix_repo.py --apply --cleanup     (thực thi + tự backup)
```

Cấu trúc các module mới được script ghi hoàn chỉnh:
- `src/data_processing.py`: sửa `eow` `ffill(limit=limit)`, cộng tổng `precipitation_sum`, sắp xếp trước khi `drop_duplicates`, thêm `detect_daily_anomalies()`, hỗ trợ `provinces` & `drop_weekends`.
- `src/evaluation.py`: thêm `_clean_pair()`, lọc `NaN`/`inf`, kiểm tra độ dài, hỗ trợ `empty_weeks` & hiệu chỉnh HLN (`hln=True`) trong `diebold_mariano_test`.
- `src/arima_sarima.py`: bỏ `y_future` khỏi `fit_arima_grid`/`fit_sarima_grid`, bắt `ConvergenceWarning` và xuất cột `converged`.
- `src/stl_xgboost.py`: sửa lỗi reset siêu tham số khi `refit_every` chạy (`_clone_xgb_params`), lọc tuần trống khỏi `build_diff_causal_dataset` và `new_rows`/`new_dys`.
- `src/tune_xgb.py`: script dò lưới tái lập trên `Train` → `Validation`, lưu kết quả ra `DOC/xgb_grid_results.csv`.
