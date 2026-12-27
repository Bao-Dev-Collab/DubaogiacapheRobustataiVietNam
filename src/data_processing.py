"""Xử lý dữ liệu: nạp, làm sạch, điền khuyết, loại trùng, chuẩn hóa chuỗi thời gian, chia tập."""

from pathlib import Path

import numpy as np
import pandas as pd

TARGET_COLUMN = "coffee_price_vnd_kg"

# Cờ True cho tuần không có quan sát nào: giá của tuần đó là giá điền, không dùng để chấm điểm
EMPTY_WEEK_COLUMN = "is_empty_week"

DATASET_FILENAME = "vietnam_coffee_price_dataset.csv"
DATASET_DIRNAME = "VNCoffeePrice_mendeley_package_EN_v5 2"

EXOG_COLUMNS = [
    "london_price_usd_ton",
    "london_price_vnd_kg",
    "usd_vnd_rate",
    "brent_price_usd_barrel",
    "wti_price_usd_barrel",
    "ron95_price_vnd_liter",
    "diesel_price_vnd_liter",
    "temperature_2m_mean",
    "precipitation_sum",
]
EOW_COLUMNS = [
    "london_price_vnd_kg",
    "usd_vnd_rate",
    "brent_price_usd_barrel",
]
# Các cột cần tổng theo tuần (thay vì lấy trung bình ngày)
SUM_AGG_COLUMNS = {"precipitation_sum"}

REQUIRED_COLUMNS = {
    "date", "split", "province", "commodity", TARGET_COLUMN,
    "london_price_usd_ton", "usd_vnd_rate", "temperature_2m_mean",
}
NON_NUMERIC_COLUMNS = {"date", "split", "province", "commodity", "coord_source"}
VALID_SPLITS = {"train", "val", "test"}


# ---------- 1. Nạp dữ liệu ----------
def find_dataset(start_dir=None):
    """Tìm file dữ liệu trong thư mục hiện tại, thư mục cha hoặc thư mục ông."""
    start = Path(start_dir or Path.cwd()).resolve()
    for base in [start, start.parent, start.parent.parent]:
        candidate = base / DATASET_DIRNAME / DATASET_FILENAME
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Không tìm thấy {DATASET_FILENAME}. "
        f"Hãy đặt thư mục {DATASET_DIRNAME} cạnh notebook hoặc ở thư mục cha."
    )


def load_dataset(path):
    return pd.read_csv(path, encoding="utf-8-sig", parse_dates=["date"])


# ---------- 2. Làm sạch dữ liệu không nhất quán ----------
def clean_data(df, target_col=TARGET_COLUMN):
    """Chuẩn hóa kiểu dữ liệu, nhãn tập và loại các dòng không hợp lệ."""
    df = df.copy()
    df.columns = df.columns.str.strip()

    missing_columns = REQUIRED_COLUMNS.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset thiếu các cột bắt buộc: {sorted(missing_columns)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    numeric_columns = [c for c in df.columns if c not in NON_NUMERIC_COLUMNS]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in ["split", "province", "commodity", "coord_source"]:
        if column in df.columns:
            df[column] = df[column].astype("string").str.strip()
    df["split"] = df["split"].str.lower()

    invalid_rows = (
        df["date"].isna()
        | df["province"].isna()
        | df["province"].eq("")
        | df["commodity"].isna()
        | df["commodity"].eq("")
        | ~df["split"].isin(VALID_SPLITS)
        | df[target_col].isna()
        | ~np.isfinite(df[target_col])
        | df[target_col].le(0)
    )
    print(f"Số dòng không hợp lệ bị loại: {int(invalid_rows.sum())}")
    df = df.loc[~invalid_rows].copy()
    df = df.sort_values(["province", "date"]).reset_index(drop=True)
    print("Số dòng sau khi chuẩn hóa ngày, nhãn và giá mục tiêu:", len(df))
    return df


# ---------- 3. Xử lý giá trị thiếu ----------
def fill_missing(df, target_col=TARGET_COLUMN):
    """Loại dòng thiếu biến mục tiêu; điền trung vị tập train (theo tỉnh) cho biến đầu vào."""
    df = df.copy()

    # Không điền giá cà phê mục tiêu; loại bỏ dòng thiếu nhãn để tránh tạo giá dự báo giả.
    missing_target = int(df[target_col].isna().sum())
    if missing_target:
        print(f"Loại {missing_target} dòng thiếu {target_col}.")
        df = df.dropna(subset=[target_col]).copy()

    feature_columns = [
        c for c in df.select_dtypes(include=np.number).columns if c != target_col
    ]
    if feature_columns:
        train_rows = df["split"].eq("train")
        if not train_rows.any():
            raise ValueError("Không có dòng train để tính giá trị điền khuyết.")

        train_medians = df.loc[train_rows].groupby("province")[feature_columns].median()
        global_train_medians = df.loc[train_rows, feature_columns].median()
        for column in feature_columns:
            province_medians = df["province"].map(train_medians[column])
            df[column] = df[column].fillna(province_medians).fillna(global_train_medians[column])

    remaining_missing = df.isna().sum()
    remaining_missing = remaining_missing[remaining_missing.gt(0)]
    if not remaining_missing.empty:
        raise ValueError(f"Vẫn còn giá trị thiếu chưa xử lý:\n{remaining_missing}")
    print("Tổng số ô thiếu sau khi xử lý:", int(df.isna().sum().sum()))
    return df


# ---------- 4. Loại bỏ dữ liệu trùng lặp ----------
def drop_duplicates(df):
    """Loại dòng trùng hoàn toàn và trùng khóa (date, province)."""
    df = df.copy()
    df = df.sort_values(["province", "date"]).reset_index(drop=True)

    duplicate_rows = int(df.duplicated().sum())
    print(f"Số bản ghi trùng hoàn toàn: {duplicate_rows}")
    if duplicate_rows:
        df = df.drop_duplicates().copy()

    # Mỗi tỉnh chỉ nên có một giá tại mỗi ngày; giữ bản ghi đầu sau khi đã sắp xếp.
    duplicate_observations = int(df.duplicated(subset=["date", "province"]).sum())
    print(f"Số bản ghi trùng khóa (date, province): {duplicate_observations}")
    if duplicate_observations:
        df = df.drop_duplicates(subset=["date", "province"], keep="first").copy()

    df = df.sort_values(["province", "date"]).reset_index(drop=True)
    print("Kích thước cuối cùng:", df.shape)
    print("Ngày:", df["date"].min().date(), "đến", df["date"].max().date())
    print("Tập dữ liệu:", df["split"].value_counts().to_dict())
    return df


# ---------- 5. Kiểm tra nhanh bất thường giá ngày ----------
def detect_daily_anomalies(df, target_col=TARGET_COLUMN, jump_threshold=8000):
    """Liệt kê các ngày có biến động giá trung bình ngày vượt ngưỡng hoặc rơi vào cuối tuần."""
    daily = df.groupby("date").agg(
        mean_price=(target_col, "mean"),
        n_provinces=("province", "nunique"),
    ).sort_index()
    daily["prev_price"] = daily["mean_price"].shift(1)
    daily["next_price"] = daily["mean_price"].shift(-1)
    daily["chg_1d"] = daily["mean_price"] - daily["prev_price"]
    daily["is_weekend"] = daily.index.day_of_week >= 5
    mask = daily["chg_1d"].abs().ge(jump_threshold) | daily["is_weekend"]
    return daily.loc[mask].copy()


# ---------- 6. Chuẩn hóa chuỗi thời gian ----------
def to_weekly(
    df,
    target_col=TARGET_COLUMN,
    exog_cols=EXOG_COLUMNS,
    freq="W-FRI",
    limit=2,
    eow_cols=None,
    provinces=None,
    drop_weekends=False,
):
    """Trung bình các tỉnh có dữ liệu theo ngày, resample sang tuần, chỉ điền từ quá khứ.

    - Tuần không có quan sát nào nhận giá trị tuần liền trước (ffill), tối đa `limit` tuần.
    - Không nội suy hai phía vì sẽ gây rò rỉ dữ liệu tương lai.
    - Cột `precipitation_sum` (trong SUM_AGG_COLUMNS) được cộng tổng theo tuần; tuần trống
      được đặt lại thành NaN trước khi ffill để tránh gán nhầm 0 mm.
    - Cột `is_empty_week` đánh dấu các tuần được điền để loại khỏi huấn luyện Δy và chấm điểm.
    """
    work = df.copy()
    if provinces is not None:
        work = work.loc[work["province"].isin(provinces)].copy()
        if work.empty:
            raise ValueError(f"Không có dữ liệu cho danh sách tỉnh: {provinces}")
    if drop_weekends:
        work = work.loc[work["date"].dt.day_of_week < 5].copy()

    daily = (
        work.groupby("date")
            .agg({target_col: "mean", **{c: "mean" for c in exog_cols}})
            .sort_index()
    )

    weekly_agg = {target_col: "mean"}
    for col in exog_cols:
        weekly_agg[col] = "sum" if col in SUM_AGG_COLUMNS else "mean"
    weekly = daily.resample(freq).agg(weekly_agg)

    empty_week = weekly[target_col].isna()
    # sum() trên tuần không có dòng nào trả về 0.0 -> đổi lại NaN trước khi ffill
    for col in SUM_AGG_COLUMNS.intersection(weekly.columns):
        weekly.loc[empty_week, col] = np.nan

    weekly = weekly.ffill(limit=limit)

    # Loại các tuần còn thiếu dữ liệu sau khi chỉ điền khoảng trống ngắn
    weekly = weekly.dropna(subset=[target_col])

    # Cảnh báo nếu còn khoảng trống tuần sau khi dropna
    expected_weeks = pd.date_range(weekly.index.min(), weekly.index.max(), freq=freq)
    missing_after = expected_weeks.difference(weekly.index)
    if len(missing_after) > 0:
        print(f"CẢNH BÁO: còn {len(missing_after)} mốc tuần bị thiếu sau ffill(limit={limit}).")

    if eow_cols:
        # Dùng cùng limit=limit để nhất quán với weekly
        eow = daily[list(eow_cols)].resample(freq).last().reindex(weekly.index).ffill(limit=limit)
        if eow.isna().any().any():
            raise ValueError("Còn giá trị thiếu trong cột eow_* sau khi ffill.")
        for col in eow_cols:
            weekly[f"eow_{col}"] = eow[col]

    weekly[EMPTY_WEEK_COLUMN] = empty_week.loc[weekly.index]
    return weekly


# ---------- 7. Chia Train / Validation / Test theo thời gian ----------
def split_by_time(weekly, val_start="2025-01-01", test_start="2026-01-01"):
    """Chia chuỗi tuần theo mốc ngày.

    Lưu ý: với W-FRI, tuần 2025-01-03 gồm cả 2024-12-28..31 (train) và 2025-01-01..03 (val);
    tuần 2026-01-02 gồm cả 2025-12-29..31 (val) và 2026-01-01..02 (test).
    Nếu muốn tách sạch theo năm, truyền val_start="2025-01-04", test_start="2026-01-03".
    """
    train = weekly.loc[weekly.index < val_start].copy()
    val = weekly.loc[(weekly.index >= val_start) & (weekly.index < test_start)].copy()
    test = weekly.loc[weekly.index >= test_start].copy()
    return train, val, test