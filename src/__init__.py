"""Mã nguồn cho đề tài dự báo giá cà phê Robusta.

- data_processing: nạp, làm sạch, điền khuyết, loại trùng, kiểm tra bất thường giá ngày,
  chuyển sang chuỗi tuần (ffill, đánh dấu tuần trống, cộng tổng lượng mưa) và chia tập.
- evaluation: hàm đánh giá MAE, RMSE, MAPE (bỏ tuần trống) và kiểm định Diebold-Mariano (HLN).
- arima_sarima: kiểm định ADF, dự báo một bước và nhiều bước, dò lưới ARIMA và SARIMA trên Validation.
- stl_xgboost: đặc trưng log-STL nhân quả, tập huấn luyện bỏ tuần trống, mô hình và dự báo rolling.
- tune_xgb: dò lưới siêu tham số XGBoost tái lập trên Validation (không chạm Test).
"""
