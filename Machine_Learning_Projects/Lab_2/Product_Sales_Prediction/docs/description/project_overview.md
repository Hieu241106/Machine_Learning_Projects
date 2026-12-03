# Mô tả đề tài: Dự đoán doanh số sản phẩm

## 1. Bối cảnh

Trong hoạt động bán lẻ, doanh thu thay đổi theo sản phẩm, thời điểm và thị trường. Việc dự đoán doanh số từ dữ liệu giao dịch lịch sử có thể hỗ trợ doanh nghiệp lập kế hoạch hàng hóa, kiểm soát tồn kho và đánh giá xu hướng tiêu thụ.

## 2. Mục tiêu

Xây dựng quy trình Machine Learning có giám sát để dự đoán doanh thu theo ngày của từng sản phẩm tại từng quốc gia. Project thực hiện khám phá dữ liệu, xây dựng đặc trưng thời gian và lịch sử, huấn luyện nhiều mô hình hồi quy, so sánh kết quả bằng MAE, MSE, RMSE và R², sau đó lưu mô hình tốt nhất để dự đoán thử.

## 3. Dữ liệu

Nguồn dữ liệu là file `clean_data.csv` được cung cấp, gồm các trường InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID và Country. Dữ liệu có 534.129 dòng, trải dài từ tháng 12/2010 đến tháng 12/2011. CustomerID có giá trị thiếu; các trường giao dịch còn lại được kiểm tra trước khi xử lý. Dữ liệu có giao dịch số lượng âm, thường liên quan đến trả hàng/hủy giao dịch.

## 4. Biến mục tiêu và đặc trưng

Biến mục tiêu `Sales` được tính bằng `Quantity × UnitPrice`. Dữ liệu được tổng hợp theo ngày, mã sản phẩm và quốc gia. Đặc trưng gồm mã sản phẩm, mã quốc gia, đơn giá trung bình, năm, tháng, ngày, thứ trong tuần, giờ giao dịch trung bình, cuối tuần, quý, doanh thu ở kỳ hoạt động trước đó và trung bình trượt của ba kỳ trước. Các đặc trưng trễ được tính từ dữ liệu quá khứ để hạn chế rò rỉ thông tin mục tiêu.

## 5. Phương pháp

Các mô hình được triển khai không dùng scikit-learn: Linear Regression, Ridge Regression, Decision Tree Regressor, Random Forest Regressor và Gradient Boosting Regressor. Dữ liệu được chia theo thứ tự thời gian; các tham số chuẩn hóa chỉ được tính trên tập huấn luyện. Kết quả được đánh giá trên tập kiểm tra bằng MAE, MSE, RMSE và R².

## 6. Giới hạn

Bộ dữ liệu không chứa đặc điểm nhân khẩu học, dữ liệu quảng cáo, chiến dịch marketing, đánh giá sản phẩm hoặc thông tin ngày lễ. Project không tạo giả dữ liệu cho các trường này. Mô hình dự đoán doanh thu lịch sử theo ngày ở cấp sản phẩm/quốc gia, không phải mô hình dự báo nhu cầu đa biến đầy đủ cho mọi tình huống kinh doanh.
