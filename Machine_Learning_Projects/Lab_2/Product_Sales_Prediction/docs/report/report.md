# Báo cáo project: Dự đoán doanh số sản phẩm

## 1. Giới thiệu

Project xây dựng mô hình hồi quy dự đoán doanh thu theo ngày của từng sản phẩm tại từng quốc gia từ dữ liệu Online Retail. Quy trình gồm tiếp nhận dữ liệu, kiểm tra và xử lý, tổng hợp dữ liệu theo ngày, tạo đặc trưng lịch sử, huấn luyện mô hình và đánh giá trên tập kiểm tra theo thời gian.

## 2. Chuẩn bị dữ liệu

Dữ liệu đầu vào có 534.129 dòng và 8 trường. CustomerID có 132.565 giá trị thiếu; do không sử dụng CustomerID làm biến dự báo nên các dòng này vẫn được giữ lại. Các giao dịch có Quantity không dương, UnitPrice không dương hoặc doanh thu ngoại lệ vượt phân vị 99,5% bị loại khỏi tập phân tích. Doanh thu được tính bằng Quantity nhân UnitPrice.

## 3. Xây dựng đặc trưng

Dữ liệu được tổng hợp theo Date, StockCode và Country. Các biến lịch gồm năm, tháng, ngày, thứ, giờ, cuối tuần và quý. Các biến lịch sử gồm SalesLag1, SalesLag2 và SalesRolling3. Việc chia dữ liệu theo thời gian và chuẩn hóa dựa trên thống kê của tập huấn luyện giúp giảm nguy cơ rò rỉ dữ liệu từ tập kiểm tra.

## 4. Mô hình

Năm thuật toán được triển khai bằng NumPy, không sử dụng scikit-learn: Linear Regression, Ridge Regression, Decision Tree, Random Forest và Gradient Boosting. Linear/Ridge dùng nghiệm bình phương tối thiểu; cây quyết định chia nhánh theo mức giảm tổng sai số bình phương; Random Forest lấy trung bình nhiều cây trên mẫu bootstrap; Gradient Boosting lần lượt học phần dư của mô hình hiện tại.

## 5. Đánh giá

Các chỉ số sử dụng gồm MAE, MSE, RMSE và R². MAE phản ánh sai số tuyệt đối trung bình; MSE phạt mạnh sai số lớn; RMSE đưa sai số về cùng đơn vị doanh thu; R² đo tỷ lệ biến thiên của biến mục tiêu được mô hình giải thích. Kết quả thực tế được sinh tự động tại `model/saved_models/metrics.json`, `docs/report/model_comparison.csv` và trang `docs/report/model_evaluation.html` sau khi chạy project.

## 6. Kết luận

Project cung cấp một quy trình dự đoán doanh thu có thể chạy lại và mở rộng. Mô hình được lựa chọn dựa trên RMSE của tập kiểm tra, đồng thời các chỉ số còn lại được trình bày để tránh đánh giá dựa trên một thước đo duy nhất. Kết quả cần được diễn giải trong giới hạn của dữ liệu Online Retail một năm và không có biến marketing hay nhân khẩu học.

## 7. Kết quả chạy thử

Với cấu hình hiện tại và mẫu huấn luyện/kiểm tra giới hạn để thời gian chạy phù hợp trên máy cá nhân, Linear Regression đạt RMSE khoảng 43,13 và MAE khoảng 22,56 trên tập kiểm tra; R² khoảng 0,402. Ridge Regression cho kết quả gần tương đương. Decision Tree, Random Forest và Gradient Boosting được giữ lại để đối chiếu. Trong lần chạy này, Linear Regression có RMSE thấp nhất nên được lưu làm mô hình mặc định. Các con số có thể thay đổi khi thay dữ liệu, cấu hình hoặc lấy mẫu huấn luyện.
