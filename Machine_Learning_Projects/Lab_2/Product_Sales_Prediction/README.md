# Product Sales Prediction

## What – Project này là gì?

Đây là project học máy có giám sát nhằm dự đoán doanh số bán hàng theo ngày của từng sản phẩm và quốc gia từ dữ liệu giao dịch bán lẻ. Biến mục tiêu là `Sales`, được tính bằng `Quantity × UnitPrice` sau bước loại giao dịch trả hàng và các bản ghi không hợp lệ. Project xây dựng quy trình từ dữ liệu giao dịch đã làm sạch đến tạo đặc trưng, huấn luyện, đánh giá, lưu mô hình và dự đoán thử.

## Why – Vì sao thực hiện project?

Doanh nghiệp bán lẻ cần ước lượng nhu cầu và doanh thu để hỗ trợ lập kế hoạch tồn kho, phân bổ nguồn lực và xác định sản phẩm có hiệu quả kinh doanh tốt. Việc dự đoán từ dữ liệu lịch sử giúp nhận diện xu hướng theo thời gian, sản phẩm và thị trường, đồng thời cung cấp cơ sở định lượng để so sánh các thuật toán hồi quy.

## Who – Ai sử dụng project?

Project được xây dựng phục vụ mục đích học tập và thực hành phân tích dữ liệu, phù hợp với sinh viên, người học Machine Learning và người cần tham khảo quy trình dự đoán doanh số. Dữ liệu sử dụng là bộ Online Retail đã được cung cấp trong file `clean_data.csv`.

## Where – Project và dữ liệu nằm ở đâu?

Toàn bộ mã nguồn nằm trong thư mục `ProductSalesProject`. Dữ liệu đầu vào được đặt tại `data/raw_data/clean_data.csv`. Dữ liệu trung gian được lưu tại `data/data_annotation/`. Mô hình và kết quả dự đoán được lưu tại `model/saved_models/`. Báo cáo và hai trang HTML nằm trong `docs/report/`.

## When – Khi nào chạy các bước?

Chạy toàn bộ quy trình khi bắt đầu làm việc với dữ liệu hoặc khi cần huấn luyện lại mô hình. Sau khi chạy xong, có thể mở hai báo cáo HTML để xem phân tích doanh số và đánh giá mô hình. Khi có dữ liệu mới cùng cấu trúc, thay file đầu vào rồi chạy lại quy trình để cập nhật mô hình.

## How – Cách cài đặt và sử dụng

### 1. Yêu cầu

- Python 3.10 trở lên.
- Visual Studio Code.
- Các thư viện trong `requirements.txt`.

### 2. Mở project

Giải nén project, mở thư mục `ProductSalesProject` bằng VS Code và mở Terminal tại thư mục gốc.

### 3. Cài thư viện

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Cài đặt thư viện:

```bash
pip install -r requirements.txt
```

### 4. Chạy toàn bộ project

```bash
python scripts/run_all.py
```

Lệnh trên lần lượt kiểm tra dữ liệu đầu vào, xử lý dữ liệu, tạo đặc trưng, huấn luyện và đánh giá năm mô hình, tạo trang phân tích doanh số và trang đánh giá mô hình.

### 5. Xem báo cáo

- `docs/report/sales_analysis.html`: phân tích doanh số theo tháng, sản phẩm, quốc gia, thứ trong tuần, giờ giao dịch và phân bố giá trị giao dịch.
- `docs/report/model_evaluation.html`: bảng MAE, MSE, RMSE, R² và biểu đồ so sánh mô hình.
- `docs/report/model_comparison.csv`: bảng kết quả dạng CSV.

Mở các file HTML bằng trình duyệt. Biểu đồ sử dụng Plotly CDN nên cần kết nối Internet khi mở trang.

### 6. Dự đoán thử

```bash
python scripts/demo.py
```

Chương trình yêu cầu nhập 13 giá trị số theo đúng thứ tự: `ProductCode, CountryCode, UnitPrice, Year, Month, Day, DayOfWeek, Hour, IsWeekend, Quarter, SalesLag1, SalesLag2, SalesRolling3`. Mã sản phẩm và quốc gia phải tương ứng với mã đã được tạo trong bộ dữ liệu hiện tại. Giá trị dự đoán là doanh thu ước tính trong ngày.

## Phạm vi và lưu ý

- Không sử dụng `scikit-learn` hoặc `sklearn`; các thuật toán hồi quy, cây quyết định, rừng ngẫu nhiên và gradient boosting được triển khai trong thư mục `model/algorithms/` bằng NumPy.
- Tập kiểm tra được tách theo thời gian để mô phỏng dự đoán các ngày tương lai.
- Dữ liệu đầu vào là dữ liệu giao dịch Online Retail, không có thông tin tuổi/giới tính khách hàng, ngân sách quảng cáo hoặc chiến dịch marketing. Vì vậy, các biến này không được giả định hoặc tự tạo.
- `Sales` là doanh thu giao dịch (số lượng nhân đơn giá), không phải số lượng sản phẩm bán ra.
- Đây là project thực hành; dự đoán không thay thế hệ thống lập kế hoạch tồn kho đã được kiểm định trong môi trường kinh doanh thực tế.
