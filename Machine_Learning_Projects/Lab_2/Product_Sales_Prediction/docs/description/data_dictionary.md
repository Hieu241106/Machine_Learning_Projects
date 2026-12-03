# Từ điển dữ liệu

| Trường | Ý nghĩa | Vai trò |
|---|---|---|
| InvoiceNo | Mã hóa đơn | Định danh giao dịch |
| StockCode | Mã sản phẩm | Đặc trưng định danh |
| Description | Mô tả sản phẩm | Thông tin mô tả |
| Quantity | Số lượng giao dịch | Dùng tính doanh thu |
| InvoiceDate | Thời điểm giao dịch | Tạo đặc trưng thời gian |
| UnitPrice | Đơn giá | Đặc trưng đầu vào |
| CustomerID | Mã khách hàng | Thống kê dữ liệu, không dùng trực tiếp trong mô hình |
| Country | Quốc gia | Đặc trưng định danh |
| Sales | Quantity nhân UnitPrice | Biến mục tiêu sau xử lý |
| SalesLag1 | Doanh thu ở kỳ hoạt động trước | Đặc trưng lịch sử |
| SalesLag2 | Doanh thu ở hai kỳ hoạt động trước | Đặc trưng lịch sử |
| SalesRolling3 | Trung bình doanh thu ba kỳ hoạt động trước | Đặc trưng lịch sử |

Dữ liệu gốc có thể chứa số lượng âm do trả hàng/hủy đơn. Quy trình phân tích và huấn luyện loại các dòng có Quantity hoặc UnitPrice không dương và giới hạn ngoại lệ doanh thu theo phân vị 99,5% của dữ liệu hợp lệ. CustomerID bị thiếu không làm mất dòng giao dịch vì trường này không phải đầu vào bắt buộc.
