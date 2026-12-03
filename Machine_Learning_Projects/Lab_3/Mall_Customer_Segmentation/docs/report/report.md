# Báo cáo Lab 3 – Mall Customer Segmentation

## 1. Mục tiêu
Phân nhóm khách hàng cửa hàng bán lẻ dựa trên tuổi, thu nhập hằng năm và điểm chi tiêu. Giới tính được giữ để mô tả phân khúc, không đưa vào khoảng cách Euclidean vì là biến phân loại.

## 2. Dữ liệu và tiền xử lý
Nguồn: `Mall_Customers.csv` (200 khách hàng). Loại bản ghi trùng CustomerID, chuyển ba thuộc tính số về dạng số và loại hàng thiếu. Chuẩn hóa theo z-score bằng NumPy: lấy trung bình và độ lệch chuẩn trên từng thuộc tính.

## 3. Thuật toán
Tất cả thuật toán được cài đặt trực tiếp bằng NumPy trong `model/algorithms/`:
- K-Means (Lloyd), K-Medoids (PAM-style).
- DBSCAN, OPTICS.
- Hierarchical Agglomerative (average linkage).
- Gaussian Mixture Model (EM).

Các chỉ số Silhouette, Davies–Bouldin và Calinski–Harabasz được tính trực tiếp bằng NumPy. PCA được thực hiện bằng SVD của NumPy.

## 4. Đánh giá
Chạy `python scripts/run_all.py` để tạo kết quả thực nghiệm mới. Bảng đầy đủ nằm tại `outputs/tables/algorithm_comparison.csv`. Với thuật toán mật độ, điểm nhiễu (-1) được loại khỏi phép tính chỉ số và số lượng noise được báo riêng; kết quả có nhiều noise cần được diễn giải thận trọng. Không so sánh trực tiếp Silhouette của các thuật toán nếu số cụm/noise rất khác nhau.

K-Means được chọn làm mô hình diễn giải chính. Số cụm k được chọn bằng Silhouette tốt nhất trong khoảng k=2..10; Elbow được cung cấp để đối chiếu. Xem `outputs/tables/cluster_profiles.csv` để diễn giải từng phân khúc.

## 5. Image Segmentation
Phần mở rộng dùng K-Means NumPy trên vector RGB của từng pixel. Ảnh được resize trước, gán pixel vào centroid gần nhất, cập nhật centroid bằng trung bình màu và lưu ảnh kết quả tại `outputs/image_segmentation/`.

## 6. Giới hạn
OPTICS sử dụng bước trích xuất cụm với ngưỡng `max_eps` cố định, là bản thực hành rút gọn. Hierarchical dùng average linkage. Các thuật toán được viết để minh họa nguyên lý, ưu tiên tính dễ đọc và khả năng giải thích trong bài lab; không thay thế thư viện tối ưu cho dữ liệu quy mô lớn.
