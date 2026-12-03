# Mall Customer Segmentation – Practice Exercise 3

## 1. Mục tiêu
Phân cụm khách hàng cửa hàng bán lẻ dựa trên `Age`, `Annual Income (k$)` và `Spending Score (1-100)`. `Gender` được dùng trong EDA và mô tả dữ liệu, không đưa vào khoảng cách Euclidean.

## 2. Cấu trúc project
- `data/raw_data/`: dữ liệu CSV gốc.
- `data/processed/`: dữ liệu đã làm sạch.
- `data/scripts/`: chuẩn bị dữ liệu.
- `model/algorithms/`: mã nguồn 6 thuật toán clustering tự cài đặt.
- `model/saved_models/`: tham số mô hình K-Means lưu dạng NPZ.
- `scripts/`: EDA, huấn luyện/đánh giá, image segmentation và chạy toàn bộ pipeline.
- `outputs/tables/`: nhãn cụm, hồ sơ cụm và bảng metrics.
- `outputs/figures/`: biểu đồ phân tích.
- `outputs/image_segmentation/`: ảnh trước/sau phân đoạn.
- `docs/report/`: báo cáo Lab 3.

## 3. Cài đặt
Yêu cầu Python 3.10+.

Windows:
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python scripts/run_all.py
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all.py
```

## 4. Thuật toán và thư viện
Các thuật toán được cài đặt trực tiếp trong `model/algorithms/` bằng NumPy:
1. K-Means (Lloyd)
2. K-Medoids (PAM-style)
3. DBSCAN
4. Hierarchical Agglomerative (average linkage)
5. OPTICS (reachability ordering, extraction theo max_eps)
6. Gaussian Mixture Model (EM)

Chuẩn hóa z-score, Silhouette Score, Davies–Bouldin Index, Calinski–Harabasz Score và PCA bằng SVD cũng được triển khai bằng NumPy.

**Toàn bộ thuật toán clustering và các chỉ số đánh giá được tự triển khai trong project.**

Các thư viện runtime duy nhất:
- NumPy: tính toán và thuật toán.
- pandas: đọc/ghi và xử lý CSV.
- Matplotlib: biểu đồ.
- Pillow: xử lý ảnh.

## 5. Kết quả
Sau khi chạy `python scripts/run_all.py`, xem:
- `outputs/tables/algorithm_comparison.csv`: so sánh 6 thuật toán.
- `outputs/tables/customer_segments.csv`: phân cụm từng khách hàng.
- `outputs/tables/cluster_profiles.csv`: thống kê từng phân khúc.
- `outputs/figures/`: biểu đồ EDA, chọn số cụm, phân cụm và hierarchical.
- `outputs/image_segmentation/segmentation_comparison.png`: ảnh gốc và ảnh phân đoạn.
- `model/saved_models/kmeans_customer_segmentation.npz`: tâm cụm và tham số chuẩn hóa.

## 6. Lưu ý
DBSCAN và OPTICS phụ thuộc tham số mật độ; điểm noise có nhãn `-1`. Với thuật toán mật độ, các metrics được tính trên điểm không phải noise và số lượng noise được báo riêng. Nếu thuật toán chỉ tìm được một cụm, các metrics cần nhiều cụm sẽ để trống (NaN). OPTICS trong project là bản thực hành rút gọn, trích xuất cụm theo ngưỡng `max_eps` cố định.

Nguồn dữ liệu: [Mall Customers CSV](https://github.com/NelakurthiSudheer/Mall-Customers-Segmentation/blob/main/Dataset/Mall_Customers.csv)

Tham khảo nội dung môn học: Chapter 3 – Unsupervised Learning, Practice Exercise 3.
