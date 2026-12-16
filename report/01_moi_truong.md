# Môi trường thực nghiệm

Toàn bộ thực nghiệm trên CPU được chạy trong một container Docker dựng từ image `python:3.12-slim` (Python 3.12.16). Các thư viện được ghim phiên bản trong `requirements.txt`: NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, NLTK 3.10.4, PyArrow 26.0.1 và Matplotlib 3.11.2. NumPy và SciPy dùng thư viện đại số tuyến tính OpenBLAS 0.3.34 (chỉ số nguyên 64 bit). Container thấy 8 lõi CPU và khoảng 7,7 GiB bộ nhớ, và bị giới hạn ở 6 GB để lỗi cấp phát bộ nhớ không làm treo máy chủ.

Image chỉ chứa môi trường chạy; mã nguồn và dữ liệu được gắn vào container khi chạy. Dữ liệu gốc gồm 55 tệp CSV của bộ GIANT (tổng 103 GB, mỗi tệp khoảng 2,0 GB) được gắn ở chế độ chỉ đọc, và việc ghi vào thư mục này đã được kiểm tra là bị từ chối. Các tệp trung gian (Parquet, tóm tắt tải về) được ghi ra thư mục riêng nằm ngoài kho mã. Kho mã chỉ chứa mã nguồn, cấu hình và kết quả nhỏ; tóm tắt bài báo không được đưa vào kho vì có thể còn thuộc bản quyền của nhà xuất bản. Các tệp CSV trong kho mã được Git lưu nguyên byte (thuộc tính `-text`) để mã SHA-256 của danh sách truy vấn không thay đổi giữa các hệ điều hành.

Phần thực nghiệm trên GPU dùng một image dẫn xuất từ cùng môi trường CPU, bổ sung PyTorch bản CUDA 12.6, nên hai môi trường chỉ khác nhau ở thư viện GPU.
