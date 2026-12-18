# SVD_Citation

**Kết hợp phân tích ngữ nghĩa tiềm ẩn (LSA) và BM25 với các phương pháp tính toán số trong tìm kiếm tài liệu khoa học tương tự câu truy vấn**

Tác giả:

- Mai Văn Trọng Nghĩa (MSHV: MIT26206)
- Lê Huỳnh Thanh Ngân (MSHV: MIT26205)

Học phần: Khám phá tri thức và Khai thác dữ liệu (IT252KLDD), HUFLIT. Giảng viên: PGS. TS. Trần Mạnh Hà.

## Mục tiêu

- Dựng ma trận từ khoá–tài liệu tf×idf và BM25 dạng thưa từ tiêu đề kèm tóm tắt của các bài báo trong bộ dữ liệu trích dẫn GIANT (55 file CSV, khoảng 103 GB).
- Tự cài và so sánh các thuật toán SVD rút gọn (lặp không gian con, Golub–Kahan–Lanczos, SVD ngẫu nhiên, Block Krylov) về sai số, độ ổn định số, thời gian và bộ nhớ.
- Truy hồi trong không gian LSA, kết hợp điểm LSA với BM25, so với TF-IDF và BM25 bằng nDCG@10, P@10, R@100 và kiểm định thống kê.
- Chọn tham số trên truy vấn phát triển, khoá cấu hình, rồi đánh giá đúng một lần trên truy vấn kiểm thử.

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `src/` | Mã nguồn: đọc dữ liệu, tiền xử lý, ma trận, SVD, truy hồi, đánh giá |
| `tests/` | Kiểm tra bằng `pytest` |
| `configs/` | Cấu hình thí nghiệm và cấu hình đã khoá |
| `results/` | Kết quả nhỏ: bảng, hình, log đo của từng thí nghiệm |
| `app/` | Demo tìm kiếm (Streamlit) |
| `report/` | Báo cáo |
| `Dockerfile`, `compose.yaml`, `requirements.txt` | Môi trường chạy |

## Dữ liệu

Repo chỉ chứa mã, cấu hình và kết quả nhỏ. Dữ liệu nằm ngoài repo, trong thư mục cha `../`, và được gắn vào container khi chạy:

| Đường dẫn trong container | Thư mục trên máy (tính từ repo) | Nội dung | Quyền |
|---|---|---|---|
| `/data/goc` | `../DATA` | 55 file CSV gốc của GIANT | Chỉ đọc |
| `/data/nho` | `../du_lieu_nho` | `docs.json`: bản ghi bài tạp chí đã trích | Chỉ đọc |
| `/data/day_du` | `../parquet_103gb` | Parquet tạo từ 55 file CSV | Đọc, ghi |
| `/data/tom_tat` | `../tom_tat` | Tóm tắt tải theo DOI | Đọc, ghi |
| `/data/tham_do/day_du` | `../du_lieu_day_du` | Parquet của giai đoạn thăm dò, để đối chiếu | Chỉ đọc |
| `/data/tham_do/ma` | `../thuc_nghiem_tham_do` | Mã thăm dò, để đối chiếu | Chỉ đọc |

Tóm tắt bài báo có thể còn thuộc bản quyền của nhà xuất bản, nên repo chỉ chứa mã tải và danh sách DOI, không chứa nội dung tóm tắt. Khoá API đặt trong file `.env` (không đưa lên repo):

```
OPENALEX_KEY=...
```

## Lệnh chạy

Chạy mọi lệnh trong thư mục gốc của repo.

| Việc | Lệnh |
|---|---|
| Tạo môi trường (lần đầu hoặc khi đổi `requirements.txt`) | `docker compose build lab` |
| Kiểm tra phiên bản Python | `docker compose run --rm lab python --version` |
| Chạy một file | `docker compose run --rm lab python src/ten_file.py` |
| Chạy kiểm tra | `docker compose run --rm lab pytest tests/ -q` |
| Mở demo tại `http://localhost:8501` | `docker compose --profile demo up demo` |
| Tạo bản có GPU (PyTorch CUDA, tải vài GB) | `docker compose --profile gpu build gpu` |

Các script đánh giá nhận `--tap phat_trien|kiem_thu` (cột `tap` trong `configs/truy_van_*_v2.csv`), mặc định `phat_trien`. Tập kiểm thử chỉ được dùng một lần, sau khi cấu hình đã khoá.

## Báo cáo và kết quả

Mỗi chương báo cáo dẫn tới mã đo và số liệu trong `results/`. Tệp có tiền tố `_` là script đo hoặc log của lần chạy.

| Báo cáo | Nội dung | Kết quả |
|---|---|---|
| [`report/01_moi_truong.md`](report/01_moi_truong.md) | Môi trường thực nghiệm | |
| [`report/02_du_lieu.md`](report/02_du_lieu.md) | Đọc 103 GB sang Parquet, tải tóm tắt | `results/du_lieu/` |
| [`report/03_tap_du_lieu.md`](report/03_tap_du_lieu.md) | Tạo tập chính, tập mở rộng, khoá truy vấn | `results/tap_du_lieu/`, `configs/truy_van_*_v2.csv` |
| [`report/04_tien_xu_ly.md`](report/04_tien_xu_ly.md) | Tiền xử lý văn bản | `results/tien_xu_ly/` |
| [`report/05_kham_pha_tf_idf.md`](report/05_kham_pha_tf_idf.md) | Khám phá dữ liệu, ma trận tf×idf | `results/kham_pha/`, `results/tf_idf/` |
| [`report/06_bm25.md`](report/06_bm25.md) | Ma trận BM25 | `results/bm25/` |
| [`report/07_svd_s1.md`](report/07_svd_s1.md) | SVD rút gọn, lặp không gian con (S1) | `results/svd/s1.json` (phổ S0 `results/svd/s0_sigma.npy` tạo lại khi chạy `results/svd/_do_s1.py`, không lưu trong repo) |
| [`report/08_svd_s2.md`](report/08_svd_s2.md) | Golub–Kahan–Lanczos (S2) | `results/svd/s2.json` |
| [`report/09_svd_s3_s6.md`](report/09_svd_s3_s6.md) | SVD ngẫu nhiên (S3), CountSketch, Block Krylov (S6) | `results/svd/s3_s6.json` |
| [`report/10_n1.md`](report/10_n1.md) | So sánh thuật toán SVD (N1) | `results/n1/` |
| [`report/11_n2_n9.md`](report/11_n2_n9.md) | Ổn định số (N2), SVD trên 103 GB gộp và không gộp (N9) | `results/n2/`, `results/n9/` |
