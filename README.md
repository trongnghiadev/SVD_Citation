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

### Dựng dữ liệu từ đầu

Chỉ cần khi chưa có các thư mục ở bảng trên. Bộ kiểm tra và các lệnh `--kiem` ở mục [Lệnh chạy](#lệnh-chạy) chạy được mà không cần tóm tắt.

1. Tải bộ GIANT từ Harvard Dataverse (<https://doi.org/10.7910/DVN/LXQXAO>), giải nén vào `../DATA/part.../`, mỗi thư mục chứa các file `1 Billion Citation Dataset, v1 (*).csv`.
2. Trích bản ghi bài báo, rồi chép `../tom_tat/docs.json` vào `../du_lieu_nho/`. Script in `trung_ban_khoa: true` khi file trùng bản trong `configs/khoa.json`:

```
docker compose run --rm lab python src/trich_docs.py --ra /data/tom_tat/docs.json
```

3. Thử tải tóm tắt với 200 DOI (2 lô, vài giây; không bắt buộc có `OPENALEX_KEY`). `--ket-qua` để log và thống kê không ghi đè số liệu trong `results/du_lieu/`:

```
docker compose run --rm lab python src/abstracts.py tai --so-lo 2 --ket-qua /data/tom_tat/ket_qua
docker compose run --rm lab python src/abstracts.py lam-sach --ket-qua /data/tom_tat/ket_qua
```

4. Tải đủ: chạy lần lượt `tai`, `tai-crossref`, `lam-sach`, `bo-sung-crossref`, `lam-sach` (cùng `--ket-qua` như trên, bỏ `--so-lo`). Lô đã có thì được bỏ qua, nên có thể dừng và chạy tiếp.
5. Chỉ cho thí nghiệm trên toàn bộ 103 GB: `docker compose run --rm lab python src/extract.py --log /data/tom_tat/ket_qua/extract.jsonl` tạo 55 file Parquet.

OpenAlex và Crossref thay đổi theo thời gian, nên tóm tắt tải lại có thể khác bản đã khoá (SHA-256 trong `configs/khoa.json`). Khi đó demo báo lỗi SHA-256, và các chỉ số tính lại có thể lệch nhẹ so với báo cáo. Danh sách truy vấn đã khoá nằm sẵn trong `configs/`, không cần tạo lại.

## Lệnh chạy

Chạy mọi lệnh trong thư mục gốc của repo.

| Việc | Lệnh |
|---|---|
| Tạo môi trường (lần đầu hoặc khi đổi `requirements.txt`) | `docker compose build lab` |
| Kiểm tra phiên bản Python | `docker compose run --rm lab python --version` |
| Chạy một file | `docker compose run --rm lab python src/ten_file.py` |
| Chạy kiểm tra | `docker compose run --rm lab pytest tests/ -q` |
| Mở demo tại `http://localhost:8501` (xem [Chạy demo](#chạy-demo)) | `docker compose --profile demo up demo` |
| Tạo bản có GPU (PyTorch CUDA, tải vài GB) | `docker compose --profile gpu build gpu` |

Các script đánh giá và chọn tham số chỉ nhận `--tap phat_trien` (cột `tap` trong `configs/truy_van_*_v2.csv`). **Tập kiểm thử đã được chấm đúng một lần, ngày 28/12/2026**, từ tag `khoa-cau-hinh`; số gốc ở `results/kiem_thu/kiem_thu/`, không chấm lại. Các lệnh sau chỉ đọc số gốc:

| Việc | Lệnh |
|---|---|
| Tính lại độc lập từ csv, ghi `tong_hop_kiem_thu.json`, in các bảng | `docker compose run --rm lab python results/kiem_thu/_tong_hop_kiem_thu.py` |
| Đếm bài, truy vấn và tạp chí chung của hai tập, ghi `kho_chung.json` (không tính điểm) | `docker compose run --rm lab python results/kiem_thu/_dem_kho_chung.py` |
| So các bảng số của báo cáo với số gốc | `docker compose run --rm lab python results/kiem_thu/_tong_hop_kiem_thu.py --kiem` |
| Vẽ lại hình | `docker compose run --rm lab python results/kiem_thu/_ve_kiem_thu.py` |
| So các bảng của report/23 với số gốc | `docker compose run --rm lab python results/phan_tich/_tra_loi_cau_hoi.py --kiem` |
| Kiểm bảng, số trong lời văn và PDF của báo cáo cuối | `docker compose run --rm lab python report/tong_hop/_sinh_bang.py --kiem` |
| Kiểm hình của báo cáo cuối | `docker compose run --rm lab python report/tong_hop/_ve_hinh.py --kiem` |

Phần còn lại của mục này ghi quy trình đã dùng. Sau khi khoá, tập kiểm thử chỉ được chấm bằng `sh results/kiem_thu/_chay_cham_khoa.sh "<ghi chú máy>" <chế độ>`. Script vỏ kiểm tag `khoa-cau-hinh` tồn tại (ở chế độ chấm tập kiểm thử không nhận tag khác, và script vỏ phải trùng bản ở tag), dựng worktree `../SVD_Citation_khoa` ở đúng commit của tag, kiểm worktree sạch, và kiểm nhãn image `svd-citation:khoa` trùng `moi_truong.image_id`. Container dùng service `cham` (mọi `/data` chỉ đọc) với `LAB_IMAGE=svd-citation:khoa`. Nhánh chính vẫn commit được sau tag. Container chạy từ worktree. `results/kiem_thu/_cham_khoa.py` chấm mọi phương pháp với cấu hình trong `configs/khoa.json` và tự ghi kết luận theo quy tắc khoá (mức ý nghĩa 0,05, Holm theo từng tập). Chế độ `kiem_tra` chỉ kiểm tag, worktree và image; `chay_kho` chấm truy vấn phát triển từ một worktree riêng `../SVD_Citation_khoa_thu`, chép kết quả về `results/kiem_thu/chay_kho/` rồi xoá worktree đó. Lỗi kỹ thuật trước khi in số thì chạy lại đúng một lần với cờ `--dung_lai`. Các script chọn tham số của chương 12–15 (và `results/l2/_l2.py`) chỉ nhận `--tap phat_trien`.

Khi gắn tag, ghim image đã khoá: `docker tag <image_id> svd-citation:khoa`, với `<image_id>` là `moi_truong.image_id` trong `configs/khoa.json`, rồi lưu bản dự phòng `docker save svd-citation:khoa -o ../SVD_Citation_image_khoa.tar` (ngoài repo) và ghi SHA-256 của file. Giữ nhãn `svd-citation:khoa` để tái lập được môi trường đã chấm. Mất nhãn thì kiểm SHA-256, `docker load -i ../SVD_Citation_image_khoa.tar` rồi `docker tag <image_id> svd-citation:khoa`; ID phải trùng `moi_truong.image_id`. Không build lại image.

Lượt chấm dùng bản script vỏ lấy từ tag, từ thư mục repo chính: `git show khoa-cau-hinh:results/kiem_thu/_chay_cham_khoa.sh > ../_chay_cham_khoa_tag.sh` (trong Git Bash) rồi `sh ../_chay_cham_khoa_tag.sh "<ghi chú máy>" <chế độ tập kiểm thử>`. Script dừng nếu có container đang chạy (`docker ps -q` không rỗng). "Đã in số" là có file `cham_khoa_<tập kiểm thử>*` hoặc log có dòng `SO_CHI_SO`; khi đó không chạy lại. Tập kiểm thử hiện ở trạng thái này, nên script vỏ từ chối chấm lần nữa.

## Chạy demo

Demo nhận một câu tiếng Anh và hiện kết quả của BM25, LSA, BM25 + LSA, BM25 + CA cạnh nhau, với tham số đã khoá trong `configs/khoa.json`. Kho là tập mở rộng (11.677 bài).

**Cần có:** Docker đang chạy; image `svd-citation:cpu` (tạo bằng `docker compose build lab` nếu chưa có); thư mục `../tom_tat` và `../du_lieu_nho` (xem [Dữ liệu](#dữ-liệu)); khoảng 350 MB đĩa cho dữ liệu tính sẵn; cổng 8501 còn trống.

**Bước 1, chỉ làm một lần:** tính sẵn ma trận và SVD, khoảng 12–14 phút. Dữ liệu ghi vào `../tom_tat/demo/v2/mo_rong/`, ngoài repo. Cuối bước này script tự kiểm: top 10 trên 1.000 truy vấn phát triển phải trùng cấu hình khoá. Không trùng thì script báo `LỖI`, và demo coi như chưa có dữ liệu. Log đo ghi cạnh dữ liệu (`log_tinh_san.json`), không đè số liệu trong `results/demo/`; muốn ghi chỗ khác thì thêm `--log <file>`.

**Dừng demo trước khi chạy lại bước 1** hoặc lệnh chuyển dạng dưới đây, vì demo đang mở đọc trực tiếp các file này.

```
docker compose run --rm -e OPENBLAS_NUM_THREADS=4 lab python -m src.demo
```

Máy đã có dữ liệu bản cũ (`../tom_tat/demo/mo_rong/ma_tran.npz`) thì không cần tính lại, chỉ chuyển dạng (dưới một phút):

```
docker compose run --rm lab python -m src.demo --chuyen-doi
```

**Bước 2, mỗi lần mở:**

```
docker compose --profile demo up demo
```

Mở http://localhost:8501. Trang hiện vòng chờ cho tới khi nạp xong. Khi bộ đệm ấm, 5 lần đo trên một máy cho 8,1–8,9 giây kể từ lúc gõ lệnh; lần đầu sau khi bật máy chưa đo với bản này và có thể vượt 10 giây.

Demo không cần Internet, trừ các đường dẫn DOI mở trang của nhà xuất bản. Điều này đã thử với container không có đường ra Internet và trình duyệt chặn mọi tên miền ngoài; chưa thử rút mạng của máy.

**Dừng:** nhấn `Ctrl+C` ở cửa sổ đang chạy, hoặc `docker compose --profile demo stop demo` ở cửa sổ khác.

**Ba truy vấn trình diễn** (có nút bấm sẵn dưới ô tìm). Ba câu này được chọn sau khi xem kết quả, để minh hoạ, không phải bằng chứng thống kê; căn cứ và các câu đã bỏ ở [`report/20_demo_phan2.md`](report/20_demo_phan2.md):

| Tình huống | Truy vấn |
|---|---|
| LSA giúp ích | `heart attack treatment` |
| BM25 tốt hơn | `superconductivity in copper oxides` |
| LSA sai | `malaria vaccine` |

**Lỗi thường gặp**

| Hiện tượng | Cách xử lý |
|---|---|
| Trang báo "Chưa có dữ liệu tính sẵn" | Chạy bước 1, rồi tải lại trang. Nếu lần chạy bước 1 trước đó báo `LỖI` thì dừng demo trước khi chạy lại |
| Trang báo "không đọc được dữ liệu tính sẵn" | Có file hỏng hoặc ghi dở; dừng demo, chạy lại bước 1 |
| Trang báo cấu hình trong `meta.json` khác cấu hình khoá | Dữ liệu tính sẵn cũ hơn `configs/khoa.json`; chạy lại bước 1 |
| `ports are not available` hoặc `port is already allocated` | Cổng 8501 đang bận; dừng chương trình dùng cổng đó (có thể là một demo đang mở) |
| Bước 1 dừng vì "SHA-256 khác khoa.json" | Tóm tắt hoặc `docs.json` khác bản đã khoá; dùng đúng bản dữ liệu của `configs/khoa.json` |
| Trang báo không từ nào có trong từ vựng | Truy vấn phải bằng tiếng Anh và có ít nhất một từ xuất hiện trong kho |
| `failed to connect to the docker API` hoặc `Cannot connect to the Docker daemon` | Mở Docker Desktop rồi chạy lại |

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
| [`report/12_danh_gia.md`](report/12_danh_gia.md) | Chỉ số đánh giá, kiểm định, T1 và T2 | `results/danh_gia/` |
| [`report/13_lsa_l1.md`](report/13_lsa_l1.md) | LSA (L1), folding-in | `results/l1/` |
| [`report/14_ket_hop_h1_h2_e1.md`](report/14_ket_hop_h1_h2_e1.md) | Kết hợp H1, H2, H3; E1, P1 | `results/ket_hop/` |
| [`report/15_phan_tich_tuong_ung_ca.md`](report/15_phan_tich_tuong_ung_ca.md) | Phân tích tương ứng CA1, CA2; T3 | `results/ca/` |
| [`report/16_khoa_cau_hinh.md`](report/16_khoa_cau_hinh.md) | Tái lập, L2, khoá cấu hình và script chấm ngày 20 | `results/khoa/`, `results/l2/`, `results/kiem_thu/`, `configs/khoa.json` |
| [`report/17_cham_tay_n4_huong1_2.md`](report/17_cham_tay_n4_huong1_2.md) | Chuẩn bị chấm tay lần 1; N4 hướng 1 (lưu trữ) và hướng 2 (thuật toán SVD) | `results/cham_tay/`, `results/n4/` |
| [`report/18_toi_uu_huong3_4_n10_n5.md`](report/18_toi_uu_huong3_4_n10_n5.md) | Tối ưu N4 hướng 3–4, N10, cấu hình gộp N5 | `results/n4/`, `results/n10/`, `results/n5/` |
| [`report/19_demo_phan1.md`](report/19_demo_phan1.md) | Demo, phần 1: dữ liệu tính sẵn, ứng dụng, kiểm tra | `results/demo/` |
| [`report/20_demo_phan2.md`](report/20_demo_phan2.md) | Demo, phần 2: thời gian mở, giải thích kết quả, truy vấn trình diễn, chạy không mạng | `results/demo/` |
| [`report/21_toi_uu_huong5_7.md`](report/21_toi_uu_huong5_7.md) | Tối ưu N4 hướng 5 (nhớ đệm stemming, feature hashing) và số luồng BLAS | `results/n4/` |
| [`report/22_ket_qua_kiem_thu.md`](report/22_ket_qua_kiem_thu.md) | **Kết quả chính thức trên tập kiểm thử**: hai bảng kết quả, kiểm định, kết luận từng giả thuyết, so với truy vấn phát triển | `results/kiem_thu/` |
| [`report/23_phan_tich_va_tra_loi_cau_hoi.md`](report/23_phan_tich_va_tra_loi_cau_hoi.md) | Phân tích lỗi, chiều ẩn, trả lời RQ1–RQ4, LSA và các cải tiến | `results/phan_tich/` |
| [`report/24_tach_thanh_phan_ca.md`](report/24_tach_thanh_phan_ca.md) | Khảo sát thêm: phần nào của CA1 có công, LSA với *k* tới 4.000 | `results/ca_tach/` |
| [`results/xac_nhan/KET_QUA.md`](results/xac_nhan/KET_QUA.md) | LSA trên tf×idf²: vì sao, kiểm trên 892 truy vấn mới, nhãn trích dẫn, chọn ma trận không cần nhãn | `results/xac_nhan/` |
| [`results/kho_ba/KET_QUA.md`](results/kho_ba/KET_QUA.md) | Lặp lại trên kho thứ ba, 590 tạp chí không trùng hai tập đầu | `results/kho_ba/` |
| [`results/kho_tu/KET_QUA.md`](results/kho_tu/KET_QUA.md) | Trọng số α = 0,7 của BM25 + L3 trên kho thứ tư, 1.343 tạp chí khác | `results/kho_tu/` |
| [`report/tong_hop/bao_cao.pdf`](report/tong_hop/bao_cao.pdf) | **Báo cáo cuối**, rút gọn từ các chương 01–23 | `report/tong_hop/` |
