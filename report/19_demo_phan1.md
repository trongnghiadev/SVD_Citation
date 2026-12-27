# Demo tìm kiếm, phần 1: dữ liệu tính sẵn, ứng dụng và kiểm tra

Chương này ứng với checklist ngày 18 và mô tả bản demo của ngày đó. Ngày 19 đổi cách lưu dữ liệu tính sẵn (mỗi mảng một file `.npy` thay cho `ma_tran.npz`), cách nạp và thêm phần giải thích; các thay đổi này ở `report/20_demo_phan2.md`. Demo cho người dùng nhập một câu truy vấn và xem kết quả của bốn phương pháp đặt cạnh nhau: BM25 (T2), LSA (L1), BM25 + LSA (H2) và BM25 + CA (CA2). Tham số là cấu hình đã khoá trong `configs/khoa.json`. Demo không chạy gì trên tập kiểm thử và không chọn lại tham số nào.

Mã: `src/demo.py` (tính sẵn, lưu, nạp, truy hồi, lọc trùng), `app/app.py` (giao diện Streamlit), `.streamlit/config.toml` (tắt gửi thống kê sử dụng và việc tra IP ngoài), kiểm tra `tests/test_demo.py`. Script đo: `results/demo/_do_demo.py`, `results/demo/_do_mo_demo.sh`. Số liệu: `results/demo/tinh_san.json`, `results/demo/do_demo.json` (gộp cả `mo_demo.jsonl`, `mo_demo_trinh_duyet.jsonl`), log `results/demo/_tinh_san.log` và `results/demo/_may.log`.

## 1. Thiết kế

### 1.1. Chọn kho

Đề cương không quy định demo dùng tập nào. Demo dùng **tập mở rộng** (11.677 bài, 20.623 từ sau tiền xử lý), cùng lý do với chấm tay (`khoa.json → cham_tay.ly_do_kho`): truy vấn tự do có thể thuộc bất kỳ lĩnh vực nào, mà tập mở rộng có nhiều tạp chí hơn và số bài gấp đôi tập chính, nên ít gặp câu không có bài phù hợp. Kho được dựng đúng như khi chấm: bài của tập trừ mọi truy vấn phát triển và kiểm thử (danh sách DOI của truy vấn chỉ dùng để loại bài khỏi kho), tiêu đề kèm tóm tắt, ngưỡng df 0,5. Script nhận `--kho chinh` nếu cần dùng tập chính.

Cấu hình khoá của tập mở rộng:

| Phương pháp | Tham số |
|---|---|
| T2, BM25 | $k_1$ = 0,9; *b* = 0,75 |
| L1, LSA | *k* = 800 |
| H2, BM25 + LSA | *k* = 100; α = 0,5 |
| CA2, BM25 + CA | *k* = 300; α = 0,5 |

### 1.2. Hai pha: tính sẵn và nạp

**Tính sẵn** (`python -m src.demo`, chạy một lần): tiền xử lý kho, rồi chạy hai SVD S2 đúng tham số khoá (seed 0, tol $10^{-8}$, $k_{\max}$ = 800, ước lượng phần dư mỗi 50 bước, tối đa $\min(m,n,4k_{\max})$ bước). SVD thứ nhất trên ma trận tf×idf cho LSA; SVD thứ hai trên ma trận CA $S$ cho CA. Kết quả ghi ra `/data/tom_tat/demo/mo_rong/`, ngoài repo:

- `ma_tran.npz` (282 MiB): ma trận tần số $X$ (CSR), từ vựng, $U_k,\Sigma_k,V_k$ của LSA ở *k* = 800, $U_k,\Sigma_k,V_k$ cùng $r^{-1/2}$, $c^{-1/2}$ của CA ở *k* = 300 (phần cắt bỏ không được lưu), và hoán vị phá hoà;
- `tai_lieu.json` (5,5 MiB): DOI, tiêu đề, tạp chí, năm và trích đoạn tóm tắt tối đa 40 từ;
- `meta.json`: cấu hình, thông tin SVD, SHA-256 của hai file trên.

**Nạp** (lúc mở demo): đọc các file trên, đối chiếu cấu hình ghi trong `meta.json` với `configs/khoa.json` (khác thì báo lỗi và chỉ lệnh tạo lại), dựng lại tf×idf và BM25 từ $X$ bằng các hàm của `src/weighting.py`, dựng lại `LSA` và `CA` từ các mảng đã lưu. Không tính SVD. Truy vấn đi qua bước 1–5 của tiền xử lý rồi giữ từ thuộc từ vựng của kho, như tiêu đề của truy vấn tự động. Điểm của bốn phương pháp tính bằng cùng công thức với mã chấm: cosine trong không gian LSA hoặc CA; H2 và CA2 chuẩn hoá min-max theo hàng rồi lấy $\alpha\tilde s_{\text{ẩn}}+(1-\alpha)\tilde s_{BM25}$. Top 10 chọn bằng `top_k` (`argpartition`, phá hoà theo hoán vị cố định).

Demo **không dùng các tối ưu xấp xỉ** của ngày 16–17 (S3, S6, nén int8, float32). Lý do: chi phí SVD chỉ phải trả một lần, lúc tính sẵn; giữ float64 và S2 làm thứ hạng của demo trùng đúng cấu hình khoá. Cái giá là phải đọc 282 MiB khi mở, và mục tiêu mở dưới 10 giây chưa đạt (mục 3). Demo vẫn dùng các tối ưu chính xác đã có sẵn trong mã chấm: tính một lần ở $k_{\max}$ rồi cắt, chấm theo lô và `argpartition`.

### 1.3. Lọc trùng theo DOI và xử lý lỗi

Mỗi cột lấy 50 ứng viên đầu theo `top_k` trên toàn kho (như mã chấm), bỏ bài có DOI (đã chuẩn hoá: bỏ tiền tố `https://doi.org/`, `doi:`, chuyển chữ thường) đã xuất hiện, rồi giữ 10 bài. Phễu lọc của mục 3.2 đã khử trùng theo DOI và theo tiêu đề, nên trên kho hiện tại số DOI trùng sau chuẩn hoá bằng 0 và bước lọc không đổi thứ hạng. Bước này để chặn lỗi khi dữ liệu thay đổi.

**Cột BM25 chỉ hiện bài có điểm dương.** Điểm BM25 của một bài bằng 0 khi bài không chứa từ nào của truy vấn. Với truy vấn chỉ có từ hiếm, số bài có điểm dương ít hơn 10, và `top_k` lấp các hạng còn lại bằng bài điểm 0 theo hoán vị phá hoà, tức là bài ngẫu nhiên. Ví dụ, "zebra giraffe savannah" chỉ còn một từ thuộc từ vựng, và chỉ 4 bài chứa từ đó. Vì vậy, **chỉ ở lớp hiển thị** (hàm `tim`), cột BM25 bỏ ứng viên có điểm ≤ 0 trước khi lọc trùng DOI, rồi ghi chú "Chỉ có *n* bài chứa từ của truy vấn". Mã chấm không đổi: phần đối chiếu ở mục 2 dùng `top_k` trên toàn kho, tính cả bài điểm 0, như khi chấm. Cột H2 và CA2 giữ nguyên, vì điểm kết hợp có thêm phần LSA hoặc CA nên thứ tự các bài vẫn có nghĩa.

Các trường hợp truy vấn không dùng được đều được báo bằng lời, không ném lỗi:

- ô trống: nhắc nhập truy vấn;
- không còn từ nào sau tiền xử lý (chỉ có số, từ ngắn hoặc stop word): báo rõ lý do;
- còn từ nhưng không từ nào thuộc từ vựng của kho: báo và liệt kê các từ sau tiền xử lý;
- truy vấn có từ nhưng một phương pháp cho vector truy vấn bằng 0 sau khi chiếu: cột của phương pháp đó báo "không tìm được", các cột khác vẫn hiện kết quả;
- chưa có dữ liệu tính sẵn: báo lỗi và chỉ lệnh tạo dữ liệu.

### 1.4. Bản quyền tóm tắt

Tóm tắt có thể còn thuộc bản quyền của nhà xuất bản (đề cương mục 3.6, phần chia sẻ dữ liệu), nên demo chỉ hiện tiêu đề, tạp chí, năm, đường dẫn DOI và **trích đoạn tối đa 40 từ** của tóm tắt, đặt trong phần thu gọn. Toàn bộ dữ liệu có văn bản nằm dưới `/data/tom_tat/demo/`, không vào repo. Trong repo chỉ có mã và log đo, không có tiêu đề hay tóm tắt. Tên tạp chí chỉ hiện để người xem đối chiếu, không là đặc trưng của phương pháp nào.

## 2. Kiểm tra demo trùng cấu hình khoá

**Trên 1.000 truy vấn phát triển của tập mở rộng** (`tinh_san.json → doi_chieu_phat_trien`):

- Tách từ bằng hàm của demo cho kết quả giống `TienXuLy.bien_doi_truy_van` ở cả 1.000 truy vấn.
- Top 10 của mô hình nạp từ đĩa trùng top 10 của mô hình trong bộ nhớ (đối tượng `TfIdf`, `BM25`, `LSA`, `CA` như lúc chấm) ở mọi truy vấn: 0 truy vấn lệch cho cả T2, L1, H2 và CA2.
- Trung bình chỉ số của demo trùng số đã commit ở `results/ket_hop/quet_phat_trien.json` và `results/ca/ca_phat_trien.json`:

| Phương pháp | P@10 | R@100 | nDCG@10 |
|---|---|---|---|
| T2 | 0,1171 | 0,1116 | 0,1296 |
| L1 | 0,1097 | 0,1279 | 0,1176 |
| H2 | 0,1249 | 0,1382 | 0,1372 |
| CA2 | 0,1396 | 0,1662 | 0,1493 |

SVD của LSA dừng sau 2.150 bước, phần dư tương đối lớn nhất $1{,}42\times10^{-10}$, đúng như lần chạy chuẩn bị chấm tay (`results/cham_tay/chuan_bi_lan1.json`). SVD của CA dừng sau 2.700 bước, phần dư $2{,}2\times10^{-12}$.

**Trên sáu câu chấm tay** (`do_demo.json → top10_cham_tay`): top 10 của T2, L1 và H2 trong demo trùng cả thứ tự với top 10 đã dùng để lập file chấm tay lần 1 ở cả sáu câu (18/18 danh sách). File đó không có CA2.

## 3. Thời gian

Máy: laptop Intel Core i5-10300H, Docker Desktop trên WSL2, giới hạn bộ nhớ container 6 GiB, không container nào khác chạy (`results/demo/_may.log`).

| Bước | Thời gian |
|---|---|
| Tính sẵn (một lần; OpenBLAS 4 luồng) | 832,5 s, gồm tiền xử lý 16,5 s, SVD LSA 328,2 s, SVD CA 479,7 s |
| Nạp dữ liệu trong một tiến trình (`nap_du_lieu`, không kiểm SHA, lần 2 và 3) | 2,4 và 2,8 s |
| Nạp dữ liệu có kiểm SHA-256 (lần đầu trong tiến trình) | 3,9 s |
| Trả lời một truy vấn (trung vị 5 lần, tám câu có kết quả) | 21–70 ms |

**Thời gian mở demo** đo 3 lần bằng `results/demo/_do_mo_demo.sh` (`do_demo.json → mo_demo_compose`). Mỗi lần dừng và xoá container demo, chạy `docker compose --profile demo up -d demo`, rồi đo thời gian tới khi `/_stcore/health` trả lời. Sau đó mở trang trong trình duyệt; một đoạn mã chạy trong trang kiểm mỗi 50 ms và đọc `performance.now()` lúc dòng "Nạp dữ liệu" hiện ra. Các số này nằm trong `mo_demo_trinh_duyet.jsonl` và được ghép với lần chạy compose theo số `lan`; ba dòng hiện có không ghi thời điểm. Từ lần đo sau, các dòng được ghi bằng `_do_mo_demo.sh trang <lần> <ms>`, có kèm trường `thoi_diem`. Thời gian nạp lấy từ dòng `DEMO_NAP_S` mà app ghi vào log. **Bộ đệm hệ điều hành ấm**, vì dữ liệu vừa được đọc ở lần trước. Lần mở gần nguội và cách mở mới được đo ở ngày 19 (`report/20_demo_phan2.md`, mục 1).

**Đính chính (27/12/2026).** Trường `cach_do` trong `do_demo.json` và dòng 4 của `_may.log`, đều ghi ngày 19/12/2026, nói thời gian mở trang được "bấm giờ tay". Mô tả đó sai: mọi thời gian mở trang của ngày 18, kể cả lần 4,9 s trong `_may.log`, đều đọc từ `performance.now()` trong trang. Các con số không đổi. Hai file được giữ nguyên nội dung của ngày 18; `_may.log` có thêm một dòng đính chính ở cuối. Số đo của ngày 19 nằm ở file riêng `do_demo_ngay19.json`.

| Lần | Tới health | Mở trang tới khi có dữ liệu | Trong đó nạp dữ liệu (đọc npz) | Tổng |
|---|---|---|---|---|
| 1 | 4,3 s | 11,1 s | 6,6 s (6,0 s) | 15,4 s |
| 2 | 3,0 s | 8,7 s | 3,9 s (3,6 s) | 11,7 s |
| 3 | 3,6 s | 8,6 s | 4,2 s (3,8 s) | 12,2 s |

**Ở bản ngày 18, mục tiêu dưới 10 giây chưa đạt**: tổng là 11,7–15,4 s. Bản ngày 19 đã rút ngắn (`report/20_demo_phan2.md`, mục 1). Một lần đo trước đó (cũng bằng `performance.now()`, nhưng không có log thời gian nạp) cho 7,7 s; con số này không dùng. Thời gian mở trang gồm ba phần. Phần thứ nhất là import NumPy, SciPy, scikit-learn và NLTK ở phiên đầu tiên, khoảng 2,5 s (một lần đo, `do_demo.json → thoi_gian_import_src_demo_s`). Phần thứ hai là đọc 282 MiB qua thư mục gắn từ Windows, 3,6–6,0 s và dao động nhiều giữa các lần. Phần còn lại là vẽ trang. Hướng rút ngắn ghi ở mục 4. Demo không kiểm SHA-256 khi mở; việc kiểm này nằm trong bước tính sẵn và trong `_do_demo.py`. Thời gian tính sẵn lâu hơn lần chuẩn bị chấm tay (SVD LSA 328 s so với 245 s) vì máy chạy ở trạng thái khác. Con số này chỉ mô tả chi phí chuẩn bị, không dùng để so sánh phương pháp.

## 4. Hạn chế

- Dữ liệu tính sẵn phải tạo lại (khoảng 14 phút) khi đổi kho hoặc đổi mã tiền xử lý. `meta.json` có số phiên bản dữ liệu; khác phiên bản thì demo báo lỗi và chỉ lệnh tạo lại.
- Mục tiêu mở dưới 10 giây chưa đạt ở bản này (mục 3). Có ba hướng rút ngắn; ngày 19 đã làm hướng (c) cùng một số thay đổi không đổi kết quả (`report/20_demo_phan2.md`). (a) Lưu $U$, $V$ ở float32 để giảm khoảng một nửa lượng đọc; ngày 16 đo float32 không đổi top 100, nhưng phải kiểm lại top 10 so với cấu hình khoá. (b) Đặt dữ liệu demo trong ổ của WSL hoặc trong volume Docker thay vì thư mục gắn từ Windows; việc này cần sửa `compose.yaml`, mà file này đã khoá. (c) Nạp sẵn dữ liệu khi server khởi động thay vì ở phiên đầu tiên.
- Streamlit không còn tra IP ngoài: `.streamlit/config.toml` đặt `browser.serverAddress = "localhost"`. Log của cả 3 lần mở không có dòng "External URL". Việc chạy khi không có mạng được kiểm ở ngày 19 (`report/20_demo_phan2.md`, mục 4).
- Service `demo` trong `compose.yaml` thừa hưởng khối chung `x-chung`. Vì vậy nó nhận biến `OPENALEX_KEY` và ghi được vào `/lab`, `/data/tom_tat`, `/data/day_du`, dù demo chỉ cần đọc. `compose.yaml` thuộc danh sách file khoá (`khoa.json → ma_nguon.blob_git`) nên chưa sửa. Đề xuất: sau ngày 20 (sau khi chạy tập kiểm thử), tách service demo riêng, gắn mọi thư mục ở chế độ chỉ đọc và không truyền khoá API.
- Giải thích kết quả (từ sau tiền xử lý, từ trùng giữa truy vấn và từng bài) và ba truy vấn trình diễn được thêm ở ngày 19 (`report/20_demo_phan2.md`, mục 2–3).
