# Khoá cấu hình trước khi chạy tập kiểm thử

Chương này ghi lại bước khoá cấu hình (đề cương mục 3.5, 4.6, 5.3; checklist ngày 15). Bước này gồm ba việc. Thứ nhất, chạy lại toàn bộ chuỗi tính toán của các chương 12–15 trong một container mới để kiểm tra rằng các số dùng để chọn tham số tái lập được giống hệt. Thứ hai, rút cấu hình chọn của từng phương pháp theo đúng các quy tắc đã ghi trước khi xem tập kiểm thử. Thứ ba, ghi mọi thứ cần cho lần chạy tập kiểm thử vào `configs/khoa.json` và viết kiểm tra tự động để cấu hình này không bị lệch về sau.

Mã: `results/khoa/_tai_lap.py` (tái lập và so sánh), `results/khoa/_chay_tai_lap.sh` (chạy trên máy chủ, ghi `git status` và `docker ps` trước và sau vào `results/khoa/_may.log`), `results/khoa/_tao_khoa.py` (sinh `configs/khoa.json` và `results/khoa/kiem_chon.json`), `tests/test_khoa.py`. Phần thêm trước khi gắn tag: `results/l2/_l2.py` (L2), `results/khoa/_e1_l1_day_du.py` (kiểm *k* của L1 trong E1 bằng số đầy đủ), `results/kiem_thu/_cham_khoa.py` và `_chay_cham_khoa.sh` (chấm cấu hình khoá). Số liệu: `results/khoa/tai_lap.json`, `results/khoa/kiem_chon.json`, `results/khoa/e1_l1_day_du.json`, `results/l2/l2_phat_trien.json`, `results/kiem_thu/doi_chieu_phat_trien.json`; log của từng script chạy lại nằm ở `results/khoa/_tai_lap_*.log`.

**Mọi số trong chương này đo trên truy vấn phát triển.** Không có bước nào đọc truy vấn hay nhãn của tập kiểm thử. p-value trong chương chưa hiệu chỉnh Holm, trừ phần kiểm mã ở mục 5.1.

**Tóm tắt.**

- Chạy lại từ đầu trong một container mới (mã của commit `1341c3c`, đối chiếu mã blob git từng file; dữ liệu `/data` chỉ đọc; 4 luồng BLAS): 13 lượt chạy của 12 script, 5.777 s. **Cả 37 file kết quả đã commit của bốn thư mục `results/danh_gia`, `results/l1`, `results/ket_hop`, `results/ca` được tạo lại giống hệt**: 14 csv trùng từng byte; 17 json trùng ở mọi lá (12.968 lá, lệch 0), chỉ khác ở các trường thời gian và thông tin máy; 6 hình png cũng trùng từng byte. Mọi cấu hình chọn tái lập đúng.
- Áp lại từng quy tắc chọn trên lưới đã làm tròn 4 chữ số cho đúng cấu hình mà script đã chọn trên trung bình đầy đủ, ở mọi phương pháp và cả hai tập.
- Cấu hình khoá (tập chính / tập mở rộng): BM25 $(k_1,b)=(1{,}5;\,0{,}5)$ / $(0{,}9;\,0{,}75)$; L1 *k* = 100 / 800; H1 và H2 $(k,\alpha)=(100;\,0{,}5)$ ở cả hai tập; H3 *k* = 100 / 300; CA1 *k* = 100 / 300; CA2 $(100;\,0{,}5)$ / $(300;\,0{,}5)$; T3 *a* = 0,7 ở cả hai tập; giữ stemming.
- 20 vị trí chọn nằm ở biên lưới (19 vị trí của các phương pháp đã chạy trước ngày 15, thêm L2 *k* = 800 ở tập mở rộng). Quan trọng nhất là $\alpha=0{,}5$ của H1, H2, CA2 ở cả hai tập: đây là điểm chặn của lưới $\alpha\le0{,}5$, không phải điểm tối ưu (đề cương mục 4.6). Ba lựa chọn có khoảng cách tới cấu hình đứng sau dưới $2\times10^{-4}$: $(k_1,b)$ của BM25 và *k* của L1 ở tập chính, và *k* của L1 trong E1 (tiêu đề kèm tóm tắt) ở tập chính.
- Hai câu hỏi trước khi gắn tag đã được quyết (mục 6). Holm hiệu chỉnh riêng trong từng tập: $m=4$ cho 4 cặp chính, $m=2$ cho 2 cặp bổ trợ. L2 (LSA trên ma trận BM25 chuẩn hoá cột) đã chạy trên truy vấn phát triển và được khoá ở *k* = 200 (tập chính) và *k* = 800 (tập mở rộng). L2 thấp hơn L1 ở mọi *k* (mục 3.7).
- Script chấm ngày 20 (`results/kiem_thu/_cham_khoa.py`) chỉ đọc cấu hình khoá. Script kiểm SHA của truy vấn và dữ liệu, blob mã, môi trường và tag trước khi chấm. Chạy thử trên truy vấn phát triển cho đúng mọi số đã commit: ở mỗi tập trùng 23 trung bình, 16 so sánh (chênh, CI, p) và 18 cột chỉ số theo truy vấn (mục 5.1).

## 1. Tái lập trong một container mới

**Cách làm.** `_chay_tai_lap.sh` chạy trên máy chủ: kiểm `git status` của `src/`, `configs/` và bốn thư mục kết quả (phải sạch, tức trùng commit `1341c3c`), ghi `git ls-tree` của commit ra một file tạm, ghi `docker version` và `docker ps` vào `results/khoa/_may.log`, rồi mở **một** container mới (`docker compose run --rm`, 4 luồng BLAS). Trong container, `_tai_lap.py` chép `src/`, `configs/` và các script `_*.py` của bốn thư mục kết quả sang một thư mục trống `/tmp/tai_lap`. Mỗi file được kiểm bằng mã băm blob của git: 30/30 file trùng nguyên byte với commit. Thư mục làm việc không chứa file kết quả cũ nào, nên mọi json, csv, png đều phải được sinh mới. Các script sau đó được chạy lại theo thứ tự phụ thuộc, mỗi script một tiến trình con, từ `docs.json` và tóm tắt đã làm sạch trong `/data` (chỉ đọc): tiền xử lý, dựng ma trận, SVD, chấm, chọn tham số, kiểm định. Chỉ dùng truy vấn phát triển (và truy vấn phát triển cũ của phần kiểm tra mã).

| Nhóm | Script | Thời gian (s) | Mã thoát |
|---|---|---:|---:|
| Chọn cấu hình | `danh_gia/_danh_gia_t1_t2.py` (T1, T2 mặc định, ngày 11) | 26 | 0 |
| Chọn cấu hình | `l1/_l1.py` (L1 theo *k*, hai ngưỡng df, ngày 12) | 1.045 | 0 |
| Chọn cấu hình | `l1/_khao_sat_k50.py` | 832 | 0 |
| Chọn cấu hình | `ket_hop/_ket_hop.py` (kiểm tra mã, quét BM25, H1, H2, H3, E1, P1; ngày 13) | 1.922 | 0 |
| Chọn cấu hình | `ket_hop/_khao_sat_alpha.py` | 434 | 0 |
| Chọn cấu hình | `ca/_ca.py` (kiểm tra mã, CA1, CA2, T3; ngày 14) | 1.194 | 0 |
| Chẩn đoán | `_nhan_tap_chi_trung_ten.py`, `_nhay_pha_hoa.py`, `_chan_doan_tien_xu_ly.py`, `_bo_sung.py` (hai lượt), `_chan_doan_thanh_phan.py`, `_deerwester.py` | 323 | 0 |

Tổng 5.777 s (khoảng 1,6 giờ) trên laptop i5-10300H, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, OpenBLAS 0.3.34 với 4 luồng, Docker 29.9.3 trên WSL2. `docker ps` rỗng trước khi chạy. Trong lúc chạy có thêm một container ngắn (vài giây, 1 luồng) để thử `_tao_khoa.py`; việc này chỉ có thể ảnh hưởng đến thời gian, không ảnh hưởng số.

**So sánh.** Mỗi file kết quả đã commit được so với bản vừa tạo: csv so từng byte; json đọc thành cây và so từng lá bằng phép bằng (số đã làm tròn khi ghi, cho phép lệch 0), bỏ qua các trường đo thời gian (`thoi_gian*`, `ms_moi_buoc`) và thông tin máy (`may`); hình png chỉ ghi có trùng byte hay không.

| Thư mục | json giống hệt (số lá) | csv trùng byte | png trùng byte |
|---|---|---:|---:|
| `results/danh_gia` | 4/4 (2.367) | 4/4 | — |
| `results/l1` | 6/6 (3.648) | 4/4 | 2/2 |
| `results/ket_hop` | 5/5 (4.806) | 4/4 | 2/2 |
| `results/ca` | 2/2 (2.147) | 2/2 | 2/2 |

Không có file nào khác, không có file nào thiếu, và không có file mới ngoài các file đã commit. Các json không trùng byte (12 file) chỉ khác ở trường thời gian và thông tin máy. Vì các csv theo truy vấn trùng từng byte, mọi chỉ số của từng truy vấn (6 chữ số có nghĩa), mọi khoảng tin cậy bootstrap và mọi p hoán vị đều tái lập được. Cấu hình chọn rút từ các json tạo lại (`tai_lap.json`, trường `cau_hinh_chon_tai_lap`) trùng bảng ở mục 3; đối chiếu nội bộ của `_ca.py` với kết quả ngày 13 (`doi_chieu_ngay_13.khop`) là đúng ở cả hai tập.

Kết luận: chuỗi tính toán từ dữ liệu đến cấu hình chọn là tất định với cùng mã, cùng image Docker và cùng số luồng BLAS. Phép thử này chưa kiểm sự ổn định khi đổi số luồng hay phiên bản thư viện.

## 2. Quy tắc chọn

Các quy tắc dưới đây đã được ghi ở đề cương mục 4.6 (kể cả "Quy ước bổ sung 18/12/2026"), 4.8, 5.1 và 5.3 trước khi khoá; chương này chỉ áp dụng, không đổi quy tắc nào.

| Tham số | Quy tắc | Tham chiếu |
|---|---|---|
| $(k_1,b)$ của BM25 (T2) | nDCG@10 cao nhất của riêng BM25 trên lưới $k_1\in\{0{,}6;0{,}9;1{,}2;1{,}5;2{,}0\}$, $b\in\{0{,}25;0{,}5;0{,}75;1\}$ | Mục 4.6 bước 1 |
| $(k,\alpha)$ của H2, CA2 | R@100 cao nhất trong các cấu hình có nDCG@10 $\ge$ nDCG@10(T2) − 0,002; hoà R@100 thì nDCG@10 cao hơn, rồi *k*, $\alpha$ nhỏ hơn | Mục 4.6 bước 2 |
| $(k,\alpha)$ của H1 | Như H2, với T1 làm tham chiếu | Quy ước bổ sung 18/12/2026 |
| *k* của H3 (RRF) | Như bước 2 trên lưới *k*, BM25 làm tham chiếu | Quy ước bổ sung 18/12/2026 |
| *k* của L1 (cho H2b và E1), *k* của CA1 | nDCG@10 cao nhất của riêng phương pháp; hoà thì R@100 cao hơn, rồi *k* nhỏ hơn | Mục 5.1, 5.3 |
| *a* của T3 | nDCG@10 cao nhất của riêng T3; hoà thì R@100 cao hơn, rồi *a* nhỏ hơn | Mục 4.8 |

Lưới: $k\in\{100,200,300,500,800\}$, $\alpha\in\{0;0{,}1;\dots;0{,}5\}$, $a\in\{0{,}1;0{,}2;0{,}3;0{,}5;0{,}7;0{,}9\}$. Mọi phép so sánh dùng trung bình đầy đủ (float64); mỗi tập chọn riêng. Khảo sát phụ *k* = 50 (L1, CA1, CA2) và $\alpha>0{,}5$ (H1, H2) chỉ để mô tả, không tham gia chọn.

Các script của chương 13–15 thực hiện việc chọn ngay khi chạy (`retrieval.chon_cau_hinh` cho bước 2; một hàm `max` trên khoá (nDCG@10, R@100, −*k*) cho các quy tắc chọn theo nDCG@10). Json chỉ ghi trung bình đã làm tròn 4 chữ số. Để kiểm độc lập, `_tao_khoa.py` áp lại từng quy tắc trên các số đã làm tròn trong json và so với lựa chọn của script. Kết quả trùng ở mọi phương pháp và cả hai tập (`results/khoa/kiem_chon.json`, trường `khop_script`). Khi hai cấu hình chỉ cách nhau dưới $2\times10^{-4}$ trên số làm tròn, phép kiểm này không phân xử được; khi đó lựa chọn của script (trên số đầy đủ) là lựa chọn khoá, và trường hợp được ghi rõ ở mục 4.

## 3. Cấu hình chọn và lý do

### 3.1. BM25: $(k_1,b)$

| Tập | Chọn | nDCG@10 | R@100 | Đứng thứ hai | BM25 mặc định (1,2; 0,75) |
|---|---|---:|---:|---|---:|
| Chính | (1,5; 0,5) | 0,1959 | 0,1247 | (0,9; 0,5): 0,1958 | 0,1933 |
| Mở rộng | (0,9; 0,75) | 0,1296 | 0,1116 | (1,2; 0,75): 0,1291 | 0,1291 |

Ở tập chính, $(1{,}5;\,0{,}5)$ hơn $(0{,}9;\,0{,}5)$ chưa tới $2\times10^{-4}$ (0,1959 so với 0,1958 sau làm tròn). Khoảng cách này nhỏ hơn nhiều so với độ bất định thống kê: chênh giữa BM25 đã chọn và BM25 mặc định chỉ là +0,0025 nDCG@10, CI [−0,0015; +0,0064] ở tập chính và +0,0005 [−0,0010; +0,0021] ở tập mở rộng (chương 14, mục 5.1). Vì vậy việc chọn $(k_1,b)$ gần như không ảnh hưởng các kết luận; quy tắc vẫn được áp dụng đúng như đã ghi, không chọn lại theo cảm nhận. Không cấu hình nào nằm ở biên lưới $k_1$ hay *b*. Hai tập chọn hai cặp khác nhau, phù hợp với việc hai kho khác nhau về độ dài tài liệu và số tạp chí.

### 3.2. L1 (*k* cho H2b và E1)

| Tập | *k* = 100 | 200 | 300 | 500 | 800 | Chọn |
|---|---:|---:|---:|---:|---:|---|
| Chính, nDCG@10 | **0,1931** | 0,1910 | 0,1930 | 0,1862 | 0,1875 | *k* = 100 (biên dưới) |
| Mở rộng, nDCG@10 | 0,1010 | 0,1062 | 0,1113 | 0,1145 | **0,1176** | *k* = 800 (biên trên) |

Ở tập chính, *k* = 100 hơn *k* = 300 chỉ $9{,}3\times10^{-5}$ (0,193106 so với 0,193013, trung bình lại từ `results/ket_hop/theo_truy_van_chinh_phat_trien.csv`, sai số làm tròn của file dưới $10^{-6}$). Hai *k* này về thực chất ngang nhau theo nDCG@10, nhưng R@100 khác xa (0,1853 so với 0,1619), nên lựa chọn *k* = 100 không làm L1 yếu đi ở chỉ số độ phủ. Ở tập mở rộng, nDCG@10 tăng đều theo *k* và dừng ở biên trên 800: L1 có thể còn tốt hơn ở *k* lớn hơn, nhưng lưới đã cố định từ đề cương (mục 4.3) và chương 13 đã ghi đây là giới hạn. Cặp H2b (T2 − L1, nDCG@10) trên truy vấn phát triển: tập chính +0,0027 [−0,0229; +0,0278]; tập mở rộng +0,0120 [+0,0043; +0,0193].

### 3.3. H1, H2 (bước 2) và H3

| Tập | Phương pháp | Chọn | nDCG@10 | R@100 | Ngưỡng nDCG@10 | Số cấu hình đạt | Đứng thứ hai theo R@100 |
|---|---|---|---:|---:|---:|---:|---|
| Chính | H2 | (100; 0,5) | 0,2141 | 0,1654 | 0,1939 | 30/30 | (100; 0,4): 0,1581 |
| Chính | H1 | (100; 0,5) | 0,2096 | 0,1699 | 0,1810 | 30/30 | (100; 0,4): 0,1625 |
| Chính | H3 | *k* = 100 | 0,2097 | 0,1689 | 0,1939 | 5/5 | *k* = 200: 0,1586 |
| Mở rộng | H2 | (100; 0,5) | 0,1372 | 0,1382 | 0,1276 | 30/30 | (100; 0,4): 0,1342 |
| Mở rộng | H1 | (100; 0,5) | 0,1307 | 0,1392 | 0,1097 | 30/30 | (100; 0,4): 0,1358 |
| Mở rộng | H3 | *k* = 300 | 0,1277 | 0,1335 | 0,1276 | 3/5 | *k* = 500: 0,1308 |

Ở cả hai tập, R@100 của H1 và H2 tăng đều theo $\alpha$ ở *k* = 100 và đạt cao nhất ở $\alpha=0{,}5$, biên trên của lưới. Mọi cấu hình của lưới đều vượt ngưỡng nDCG@10, nên điều kiện "không thấp hơn BM25 quá 0,002" không loại cấu hình nào; lựa chọn hoàn toàn do R@100 quyết định. Theo quy ước bổ sung 18/12/2026, $\alpha=0{,}5$ là điểm chặn của lưới; khảo sát phụ $\alpha>0{,}5$ (chương 14, mục 5.4) không tham gia chọn. Ở tập mở rộng, H2 tại $(100;\,0{,}4)$ có nDCG@10 cao hơn (0,1382 so với 0,1372), nhưng quy tắc chọn theo R@100 nên giữ $(100;\,0{,}5)$.

H3 ở tập mở rộng chỉ có 3/5 *k* đạt ngưỡng, và *k* = 300 vượt ngưỡng sát (nDCG@10 0,1277 so với ngưỡng 0,1276, dư khoảng $10^{-4}$ trên số làm tròn). Script chọn trên số đầy đủ nên lựa chọn này hợp lệ; nhưng cần ghi rằng nếu ngưỡng chặt thêm một chút thì H3 sẽ chọn *k* khác. H3 chỉ là đối chứng của cách kết hợp, báo riêng, không thuộc các cặp kiểm định chỉ định trước.

### 3.4. CA1 và CA2

| Tập | *k* = 100 | 200 | 300 | 500 | 800 | Chọn CA1 |
|---|---:|---:|---:|---:|---:|---|
| Chính, nDCG@10 | **0,2218** | 0,2166 | 0,2191 | 0,2099 | 0,1962 | *k* = 100 (biên dưới) |
| Mở rộng, nDCG@10 | 0,0929 | 0,1200 | **0,1303** | 0,1255 | 0,1186 | *k* = 300 |

CA1 ở tập chính chọn *k* = 100 với cách biệt 0,0027 so với *k* = 300, ở biên dưới của lưới. Khảo sát phụ *k* = 50 (không tham gia chọn) cho nDCG@10 0,2067, thấp hơn *k* = 100 nhưng không khác có ý nghĩa (chương 15, mục 4.4), nên biên dưới ở đây không che một cực đại rõ ràng bên ngoài lưới. Ở tập mở rộng, *k* = 300 là cực đại trong lưới, cách *k* = 500 0,0048.

CA2 chọn $(100;\,0{,}5)$ ở tập chính và $(300;\,0{,}5)$ ở tập mở rộng; mọi 30 cấu hình đều đạt ngưỡng; R@100 hơn cấu hình đứng sau 0,0074 và 0,0028. $\alpha=0{,}5$ lại là điểm chặn của lưới. Cặp bổ trợ trên truy vấn phát triển: CA1 − L1 (nDCG@10) +0,029 [+0,001; +0,058] (p = 0,059) ở tập chính và +0,013 [+0,001; +0,024] (p = 0,036) ở tập mở rộng; CA2 − T2 (R@100) +0,069 và +0,055, p = 0,0001 ở cả hai (chương 15, mục 4.5).

### 3.5. T3

| Tập | *a* = 0,1 | 0,2 | 0,3 | 0,5 | 0,7 | 0,9 | Chọn |
|---|---:|---:|---:|---:|---:|---:|---|
| Chính, nDCG@10 | 0,1996 | 0,2030 | 0,2062 | 0,2092 | **0,2133** | 0,2038 | *a* = 0,7 |
| Mở rộng, nDCG@10 | 0,1324 | 0,1347 | 0,1383 | 0,1406 | **0,1420** | 0,1312 | *a* = 0,7 |

T3 chọn *a* = 0,7 ở cả hai tập, không ở biên lưới; cách *a* = 0,5 là 0,0041 và 0,0014. nDCG@10 tăng đến *a* = 0,7 rồi giảm ở 0,9, đúng dạng có cực đại bên trong. Đồ thị 20 láng giềng, CG với tol $10^{-6}$, vế phải là điểm BM25 với $(k_1,b)$ đã chọn của tập.

### 3.6. E1 và P1

E1 so chỉ tiêu đề với tiêu đề kèm tóm tắt trên cùng tài liệu (5.446 bài ở tập chính, 11.517 bài ở tập mở rộng) và cùng truy vấn. Theo phương án chính đã chốt ở chương 14 (mục 6), T2 và H2 dùng cấu hình chọn ở tiêu đề kèm tóm tắt cho cả hai chế độ; L1 ở mỗi chế độ dùng *k* chọn riêng theo quy tắc của H2b:

| Tập | L1 chỉ tiêu đề (ngưỡng df 10%) | L1 tiêu đề kèm tóm tắt (ngưỡng df 50%) |
|---|---|---|
| Chính | *k* = 800 (biên trên; nDCG@10 0,1256, cách *k* = 500 0,0092) | *k* = 100 (biên dưới; 0,1946, bằng *k* = 300 sau làm tròn) |
| Mở rộng | *k* = 800 (biên trên; 0,0701, cách *k* = 500 0,0093) | *k* = 800 (biên trên; 0,1176, cách *k* = 500 0,0025) |

Ở tập chính, chế độ tiêu đề kèm tóm tắt, *k* = 100 và *k* = 300 bằng nhau sau làm tròn (0,1946). Để chắc lựa chọn không phụ thuộc làm tròn, `results/khoa/_e1_l1_day_du.py` dựng lại đúng kho E1 và tính L1 ở mọi *k* với trung bình đầy đủ (`results/khoa/e1_l1_day_du.json`, cột nDCG@10 theo truy vấn ở `e1_l1_theo_truy_van_*.csv`): nDCG@10 của *k* = 100 là 0,194577225, của *k* = 300 là 0,194575556, chênh $1{,}7\times10^{-6}$. *k* = 100 cao hơn thật trên số đầy đủ, nên quy tắc chọn *k* = 100 ngay ở bước nDCG@10; nếu hai số có hoà thì R@100 (0,1866 so với 0,1626) cũng cho *k* = 100. Áp lại quy tắc trên số đầy đủ cho đúng *k* đã khoá ở cả bốn ô (hai tập × hai chế độ), và trung bình làm tròn của lần chạy này trùng `e1_phat_trien.json`. Chênh $1{,}7\times10^{-6}$ nhỏ hơn rất nhiều so với sai số thống kê, nên *k* = 100 và *k* = 300 ngang nhau về thực chất; quy tắc đã cố định trước nên lựa chọn không đổi. Cấu hình chọn riêng của H2 và BM25 trong từng chế độ được ghi trong `configs/khoa.json` (trường `cau_hinh_chon_rieng_moi_che_do_mo_ta`) chỉ để mô tả.

P1 (không stemming, cùng ngưỡng df 0,5, cấu hình cố định của tập) so từng phương pháp với bản có stemming ở cùng cấu hình: T1; T2 với $(k_1,b)$ của tập; L1 ở *k* của H2 (`L1_co_dinh`, *k* = 100 ở cả hai tập, không phải *k* chọn riêng của L1) và L1 ở *k* = 100; H2 với $(k,\alpha)$ của tập. Ở tập chính, bỏ stemming làm giảm nDCG@10 của T2 0,0172 [−0,0282; −0,0069] và của H2 0,0189 [−0,0297; −0,0084]; ở tập mở rộng, các chênh lệch không khác 0 (chương 14, mục 7). Kết luận đã ghi ở chương 14 được giữ: **giữ stemming**.

### 3.7. L2: LSA trên ma trận BM25 đã chuẩn hoá

L2 có trong ma trận thực nghiệm (mục 5.1, mức Bổ trợ) và bảng mẫu 5.7 nhưng chưa được chạy trước ngày khoá. Để bảng chính thức có đủ dòng, L2 được chạy trên truy vấn phát triển trước khi gắn tag (`results/l2/_l2.py`, hàm `ma_tran_l2` và `diem_l2` trong `src/retrieval.py`, kiểm tra ở `tests/test_l2.py`). Đề cương chỉ ghi "ma trận BM25 đã chuẩn hoá", nên cách dựng được chốt sao cho L2 khác L1 đúng một điểm là trọng số của ma trận:

- Ma trận: $W$ của BM25 với $(k_1,b)$ **đã chọn của T2** ở từng tập (không chọn lại), mỗi cột chuẩn hoá về độ dài 1, giống cột của $A$ trong L1. Chuẩn hoá cột giữ cho cosine trong không gian LSA không bị chi phối bởi độ dài tài liệu, điều mà BM25 đã xử lý một phần bằng $b$.
- Truy vấn: vector 0/1 của BM25, tức đúng vế truy vấn trong $s=W^Tq$. Truy vấn được chiếu $U_k^Tq$ và so cosine với $\Sigma_kv_j$ như L1. Khi giữ đủ hạng, điểm L2 nhân với $\lVert U^Tq\rVert$ bằng $\tilde W^Tq$, tức BM25 trên tài liệu đã chuẩn hoá độ dài (kiểm tra `test_du_hang_cho_thu_hang_bm25_chuan_hoa`). Quan hệ này song song với việc L1 ở hạng đầy đủ trở thành T1.
- SVD: S2, seed 0, tol $10^{-8}$, một lần ở $k_{\max}=800$ rồi cắt; $k\in\{100,200,300,500,800\}$; chọn *k* theo nDCG@10 của riêng L2, hoà thì R@100 cao hơn, rồi *k* nhỏ hơn (cùng quy tắc với L1 trong H2b).

S2 hội tụ ở cả hai tập (2.000 bước ở tập chính, 2.150 bước ở tập mở rộng; phần dư tương đối lớn nhất $1{,}4\times10^{-9}$ và $8{,}6\times10^{-14}$). Cùng lần chạy tính lại T1, T2 và L1; cả ba trùng số đã commit ở chương 13 (`doi_chieu_ngay_13`). L2 tất định: chạy lần thứ hai trong một container khác cho json trùng ở mọi lá (557 lá, so kiểu chặt, chỉ bỏ qua thông tin máy và thời gian), hai csv theo truy vấn và hình trùng từng byte (`results/l2/tat_dinh.json`).

| Tập | *k* | 100 | 200 | 300 | 500 | 800 | *k* chọn |
|---|---|---|---|---|---|---|---|
| Chính | nDCG@10 của L2 | 0,1725 | **0,1734** | 0,1712 | 0,1668 | 0,1682 | 200 |
| Chính | nDCG@10 của L1 | **0,1931** | 0,1910 | 0,1930 | 0,1862 | 0,1875 | 100 |
| Mở rộng | nDCG@10 của L2 | 0,0896 | 0,0921 | 0,0979 | 0,0994 | **0,1021** | 800 (biên trên) |
| Mở rộng | nDCG@10 của L1 | 0,1010 | 0,1062 | 0,1113 | 0,1145 | **0,1176** | 800 |

L2 thấp hơn L1 ở mọi *k* của cả hai tập. Ở *k* chọn riêng của mỗi phương pháp, L2 − L1 về nDCG@10 là −0,0197 [−0,0337; −0,0066] (p hoán vị 0,0044) ở tập chính và −0,0156 [−0,0228; −0,0086] (p 0,0001) ở tập mở rộng; về R@100 là −0,0312 và −0,0149. L2 cũng thấp hơn T2 về nDCG@10 (−0,0225 và −0,0276). Trên truy vấn phát triển, đổi trọng số đầu vào từ tf×idf sang BM25 không giúp LSA. Kết quả này khác số thăm dò ghi trong đề cương (mục 5.6: L2 − L1 về nDCG@10 là −0,0005 [−0,0021; +0,0012], không khác 0). Lần thăm dò đó đo khi truy vấn còn nằm trong ma trận, chỉ dùng tiêu đề, với tham số BM25 và cách chuẩn hoá khác; một hay nhiều khác biệt này có thể giải thích độ lệch, nhưng chưa có thí nghiệm nào tách riêng từng yếu tố. Các số này chỉ để mô tả: L2 là phương pháp Bổ trợ, không thuộc họ Holm nào, p chưa hiệu chỉnh. Ở tập mở rộng, *k* = 800 của L2 nằm ở biên trên và nDCG@10 vẫn tăng theo *k*, giống L1.

## 4. Điểm chặn biên lưới và lựa chọn sát nhau

`_tao_khoa.py` liệt kê 20 vị trí cấu hình chọn nằm ở biên lưới (`diem_chan_bien_luoi` trong `configs/khoa.json`):

- $\alpha=0{,}5$ (biên trên) của H1, H2, CA2 ở cả hai tập: 6 vị trí. Đây là điểm chặn đã được dự liệu ở quy ước bổ sung 18/12/2026. Báo cáo kết quả kiểm thử phải gọi đây là "cấu hình tốt nhất trong lưới $\alpha\le0{,}5$", không phải $\alpha$ tối ưu.
- *k* = 100 (biên dưới): L1, CA1, H3, H1, H2, CA2 ở tập chính; H1, H2 ở tập mở rộng; L1 trong E1 (tiêu đề kèm tóm tắt) ở tập chính. Khảo sát phụ *k* = 50 của L1, CA1 và CA2 ở tập chính không cho thấy *k* = 50 tốt hơn *k* = 100 có ý nghĩa.
- *k* = 800 (biên trên): L1 và L2 ở tập mở rộng; L1 trong E1 chỉ tiêu đề ở cả hai tập và tiêu đề kèm tóm tắt ở tập mở rộng. nDCG@10 của L1 vẫn tăng ở *k* = 800, nên L1 tại *k* = 800 có thể chưa đạt đỉnh của nó. Điều này nghiêng về phía làm L1 yếu đi trong cặp T2 − L1, và phải được nêu khi diễn giải H2b.

Ba lựa chọn sát nhau (khoảng cách tới cấu hình đứng sau dưới $2\times10^{-4}$ trên số làm tròn): $(k_1,b)$ của BM25 ở tập chính; *k* của L1 ở tập chính ($9{,}3\times10^{-5}$); *k* của L1 trong E1 tiêu đề kèm tóm tắt ở tập chính. Ngoài ra, H3 *k* = 300 ở tập mở rộng vượt ngưỡng nDCG@10 chỉ khoảng $10^{-4}$, và H2 chỉ tiêu đề trong E1 ở tập mở rộng hơn cấu hình đứng sau $10^{-4}$ R@100 (chỉ để mô tả). Với các trường hợp này, lựa chọn là một trong vài cấu hình ngang nhau về thống kê. Quy tắc đã cố định trước nên lựa chọn không bị đổi; sự bất định được nêu trong báo cáo cuối.

## 5. Nội dung của `configs/khoa.json` và kiểm tra

`configs/khoa.json` do `_tao_khoa.py` sinh: hằng số đọc thẳng từ `src/` và các script, cấu hình chọn đọc từ json kết quả, nên không có số nào gõ tay. Các mục chính:

| Mục | Nội dung |
|---|---|
| `file_khoa_sha256` | SHA-256 của `truy_van_chinh_v2.csv` (`2ff40cb65f8dd4a0…`), `truy_van_mo_rong_v2.csv` (`6c04d4470bc5847c…`), `gop_tap_chi.csv` (`c003b157d29aebe2…`), `truy_van_cham_tay.csv` (`834fb4a7535a41b9…`) |
| `tien_xu_ly` | 7 bước; ngưỡng df 50% (tiêu đề kèm tóm tắt) và 10% (chỉ tiêu đề); df ≥ 2; tài liệu ≥ 2 từ; stop word scikit-learn trừ 20 từ giữ lại, cộng NLTK tiếng Đức trừ 10 từ (số từ và SHA-256 của danh sách); Snowball |
| `trong_so` | tf×idf $(1+\ln tf)\ln(n/df)$ chuẩn hoá cột; BM25 với lưới, giá trị mặc định và $(k_1,b)$ theo tập |
| `svd` | S2, seed 0, tol $10^{-8}$, $k_{\max}=800$ rồi cắt, kiểm phần dư mỗi 50 bước, tối đa $\min(m,n,4k_{\max})$ bước; CA dừng khi đồ thị không liên thông hoặc có $\sigma>0{,}999$ |
| `cau_hinh` | Cấu hình của T1, T2, L1, L2, H1, H2, H3, CA1, CA2, T3, E1, P1 cho từng tập; P1 ghi rõ L1 ở *k* của H2 (`L1_co_dinh`) |
| `danh_gia` | nDCG@10, P@10, R@100 (chia $\min(100,R)$); phá hoà seed 0; bootstrap cụm tạp chí và hoán vị đổi dấu theo tạp chí, 10.000 lần, seed 20261228; Holm: mỗi tập một họ, $m=4$ cho 4 cặp chính, $m=2$ cho 2 cặp bổ trợ; các mục báo riêng kèm chỉ số (T3 − T2 và H3 − T2 theo R@100 và nDCG@10; L2 − L1; E1 (H2c); P1; độ nhạy theo *k*); điều kiện H3 (ngưỡng −0,005); mức ý nghĩa 0,05 và quy tắc kết luận (mục 5.1) |
| `nhan` | Cùng tạp chí sau gộp theo `gop_tap_chi.csv` (4 cặp), qua `evaluation.nhan_danh_gia` |
| `ma_nguon`, `tai_lap` | Commit của mã đã sinh mọi số dùng để chọn; blob git của 25 file mã và cấu hình ảnh hưởng tới điểm (11 file `src/`, 4 file `configs/` trừ `khoa.json`, 6 script đánh giá gồm script ngày 20, `Dockerfile`, `compose.yaml`, `requirements.txt`); kết quả tái lập |
| `moi_truong`, `du_lieu` | OPENBLAS 4 luồng, ID image Docker, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, NLTK 3.10.4; SHA-256 của `docs.json` (`593e7060…`, 159.141 bản ghi) và `tom_tat_sach.jsonl` (`0ae64cb8…`, 55.951 dòng), hai file dữ liệu duy nhất mà kho đọc |
| `cham_tay` | Đề cương 5.4: kho mở rộng, T2 $(0{,}9;\,0{,}75)$, L1 *k* = 800, H2 $(100;\,0{,}5)$; top 10, tối đa 180 cặp, xáo trộn seed 20260105; chấm lại 30 cặp seed 20260111 |
| `chay_kiem_thu` | Script ngày 20, script vỏ, điều kiện chạy theo phương án worktree, nhãn image `svd-citation:khoa`, service `cham` và quy tắc chạy lại (mục 5.1) |
| `ngay_khoa` | 2026-12-19: ngày chốt Holm, L2 và quy tắc kết luận; tham số các phương pháp khác chọn ngày 18/12 |
| `cau_hoi_can_xac_nhan_truoc_tag` | Rỗng: hai câu hỏi trước đây đã được quyết (mục 6) |

`tests/test_khoa.py` (13 hàm, 14 lượt kiểm tra vì một hàm chạy riêng cho từng tập; không phụ thuộc thư mục làm việc) đối chiếu `khoa.json` với: SHA-256 hiện tại của bốn file cấu hình; hằng của `src/preprocess.py`, `src/weighting.py`, `src/svd.py`, `src/evaluation.py`, `src/retrieval.py`, `src/do_thi.py` và `results/l1/_l1.py`; cấu hình chọn trong `quet_phat_trien.json`, `ca_phat_trien.json`, `e1_phat_trien.json`, `l2_phat_trien.json`; mọi tham số nằm trên lưới; kết quả tái lập; `kiem_chon.json` (26 vị trí, mọi `khop_script` đúng); `e1_l1_day_du.json`; không còn câu hỏi mở hay chuỗi "cần xác nhận"; blob git của các file `configs/` (so chặt) và của file mã; SHA-256 và cỡ dữ liệu khi `/data` có mặt (bỏ qua có lý do khi chạy ngoài container); mục chấm tay; và việc `so_json` phân biệt bool, int, float. Phạm vi của kiểm tra: đổi một hằng mà test đọc từ `src/`, một file trong `configs/` hay một json kết quả thì test hỏng. File mã sửa sau tag (ngày 16–17 có thể sửa `src/`) thì test chỉ bỏ qua có lý do; bảo đảm cho ngày 20 nằm ở script chấm, mục 5.1.

### 5.1. Script chấm ngày 20

Các script của chương 12–15 (và `_l2.py` của mục 3.7) chọn tham số ngay trên tập truy vấn được truyền vào, nên không được dùng cho tập kiểm thử. Ngày 20 dùng `results/kiem_thu/_cham_khoa.py`. Script này đọc `configs/khoa.json` và chỉ chấm, không có nhánh chọn tham số: T1, T2, L1, L2, H1, H2, H3, CA1, CA2, T3 trên tiêu đề kèm tóm tắt; E1 (hai chế độ trên cùng tài liệu, T2 và H2 cố định, L1 ở *k* khoá cho từng chế độ, kèm L1 *k* = 100); P1 (không stemming, cấu hình cố định). Sau đó script làm bootstrap theo cụm, hoán vị và Holm theo `khoa.json`: một họ $m=4$ và một họ $m=2$ trong mỗi tập; T3 − T2, H3 − T2, L2 − L1, E1 và P1 báo riêng, không hiệu chỉnh. Kết quả theo truy vấn được ghi vào csv gồm DOI, tạp chí, nhãn và chỉ số, không có văn bản.

Trước khi chấm, script kiểm:

- SHA-256 của bốn file cấu hình khoá và của `docs.json`, `tom_tat_sach.jsonl`;
- blob git của 25 file trong `ma_nguon.blob_git`;
- số luồng OpenBLAS, phiên bản Python, NumPy, SciPy, scikit-learn, NLTK và ID image Docker;
- cỡ kho sau bước 7 của từng tập.

Với tập kiểm thử, chỉ cần một mục sai là script dừng; với truy vấn phát triển, script chỉ cảnh báo.

Container không có git, nên phần kiểm tag nằm ở script vỏ `results/kiem_thu/_chay_cham_khoa.sh`, chạy trên máy chủ. Script vỏ theo phương án worktree: sau tag, nhánh chính vẫn được commit (ngày 16–17 có thể sửa `src/`), nên script **không** đòi HEAD trùng tag hay cây chính sạch. Ở các chế độ dùng worktree (`kiem_tra`, `chay_kho`, và chế độ chấm tập kiểm thử), script vỏ:

1. đòi tag tồn tại. Ở chế độ chấm tập kiểm thử, tag bắt buộc là `khoa-cau-hinh`: biến `KHOA_TAG` đặt tên khác thì dừng (`KHOA_TAG` chỉ dùng cho `kiem_tra` và `chay_kho`). Cũng ở chế độ này, script vỏ so `git hash-object "$0"` với blob của chính nó ở tag (`git rev-parse "$TAG:results/kiem_thu/_chay_cham_khoa.sh"`) và dừng nếu khác;
2. dựng worktree ở commit của tag nếu chưa có, rồi kiểm `.git` của nó là file (dấu hiệu worktree), worktree ở đúng commit của tag và sạch. Worktree `../SVD_Citation_khoa` chỉ dùng cho tập kiểm thử. `chay_kho` dựng một worktree riêng `../SVD_Citation_khoa_thu` (xoá bản cũ nếu còn), chấm từ đó, chép kết quả về `results/kiem_thu/chay_kho/` của cây chính rồi `git worktree remove`, nên không làm bẩn worktree khoá;
   kiểm nhãn image `svd-citation:khoa` có ID trùng `moi_truong.image_id` trong `khoa.json` của worktree. Nhãn này được đặt lúc gắn tag bằng `docker tag <image_id> svd-citation:khoa`; **không xoá nhãn `svd-citation:khoa` trước ngày 20**. Script đặt `LAB_IMAGE=svd-citation:khoa` (compose dùng `image: ${LAB_IMAGE:-svd-citation:cpu}`), nên dù image `svd-citation:cpu` có được build lại sau tag, lần chấm vẫn dùng image đã khoá;
3. chạy container **từ worktree** bằng service `cham` của `compose.yaml` trong worktree: gắn worktree vào `/lab`, không gắn cây chính, mọi thư mục `/data` chỉ đọc (service `lab` giữ nguyên vì ngày 16 còn ghi vào `/data/tom_tat/cham_tay`). Commit của tag (`KHOA_TAG_COMMIT`), tên worktree (`KHOA_WORKTREE_TEN`) và ID image (`KHOA_IMAGE_ID`) đi vào qua biến môi trường. Khi chấm tập kiểm thử, `_cham_khoa.py` từ chối chạy nếu thiếu `KHOA_TAG_COMMIT`, hoặc nếu `/lab/.git` không phải file `gitdir: …/worktrees/<tên worktree>`;
4. chỉ ghi log và kết quả **sau** mọi bước kiểm. Trước docker, script xoá `cham_khoa_<tập>*` (và `doi_chieu_*` khi chấm truy vấn phát triển) trong worktree, để kết quả phát triển đã commit trong tag không bị chép nhầm như kết quả mới; `_cham_khoa.py` ghi kết quả trong worktree; chỉ khi mã thoát 0 thì kết quả được chép về `results/kiem_thu/<chế độ>/` của cây chính (`doi_chieu_phat_trien.json` chỉ chép khi chấm truy vấn phát triển).

Script vỏ dừng ngay nếu không đứng ở gốc repo chính (`git rev-parse --show-prefix` không rỗng). Ở chế độ chấm tập kiểm thử, script vỏ còn dừng nếu `KHOA_WORKTREE` đặt khác `../SVD_Citation_khoa`, và (trước mọi phép kiểm khác, trước cả việc xét "đã in số" hay xoá worktree) nếu `docker ps -q` không rỗng (có container đang chạy, số đo thời gian và bộ nhớ sẽ lẫn việc khác). Ngày 20 chạy bản script vỏ lấy từ tag, không chạy bản trong cây chính (có thể đã sửa sau tag): `git show khoa-cau-hinh:results/kiem_thu/_chay_cham_khoa.sh > ../_chay_cham_khoa_tag.sh` (trong Git Bash) rồi `sh ../_chay_cham_khoa_tag.sh "<ghi chú máy>" <chế độ tập kiểm thử>`, từ thư mục repo chính. Phép so `git hash-object "$0"` vẫn qua với cách gọi này (đã thử, xem dưới).

Chế độ `kiem_tra` dừng ngay sau bước 2, không ghi file. Chế độ `chay_kho` đi hết đường chạy ngày 20 trên worktree thử nhưng chấm truy vấn phát triển.

**Quy tắc chạy lại** (`chay_kiem_thu.chay_lai`): lỗi kỹ thuật trước khi in số (OOM, mất điện, lỗi môi trường) thì được chạy lại đúng một lần trên worktree dựng mới, bằng cờ `--dung_lai`; worktree cũ bị xoá bằng `git worktree remove --force`; cả hai lần được ghi vào `_may.log`. "Đã in số" được định nghĩa chặt: có một file `cham_khoa_<tập kiểm thử>*` (json hoặc csv) ở `results/kiem_thu/<chế độ tập kiểm thử>/` của cây chính hay trong worktree, hoặc log có dòng bắt đầu bằng `SO_CHI_SO`. "Đã in số" là nguyên tử: `_cham_khoa.py` chấm xong cả hai tập rồi mới ghi mọi file số (csv, json) và in dòng `SO_CHI_SO`; trước đó không ghi file số và không in số nào, nên hỏng giữa chừng thì không có số nào và được chạy lại theo quy tắc này. Ngay trước docker, script vỏ ghi file đánh dấu `_da_bat_dau_cham` ở cây chính. Script tự kiểm: đã in số thì dừng (kể cả có `--dung_lai`); có file đánh dấu mà chưa in số thì chỉ chạy tiếp khi có `--dung_lai`, và chỉ một lần; `--dung_lai` khi chưa có file đánh dấu thì dừng. Phép chặn chỉ xét tên của tập kiểm thử, nên `cham_khoa_phat_trien.json` đã commit trong tag không chặn lần chấm. Mã chấm là mã đã khoá, kể cả khi nhánh chính đã sửa `src/`. Danh sách blob trong `khoa.json` là lớp kiểm thứ hai. Đường dẫn dữ liệu `../DATA`, `../tom_tat` của `compose.yaml` vẫn đúng từ worktree vì worktree nằm cạnh repo.

Phần kiểm tag và worktree được thử với một tag tạm `thu-khoa-tam` trên HEAD (chỉ trên máy, không push, `results/kiem_thu/_thu_worktree_tam.log`). Log đánh số bảy mục; mục 2 và 3 là cùng một lần chạy nên gộp làm một dòng, còn sáu trường hợp:

- chưa có tag: dừng;
- có tag: worktree được dựng và đạt, dù cây chính đang có thay đổi chưa commit;
- worktree có file lạ: dừng;
- worktree ở commit khác tag: dừng;
- thư mục không phải worktree: dừng;
- `chay_kho`: qua kiểm tra rồi dừng trước docker, vì commit của tag tạm (`1341c3c`) chưa có `_cham_khoa.py`. Phần chấm từ worktree vì vậy chưa thử được trước khi các file này được commit; lần thử đó chỉ chứng minh phần kiểm tag và worktree.

Thử xong, tag tạm và worktree tạm đã được xoá.

Sau khi thêm các ràng buộc ở bước 1–3 (tag bắt buộc, so bản script vỏ, worktree thử riêng, nhãn image, quy tắc chạy lại), script vỏ được thử lại trong một repo tạm dùng một lần, tạo ngoài repo dự án, có tag `khoa-cau-hinh` và tag khác của riêng nó (`results/kiem_thu/_thu_vo_repo_tam.sh`, log `results/kiem_thu/_thu_vo_repo_tam.log`). Chế độ chấm tập kiểm thử được gọi gián tiếp qua file `.sh` này. Trong lúc thử, nhãn `svd-citation:khoa` được đặt tạm trỏ vào image `svd-citation:cpu` (cùng ID với `moi_truong.image_id`) rồi bỏ ngay sau đó. Biến `KHOA_THU_DUNG_TRUOC_DOCKER` làm script vỏ dừng ngay trước docker, sau mọi bước kiểm và trước khi ghi file. Commit của tag trong repo tạm có sẵn `cham_khoa_phat_trien.json`, như commit thật. Kết quả mười tám trường hợp (14 dừng đúng chỗ, 3 qua mọi bước kiểm tới trước docker, 1 `kiem_tra` đạt):

- chế độ chấm tập kiểm thử với `KHOA_TAG` là tên khác: dừng ngay;
- script vỏ ngoài cây khác bản ở tag: dừng; script vỏ trong cây bị sửa sau tag: dừng;
- `kiem_tra` trên tag có `cham_khoa_phat_trien.json`: đạt (tag, worktree, image);
- chế độ chấm tập kiểm thử bằng bản lấy từ tag (`git show … > ../_chay_cham_khoa_tag.sh`): phép so blob qua, `cham_khoa_phat_trien.json` không chặn, tới trước docker;
- tag có `image_id` khác ID của nhãn: dừng ở bước kiểm image;
- `chay_kho`: dựng `SVD_Citation_khoa_thu`, tới trước docker, tự xoá worktree thử;
- `--dung_lai` ở chế độ khác: dừng; `--dung_lai` khi chưa có file đánh dấu: dừng; có file đánh dấu mà không có `--dung_lai`: dừng;
- có file đánh dấu, chưa in số, có `--dung_lai`: worktree cũ bị xoá và dựng mới, tới trước docker; đã chạy lại một lần: dừng;
- có csv số ở cây chính, có json số trong worktree, hoặc log có dòng `SO_CHI_SO`: dừng dù có `--dung_lai`;
- không đứng ở gốc repo (chạy từ thư mục con): dừng;
- chế độ chấm tập kiểm thử với `KHOA_WORKTREE` khác mặc định: dừng, không dựng worktree khác;
- có container đang chạy: dừng, và phép kiểm này đứng trước "đã in số" (có cả file số mà vẫn báo `docker ps`).

Phần chấm đầy đủ từ worktree tới docker chỉ thử được sau khi các file này được commit. Kế hoạch theo thứ tự:

1. commit các thay đổi của ngày 15;
2. gắn tag `khoa-cau-hinh` ở máy (chưa push), ghim image bằng `docker tag <image_id> svd-citation:khoa`, với `<image_id>` là `moi_truong.image_id`, rồi lưu bản dự phòng `docker save svd-citation:khoa -o ../SVD_Citation_image_khoa.tar` (ngoài repo) và ghi SHA-256 của file;
3. `sh results/kiem_thu/_chay_cham_khoa.sh "<ghi chú máy>" kiem_tra`;
4. `sh results/kiem_thu/_chay_cham_khoa.sh "<ghi chú máy>" chay_kho`, rồi kiểm `results/kiem_thu/chay_kho/`: trong `cham_khoa_phat_trien.json`, `kiem_tra_truoc.loi` rỗng, `kiem_tra_truoc.worktree.dat` là true, `kiem_tra_truoc.tag_commit` bằng commit của tag; `doi_chieu_phat_trien.json` có `tat_ca_khop` true; số trùng lần chạy ở cây chính;
5. `kiem_tra` lại để xác nhận worktree khoá vẫn sạch;
6. push tag.

Nếu bước 3–5 lộ lỗi: xoá tag ở máy (`git tag -d khoa-cau-hinh`), xoá worktree khoá (`git worktree remove ../SVD_Citation_khoa`), sửa, sinh lại `configs/khoa.json` nếu blob của file nào trong `ma_nguon.blob_git` đổi (`results/khoa/_tao_khoa.py`), chạy pytest, commit lại và làm lại từ bước 2.

**Dự phòng image** (`chay_kiem_thu.du_phong_image`): nếu mất nhãn `svd-citation:khoa`, kiểm SHA-256 của `../SVD_Citation_image_khoa.tar`, chạy `docker load -i ../SVD_Citation_image_khoa.tar` rồi `docker tag <image_id> svd-citation:khoa`; ID phải trùng `moi_truong.image_id`. Không build lại image. Không xoá nhãn `svd-citation:khoa` trước ngày 20.

**Mức ý nghĩa và quy tắc kết luận** (`danh_gia.muc_y_nghia` = 0,05 và `danh_gia.quy_tac_ket_luan`). Quy tắc áp cho 6 cặp trong hai họ Holm của mỗi tập. Mọi giả thuyết có chiều A − B > 0, đối chiếu với đề cương mục 2 và 5.1: BM25 hơn TF-IDF; LSA thuần kém BM25; kết hợp tăng R@100; H2 hơn H1; CA1 hơn L1; CA2 hơn T2. Tiêu chí quyết định duy nhất là p sau Holm; CI cụm 95% (chưa hiệu chỉnh) chỉ dùng để ghi lý do. Điều kiện của H3 được xét trước.

- **Không đạt (hỏng điều kiện nDCG@10)**: riêng cặp H2 − T2 theo R@100, khi cận dưới CI cụm nDCG@10 của H2 − T2 không lớn hơn −0,005 (so trên số đầy đủ).
- **Đạt** khi p sau Holm ≤ 0,05 và chênh > 0.
- **Ngược giả thuyết** khi p sau Holm ≤ 0,05 và chênh < 0.
- **Chưa đủ bằng chứng** khi p sau Holm > 0,05, bất kể CI. Nếu CI cụm chưa hiệu chỉnh không chứa 0, lý do ghi "CI cụm chưa hiệu chỉnh không chứa 0 nhưng p sau Holm > 0,05; hai phương pháp khác nhau", kèm chiều ngược nếu chênh < 0.

`_cham_khoa.py` tự ghi trường `ket_luan` cho từng cặp theo đúng quy tắc này (hàm `ket_luan`, kiểm tra ở `tests/test_khoa.py`).

Năm script chọn tham số của chương 12–15 (`_danh_gia_t1_t2.py`, `_l1.py`, `_khao_sat_k50.py`, `_ket_hop.py`, `_ca.py`) nay chỉ nhận `--tap phat_trien`, giống `_l2.py`. Thay đổi chỉ ở dòng khai báo tham số dòng lệnh nên không đổi số nào đã tái lập.

**Chạy thử trên truy vấn phát triển** (`sh results/kiem_thu/_chay_cham_khoa.sh "…" phat_trien`, lần cuối 3.984 s với quy tắc kết luận mới và service `cham` chỉ đọc `/data`; lần trước đó mất 2.655 s, máy không chạy container nào khác ở cả hai lần nên chênh lệch thời gian đến từ tải của máy chủ, không từ mã; `docker ps` rỗng trước khi chạy; log ở `results/kiem_thu/phat_trien/`). Script không báo lỗi kiểm tra nào: 25/25 blob khớp, dữ liệu và môi trường khớp. Ở chế độ `chay_kho`, trước docker script còn xoá `cham_khoa_*` và `doi_chieu_*` của lần `chay_kho` trước trong `results/kiem_thu/chay_kho/`. Lần chạy này dùng đúng bản script vỏ và `_cham_khoa.py` cuối cùng (bản chấm xong cả hai tập rồi mới ghi file số); `khoa.json` được sinh trước lần chạy và 25/25 blob khớp. `results/kiem_thu/doi_chieu_phat_trien.json` so kết quả với các json và csv phát triển đã commit ở chương 12–15 và mục 3.7. Ở mỗi tập, các mục sau đều trùng:

- 23 trung bình: 10 phương pháp chính, 8 ô của E1, 5 phương pháp của P1;
- 16 so sánh, đủ chênh, CI cụm và p hoán vị: 6 cặp trong hai họ Holm, T3 − T2, H3 − T2, L2 − L1, sáu so sánh E1, P1;
- 18 cột chỉ số theo truy vấn.

Như vậy script chấm đúng cấu hình đã khoá và cho lại đúng các số mà quy tắc chọn đã dùng. Số Holm của lần chạy thử chỉ để kiểm mã; trên truy vấn phát triển chúng bị ước lượng quá cao (mục 6). Kết luận do script tự ghi trên truy vấn phát triển (chỉ để kiểm mã, không phải kết quả) cho thấy đủ các nhánh của quy tắc. Ở tập chính, H2 − T2 và CA2 − T2 *đạt*; T2 − T1, T2 − L1, H2 − H1 và CA1 − L1 *chưa đủ bằng chứng*. Với CA1 − L1, CI cụm chưa hiệu chỉnh không chứa 0 nhưng p sau Holm là 0,0586 > 0,05, nên lý do được ghi kèm. Ở tập mở rộng, cả sáu cặp *đạt*. Điều kiện nDCG@10 của H3 đạt ở cả hai tập, với cận dưới đầy đủ 0,00512 và 0,00215.

Lần chạy thử đầu dừng ở bước thống kê vì một lỗi đọc khoá: `thong_ke` đọc trường `cap` cả ở các mục chỉ có trường `muc`. Lỗi được sửa rồi chạy lại toàn bộ; `khoa.json` được sinh lại để blob của script khớp.

## 6. Các quyết định trước khi gắn tag và giới hạn

1. **Phạm vi họ Holm: mỗi tập là một họ riêng.** Đề cương mục 5.3 và checklist ngày 20 ghi "4 cặp chính, hiệu chỉnh Holm" nhưng không nói họ gồm p-value của một tập hay của cả hai tập. Quyết định: 4 cặp chính được hiệu chỉnh với $m=4$ trong tập chính, và riêng $m=4$ trong tập mở rộng; 2 cặp bổ trợ hiệu chỉnh riêng với $m=2$ trong từng tập. Lý do: hai tập là hai câu hỏi về hai quần thể tạp chí khác nhau (đề cương mục 3.5, quy tắc 3), mỗi tập có kết luận riêng; mọi bài của tập chính cũng nằm trong tập mở rộng (ngưỡng số bài mỗi tạp chí của tập chính cao hơn của tập mở rộng) nên p-value của hai tập không độc lập, và gộp thành một họ $m=8$ sẽ phạt hai lần cùng một bằng chứng. Không có quy tắc kết luận gộp hai tập; hai tập được báo cạnh nhau (`danh_gia.holm.pham_vi_ho` trong `configs/khoa.json`).
2. **L2 đã chạy và được khoá** (mục 3.7): *k* = 200 ở tập chính, *k* = 800 ở tập mở rộng, BM25 với $(k_1,b)$ của T2. L2 vào bảng 5.7 như một dòng mô tả, không vào họ Holm nào.
3. **Phá hoà ở bước 1 (BM25)** nay được ghi trong `quy_tac_chon.hoa_buoc_1`: so chính xác trên trung bình đầy đủ, nDCG@10 bằng nhau thì R@100 cao hơn, rồi $k_1$ nhỏ hơn, rồi $b$ nhỏ hơn. Trên dữ liệu không có hoà thật, nên quy tắc này không đổi cấu hình khoá. `quy_tac_chon.du_phong_H3` ghi nhánh dự phòng của H3 (không *k* nào đạt ngưỡng thì lấy *k* có nDCG@10 cao nhất); nhánh này không được dùng ở tập nào.
4. Kết luận ở chương này dựa trên truy vấn phát triển, là chính những truy vấn đã dùng để chọn tham số. Ưu thế của cấu hình chọn trên chính tập đó bị ước lượng quá cao; số chính thức là số trên tập kiểm thử.
