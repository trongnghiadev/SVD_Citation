# Phân tích lỗi và trả lời câu hỏi nghiên cứu

Chương này làm ba việc của ngày 21: xem LSA và các cải tiến thắng, thua ở truy vấn nào; trả lời RQ1–RQ4; rà soát hình và bảng (đề cương 1.3, 5.7, 5.8). Tập kiểm thử đã chấm đúng một lần (chương 22). Ở đây không xếp hạng lại, không chấm lại, không đổi tham số. Thắng và thua của từng truy vấn đọc từ csv của lượt chấm đó.

Mã nằm trong `results/phan_tich/`: `_phan_tich_loi.py` (đặc điểm truy vấn, thắng và thua), `_chieu_an.py` (chiều ẩn, phổ giá trị kỳ dị), `_tra_loi_cau_hoi.py` (gom số, dựng bảng), `_ve_phan_tich.py` (hình). Kiểm tra: `tests/test_phan_tich_loi.py`. Lệnh `python results/phan_tich/_tra_loi_cau_hoi.py --kiem` so nguyên khối các bảng số với số gốc. Với lời văn, lệnh này chỉ kiểm mỗi số từ ba chữ số thập phân có mặt trong một bảng nào đó, không kiểm số có dùng đúng ý hay không. Các số khác trong lời văn được đối chiếu bằng tay.

**Ký hiệu và thuật ngữ.**

| Ký hiệu | Nghĩa |
|---|---|
| T1, T2 | Hai mốc so sánh khớp từ: T1 là TF-IDF, T2 là BM25 |
| L1 | LSA gốc: SVD của ma trận tf×idf, giữ *k* chiều (100 ở tập chính, 800 ở tập mở rộng) |
| H1, H2 | Kết hợp tuyến tính, trọng số bằng nhau: H1 là TF-IDF + LSA, H2 là BM25 + LSA |
| CA1, CA2 | CA1 là phân tích tương ứng thay cho tf×idf trước SVD [54]; CA2 là BM25 + CA |
| R@100 | Số bài liên quan trong 100 kết quả đầu, chia cho số nhỏ hơn giữa 100 và số bài liên quan |
| nDCG@10 | Chất lượng 10 kết quả đầu; bài liên quan đứng càng cao càng được nhiều điểm |
| CI theo cụm | Khoảng tin cậy 95%, lấy lại mẫu theo cả tạp chí chứ không theo từng truy vấn, vì truy vấn cùng tạp chí không độc lập |
| Holm | Cách chỉnh giá trị p khi kiểm nhiều cặp cùng lúc; m là số cặp trong họ |
| idf | Độ hiếm của từ: càng ít bài chứa thì idf càng lớn |
| ρ | Tương quan hạng Spearman, từ −1 đến 1; gần 0 là gần như không liên hệ |
| GKL | Golub–Kahan–Lanczos, thuật toán lặp tính các giá trị kỳ dị lớn nhất mà không cần ma trận đặc |
| Mất trực giao | Các vector cơ sở của GKL đáng lẽ vuông góc nhau, nhưng mất dần tính chất đó do sai số làm tròn |
| Bản sao | Một giá trị kỳ dị thật bị GKL trả về nhiều lần vì cơ sở đã mất trực giao |
| N1, N2, N4, N5, N9 | Các phép đo thuật toán ở chương 10, 11, 17, 18. Không so số giây của hai lượt đo khác nhau |

**Tên trùng.** H1, H2, H3 vừa là tên giả thuyết vừa là tên phương pháp. Mục 1 và mục 5 dùng tên phương pháp. Mục 2 ghi rõ "giả thuyết" khi nói về giả thuyết.

**Tóm tắt.**

- **Kiểm định trên tập kiểm thử.** Giả thuyết H2a (BM25 hơn TF-IDF) và H3 (ghép LSA với BM25 tăng R@100) được xác nhận ở cả hai tập. Giả thuyết H2b (BM25 hơn LSA ở nDCG@10) chỉ được một phần: đạt ở tập mở rộng với *k* ≤ 800, chưa đủ bằng chứng ở tập chính.
- **LSA gốc** tìm được nhiều bài cùng tạp chí hơn BM25 trong top 100 ở cả hai tập, nhưng không hơn ở top 10.
- **Ghép LSA với BM25 (H2)** có ích cho nhiều truy vấn, không chỉ cho vài ca lớn. Theo R@100, H2 thắng BM25 ở 307 trên 500 truy vấn (chính) và 477 trên 1.000 (mở rộng), thua ở 116 và 213.
- **Đổi ma trận trước SVD (CA1)** thắng LSA ở nhiều truy vấn hơn thua, ở cả hai chỉ số và hai tập: thắng 57,4% (chính) và 50,8% (mở rộng) số truy vấn theo R@100, 48,4% và 31,7% theo nDCG@10 (phần còn lại gồm cả hoà). Đây là phần bổ trợ của đề tài. Phân tích tương ứng là phương pháp đã công bố [54].
- **Các giả thuyết còn lại.** H1 được số liệu phát triển ủng hộ nhưng chưa kiểm trên tập kiểm thử. H2c là bổ trợ, không kết luận. H4a, H4b, H4c đúng trong phạm vi đã đo.
- **Phân tích lỗi (mô tả).** Phần R@100 mà H2 cộng thêm so với BM25, tính tuyệt đối, lớn hơn ở truy vấn có nhiều từ chung với bài liên quan, nơi BM25 vốn đã khá. Tính tương đối thì không có chiều chung. Tỉ số L1/T2 lại lớn nhất ở nhóm ít từ chung nhất, tại cả hai tập. Ở tập mở rộng, 18 tiêu đề tiếng Đức đóng góp khoảng 31% mức tăng R@100 của LSA gốc so với BM25.
- Nhãn "liên quan" là *cùng tạp chí*, một nhãn thay thế. Hai kho có 4.631 bài chung, nên "đạt ở cả hai tập" không phải hai lần xác nhận độc lập.

## 1. Phân tích lỗi trên tập kiểm thử

### 1.1. Cách làm

Quy tắc ghi ở đầu `_phan_tich_loi.py`. Theo ghi chú trong mã, chúng được viết trước khi xem từng truy vấn, lúc đã biết các số trung bình của chương 22; không có dấu thời gian độc lập để chứng minh thứ tự này.

- **Chênh của một truy vấn** là A − B, với ba cặp: H2 − T2, L1 − T2, CA1 − L1. Chỉ số chính là R@100, chỉ số của giả thuyết H3. nDCG@10 làm thêm (phụ lục B). Thắng là chênh dương, thua là chênh âm, hoà là chênh bằng 0.
- **10 ca thắng và 10 ca thua nhiều nhất** của mỗi tập. Chênh bằng nhau thì xếp theo SHA-256 của DOI. Với H2 − T2, có một chỗ hoà đúng ở vị trí thứ 10: phía thua của tập mở rộng.
- **Bảy đặc điểm** của truy vấn: số từ khác nhau sau tiền xử lý; số từ không có trong kho; idf trung bình và cao nhất ($\ln(n/df)$); số bài liên quan; số từ chung trung bình với một bài liên quan; tỉ lệ bài liên quan không có từ nào chung với truy vấn.
- **Trên toàn bộ truy vấn:** chia ba nhóm theo phân vị 1/3 và 2/3, và tính tương quan hạng Spearman (ρ). CI 95% là bootstrap theo cụm tạp chí, 10.000 lần, seed 20261228.

**Đọc các số này thế nào.** Tất cả là mô tả, không phải kiểm định. Nhóm 10 ca được chọn *vì* chênh của chúng cực trị, nên chênh trung bình của nhóm không ước lượng lợi ích thật. Đây là hiện tượng **hồi quy về trung bình**: ca được chọn vì điểm rất cao hoặc rất thấp có một phần do may rủi, nên đo lại bằng cách khác thì thường gần mức trung bình hơn. Mỗi nhóm chỉ có 10 truy vấn, lại dồn vào vài tạp chí. Bảng tương quan có hàng chục ô và chưa hiệu chỉnh so sánh nhiều lần, nên vài khoảng không chứa 0 có thể do ngẫu nhiên. Vì vậy nhận xét chính dựa vào mục 1.4 (toàn bộ truy vấn) và chỉ nêu điều cùng chiều ở hai tập.

**Kiểm dữ liệu.** Đặc điểm cần dựng lại kho. Kho dựng lại có đúng 5.496 và 11.677 bài như bản khoá. Danh sách truy vấn và nhãn trùng csv đã chấm. R@100 nhân với mẫu số của nó ra số nguyên ở mọi truy vấn. Phép kiểm này có giới hạn: mẫu số là số nhỏ hơn giữa 100 và số bài liên quan, nên với truy vấn có hơn 100 bài liên quan, mẫu số luôn là 100 và phép kiểm không nói gì về số đếm. Ở các truy vấn đó, số bài liên quan chỉ dựa vào việc kho và nhãn đã trùng.

### 1.2. Bao nhiêu truy vấn thắng, thua, hoà

| Cặp | Chỉ số | Tập | Thắng | Hoà | Thua | TB khi thắng | TB khi thua | Tạp chí +/0/− | Chênh trung bình [CI 95%] |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| H2 − T2 | R@100 | Chính | 307 | 77 | 116 | +0,0697 | −0,0238 | 60 / 3 / 8 | +0,0373 [+0,0281; +0,0468] |
| H2 − T2 | R@100 | Mở rộng | 477 | 310 | 213 | +0,0733 | −0,0418 | 192 / 40 / 50 | +0,0261 [+0,0210; +0,0316] |
| H2 − T2 | nDCG@10 | Chính | 217 | 147 | 136 | +0,0892 | −0,0842 | 45 / 5 / 21 | +0,0158 [+0,0070; +0,0247] |
| H2 − T2 | nDCG@10 | Mở rộng | 279 | 494 | 227 | +0,0785 | −0,0882 | 101 / 75 / 106 | +0,0019 [−0,0031; +0,0070] |
| L1 − T2 | R@100 | Chính | 306 | 57 | 137 | +0,1095 | −0,0357 | 61 / 2 / 8 | +0,0572 [+0,0415; +0,0744] |
| L1 − T2 | R@100 | Mở rộng | 378 | 328 | 294 | +0,0839 | −0,0490 | 127 / 72 / 83 | +0,0173 [+0,0102; +0,0259] |
| L1 − T2 | nDCG@10 | Chính | 186 | 107 | 207 | +0,1635 | −0,1574 | 30 / 3 / 38 | −0,0044 [−0,0173; +0,0088] |
| L1 − T2 | nDCG@10 | Mở rộng | 239 | 455 | 306 | +0,1181 | −0,1362 | 88 / 68 / 126 | −0,0134 [−0,0221; −0,0047] |
| CA1 − L1 | R@100 | Chính | 287 | 35 | 178 | +0,1365 | −0,0813 | 54 / 0 / 17 | +0,0494 [+0,0282; +0,0723] |
| CA1 − L1 | R@100 | Mở rộng | 508 | 193 | 299 | +0,1324 | −0,0991 | 173 / 24 / 85 | +0,0376 [+0,0246; +0,0504] |
| CA1 − L1 | nDCG@10 | Chính | 242 | 95 | 163 | +0,2426 | −0,1824 | 51 / 1 / 19 | +0,0580 [+0,0314; +0,0865] |
| CA1 − L1 | nDCG@10 | Mở rộng | 317 | 413 | 270 | +0,1822 | −0,1500 | 114 / 62 / 106 | +0,0173 [+0,0055; +0,0291] |

- **H2 − T2.** Theo R@100, số thắng gấp hơn hai lần số thua ở cả hai tập, và một lần thắng trung bình lớn hơn một lần thua. Theo nDCG@10, lợi thế nhỏ hơn nhiều. Ở tập mở rộng, 494 truy vấn hoà và số tạp chí tăng, giảm gần bằng nhau (101 và 106).
- **L1 − T2.** Hai chỉ số cho hai câu trả lời khác nhau. Theo R@100, LSA thắng nhiều hơn thua. Theo nDCG@10, LSA thua nhiều hơn thắng ở cả hai tập. Nói cách khác, LSA đưa thêm bài cùng tạp chí vào top 100, nhưng không đưa thêm lên top 10.
- **CA1 − L1.** CA thắng nhiều hơn thua ở cả hai chỉ số, nhưng vẫn thua ở 178 trên 500 và 299 trên 1.000 truy vấn theo R@100. Đây là đổi phương pháp có được có mất, không phải cải thiện ở mọi truy vấn.

### 1.3. Mười ca thắng và mười ca thua nhiều nhất của H2 so với T2

Đặc điểm là trung vị của nhóm. Danh sách đầy đủ ở phụ lục A.

| H2 − T2, R@100 | Chính: 10 thắng | Chính: 10 thua | Chính: toàn bộ | Mở rộng: 10 thắng | Mở rộng: 10 thua | Mở rộng: toàn bộ |
|---|---:|---:|---:|---:|---:|---:|
| Số từ của truy vấn | 6,5 | 9,5 | 8,0 | 8,0 | 8,0 | 8,0 |
| Số từ không có trong kho | 0,5 | 0,0 | 0,0 | 1,0 | 0,5 | 0,0 |
| idf trung bình | 4,96 | 4,17 | 3,96 | 5,21 | 4,41 | 4,17 |
| idf cao nhất | 7,11 | 6,74 | 6,53 | 8,12 | 6,85 | 7,06 |
| Số bài liên quan | 87,0 | 59,0 | 74,0 | 17,0 | 24,0 | 37,0 |
| Số từ chung trung bình | 0,65 | 0,83 | 0,64 | 1,01 | 0,90 | 0,71 |
| Tỉ lệ không có từ chung | 0,50 | 0,46 | 0,52 | 0,27 | 0,50 | 0,47 |
| Số tạp chí | 7 | 9 | 71 | 8 | 9 | 282 |
| R@100 trung bình của T2 | 0,2545 | 0,1607 | 0,1228 | 0,1974 | 0,3215 | 0,1121 |
| R@100 trung bình của L1 | 0,6917 | 0,0837 | 0,1800 | 0,3985 | 0,2507 | 0,1294 |
| R@100 trung bình của H2 | 0,5923 | 0,1060 | 0,1601 | 0,5664 | 0,1932 | 0,1381 |
| Chênh R@100 trung bình | +0,3378 | −0,0547 | +0,0373 | +0,3690 | −0,1283 | +0,0261 |

Các nhận xét sau nói về mười ca được chọn, không nói về mọi truy vấn.

- **Ca thắng lớn là ca LSA vốn đã rất mạnh, ca thua lớn là ca LSA yếu.** Ở tập chính, R@100 trung bình của L1 là 0,6917 trong nhóm thắng và 0,0837 trong nhóm thua. Điều này một phần là hệ quả của cách cộng điểm: H2 trộn điểm BM25 với điểm LSA theo tỉ lệ bằng nhau.
- **Mất ít hơn được.** Ca thua nặng nhất ở tập chính là −0,0851, còn ca thắng lớn nhất là +0,5472.
- **Ở tập mở rộng, ca cực trị dồn vào tạp chí ít bài.** Số bài liên quan trung vị là 17 và 24, so với 37 của toàn bộ. Khi mẫu số của R@100 nhỏ, thêm hay bớt một bài làm chỉ số nhảy một bước lớn. Đây là tính chất của chỉ số, không nói gì về phương pháp.
- Ca thắng có idf trung bình cao hơn toàn bộ truy vấn ở cả hai tập. Ca thua cũng cao hơn, nhưng ít hơn.
- Độ dài: ở tập chính ca thắng ngắn hơn ca thua (6,5 so với 9,5 từ), ở tập mở rộng bằng nhau. Mục 1.4 cho thấy không nên kết luận từ chênh này.

Vài ví dụ. Truy vấn thắng lớn nhất ở tập chính là bài của *Academy of Management Proceedings* về ngành đồng hồ Thuỵ Sĩ. Tiêu đề có từ riêng của đề tài hẹp, nhưng LSA vẫn xếp nhiều bài cùng tạp chí lên trên. Phía thua có nhiều tiêu đề y sinh và hoá sinh cụ thể, ví dụ bài về phorbol 12,13-dibutyrate của *European Journal of Biochemistry*. Kho có nhiều tạp chí y sinh gần nhau về từ vựng. Một cách giải thích có thể là LSA đưa bài đúng chủ đề nhưng khác tạp chí lên trên; việc này chưa đo.

### 1.4. Trên toàn bộ truy vấn

![Hình 1. Chênh R@100 theo ba nhóm truy vấn](../results/phan_tich/chenh_theo_nhom.png)

*Hình 1. Chênh R@100 theo ba nhóm truy vấn, tập kiểm thử. Chấm là trung bình của nhóm, vạch dọc là CI 95% theo cụm tạp chí, đường ngang ở 0 là "không khác nhau". Màu là cặp so sánh. Hình vẽ ba trong bảy đặc điểm, mỗi loại một đại diện: từ chung (tỉ lệ bài liên quan không có từ chung), độ hiếm (idf trung bình), độ dài (số từ). Bốn đặc điểm còn lại nằm trong bảng dưới.*

| H2 − T2, R@100 | Tập | Hai biên | Nhóm thấp | Nhóm giữa | Nhóm cao |
|---|---|---|---:|---:|---:|
| Số từ của truy vấn | Chính | 7,0; 9,0 | +0,0383 [+0,0260; +0,0522] (n = 212) | +0,0306 [+0,0205; +0,0415] (n = 141) | +0,0423 [+0,0307; +0,0547] (n = 147) |
| Số từ của truy vấn | Mở rộng | 7,0; 10,0 | +0,0194 [+0,0127; +0,0268] (n = 388) | +0,0288 [+0,0207; +0,0377] (n = 347) | +0,0323 [+0,0231; +0,0420] (n = 265) |
| Số từ không có trong kho | Chính | 0,0; 1,0 | +0,0320 [+0,0231; +0,0420] (n = 327) | +0,0369 [+0,0245; +0,0498] (n = 122) | +0,0721 [+0,0395; +0,1020] (n = 51) |
| Số từ không có trong kho | Mở rộng | 0,0; 1,0 | +0,0238 [+0,0181; +0,0297] (n = 662) | +0,0279 [+0,0184; +0,0383] (n = 237) | +0,0365 [+0,0193; +0,0554] (n = 101) |
| idf trung bình | Chính | 3,68; 4,29 | +0,0227 [+0,0167; +0,0297] (n = 167) | +0,0270 [+0,0180; +0,0363] (n = 167) | +0,0623 [+0,0413; +0,0831] (n = 166) |
| idf trung bình | Mở rộng | 3,88; 4,53 | +0,0257 [+0,0191; +0,0329] (n = 334) | +0,0198 [+0,0138; +0,0261] (n = 333) | +0,0327 [+0,0227; +0,0429] (n = 333) |
| idf cao nhất | Chính | 5,84; 7,00 | +0,0238 [+0,0175; +0,0313] (n = 169) | +0,0387 [+0,0268; +0,0512] (n = 169) | +0,0499 [+0,0343; +0,0651] (n = 162) |
| idf cao nhất | Mở rộng | 6,37; 7,76 | +0,0187 [+0,0127; +0,0251] (n = 343) | +0,0277 [+0,0204; +0,0356] (n = 369) | +0,0327 [+0,0229; +0,0434] (n = 288) |
| Số bài liên quan | Chính | 59,0; 119,0 | +0,0361 [+0,0222; +0,0519] (n = 176) | +0,0453 [+0,0288; +0,0605] (n = 159) | +0,0308 [+0,0169; +0,0490] (n = 165) |
| Số bài liên quan | Mở rộng | 25,0; 56,0 | +0,0320 [+0,0209; +0,0441] (n = 335) | +0,0262 [+0,0184; +0,0342] (n = 333) | +0,0199 [+0,0141; +0,0267] (n = 332) |
| Số từ chung trung bình | Chính | 0,43; 0,87 | +0,0234 [+0,0100; +0,0368] (n = 167) | +0,0411 [+0,0260; +0,0588] (n = 167) | +0,0475 [+0,0366; +0,0593] (n = 166) |
| Số từ chung trung bình | Mở rộng | 0,50; 1,00 | +0,0100 [+0,0040; +0,0165] (n = 334) | +0,0236 [+0,0157; +0,0321] (n = 334) | +0,0447 [+0,0352; +0,0546] (n = 332) |
| Tỉ lệ không có từ chung | Chính | 0,40; 0,65 | +0,0506 [+0,0391; +0,0635] (n = 167) | +0,0375 [+0,0242; +0,0538] (n = 167) | +0,0237 [+0,0104; +0,0369] (n = 166) |
| Tỉ lệ không có từ chung | Mở rộng | 0,34; 0,61 | +0,0461 [+0,0358; +0,0577] (n = 334) | +0,0217 [+0,0147; +0,0291] (n = 333) | +0,0103 [+0,0046; +0,0168] (n = 333) |

| ρ với chênh R@100 | H2 − T2, chính | H2 − T2, mở rộng | L1 − T2, chính | L1 − T2, mở rộng | CA1 − L1, chính | CA1 − L1, mở rộng |
|---|---:|---:|---:|---:|---:|---:|
| Số từ của truy vấn | +0,08 [0,00; +0,16] | +0,10 [+0,04; +0,16] | +0,04 [−0,05; +0,12] | +0,04 [−0,03; +0,11] | −0,04 [−0,12; +0,05] | 0,00 [−0,07; +0,06] |
| Số từ không có trong kho | +0,09 [−0,01; +0,19] | +0,04 [−0,02; +0,10] | +0,07 [−0,02; +0,17] | +0,05 [−0,02; +0,12] | −0,08 [−0,18; +0,01] | −0,02 [−0,09; +0,05] |
| idf trung bình | +0,15 [+0,03; +0,27] | +0,02 [−0,04; +0,08] | +0,17 [+0,04; +0,29] | +0,07 [0,00; +0,14] | +0,02 [−0,08; +0,12] | +0,06 [−0,01; +0,12] |
| idf cao nhất | +0,11 [+0,02; +0,21] | +0,06 [0,00; +0,12] | +0,10 [−0,01; +0,19] | +0,07 [+0,01; +0,12] | +0,04 [−0,06; +0,15] | +0,05 [−0,02; +0,10] |
| Số bài liên quan | −0,01 [−0,14; +0,12] | −0,04 [−0,11; +0,03] | −0,04 [−0,16; +0,10] | −0,06 [−0,14; +0,01] | +0,12 [−0,01; +0,23] | +0,08 [0,00; +0,16] |
| Số từ chung trung bình | +0,20 [+0,09; +0,30] | +0,23 [+0,17; +0,30] | +0,11 [+0,01; +0,21] | +0,09 [+0,02; +0,17] | −0,07 [−0,18; +0,06] | −0,04 [−0,11; +0,04] |
| Tỉ lệ không có từ chung | −0,20 [−0,30; −0,10] | −0,24 [−0,30; −0,17] | −0,13 [−0,22; −0,03] | −0,10 [−0,18; −0,03] | +0,08 [−0,05; +0,20] | +0,04 [−0,03; +0,12] |

- **H2 hơn T2 ở mọi nhóm của mọi đặc điểm**, CI đều trên 0. Lợi ích không chỉ nằm ở một loại truy vấn.
- **Từ chung là đặc điểm rõ nhất và cùng chiều ở hai tập.** Truy vấn càng có nhiều từ chung với bài liên quan thì chênh H2 − T2 càng lớn. Ở tập mở rộng, chênh đi từ +0,0100 (nhóm ít từ chung) lên +0,0447 (nhóm nhiều từ chung). Quan hệ yếu: |ρ| không quá 0,24.
- **L1 − T2 cũng cùng chiều đó nhưng yếu hơn**: ρ với số từ chung trung bình là +0,11 và +0,09.
- **Độ hiếm của từ:** ở tập chính, idf trung bình cao đi với lợi ích lớn hơn; ở tập mở rộng, tương quan này gần 0. Không coi là kết quả chung.
- **Độ dài truy vấn:** tương quan rất yếu (+0,08 và +0,10).
- **CA1 − L1:** mọi CI của ρ theo R@100 đều chứa 0 ở cả hai tập. Bảy đặc điểm này không cho biết trước CA sẽ hơn LSA ở truy vấn nào.

Kết quả về từ chung cần đọc cẩn thận, vì chênh ở trên là chênh *tuyệt đối*. Bảng sau cho R@100 của từng phương pháp theo tỉ lệ bài liên quan không có từ chung, kèm tỉ số so với BM25.

| Tập | Tỉ lệ bài liên quan không có từ chung | n | T2 | L1 | H2 | CA1 | L1/T2 | H2/T2 | CA1/T2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Chính | ≤ 0,40 | 167 | 0,1790 | 0,2495 | 0,2296 | 0,2742 | 1,39 | 1,28 | 1,53 |
| Chính | 0,40–0,65 | 167 | 0,1217 | 0,1790 | 0,1593 | 0,2377 | 1,47 | 1,31 | 1,95 |
| Chính | > 0,65 | 166 | 0,0674 | 0,1112 | 0,0911 | 0,1761 | 1,65 | 1,35 | 2,61 |
| Mở rộng | ≤ 0,34 | 334 | 0,1810 | 0,2061 | 0,2271 | 0,2316 | 1,14 | 1,25 | 1,28 |
| Mở rộng | 0,34–0,61 | 333 | 0,1018 | 0,1124 | 0,1235 | 0,1642 | 1,10 | 1,21 | 1,61 |
| Mở rộng | > 0,61 | 333 | 0,0532 | 0,0695 | 0,0635 | 0,1050 | 1,31 | 1,19 | 1,97 |

Khi ít bài có từ chung, *mọi* phương pháp đều thấp, nên chênh tuyệt đối cũng nhỏ theo. Ba điều rút ra:

- **Tuyệt đối:** phần R@100 mà H2 cộng thêm lớn hơn ở truy vấn nhiều từ chung, nơi BM25 vốn đã khá.
- **Tương đối:** tỉ số H2/T2 không có chiều chung. Từ nhóm nhiều từ chung đến nhóm ít từ chung, nó tăng ở tập chính (1,28; 1,31; 1,35) và giảm ở tập mở rộng (1,25; 1,21; 1,19).
- **LSA riêng:** tỉ số L1/T2 lớn nhất ở nhóm ít từ chung nhất tại cả hai tập (1,65 và 1,31). Vậy không nên nói LSA vô ích khi thiếu từ chung. Tỉ số này không tăng đều ở tập mở rộng (1,14; 1,10; 1,31), và nó lớn một phần vì mẫu số T2 nhỏ.

**So hai tập: khi nào kết hợp có ích.** Kết hợp tăng R@100 ở cả hai tập, tăng nhiều hơn ở tập chính. Ở nDCG@10, tập chính tăng, còn tập mở rộng có CI chứa 0. Tập mở rộng có gấp bốn lần số tạp chí truy vấn và ít bài hơn cho mỗi tạp chí, nên nhãn "cùng tạp chí" khó đoán hơn. Đây là khác biệt đi kèm, chưa phải nguyên nhân đã chứng minh.

### 1.5. LSA gốc so với BM25

| L1 − T2, R@100 | Chính: 10 thắng | Chính: 10 thua | Chính: toàn bộ | Mở rộng: 10 thắng | Mở rộng: 10 thua | Mở rộng: toàn bộ |
|---|---:|---:|---:|---:|---:|---:|
| Số từ của truy vấn | 6,0 | 9,5 | 8,0 | 5,0 | 10,5 | 8,0 |
| Số từ không có trong kho | 0,0 | 0,0 | 0,0 | 1,5 | 0,0 | 0,0 |
| idf trung bình | 4,99 | 4,20 | 3,96 | 7,63 | 4,39 | 4,17 |
| idf cao nhất | 7,37 | 6,83 | 6,53 | 8,01 | 7,13 | 7,06 |
| Số bài liên quan | 79,0 | 84,5 | 74,0 | 31,0 | 23,0 | 37,0 |
| Số từ chung trung bình | 0,54 | 0,88 | 0,64 | 0,11 | 1,07 | 0,71 |
| Tỉ lệ không có từ chung | 0,56 | 0,42 | 0,52 | 0,90 | 0,34 | 0,47 |
| Số tạp chí | 6 | 9 | 71 | 6 | 10 | 282 |
| R@100 trung bình của T2 | 0,2127 | 0,1824 | 0,1228 | 0,1220 | 0,2558 | 0,1121 |
| R@100 trung bình của L1 | 0,6998 | 0,0712 | 0,1800 | 0,6368 | 0,0548 | 0,1294 |
| Chênh R@100 trung bình | +0,4871 | −0,1112 | +0,0572 | +0,5148 | −0,2010 | +0,0173 |

Bảng này là đặc điểm của mười ca được chọn ở mỗi phía, không phải quy luật chung.

- Ở tập chính, bảy trong mười ca LSA thắng lớn thuộc ba tạp chí có phạm vi rõ (làm vườn, quản trị, âm học). Phần lớn là tiêu đề ngắn, trung vị 6 từ.
- Ở tập mở rộng, nhóm thắng rất khác: idf trung bình 7,63, tức từ rất hiếm. Trong mười ca, trung vị của tỉ lệ bài liên quan không có từ chung là 90%. Tám trong mười ca là tiêu đề tiếng Đức (mục 1.7).
- Mười ca LSA thua lớn có tiêu đề dài hơn và nhiều từ chung hơn mười ca thắng. L1 chỉ đạt R@100 trung bình 0,0712 và 0,0548 ở các ca này, thấp hơn BM25 nhiều. Không suy ra được rằng LSA kém đi khi có nhiều từ chung: trên toàn bộ truy vấn, tương quan của L1 − T2 với số từ chung là dương nhẹ (mục 1.4), tức ngược chiều với ấn tượng từ mười ca này.

### 1.6. CA hơn và kém LSA gốc ở đâu

| CA1 − L1, R@100 | Chính: 10 thắng | Chính: 10 thua | Chính: toàn bộ | Mở rộng: 10 thắng | Mở rộng: 10 thua | Mở rộng: toàn bộ |
|---|---:|---:|---:|---:|---:|---:|
| Số từ của truy vấn | 8,5 | 9,0 | 8,0 | 10,0 | 6,5 | 8,0 |
| Số từ không có trong kho | 0,0 | 0,5 | 0,0 | 0,0 | 1,0 | 0,0 |
| idf trung bình | 4,05 | 3,84 | 3,96 | 4,80 | 7,35 | 4,17 |
| idf cao nhất | 6,83 | 6,56 | 6,53 | 7,57 | 8,01 | 7,06 |
| Số bài liên quan | 87,0 | 70,5 | 74,0 | 34,5 | 31,0 | 37,0 |
| Số từ chung trung bình | 0,46 | 1,35 | 0,64 | 0,84 | 0,27 | 0,71 |
| Tỉ lệ không có từ chung | 0,64 | 0,26 | 0,52 | 0,37 | 0,79 | 0,47 |
| Số tạp chí | 6 | 9 | 71 | 9 | 7 | 282 |
| R@100 trung bình của T2 | 0,1133 | 0,2221 | 0,1228 | 0,2158 | 0,2622 | 0,1121 |
| R@100 trung bình của L1 | 0,0968 | 0,4688 | 0,1800 | 0,1361 | 0,6755 | 0,1294 |
| R@100 trung bình của CA1 | 0,6765 | 0,1134 | 0,2294 | 0,7352 | 0,1449 | 0,1670 |
| Chênh R@100 trung bình | +0,5797 | −0,3554 | +0,0494 | +0,5991 | −0,5306 | +0,0376 |

Bảng sau chia truy vấn theo kết quả của L1 so với T2, rồi đếm CA1.

| Tập | Nhóm truy vấn (R@100) | n | CA1 hơn / kém L1 | CA1 hơn / kém T2 |
|---|---|---:|---:|---:|
| Chính | L1 hơn T2 | 306 | 163 / 133 | 246 / 40 |
| Chính | L1 bằng T2 | 57 | 30 / 11 | 30 / 11 |
| Chính | L1 kém T2 | 137 | 94 / 34 | 71 / 52 |
| Mở rộng | L1 hơn T2 | 378 | 177 / 160 | 268 / 70 |
| Mở rộng | L1 bằng T2 | 328 | 142 / 82 | 142 / 82 |
| Mở rộng | L1 kém T2 | 294 | 189 / 57 | 140 / 123 |

- Trong 137 truy vấn L1 kém T2 của tập chính, CA1 hơn L1 ở 94 và kém ở 34; CA1 hơn T2 ở 71 và kém T2 ở 52. Trong 294 truy vấn như vậy của tập mở rộng, CA1 hơn L1 ở 189 và kém ở 57; hơn T2 ở 140 và kém T2 ở 123.
- **Bảng này không chứng minh CA sửa đúng lỗi của LSA.** Nhóm "L1 kém T2" được chọn vì L1 thấp *và* T2 cao. Do hồi quy về trung bình, cột so với L1 nghiêng về phía có lợi cho CA1, còn cột so với T2 nghiêng về phía bất lợi.
- Ở các truy vấn L1 đã hơn T2, CA1 vẫn hơn L1 nhiều hơn kém, nhưng sát nhau: 163 so với 133 và 177 so với 160. Ở đây độ lệch do cách chọn thì ngược lại.

Để tránh chọn theo L1, bảng sau chia truy vấn thành ba nhóm theo điểm của T2. Nhóm không được chọn theo điểm của L1 hay của CA1, nên cột so CA1 với L1 không bị lệch kiểu trên. Cột so với T2 thì vẫn lệch: có lợi cho CA1 ở nhóm T2 thấp, bất lợi ở nhóm T2 cao.

| Tập | R@100 của T2 | n | T2 | L1 | H2 | CA1 | CA1 hơn / kém L1 | CA1 hơn / kém T2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Chính | ≤ 0,0625 | 168 | 0,0328 | 0,0611 | 0,0498 | 0,0933 | 93 / 56 | 106 / 30 |
| Chính | 0,0625–0,1400 | 169 | 0,0993 | 0,1438 | 0,1244 | 0,2209 | 97 / 61 | 122 / 37 |
| Chính | > 0,1400 | 163 | 0,2400 | 0,3402 | 0,3109 | 0,3785 | 97 / 61 | 119 / 36 |
| Mở rộng | ≤ 0,0476 | 341 | 0,0179 | 0,0296 | 0,0316 | 0,0571 | 157 / 72 | 175 / 60 |
| Mở rộng | 0,0476–0,1250 | 337 | 0,0824 | 0,0943 | 0,1050 | 0,1480 | 190 / 97 | 195 / 99 |
| Mở rộng | > 0,1250 | 322 | 0,2429 | 0,2718 | 0,2855 | 0,3034 | 161 / 130 | 180 / 116 |

- CA1 hơn L1 nhiều hơn kém ở cả sáu nhóm, và trung bình cũng cao hơn ở cả sáu. Vậy lợi thế của CA1 không chỉ nằm ở truy vấn mà BM25 làm kém.
- Ở nhóm T2 cao nhất của tập mở rộng, hai bên gần nhau nhất: 161 hơn, 130 kém.
- Một ca cực trị để minh hoạ: tiêu đề của tạp chí *Arthroscopy* về cố định gãy mâm chày, 13 bài liên quan. Trong top 100, BM25 tìm được 8, L1 chỉ 1 (ca kém BM25 nhiều nhất của tập mở rộng), CA1 tìm được 12. Đây là một ca được chọn vì cực trị, không đại diện cho cả tập.

### 1.7. Tiêu đề tiếng Đức

Khi đọc danh sách ca thắng của LSA, nhiều tiêu đề là tiếng Đức. Nhóm này được lập **sau khi** thấy kết quả, bằng cách đọc tiêu đề; danh sách DOI ở `results/phan_tich/tieu_de_tieng_duc.csv`. Vì vậy các bảng sau chỉ mô tả và **không dùng để đổi kết luận nào của chương 22**. Chênh của nhóm không kèm CI vì chỉ có 7 và 18 truy vấn, tập trung ở vài tạp chí.

| Cặp, R@100 | Tập | Số tiêu đề tiếng Đức | Chênh nhóm này | Thắng / thua | Chênh phần còn lại [CI 95%] | Chênh toàn bộ | Có mặt trong 10 thắng / 10 thua |
|---|---|---:|---:|---:|---:|---:|---:|
| H2 − T2 | Chính | 7 | +0,1147 | 5 / 0 | +0,0362 [+0,0271; +0,0459] | +0,0373 | 1 / 0 |
| H2 − T2 | Mở rộng | 18 | +0,0882 | 10 / 3 | +0,0249 [+0,0199; +0,0302] | +0,0261 | 2 / 0 |
| L1 − T2 | Chính | 7 | +0,1087 | 4 / 0 | +0,0565 [+0,0408; +0,0740] | +0,0572 | 0 / 0 |
| L1 − T2 | Mở rộng | 18 | +0,2970 | 13 / 2 | +0,0122 [+0,0070; +0,0179] | +0,0173 | 8 / 0 |
| CA1 − L1 | Chính | 7 | −0,0644 | 1 / 4 | +0,0510 [+0,0302; +0,0736] | +0,0494 | 0 / 0 |
| CA1 − L1 | Mở rộng | 18 | −0,2762 | 5 / 13 | +0,0434 [+0,0317; +0,0551] | +0,0376 | 0 / 7 |

| Cặp, nDCG@10 | Tập | Số tiêu đề tiếng Đức | Chênh nhóm này | Thắng / thua | Chênh phần còn lại [CI 95%] | Chênh toàn bộ | Có mặt trong 10 thắng / 10 thua |
|---|---|---:|---:|---:|---:|---:|---:|
| H2 − T2 | Chính | 7 | +0,0734 | 4 / 1 | +0,0150 [+0,0062; +0,0240] | +0,0158 | 1 / 1 |
| H2 − T2 | Mở rộng | 18 | −0,0680 | 5 / 12 | +0,0031 [−0,0016; +0,0082] | +0,0019 | 0 / 1 |
| L1 − T2 | Chính | 7 | +0,0925 | 4 / 1 | −0,0057 [−0,0183; +0,0070] | −0,0044 | 1 / 0 |
| L1 − T2 | Mở rộng | 18 | −0,0456 | 5 / 11 | −0,0128 [−0,0215; −0,0039] | −0,0134 | 1 / 0 |
| CA1 − L1 | Chính | 7 | +0,0084 | 2 / 3 | +0,0587 [+0,0318; +0,0874] | +0,0580 | 0 / 0 |
| CA1 − L1 | Mở rộng | 18 | +0,0091 | 8 / 9 | +0,0174 [+0,0059; +0,0294] | +0,0173 | 0 / 1 |

| Chỉ các tiêu đề tiếng Đức | n | Chỉ số | T2 | L1 | H2 | CA1 |
|---|---:|---|---:|---:|---:|---:|
| Chính | 7 | R@100 | 0,0402 | 0,1489 | 0,1549 | 0,0845 |
| Chính | 7 | nDCG@10 | 0,1547 | 0,2472 | 0,2281 | 0,2556 |
| Mở rộng | 18 | R@100 | 0,1228 | 0,4198 | 0,2110 | 0,1436 |
| Mở rộng | 18 | nDCG@10 | 0,2676 | 0,2220 | 0,1996 | 0,2311 |

- **nDCG@10: bỏ nhóm này ra, chênh của ba cặp gần như không đổi.** Không hiệu nào đổi dấu, và CI chứa 0 hay không vẫn như khi tính trên mọi truy vấn. Vậy các kết luận kiểm định theo nDCG@10 của hai cặp L1 − T2 và CA1 − L1, và điều kiện nDCG@10 của H2 − T2, không dựa vào nhóm này.
- **Ảnh hưởng rõ chỉ ở mức tăng R@100 của LSA gốc trên tập mở rộng.** 18 truy vấn (1,8%) có chênh L1 − T2 trung bình +0,2970 và đóng góp khoảng 31% mức tăng +0,0173 của toàn tập. Phần còn lại vẫn tăng +0,0122, CI trên 0. H2 − T2 ít phụ thuộc hơn: còn +0,0249 thay vì +0,0261.
- **CA1 − L1 ở nhóm này: thấp hơn ở R@100, gần ngang về trung bình ở nDCG@10.** Ở tập mở rộng, chênh R@100 là −0,2762, nhưng chênh nDCG@10 là +0,0091. R@100 của CA1 ở nhóm này (0,1436) thấp hơn L1 (0,4198) nhiều, nhưng vẫn trên BM25 (0,1228). Nói chính xác: CA1 không giữ được mức tăng R@100 rất lớn mà L1 có ở nhóm này.
- **Phần lớn ca CA1 thua L1 không phải tiêu đề tiếng Đức.** Theo R@100, CA1 thua L1 ở 299 truy vấn của tập mở rộng, trong đó chỉ 13 là tiêu đề tiếng Đức. Nhóm này chỉ nổi lên ở các ca thua *nặng nhất*: 7 trong 10.
- Điều LSA nhận ra ở đây có thể là *ngôn ngữ*, không phải chủ đề: các bài tiếng Đức có chung nhóm từ, và chúng tập trung ở vài tạp chí. Chương 13 (mục 5.3) đã nêu đây là nguồn rò rỉ tiềm năng. Ở đó, trên truy vấn phát triển và *k* = 100, các tạp chí nghi ngờ chỉ đóng góp 6–7% tổng chênh. Số ở đây lớn hơn; hai số khác nhau về tập truy vấn, về *k* và về cách lập nhóm (theo tạp chí so với theo tiêu đề), nên không so trực tiếp. Đề tài không lọc ngôn ngữ, để giữ đúng năm quy tắc tạo tập đã định, và không đổi điều đó sau khi thấy số.

### 1.8. Các chiều ẩn nói gì

SVD được tính lại trên **kho** với đúng hàm và tham số của bản khoá, không dùng truy vấn. Bảng liệt kê tám từ (gốc từ sau stemming) có trọng số lớn nhất ở mỗi đầu. Các chiều được chọn trước khi xem: 1–5, 10, 25, 50, 100 và chiều cuối của cấu hình khoá. Dấu của một chiều là tuỳ ý, nên "dương" và "âm" chỉ là hai phía đối nhau. Cột "10 từ lớn nhất" là phần bình phương trọng số mà mười từ mạnh nhất chiếm: càng cao thì chiều càng do ít từ quyết định.

| L1, chính: chiều | σ | 10 từ lớn nhất | Đầu dương | Đầu âm |
|---:|---:|---:|---|---|
| 1 | 10,315 | 8% |  | model, temperatur, structur, effect, field, use, measur, energi |
| 2 | 5,739 | 20% | patient, cell, cancer, tumor, protein, express, activ, gene | magnet, temperatur, field, electron, spin, state, film, energi |
| 3 | 4,723 | 14% | patient, model, equat, wave, method, system, comput, algorithm | film, protein, oxid, substrat, cell, acid, bind, surfac |
| 4 | 4,388 | 19% | film, patient, layer, deposit, thin, temperatur, silicon, anneal | protein, interact, state, bind, spin, calcul, express, coupl |
| 5 | 4,114 | 24% | base, paper, acid, reaction, process, system, design, algorithm | magnet, spin, patient, cancer, tumor, field, state, transit |
| 10 | 3,355 | 14% | frequenc, laser, temperatur, increas, concentr, exercis, pressur, measur | surfac, cluster, galaxi, cancer, film, layer, imag, tumor |
| 25 | 2,747 | 22% | scatter, laser, wave, pressur, gas, metal, ray, densiti | ion, decay, field, strain, dynam, anneal, vibrat, defect |
| 50 | 2,440 | 25% | dope, wave, resist, atom, reson, imag, type, emiss | polar, mode, photon, layer, absorpt, section, cross, phase |
| 100 | 2,184 | 12% | fiber, silicon, reson, nurs, emiss, flow, rate, energi | measur, dope, carbon, network, particl, equat, molecul, beam |

| CA1, chính: chiều | σ | 10 từ lớn nhất | Đầu dương | Đầu âm |
|---:|---:|---:|---|---|
| 1 | 0,798 | 22% | patient, use, result, cancer, measur, studi, time, cell | biologisch, komplex, lösung, chemisch, organisch, methoden, proteinen, zwei |
| 2 | 0,716 | 41% | biologisch, chemisch, proteinen, organisch, methoden, wichtigsten, seit, nahezu | umlagerung, überraschend, sigmatrop, folg, ergebni, umlagerungen, erst, ungesättigt |
| 3 | 0,692 | 38% | zwei, kupfer, additionen, nahezu, erhöht, wurden, licht, katalytisch | chemisch, beispiel, proteinen, organisch, biologisch, erst, anwendung, verständni |
| 4 | 0,680 | 16% | zwei, verknüpfung, erhöht, beim, konnt, thermisch, vollständig, gelang | nahezu, kupfer, patient, kürzlich, katalytisch, cell, enantioselekt, additionen |
| 5 | 0,678 | 35% | nahezu, kupfer, katalytisch, kürzlich, enantioselekt, additionen, seit, methoden | zwei, glycerin, verknüpfung, erhöht, beim, thermisch, konnt, vollständig |
| 10 | 0,614 | 7% | patient, year, nurs, keimbildung, month, seit, chemotherapi, molekular | protein, bind, activ, acid, cell, phosphoryl, beta, enzym |
| 25 | 0,520 | 28% | festkörper, gering, bestimmten, liefert, spektren, koordin, funktionalisierten, hochaufgelöst | supramolekularen, verhalten, anschließend, lützen, magnifi, molekular, beim, liefern |
| 50 | 0,468 | 28% | logist, allianc, game, commerc, parti, ichi, watanab, pollen | grind, alken, dresser, ermöglichen, dress, große, vmat, effekt |
| 100 | 0,432 | 31% | pyrazol, bottl, tfa, hfac, aromatisch, rsv, trifluoroethyl, polyp | dmso, palsi, int, pao, gga, oculomotor, paralysi, dune |

| L1, mở rộng: chiều | σ | 10 từ lớn nhất | Đầu dương | Đầu âm |
|---:|---:|---:|---|---|
| 1 | 13,834 | 7% |  | model, use, effect, system, measur, cell, studi, structur |
| 2 | 7,933 | 15% | patient, cell, cancer, diseas, tumor, express, protein, gene | electron, temperatur, magnet, energi, field, film, optic, calcul |
| 3 | 6,530 | 18% | patient, year, clinic, method, risk, age, case, problem | cell, protein, activ, bind, express, acid, gene, inhibit |
| 4 | 5,637 | 18% | film, patient, temperatur, oxid, deposit, thin, layer, metal | express, model, equat, protein, gene, system, wave, cell |
| 5 | 5,267 | 15% | magnet, spin, patient, field, reson, electron, wave, transit | base, reaction, paper, design, acid, process, algorithm, synthesi |
| 10 | 4,342 | 26% | magnet, spin, field, ferromagnet, research, chang, polar, subject | cancer, tumor, equat, cell, patient, model, reaction, surviv |
| 25 | 3,543 | 18% | infect, virus, film, bond, hiv, antibodi, experiment, vibrat | ion, ray, particl, diffract, electron, phase, crystal, imag |
| 50 | 3,076 | 20% | metal, particl, film, size, nanoparticl, flow, imag, plant | quantum, polym, layer, network, plasma, wave, strain, carbon |
| 100 | 2,739 | 15% | power, sampl, nonlinear, self, theori, diffus, densiti, solar | cluster, model, nois, express, predict, synthesi, growth, correl |
| 800 | 1,801 | 5% | post, examin, semiconductor, silica, visual, neutral, bladder, disord | precursor, converg, particip, zero, mediat, includ, reach, amino |

| CA1, mở rộng: chiều | σ | 10 từ lớn nhất | Đầu dương | Đầu âm |
|---:|---:|---:|---|---|
| 1 | 0,867 | 8% | use, result, effect, cell, model, measur, increas, differ | patienten, wurden, wurd, mittel, beim, sowi, untersuchung, bzw |
| 2 | 0,773 | 86% | patienten, wurden, wurd, beim, mittel, fällen, komplex, teil | wochenschr, dtsch, besonder, berücksichtigung, vergleichend, verbindung, monat, januar |
| 3 | 0,739 | 32% | verbindung, dtsch, wochenschr, selekt, med, sulfiden, behandlung, luftweg | une, por, chez, coloscopi, dan, été, les, pacient |
| 4 | 0,718 | 40% | por, pacient, cribado, edad, las, ambulatoria, seguimiento, endoscopia | une, coloscopi, chez, été, dan, les, était, examen |
| 5 | 0,708 | 20% | selekt, sulfiden, verbindung, katalysatoren, salz, festkörper, erwiesen, definiert | patienten, monat, jahr, mittel, befund, besonder, vergleichend, berücksichtigung |
| 10 | 0,636 | 23% | gao, salz, luftweg, behandlung, salzen, umlagerung, verbindung, dtsch | festkörper, organisch, organischen, bindung, besonder, berücksichtigung, konkurrieren, vergleichend |
| 25 | 0,585 | 21% | dfg, salzen, salz, gemacht, wissenschaft, angegeben, supramolekularen, nebst | dibenzoyl, valin, tartrat, konstitut, gewonnen, schwefel, optisch, phenylalanin |
| 50 | 0,538 | 9% | intestinalen, gvhd, inzidenz, sekundär, konstitut, zell, bindung, akuten | cholangiographi, chemisch, beispiel, gezeigt, antikörp, versucht, bild, dithian |
| 100 | 0,478 | 14% | nov, brasiliensi, genus, ribeiro, comb, redescrib, polymeren, brook | beurteilung, oktaedrisch, synth, calv, schmerz, entwickelt, flavon, reih |
| 300 | 0,396 | 13% | dune, insp, steganographi, insb, znte, cryptographi, vzv, mulch | cerebello, dakota, stratigraphi, erratum, sox, ting, zagoraiou, sperm |

- **LSA: các chiều đầu là lĩnh vực.** Ở cả hai tập, chiều 1 có mọi từ cùng dấu, tức là hướng chung của cả kho, không phân biệt chủ đề. Chiều 2 tách y sinh ("patient", "cell", "cancer") khỏi vật lý ("magnet", "temperatur", "electron"). Chiều 3–5 tách tiếp phương pháp tính toán, hoá sinh, vật liệu, lâm sàng.
- **LSA: các chiều sau khó đặt tên.** Từ chiều 10 trở đi, hai đầu thường trộn nhiều lĩnh vực. Ở chiều 800 của tập mở rộng, mười từ mạnh nhất chỉ chiếm khoảng 5% và không tạo thành chủ đề nào. Nên coi chúng là hướng toán học, không phải "chủ đề".
- **CA: các chiều đầu là ngôn ngữ.** Ở tập chính, một hoặc cả hai đầu của năm chiều đầu là từ tiếng Đức. Ở tập mở rộng, chiều 1 và 2 cũng vậy, còn chiều 3 và 4 tách thêm tiếng Pháp và tiếng Tây Ban Nha. Có chiều chỉ do vài từ quyết định: ở chiều 2 của tập mở rộng, mười từ chiếm 86%.
- Điều này hợp với cách CA được xây dựng: nó chia cho căn của tổng hàng và tổng cột, nên một nhóm nhỏ bài dùng chung nhóm từ hiếm được đẩy lên thành trục mạnh. Có thể nghĩ rằng CA vì thế cần nhiều chiều hơn mới đến phần chủ đề, và đó là lý do CA1 ở *k* = 100 kém L1 trên tập mở rộng nhưng hơn ở *k* = 300 (mục 2.2). Nhưng tập chính là phản ví dụ: năm chiều đầu của nó cũng là tiếng Đức mà *k* = 100 lại tốt nhất cho CA1. Giả thuyết này chưa kiểm.
- **Có chiều riêng cho tiếng Đức không đồng nghĩa truy vấn tiếng Đức được R@100 cao**: ở mục 1.7, R@100 của CA1 ở nhóm này thấp hơn L1. Chưa đo vì sao.
- Từ gốc là đầu ra của bộ stemming tiếng Anh, nên từ tiếng Đức, Pháp, Tây Ban Nha ở đây chỉ bị cắt đuôi một cách máy móc.

## 2. Trả lời câu hỏi nghiên cứu

### 2.1. Bảng trả lời giả thuyết

| Mức bằng chứng | Nghĩa |
|---|---|
| Kiểm định, cặp chính (m = 4) | Trên tập kiểm thử, cặp và chỉ số khai báo trước, chấm một lần, Holm trên bốn cặp trong từng tập. Mức mạnh nhất của đề tài |
| Kiểm định, cặp bổ trợ (m = 2) | Như trên, nhưng thuộc họ bổ trợ gồm hai cặp về CA, hiệu chỉnh riêng |
| Tập kiểm thử: mô tả | Có CI theo cụm, nhưng không thuộc họ kiểm định, không kết luận đạt hay không đạt. Gồm cả chỉ số *khác* chỉ số khai báo của một cặp |
| Mô tả, tập phát triển | Đo trên truy vấn đã dùng để chọn tham số |
| Kiểm tra số học | Tính chất của thuật toán trên một ma trận cụ thể, không cần nhãn liên quan |

| Giả thuyết | Trả lời | Số chính | Mức bằng chứng | Nguồn |
|---|---|---|---|---|
| H1 | **Được số liệu phát triển ủng hộ, chưa kiểm trên tập kiểm thử.** Sai số giảm ở mọi *k*. Có phản ví dụ rõ cho ý "sai số nhỏ nhất thì tìm kiếm tốt nhất": R@100 của L1 ở tập chính. Không phải chỉ số và tập nào cũng vậy: nDCG@10 của L1 ở tập mở rộng tốt nhất ở *k* = 800, sai số nhỏ nhất trong lưới | Sai số khi *k* từ 100 lên 800: chính 0,9221 → 0,6979, mở rộng 0,9399 → 0,7783. L1, *k* = 100 trừ *k* = 800, R@100: chính +0,0434 [+0,0305; +0,0577], mở rộng +0,0073 [−0,0015; +0,0152]; nDCG@10: chính +0,0056 [−0,0158; +0,0281], mở rộng −0,0166 [−0,0259; −0,0076] | Mô tả, tập phát triển; phần sai số là kiểm tra số học | Mục 2.2; report/11, 13, 15 |
| H2a | **Được xác nhận** ở cả hai tập | T2 − T1, nDCG@10: chính +0,0191 [+0,0073; +0,0312], p Holm 0,0111; mở rộng +0,0092 [+0,0028; +0,0156], p Holm 0,0128 | Tập kiểm thử: kiểm định, cặp chính (m = 4) | Mục 2.3; report/22 mục 3 |
| H2b | **Chỉ được một phần**: đạt ở tập mở rộng (với *k* ≤ 800), chưa đủ bằng chứng ở tập chính | T2 − L1, nDCG@10: chính +0,0044 [−0,0088; +0,0173], p Holm 0,5320; mở rộng +0,0134 [+0,0047; +0,0221], p Holm 0,0084 | Tập kiểm thử: kiểm định, cặp chính (m = 4) | Mục 2.3; report/22 mục 3 |
| H2c | **Bổ trợ, không kết luận đạt hay không đạt.** nDCG@10: với *k* chọn riêng cho từng chế độ, khoảng cách hẹp lại ở tập mở rộng, chưa rõ ở tập chính; với *k* = 100 cố định, CI trên 0 ở cả hai tập. R@100: khi có tóm tắt LSA đứng trên BM25, nên đây là vượt lên, không phải hẹp lại | Mức giảm của T2 − L1 khi thêm tóm tắt. nDCG@10, *k* chọn: chính +0,0111 [−0,0067; +0,0285], mở rộng +0,0187 [+0,0095; +0,0281]; *k* = 100: chính +0,0546 [+0,0325; +0,0773], mở rộng +0,0295 [+0,0170; +0,0423]. R@100, *k* chọn: chính +0,0561 [+0,0413; +0,0723], mở rộng +0,0250 [+0,0176; +0,0338]. R@100 của T2 / L1 khi chỉ có tiêu đề: chính 0,0850 / 0,0870, mở rộng 0,0775 / 0,0710; khi có tóm tắt: chính 0,1228 / 0,1808, mở rộng 0,1129 / 0,1314 | Tập kiểm thử: mô tả | Mục 2.3; report/22 mục 5.2 |
| H3 | **Được xác nhận** ở cả hai tập, so với BM25 riêng. Điều kiện về nDCG@10 ở tập mở rộng chỉ thoả sát | H2 − T2, R@100: chính +0,0373 [+0,0281; +0,0468], p Holm 0,0004; mở rộng +0,0261 [+0,0210; +0,0316], p Holm 0,0004; cận dưới CI của nDCG@10: chính +0,0070, mở rộng −0,0031 (ngưỡng −0,005) | Tập kiểm thử: kiểm định, cặp chính (m = 4) | Mục 2.4; report/22 mục 3 |
| H4a | **Đúng trong phép đo**, khi lấy thẳng 100 giá trị lớn nhất mà không lọc bản sao | Seed 0, 1.000 bước, không tái trực giao: mất trực giao 0,95, đúng 2/100 giá trị, 98 bản sao; có tái trực giao: 8,9·10⁻¹⁶, 100/100, 0 bản sao; thời gian 3,55 s so với 27,7 s. Seed 1–4, chỉ chạy bản không tái trực giao: 97–98 bản sao | Kiểm tra số học, một ma trận | Mục 2.5; report/11 mục N2 |
| H4b | **Đúng** ở tập chính, *k* = 100; không kiểm trực tiếp được ở tập mở rộng | S2: 4,27 s so với 153 s (36 lần; N4 hướng 2), chỉ số trùng S0 tới 4 chữ số | Mô tả, tập phát triển | Mục 2.5; report/10, 17 |
| H4c | **Đúng** | Lệch σ lớn nhất 4,7·10⁻¹⁴ (ngưỡng 10⁻¹⁰); gộp nhanh hơn 175 lần (*k* = 100) và 339 lần (*k* = 10) | Kiểm tra số học | Mục 2.5; report/11 mục N9 |

**Giả thuyết hoặc cặp chưa được xác nhận.** "Chưa đủ bằng chứng" nghĩa là dữ liệu này không phân biệt được hai phương pháp. Nó không có nghĩa là hai phương pháp như nhau.

| Cặp | Tập | Chỉ số | Chênh [CI 95%] | p Holm | Kết luận |
|---|---|---|---:|---:|---|
| T2 − L1 | Chính | nDCG@10 | +0,0044 [−0,0088; +0,0173] | 0,5320 | chưa đủ bằng chứng |
| H2 − H1 | Chính | nDCG@10 | +0,0093 [−0,0003; +0,0193] | 0,1620 | chưa đủ bằng chứng |
| H2 − H1 | Mở rộng | nDCG@10 | −0,0005 [−0,0058; +0,0048] | 0,8629 | chưa đủ bằng chứng |

### 2.2. RQ1: số chiều *k*, sai số và chất lượng

**Trả lời ngắn.** Tăng *k* luôn làm xấp xỉ chính xác hơn, nhưng trên truy vấn phát triển không luôn làm tìm kiếm tốt hơn. Vì vậy phải chọn *k* bằng chất lượng truy hồi, không chọn bằng sai số. Điều này chưa kiểm trên tập kiểm thử.

| Tập (truy vấn phát triển) | *k* | Sai số Frobenius của tf×idf | L1 nDCG@10 | L1 R@100 | CA1 nDCG@10 | CA1 R@100 |
|---|---:|---:|---:|---:|---:|---:|
| Chính | 100 | 0,9221 | 0,1931 | 0,1853 | 0,2218 | 0,2154 |
| Chính | 200 | 0,8796 | 0,1910 | 0,1722 | 0,2166 | 0,2069 |
| Chính | 300 | 0,8428 | 0,1930 | 0,1619 | 0,2191 | 0,1975 |
| Chính | 500 | 0,7789 | 0,1862 | 0,1514 | 0,2099 | 0,1806 |
| Chính | 800 | 0,6979 | 0,1875 | 0,1419 | 0,1962 | 0,1628 |
| Mở rộng | 100 | 0,9399 | 0,1010 | 0,1352 | 0,0929 | 0,1276 |
| Mở rộng | 200 | 0,9091 | 0,1062 | 0,1360 | 0,1200 | 0,1650 |
| Mở rộng | 300 | 0,8826 | 0,1113 | 0,1346 | 0,1303 | 0,1733 |
| Mở rộng | 500 | 0,8365 | 0,1145 | 0,1319 | 0,1255 | 0,1698 |
| Mở rộng | 800 | 0,7783 | 0,1176 | 0,1279 | 0,1186 | 0,1567 |

| Tập (truy vấn phát triển) | Phương pháp | Hiệu hai *k* | nDCG@10 [CI 95%] | R@100 [CI 95%] |
|---|---|---|---:|---:|
| Chính | L1 | 100 − 800 | +0,0056 [−0,0158; +0,0281] | +0,0434 [+0,0305; +0,0577] |
| Chính | L1 | 300 − 800 | +0,0055 [−0,0055; +0,0161] | +0,0200 [+0,0132; +0,0277] |
| Chính | CA1 | 100 − 800 | +0,0256 [+0,0058; +0,0459] | +0,0526 [+0,0344; +0,0716] |
| Chính | CA1 | 300 − 800 | +0,0229 [+0,0104; +0,0362] | +0,0347 [+0,0262; +0,0434] |
| Mở rộng | L1 | 100 − 800 | −0,0166 [−0,0259; −0,0076] | +0,0073 [−0,0015; +0,0152] |
| Mở rộng | L1 | 300 − 800 | −0,0063 [−0,0121; −0,0007] | +0,0067 [+0,0023; +0,0110] |
| Mở rộng | CA1 | 100 − 800 | −0,0258 [−0,0392; −0,0131] | −0,0291 [−0,0436; −0,0147] |
| Mở rộng | CA1 | 300 − 800 | +0,0116 [+0,0044; +0,0190] | +0,0167 [+0,0094; +0,0242] |

- **Sai số** giảm ở mọi bước của *k*. Đây là hệ quả của định lý Eckart–Young, phép đo chỉ xác nhận mã tính đúng. Phổ giảm chậm: ở *k* = 800, sai số tương đối vẫn là 0,6979 và 0,7783 (Hình 2 ở mục 3).
- **L1, tập chính:** R@100 cao nhất ở *k* = 100, nơi sai số *lớn nhất* trong lưới, và giảm đều khi *k* tăng. Chênh so với *k* = 800 là +0,0434, CI trên 0. Với nDCG@10, *k* = 100 cũng cao nhất nhưng CI của chênh chứa 0.
- **L1, tập mở rộng:** nDCG@10 tăng đều và cao nhất ở *k* = 800, nơi sai số nhỏ nhất trong lưới. Vế "không tốt nhất ở sai số nhỏ nhất" **không** thấy ở đây. R@100 thì cao nhất ở *k* = 200, nhưng chênh giữa các *k* nhỏ.
- *k* = 800 là biên trên của lưới, nên chưa biết nDCG@10 của L1 ở tập mở rộng đạt đỉnh ở đâu.
- **CA1** (bổ sung; giả thuyết viết cho LSA) tốt nhất ở *k* = 100 (tập chính) và *k* = 300 (tập mở rộng), đều hơn *k* = 800 với CI trên 0. Cột sai số trong bảng là của ma trận tf×idf, không áp dụng cho CA.
- Bằng chứng thêm ở cùng một *k*: S3 với *q* = 2 có σ sai khoảng 11% nhưng nDCG@10 của L1 cao hơn SVD chính xác ở mọi seed. R@100 thì thấp hơn về trung bình, có seed cao hơn (mục 2.5). Xấp xỉ tốt hơn không đồng nghĩa tìm kiếm tốt hơn.

*k* tốt nhất được nhìn thấy trên chính các truy vấn này, nên CI của "tốt nhất trừ *k* = 800" hơi lạc quan. Tập kiểm thử không chấm đủ lưới *k*.

### 2.3. RQ2: LSA so với TF-IDF và BM25

**Trả lời ngắn.** BM25 hơn TF-IDF. Ở đầu danh sách (nDCG@10), LSA gốc kém BM25 tại tập mở rộng (*k* ≤ 800), chưa đủ bằng chứng ở tập chính. LSA tìm được nhiều bài cùng tạp chí hơn trong top 100 (mô tả). Có tóm tắt thì LSA khá lên so với BM25 (mô tả).

- **Giả thuyết H2a** đạt ở cả hai tập: +0,0191 và +0,0092 nDCG@10.
- **Giả thuyết H2b chỉ được một phần.** Ở tập chính, chênh +0,0044 với CI [−0,0088; +0,0173]: chưa đủ bằng chứng. Ở tập mở rộng, chênh +0,0134, đạt. Kết luận này chỉ cho *k* ≤ 800: L1 dùng đúng biên trên của lưới và có thể chưa đạt đỉnh, điều này bất lợi cho LSA.
- **Về R@100, thứ tự đảo lại.** LSA hơn BM25 +0,0572 (chính) và +0,0173 (mở rộng). Giả thuyết H2b viết cho nDCG@10, nên không mâu thuẫn. Nhưng nói gọn "LSA kém BM25" là sai.
- **Giả thuyết H2c** là bổ trợ. Với nDCG@10 và *k* chọn riêng cho từng chế độ, khoảng cách BM25 − LSA hẹp lại khi thêm tóm tắt: rõ ở tập mở rộng (+0,0187), chưa rõ ở tập chính (CI chứa 0). Khi cố định *k* = 100, CI trên 0 ở cả hai tập (+0,0546 và +0,0295). Vậy câu trả lời ở tập chính phụ thuộc cách chọn *k*.
- Với R@100, từ "hẹp lại" không đúng. Khi chỉ có tiêu đề, hai phương pháp gần ngang nhau ở tập chính, và LSA kém một chút ở tập mở rộng. Khi có tóm tắt, LSA vượt lên trên ở cả hai tập.
- Phép so có và không có tóm tắt (E1) đổi cùng lúc cả từ vựng lẫn ngưỡng bỏ từ phổ biến (chương 22, mục 5.2). Vì vậy không quy hết phần cải thiện cho riêng tóm tắt.

### 2.4. RQ3: kết hợp LSA với BM25

**Trả lời ngắn.** Có, nếu mục tiêu là tìm được nhiều bài liên quan hơn trong top 100. Chưa đủ bằng chứng kết hợp giúp top 10 ở tập mở rộng.

- **Giả thuyết H3 đạt ở cả hai tập**: R@100 tăng +0,0373 và +0,0261. Điều kiện nDCG@10 thoả rộng ở tập chính (cận dưới +0,0070) và thoả sát ở tập mở rộng (−0,0031, ngưỡng −0,005).
- **Chưa đủ bằng chứng rằng nên ghép LSA với BM25 thay vì với TF-IDF** (cặp H2 − H1, nDCG@10, cả hai tập). Về R@100, trung bình của H1 còn cao hơn H2 ở cả hai tập (chương 22).
- **H2 không phải cách dùng LSA tốt nhất cho R@100 ở tập chính**: R@100 của H2 là 0,1601, của L1 là 0,1800. H2 đổi một phần R@100 lấy nDCG@10.

### 2.5. RQ4: thuật toán SVD và tối ưu tính toán

**Trả lời ngắn.** GKL có tái trực giao (S2), tính đúng số chiều cần dùng, cho cùng kết quả với SVD đặc và nhanh hơn hàng chục lần ở *k* = 100. Gộp bản sao có trọng số nhanh hơn hàng trăm lần trên dữ liệu 103 GB mà không đổi giá trị kỳ dị quá mức làm tròn.

**Giả thuyết H4a** (N2, chương 11). Trên ma trận tập chính, seed 0, bỏ tái trực giao thì cơ sở mất trực giao trên 0,1 sau 16 bước. Sau 1.000 bước, trong 100 giá trị lớn nhất chỉ có 2 giá trị kỳ dị thật khác nhau, 98 giá trị là bản sao. Có tái trực giao thì đúng cả 100. Giá phải trả là thời gian gấp khoảng 8 lần cho cùng số bước.

- Bản có tái trực giao chỉ chạy với seed 0. Seed 1–4 chỉ chạy bản không tái trực giao, và cho 97–98 bản sao.
- Kết luận áp dụng khi lấy *thẳng* 100 giá trị lớn nhất. Nếu có bước nhận ra và lọc bản sao thì GKL không tái trực giao vẫn có thể dùng được; đề tài không đo cách đó.
- Đo trên một ma trận. Chương 8 có thêm phép đo trên ma trận 103 GB đã gộp.

**Giả thuyết H4b** (N4 hướng 2, chương 17). "Đạt" nghĩa là nDCG@10 và R@100 không giảm quá 0,002 so với S0 ở mọi seed.

| Tập chính, *k* = 100 | Thời gian | Nhanh hơn S0 (lần) | Sai số σ | L1 nDCG@10, seed xấu nhất | L1 R@100, seed xấu nhất | Không giảm quá 0,002 ở mọi seed (L1 / H2) |
|---|---:|---:|---:|---:|---:|---|
| S0 (SVD đặc, toàn phổ) | 153 s | 1 | – | – | – | – |
| S1 (lặp không gian con), ε = 10⁻⁴ | 8,23 s | 19 | 5,1·10⁻⁴ | −0,0005 | −0,0002 | đạt / đạt |
| S2 (GKL có tái trực giao) | 4,27 s | 36 | 2,9·10⁻¹⁵ | 0,0000 | 0,0000 | đạt / đạt |
| S6 (Krylov khối), *b* = 20, *q* = 18 | 1,32 s | 116 | 3,4·10⁻³ | −0,0025 | −0,0003 | không / đạt |
| S3 (ngẫu nhiên), *q* = 2 | 0,93 s | 164 | 1,1·10⁻¹ | +0,0047 | −0,0042 | không / không |
| S3 (ngẫu nhiên), *q* = 0 | 0,19 s | 822 | 4,2·10⁻¹ | −0,0286 | −0,0667 | không / không |

- S2 và S1 đều đạt và nhanh hơn hơn 10 lần. S2 vừa nhanh hơn S1 vừa chính xác đến mức máy, nên là câu trả lời chính.
- S3 nhanh nhất nhưng không đạt: với *q* = 2, có seed làm R@100 giảm quá ngưỡng; với *q* = 0, cả hai chỉ số giảm mạnh. S6 đạt với H2, không đạt với L1 vì một seed.
- **Giới hạn thứ nhất:** hệ số phụ thuộc *k*. Trong cùng một lượt đo khác (N1, chương 10), S2 nhanh hơn SVD đặc 42 lần ở *k* = 100 nhưng chỉ 6 lần ở *k* = 300. S0 tính toàn bộ phổ nên thời gian của nó không đổi theo *k*.
- **Giới hạn thứ hai:** mã chấm chính thức chạy S2 ở *k* = 800 rồi cắt. Ở tập chính, N5 ghi 139 s cho cách đó và 3,46 s khi tính đúng *k* = 100. Đề tài không đo S0 trong cùng lượt với S2 *k* = 800, nên không báo hệ số. Hệ số hàng chục lần chỉ áp dụng khi tính đúng *k* cần dùng.
- **Giới hạn thứ ba:** ở tập mở rộng, SVD đặc vượt giới hạn bộ nhớ 6 GiB nên không chạy được. Không có mốc để kiểm H4b trực tiếp ở đó.

**Giả thuyết H4c** (N9, chương 11). So cùng một thuật toán ngẫu nhiên, cùng ma trận khởi đầu, trên 232.005.846 hàng không gộp và 157.173 hàng đã gộp.

| Tiêu đề của toàn bộ 103 GB | Không gộp | Gộp có trọng số | Nhanh hơn (lần) | Lệch σ tương đối lớn nhất | Truy vấn trùng tập top 10 |
|---|---:|---:|---:|---:|---:|
| *k* = 10 | 111 s | 0,33 s | 339 | 4,7·10⁻¹⁴ | 1.000 / 1.000 |
| *k* = 100 | 479 s | 2,73 s | 175 | 2,8·10⁻¹⁴ | 999 / 1.000 |

Hai cách cho cùng giá trị kỳ dị tới sai số làm tròn. Truy vấn duy nhất khác tập top 10 là do hoà điểm. Đây là phép kiểm "gộp có đúng không", không phải phép kiểm "SVD này chính xác không": bản thân thuật toán ngẫu nhiên ở *k* = 100 còn lệch nghiệm đúng tới khoảng 16% (chương 11).

## 3. Rà soát hình và bảng

| Hình đề cương 5.7 dự kiến | Trạng thái | File, chương |
|---|---|---|
| Phổ giá trị kỳ dị | Trước đây thiếu, nay đã vẽ (Hình 2) | `results/phan_tich/pho_gia_tri_ky_di.png`, chương này |
| nDCG@10 và R@100 theo *k* | Có, trên truy vấn phát triển | `results/l1/l1_theo_k_phat_trien.png`, chương 13 |
| R@100 theo α | Có, trên truy vấn phát triển | `results/ket_hop/h2_theo_alpha_phat_trien.png`, chương 14 |
| Mất trực giao theo số bước GKL | Có | `results/n2/n2_mat_truc_giao.png`, chương 11 |
| Thời gian theo sai số của các thuật toán SVD | Có | `results/n1/n1_danh_doi_chinh.png`, `n1_danh_doi_mo_rong.png`, chương 10; `results/n4/n4_huong2_thoi_gian_sai_so.png`, chương 17 |

![Hình 2. Phổ giá trị kỳ dị của LSA và CA, sai số theo k](../results/phan_tich/pho_gia_tri_ky_di.png)

*Hình 2. Trái: 800 giá trị kỳ dị đầu của ma trận tf×idf (LSA). Giữa: của ma trận CA. Phải: sai số tương đối ‖A − Aₖ‖ / ‖A‖ của LSA khi giữ k chiều, với A là ma trận tf×idf, Aₖ là xấp xỉ hạng k, ‖·‖ là chuẩn Frobenius. Nét liền là tập chính, nét đứt là tập mở rộng.*

Phổ của ma trận tf×idf giảm nhanh ở vài chiều đầu rồi giảm rất chậm, không có điểm gãy rõ. Vì vậy phổ không chỉ ra một *k* tự nhiên, khớp với kết luận của RQ1. Hai hình bên trái có trục tung khác nhau, vì LSA và CA phân tích hai ma trận khác nhau; không so σ của chúng với nhau.

**Rà soát 28 hình có trong `results/` trước ngày 21.** Không file nào hỏng. Những hình có lỗi trình bày và vẽ lại được từ json đã lưu thì đã vẽ lại; không đo lại gì. Toạ độ mọi điểm, đường, cột và thanh sai số của 15 hình do các script này vẽ được so giữa bản cũ và bản mới: trùng khớp hết. Một trong 15 hình (`n10_qr_dieu_kien.png`) không cần sửa.

| Hình | Vấn đề | Xử lý |
|---|---|---|
| `n1_danh_doi_chinh.png`, `n1_danh_doi_mo_rong.png` | Nhãn không dấu; nhãn đè trục và đè nhau | Đã vẽ lại |
| `n4_huong3_danh_doi.png` | Nhãn đè nhau, có nhãn không dấu | Đã vẽ lại, nhãn đưa ra lề phải |
| `n2_nang_luong.png` | Thiếu nhãn trục tung | Đã vẽ lại |
| `n2_mat_truc_giao.png` | Chú giải che một phần đường cong | Đã vẽ lại, chú giải đưa xuống dưới |
| `s1_hoi_tu.png` | Chữ dọc đè lên đường | Đã vẽ lại, đưa vào chú giải |
| `s2_sigma_ma.png`, `n4_huong2_thoi_gian_sai_so.png` | Chú giải sát đường, nhãn đè nhau, số dạng 1e-06 | Đã vẽ lại |
| `s3_s6_vuot_theo_q.png`, `n9_lech_sigma.png`, `n4_huong1_bo_nho.png`, `n4_huong5_bam.png`, `n4_huong7_tang_toc.png`, `l1_theo_k_co_k50_phat_trien.png` | Dấu chấm thập phân | Đã vẽ lại với dấu phẩy |
| `l1_theo_k_phat_trien.png`, `l2_theo_k_phat_trien.png`, `h2_theo_alpha_phat_trien.png`, `e1_phat_trien.png`, `ca1_theo_k_phat_trien.png`, `ca2_theo_alpha_phat_trien.png` | Dấu chấm thập phân | Để nguyên: script vẽ nằm trong danh sách file đã khoá trước khi chấm |
| Bốn hình của chương 5, ba hình của chương 22, `n10_qr_dieu_kien.png` | Không thấy lỗi | Để nguyên |
| `l1_theo_k_co_k50_phat_trien.png`, `l2_theo_k_phat_trien.png` | Có file nhưng chưa chương nào nhắc tới | Còn lại, xử lý khi ghép báo cáo |

## 4. Hạn chế

- **Nhãn thay thế.** "Cùng tạp chí" không phải "cùng chủ đề". Mục 1.7 cho thấy ngôn ngữ của tiêu đề cũng có thể được thưởng.
- **Phân tích lỗi là sau khi có kết quả.** Các quan hệ ở mục 1.4 yếu và chưa kiểm trên truy vấn mới. Nhóm tiếng Đức lập bằng một lần đọc tiêu đề, chưa có lần kiểm độc lập.
- **Chia nhóm theo điểm của một phương pháp gây lệch.** Các bảng ở mục 1.3, 1.5 và 1.6 chịu hồi quy về trung bình, nên không dùng làm bằng chứng phương pháp này sửa lỗi của phương pháp kia.
- **Đặc điểm từ chung dùng nhãn liên quan**, nên không tính được khi tìm kiếm thật. Nó giúp hiểu kết quả, không dùng để chọn phương pháp cho từng truy vấn.
- **Hai tập không độc lập**: 4.631 bài chung trong kho. Mẫu hình giống nhau ở hai tập là một bằng chứng yếu hơn vẻ ngoài.
- **H2b chỉ cho *k* ≤ 800.** Phân tích độ nhạy theo *k* chỉ có trên truy vấn phát triển.
- **Thời gian** đo trên một laptop, ở nhiều lượt khác nhau. Vài số chỉ đo một lần (S0 ở N4 hướng 2, S2 *k* = 800 ở N5, SVD của CA trong mỗi lượt). Không so số giây và không nhân hệ số giữa hai lượt.

## 5. LSA và các cải tiến: được gì, mất gì

Chất lượng lấy từ tập kiểm thử. Thời gian SVD là số đo ở lượt chạy trên truy vấn *phát triển* (`results/ca/ca_phat_trien.json`), **không phải của lượt chấm kiểm thử**. Mã chính thức luôn tính *k* = 800 rồi cắt, nên cột này không đổi theo *k* của phương pháp. Bộ nhớ là kích thước mảng float64: toạ độ tài liệu ($n\times k$) cộng ma trận phía từ ($m\times k$), và ma trận trọng số BM25 dạng CSR nếu phương pháp cần.

| Tập chính | nDCG@10 (so T2) | R@100 (so T2) | SVD *k* = 800, đo ở lượt phát triển | Bộ nhớ khi chấm, MiB (tài liệu + từ) |
|---|---:|---:|---:|---:|
| T2 (BM25) | 0,2014 (mốc) | 0,1228 (mốc) | không cần | 3,7 (BM25) |
| L1 (LSA, *k* = 100) | 0,1971 (−0,0044) | 0,1800 (+0,0572) | 139 s | 4,2 + 8,6 |
| H2 (BM25 + LSA, *k* = 100) | 0,2173 (+0,0158) | 0,1601 (+0,0373) | 139 s | 4,2 + 8,6 + 3,7 (BM25) |
| CA1 (CA, *k* = 100) | 0,2550 (+0,0536) | 0,2294 (+0,1066) | 199 s | 4,2 + 8,6 |
| CA2 (BM25 + CA, *k* = 100) | 0,2417 (+0,0402) | 0,2016 (+0,0787) | 199 s | 4,2 + 8,6 + 3,7 (BM25) |

| Tập mở rộng | nDCG@10 (so T2) | R@100 (so T2) | SVD *k* = 800, đo ở lượt phát triển | Bộ nhớ khi chấm, MiB (tài liệu + từ) |
|---|---:|---:|---:|---:|
| T2 (BM25) | 0,1184 (mốc) | 0,1121 (mốc) | không cần | 8,3 (BM25) |
| L1 (LSA, *k* = 800) | 0,1050 (−0,0134) | 0,1294 (+0,0173) | 251 s | 71,3 + 125,9 |
| H2 (BM25 + LSA, *k* = 100) | 0,1203 (+0,0019) | 0,1381 (+0,0261) | 251 s | 8,9 + 15,7 + 8,3 (BM25) |
| CA1 (CA, *k* = 300) | 0,1222 (+0,0038) | 0,1670 (+0,0550) | 384 s | 26,7 + 47,2 |
| CA2 (BM25 + CA, *k* = 300) | 0,1345 (+0,0161) | 0,1607 (+0,0486) | 384 s | 26,7 + 47,2 + 8,3 (BM25) |

Số giây ở trên chỉ là một lượt. SVD của CA và của LSA đã chạy ba lượt với cùng mã, cùng ma trận:

| Tập | Lượt chạy, S2, *k* = 800 | LSA | CA | LSA, số bước GKL | CA, số bước GKL |
|---|---|---:|---:|---:|---:|
| Chính | Lượt đầu, chương 15 | 154 s | 204 s | không ghi | không ghi |
| Chính | Lượt cuối, chương 15 (`ca_phat_trien.json`) | 139 s | 199 s | 2.000 | 2.400 |
| Chính | Lượt của chương này (`_chieu_an.log`) | 204 s | 305 s | 2.000 | 2.400 |
| Mở rộng | Lượt đầu, chương 15 | 221 s | 336 s | không ghi | không ghi |
| Mở rộng | Lượt cuối, chương 15 (`ca_phat_trien.json`) | 251 s | 384 s | 2.150 | 2.700 |
| Mở rộng | Lượt của chương này (`_chieu_an.log`) | 372 s | 348 s | 2.150 | 2.700 |

**CA cần nhiều bước GKL hơn LSA** để đạt cùng tol: 2.400 so với 2.000 ở tập chính, 2.700 so với 2.150 ở tập mở rộng. Số bước không đổi giữa hai lượt có ghi, nên đây là bằng chứng chính. Số giây thì dao động mạnh theo lượt. CA lâu hơn ở năm trong sáu lần so; ở lượt mới nhất của tập mở rộng, thứ tự đảo lại (348 s so với 372 s). Lượt đó (cả hai tập) chạy khi máy có việc khác.

| Cải tiến | Được | Mất hoặc giới hạn | Mức bằng chứng |
|---|---|---|---|
| Ghép LSA với BM25 (H2) | R@100 so T2: chính +0,0373; mở rộng +0,0261 | R@100 thấp hơn L1 ở tập chính; chưa đủ bằng chứng là hơn ghép với TF-IDF (H1) | R@100 so T2: kiểm định, cặp chính (m = 4); nDCG@10 so H1: kiểm định, cặp chính (m = 4); so L1: mô tả |
| Thay tf×idf bằng phân tích tương ứng (CA1) | nDCG@10 so L1: chính +0,0580; mở rộng +0,0173; R@100: chính +0,0494; mở rộng +0,0376 | GKL cần nhiều bước hơn để đạt cùng tol (*k* = 800): chính 2.400 so với 2.000, mở rộng 2.700 so với 2.150; số giây dao động theo lượt | nDCG@10: kiểm định, cặp bổ trợ (m = 2); R@100 và số bước: mô tả |
| Ghép CA với BM25 (CA2) | R@100 so T2: chính +0,0787; mở rộng +0,0486 | R@100 thấp hơn CA1 riêng ở cả hai tập | R@100 so T2: kiểm định, cặp bổ trợ (m = 2); so CA1: mô tả |
| Tái trực giao đầy đủ trong GKL | Đúng 100/100 giá trị kỳ dị thay vì 2/100 sau 1.000 bước | Lâu hơn 7,8 lần cho cùng 1.000 bước (N2) và phải giữ toàn bộ cơ sở | Kiểm tra số học |
| S2 ở đúng *k* cần dùng, thay SVD đặc | Nhanh hơn 36 lần (N4 hướng 2; chính, *k* = 100), chỉ số không đổi. N5: tính *k* = 800 rồi cắt mất 139 s, tính đúng *k* = 100 mất 3,46 s | Lợi ích giảm khi *k* tăng: trong cùng lượt N1, 42 lần ở *k* = 100 và 6 lần ở *k* = 300 | Mô tả, tập phát triển |
| S6 ở *k* = 800, thay S2 (mở rộng) | 18,7 s so với 257 s (N5; S2 đo một lần) | Chỉ số không giảm (seed xấu nhất: nDCG@10 +0,0023, R@100 +0,0028) nhưng σ chỉ gần đúng; ở tập chính, *k* = 100, một seed vượt ngưỡng 0,002 | Mô tả, tập phát triển |
| Lưu toạ độ tài liệu bằng int8 | chính 4,19 → 0,55 MiB; mở rộng 71,27 → 8,95 MiB | L1 đổi rất ít: chính nDCG@10 −0,00004; mở rộng nDCG@10 +0,00053 (N5) | Mô tả, tập phát triển |
| Gộp bản sao có trọng số | 2,73 s so với 479 s, lệch σ 2,8·10⁻¹⁴ (N9, *k* = 100) | Không mất độ chính xác đo được; chỉ có lợi khi dữ liệu có nhiều hàng trùng | Kiểm tra số học |

**Đọc bảng.**

1. **LSA gốc** đổi thời gian SVD và bộ nhớ lấy R@100. Về nDCG@10, nó kém BM25 ở tập mở rộng (*k* ≤ 800), chưa đủ bằng chứng ở tập chính. Ở tập mở rộng, L1 dùng *k* = 800, tức bộ nhớ gấp tám lần *k* = 100.
2. **Đổi ma trận trước SVD (CA1)** có chênh trung bình so với L1 lớn nhất trong bảng ở R@100 của cả hai tập và ở nDCG@10 của tập chính. Ở nDCG@10 của tập mở rộng, CA2 cao hơn CA1.
   - Hai mức bằng chứng: chênh nDCG@10 của CA1 − L1 là *kiểm định*, cặp bổ trợ, đạt ở cả hai tập; chênh R@100 của cặp này là *mô tả*.
   - Hai cảnh báo của chương 22 (mục 4). Thứ nhất, CA1 đổi cả gói: đầu vào là số đếm thô, trừ kỳ vọng, chuẩn hoá theo tổng hàng và tổng cột. Không tách được phần nào mang lại lợi ích. Thứ hai, ở tập mở rộng *k* cũng khác (300 so với 800), và L1 nằm ở biên lưới nên có thể chưa đạt mức tốt nhất.
   - Giá phải trả: GKL cần nhiều bước hơn, và ở tập mở rộng không giữ được mức tăng R@100 rất lớn của LSA ở nhóm tiêu đề tiếng Đức (mục 1.7).
   - Phân tích tương ứng thay cho LSA là phương pháp đã công bố [54]. Phần của đề tài là tự cài đặt, kiểm chứng và đánh giá nó trên dữ liệu này.
3. **Ghép với BM25** cho nDCG@10 trung bình cao hơn LSA riêng ở cả hai tập. Với CA thì không phải lúc nào cũng hơn: CA2 thấp hơn CA1 ở nDCG@10 của tập chính (0,2417 so với 0,2550), cao hơn ở tập mở rộng (0,1345 so với 0,1222). Các so sánh trong đoạn này là mô tả.
4. **Cải tiến tính toán** giữ chỉ số trong ngưỡng 0,002, trừ một seed của S6 (L1, tập chính, *k* = 100), và giảm chi phí. Đáng dùng nhất: tái trực giao (khi lấy thẳng *k* giá trị lớn nhất), tính đúng *k* cần dùng, và nén toạ độ bằng int8 (giảm gần 8 lần bộ nhớ của toạ độ tài liệu).

Kết luận chung: trên dữ liệu này, LSA gốc có giá trị như một nguồn tìm thêm bài liên quan bên cạnh BM25. Ở top 10, nó không thay được BM25 tại tập mở rộng, và chưa đủ bằng chứng để phân biệt hai bên tại tập chính. Khi thay tf×idf bằng phân tích tương ứng, chỉ số trung bình cao hơn BM25 ở cả hai chỉ số và hai tập, trong đó nDCG@10 của tập mở rộng chỉ cao hơn chút ít (mô tả). Mọi kết luận áp dụng cho nhãn "cùng tạp chí" và cho phần dữ liệu GIANT đã dùng.

## Phụ lục A. Danh sách ca thắng và thua của H2 so với T2 (R@100)

Tiêu đề cắt ở 90 ký tự và giữ nguyên lỗi dính chữ của dữ liệu gốc. "→" là từ điểm của T2 sang điểm của H2. Danh sách của hai cặp kia ở `results/phan_tich/phan_tich_loi.json`.

| Chính: chênh | T2 → H2 | Số từ | idf TB | Bài liên quan | Không từ chung | Tạp chí | Tiêu đề |
|---:|---:|---:|---:|---:|---:|---|---|
| +0,5472 | 0,2453 → 0,7925 | 7 | 5,78 | 53 | 0,57 | Academy of Management Proceedings | Institutional Resilience and the Role of Entrepreneurship and Guardianship in Swiss Watchm… |
| +0,3924 | 0,1899 → 0,5823 | 5 | 4,93 | 79 | 0,52 | Acta Horticulturae | DEVELOPMENT OF MELON CULTURE AND BREEDING IN ISRAEL |
| +0,3400 | 0,1200 → 0,4600 | 6 | 6,67 | 108 | 0,92 | Physical Review D | Supersymmetry between Jackiw-Nair and Dirac-Majorana anyons |
| +0,3396 | 0,3585 → 0,6981 | 6 | 4,98 | 53 | 0,47 | Academy of Management Proceedings | Internal Labor Markets and Organizational Knowledge Creation |
| +0,3300 | 0,2800 → 0,6100 | 11 | 4,86 | 167 | 0,45 | The Journal of the Acoustical Society of… | Effects of vocalic context, place of articulation, and speaker’s sex on ‘voiced’ stop cons… |
| +0,3099 | 0,0423 → 0,3521 | 6 | 7,51 | 71 | 0,96 | Angewandte Chemie | Rhodiumiminocarbene ausN-Sulfonyltriazolen: vielseitig abstimmbare Reaktivität |
| +0,2900 | 0,1700 → 0,4600 | 4 | 5,35 | 167 | 0,71 | The Journal of the Acoustical Society of… | Modeling phoneme perception. I: Categorical perception |
| +0,2800 | 0,4100 → 0,6900 | 9 | 4,40 | 167 | 0,37 | The Journal of the Acoustical Society of… | Seismo‐acoustic rough bottom scattering of ambient noise in a stratified ocean |
| +0,2750 | 0,3500 → 0,6250 | 10 | 4,59 | 40 | 0,33 | Procedia - Social and Behavioral Science… | ‘Will the Internet Ever Replace Colleges and Universities as We Know it Today?’ An Interne… |
| +0,2737 | 0,3789 → 0,6526 | 16 | 3,90 | 95 | 0,12 | Medicine & Science in Sports & Exercise | THE RELATIONSHIP BETWEEN MUSCLE OXYGENATION MEASURED BY NEAR INFRARED SPECTROSCOPY(NIRS) A… |
| −0,0851 | 0,1702 → 0,0851 | 12 | 4,96 | 47 | 0,60 | European Journal of Biochemistry | Phorbol 12,13-dibutyrate and mitogens increase fructose 2,6-bisphosphate in lymphocytes. C… |
| −0,0632 | 0,2211 → 0,1579 | 10 | 3,89 | 95 | 0,35 | Medicine & Science in Sports & Exercise | Efficacy of Eat-on-Move Ration for Sustaining Physical Activity, Reaction Time, and Mood |
| −0,0577 | 0,1154 → 0,0577 | 9 | 4,51 | 52 | 0,71 | New England Journal of Medicine | Interferon Alfa-2a as Compared with Conventional Chemotherapy for the Treatment of Chronic… |
| −0,0509 | 0,0508 → 0,0000 | 13 | 4,13 | 59 | 0,27 | Journal of the American Chemical Society | Intercalation of Inorganic Fullerene-like Structures Yields Photosensitive Films and New T… |
| −0,0509 | 0,0847 → 0,0339 | 9 | 4,21 | 59 | 0,76 | Journal of the American Chemical Society | X-ray Radiation Induces Deprotonation of the Bilin Chromophore in Crystalline D. radiodura… |
| −0,0500 | 0,1300 → 0,0800 | 9 | 5,13 | 190 | 0,67 | Journal of Applied Physics | Numerical approach for tailoring performance of magnetoelectric PZT/terfenol-D laminated c… |
| −0,0500 | 0,2900 → 0,2400 | 7 | 3,91 | 125 | 0,40 | Cancer Research | Abstract 4462: Resistance to selective kinase inhibitors upon epithelial to mesenchymal tr… |
| −0,0488 | 0,1463 → 0,0976 | 10 | 3,53 | 41 | 0,27 | Environmental Science & Technology | Evaluating Health and Environmental Impacts of Pesticide Use: Implications for the Design… |
| −0,0462 | 0,1538 → 0,1077 | 7 | 3,96 | 65 | 0,52 | Journal of Applied Polymer Science | Influence of the doped counteranions on the penetration of H+ cations through poly(N-methy… |
| −0,0444 | 0,2444 → 0,2000 | 11 | 4,44 | 45 | 0,24 | Journal of Neurochemistry | Pharmacological or genetic blockade of the dopamine D3 receptor increases cell proliferati… |

| Mở rộng: chênh | T2 → H2 | Số từ | idf TB | Bài liên quan | Không từ chung | Tạp chí | Tiêu đề |
|---:|---:|---:|---:|---:|---:|---|---|
| +0,5600 | 0,0800 → 0,6400 | 5 | 6,66 | 25 | 0,92 | Chemische Berichte | Polyacetylenverbindungen, 182. Weitere Acetylenverbindungen ausCarthamus tinctorius L |
| +0,4375 | 0,3750 → 0,8125 | 7 | 4,80 | 16 | 0,31 | Agronomy Journal | Tillage and Nitrogen Application Impact on Cotton following Wheat |
| +0,4118 | 0,0588 → 0,4706 | 8 | 3,17 | 17 | 0,24 | IEEE Transactions on Signal Processing | Amplitude estimation of sinusoidal signals: survey, new results, and an application |
| +0,3750 | 0,1875 → 0,5625 | 8 | 6,78 | 16 | 0,44 | Plant Disease | Foot Rot of Prickly Pear Cactus Caused by Phytophthora nicotianae |
| +0,3750 | 0,4375 → 0,8125 | 10 | 5,02 | 16 | 0,19 | Agronomy Journal | Influence of Nitrogen Fertilization, Gapping, and Burning on Seed Production of Newport Ke… |
| +0,3226 | 0,0323 → 0,3548 | 7 | 8,67 | 31 | 0,97 | RöFo - Fortschritte auf dem Gebiet der R… | Zur Röntgensymptomatologie der sogenannten isolierten Rundtumoren, einer besonderen Wachst… |
| +0,3158 | 0,2632 → 0,5789 | 12 | 5,14 | 19 | 0,16 | Organometallics | Comparison of the Reactivity of the Low Buried-Volume Carbene Complexes (ITMe)2Pd(PhC≡CPh)… |
| +0,3044 | 0,3043 → 0,6087 | 10 | 5,37 | 23 | 0,22 | Zootaxa | Review of New Zealand Coastal Marine Invertebrates 1―an illustrated compendium edited by S… |
| +0,2941 | 0,0588 → 0,3529 | 8 | 5,29 | 17 | 0,35 | Nuclear Fusion | The Fifth Workshop on Stochasticity in Fusion Plasmas (Jülich, Germany, 11–14 April 2011) |
| +0,2941 | 0,1765 → 0,4706 | 8 | 3,95 | 17 | 0,12 | IEEE Transactions on Signal Processing | Exploring estimator bias-variance tradeoffs using the uniform CR bound |
| −0,1563 | 0,4375 → 0,2813 | 6 | 3,87 | 32 | 0,31 | Stroke | Social Network, Social Support, and Risk of Incident Stroke |
| −0,1539 | 0,6154 → 0,4615 | 11 | 5,35 | 13 | 0,31 | Arthroscopy: The Journal of Arthroscopic… | Arthroscopic-assisted reduction with bilateral buttress plate fixation of complex tibial p… |
| −0,1333 | 0,2667 → 0,1333 | 7 | 5,68 | 30 | 0,50 | Biology of Reproduction | Cryopreserved Bovine Sperm Transcriptome as Revealed by RNA-Seq |
| −0,1250 | 0,3125 → 0,1875 | 8 | 4,63 | 16 | 0,50 | Critical Care Medicine | Noninvasive ventilation in acute respiratory failure— A meta-analysis update |
| −0,1250 | 0,3125 → 0,1875 | 8 | 4,19 | 16 | 0,50 | Critical Care Medicine | Practice guidelines as multipurpose tools: A qualitative study of noninvasive ventilation* |
| −0,1250 | 0,1667 → 0,0417 | 8 | 3,95 | 24 | 0,67 | Journal of Economic Entomology | Resistance Levels in Diazinon-Pressured and Nonpressured Polyresistant House Flies12 |
| −0,1250 | 0,2083 → 0,0833 | 9 | 5,78 | 24 | 0,58 | Planta Medica | Iberis amara L. constituents reduce excitatory cholinergic and inhibitory purinergic neuro… |
| −0,1177 | 0,1176 → 0,0000 | 5 | 3,93 | 17 | 0,71 | Canadian Journal of Microbiology | Octopine, nopaline, and octopinic acid utilization in Pseudomonas |
| −0,1111 | 0,2963 → 0,1852 | 14 | 4,97 | 27 | 0,26 | Human Reproduction | Infertility: CASE REPORT: Acute abdomen following dermoid cyst rupture during transvaginal… |
| −0,1111 | 0,4815 → 0,3704 | 8 | 3,87 | 27 | 0,04 | Nephrology Dialysis Transplantation | Carbimazole therapy in the setting of end-stage renal disease and haemodialysis |

## Phụ lục B. Cùng phân tích với nDCG@10

| H2 − T2, nDCG@10 | Chính: 10 thắng | Chính: 10 thua | Chính: toàn bộ | Mở rộng: 10 thắng | Mở rộng: 10 thua | Mở rộng: toàn bộ |
|---|---:|---:|---:|---:|---:|---:|
| Số từ của truy vấn | 6,5 | 7,0 | 8,0 | 8,5 | 7,5 | 8,0 |
| Số từ không có trong kho | 0,5 | 0,0 | 0,0 | 0,0 | 1,5 | 0,0 |
| idf trung bình | 4,78 | 4,05 | 3,96 | 4,39 | 3,93 | 4,17 |
| idf cao nhất | 7,51 | 6,67 | 6,53 | 6,80 | 7,27 | 7,06 |
| Số bài liên quan | 99,0 | 67,5 | 74,0 | 71,0 | 46,5 | 37,0 |
| Số từ chung trung bình | 0,54 | 0,45 | 0,64 | 1,38 | 0,55 | 0,71 |
| Tỉ lệ không có từ chung | 0,57 | 0,67 | 0,52 | 0,23 | 0,54 | 0,47 |
| Số tạp chí | 9 | 10 | 71 | 8 | 10 | 282 |
| nDCG@10 trung bình của T2 | 0,4236 | 0,3961 | 0,2014 | 0,3058 | 0,3623 | 0,1184 |
| nDCG@10 trung bình của L1 | 0,7511 | 0,0468 | 0,1971 | 0,5324 | 0,0775 | 0,1050 |
| nDCG@10 trung bình của H2 | 0,7669 | 0,0981 | 0,2173 | 0,6101 | 0,0690 | 0,1203 |
| Chênh nDCG@10 trung bình | +0,3432 | −0,2980 | +0,0158 | +0,3043 | −0,2933 | +0,0019 |

| ρ với chênh nDCG@10 | H2 − T2, chính | H2 − T2, mở rộng | L1 − T2, chính | L1 − T2, mở rộng | CA1 − L1, chính | CA1 − L1, mở rộng |
|---|---:|---:|---:|---:|---:|---:|
| Số từ của truy vấn | +0,06 [−0,03; +0,15] | +0,03 [−0,04; +0,10] | +0,02 [−0,09; +0,12] | 0,00 [−0,07; +0,06] | +0,01 [−0,06; +0,09] | −0,02 [−0,08; +0,04] |
| Số từ không có trong kho | +0,03 [−0,07; +0,13] | −0,03 [−0,10; +0,03] | +0,13 [+0,04; +0,22] | −0,01 [−0,07; +0,05] | −0,12 [−0,20; −0,04] | 0,00 [−0,06; +0,05] |
| idf trung bình | +0,11 [+0,02; +0,20] | +0,04 [−0,03; +0,11] | +0,05 [−0,05; +0,14] | −0,03 [−0,09; +0,04] | +0,02 [−0,07; +0,10] | +0,01 [−0,05; +0,07] |
| idf cao nhất | +0,07 [−0,01; +0,16] | −0,02 [−0,08; +0,04] | +0,01 [−0,07; +0,09] | −0,06 [−0,11; 0,00] | +0,03 [−0,06; +0,11] | +0,02 [−0,03; +0,08] |
| Số bài liên quan | +0,02 [−0,10; +0,14] | +0,04 [−0,02; +0,11] | 0,00 [−0,09; +0,10] | −0,02 [−0,11; +0,06] | +0,05 [−0,05; +0,15] | +0,05 [−0,01; +0,12] |
| Số từ chung trung bình | +0,05 [−0,03; +0,13] | +0,09 [+0,02; +0,15] | 0,00 [−0,09; +0,09] | −0,01 [−0,07; +0,06] | −0,01 [−0,10; +0,09] | −0,02 [−0,09; +0,04] |
| Tỉ lệ không có từ chung | −0,05 [−0,13; +0,03] | −0,08 [−0,15; −0,02] | −0,04 [−0,13; +0,06] | 0,00 [−0,06; +0,06] | +0,02 [−0,08; +0,11] | +0,02 [−0,05; +0,08] |

Với nDCG@10, đặc điểm của ca thắng và ca thua gần nhau hơn, và các tương quan yếu hơn R@100. Quan hệ với từ chung chỉ còn thấy ở tập mở rộng và rất yếu.
