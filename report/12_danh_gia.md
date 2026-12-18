# Chỉ số đánh giá, kiểm định thống kê và hai baseline T1, T2

Chương này trình bày cách đo chất lượng truy hồi (đề cương mục 5.2) và cách so sánh hai phương pháp có tính đến việc các truy vấn không độc lập (mục 5.3). Sau đó, chương áp dụng chúng cho hai baseline bắt buộc: T1 (tf×idf và cosine) và T2 (BM25 với $k_1=1{,}2$, $b=0{,}75$). Mỗi baseline được chạy hai lần theo checklist tuần 3. Lần thứ nhất là **kiểm tra mã** trên dữ liệu và truy vấn phát triển cũ, chế độ chỉ tiêu đề, để đối chiếu với số thăm dò. Lần thứ hai là **kết quả thật** trên dữ liệu có tóm tắt với truy vấn phát triển mới.

Mã nguồn gồm `src/evaluation.py` (chỉ số, xếp hạng, bootstrap, hoán vị, Holm) và `src/retrieval.py` (điểm T1, T2). Kiểm tra nằm trong `tests/test_evaluation.py`, gồm 30 kiểm tra (5 kiểm tra của bảng gộp nhãn được thêm ngày 18/12/2026). Mã chạy là `results/danh_gia/_danh_gia_t1_t2.py`. Ba script phụ là `_chan_doan_tien_xu_ly.py` (mục 4), `_nhay_pha_hoa.py` (mục 1) và `_nhan_tap_chi_trung_ten.py` (mục 6). Số liệu ghi trong `results/danh_gia/danh_gia_t1_t2_phat_trien.json`, chỉ số của từng truy vấn ghi trong `results/danh_gia/theo_truy_van_*.csv`. **Mọi số trong chương này đo trên truy vấn phát triển.** Chúng dùng để chọn cấu hình, chưa phải kết quả chính thức. Tập kiểm thử chưa được chấm và chưa được đọc nhãn: script từ chối `--tap kiem_thu` khi repo chưa có tag `khoa-cau-hinh`.

## 1. Nhãn liên quan và xếp hạng

**Nhãn.** Theo mục 3.5, một tài liệu của kho liên quan với truy vấn khi hai bài cùng tạp chí. Độ lợi là nhị phân, $rel(q,d)\in\{0,1\}$. $R_q$ là số tài liệu liên quan **trong kho**. Truy vấn nằm ngoài kho nên không tự tìm thấy chính nó. Nếu một truy vấn lỡ nằm trong kho, tham số `loai_tru` sẽ bỏ nó khỏi kết quả và khỏi $R_q$. Tên tạp chí chỉ dùng trong `src/evaluation.py`, không bao giờ là đầu vào của phép tính điểm. Từ ngày 18/12/2026, tên tạp chí đi qua bảng gộp `configs/gop_tap_chi.csv` trước khi so (mục 6): bốn tạp chí ghi dưới hai tên được coi là một nhãn. Hàm `nhan_danh_gia` là chỗ duy nhất áp dụng bảng này, và nhãn của nó dùng cho cả ma trận liên quan lẫn cụm tạp chí của bootstrap và hoán vị (mục 3).

**Xếp hạng.** Tài liệu được sắp theo điểm giảm dần. Cách lấy top *k* là tìm giá trị lớn thứ *k* bằng `np.partition` với chi phí $O(n)$, giữ mọi tài liệu có điểm từ giá trị đó trở lên (kể cả các tài liệu hoà ở biên), rồi chỉ sắp nhóm nhỏ này. Kết quả trùng hoàn toàn với sắp xếp đầy đủ, kể cả khi có rất nhiều điểm hoà; điều này đã được kiểm tra trên ma trận điểm nguyên ngẫu nhiên.

**Phá hoà bằng một hoán vị ngẫu nhiên cố định của kho** (seed 0), không phá hoà theo thứ tự DOI. Kho được sắp theo DOI, mà tiền tố DOI gắn với nhà xuất bản (`10.1103/` là APS). Nếu phá hoà theo DOI, các bài cùng nhà xuất bản (thường cùng một nhóm tạp chí) sẽ đứng cạnh nhau. Với truy vấn có ít hơn 100 tài liệu điểm dương, phần còn lại của top 100 khi đó là một dãy bài liền DOI thay vì một mẫu ngẫu nhiên. Số đo xác nhận lo ngại này (`results/danh_gia/nhay_pha_hoa.json`). Trên dữ liệu cũ, R@100 của T1 với 10 hoán vị phá hoà ngẫu nhiên (seed 0–9) dao động trong [0,0972; 0,0976], độ lệch chuẩn 0,0001. Phá hoà theo DOI cho 0,1031, cao hơn khoảng 6% tương đối và nằm xa ngoài khoảng đó, dù phương pháp không thay đổi gì. T2 cũng vậy: [0,0986; 0,0990] so với 0,1045. Trên hai tập v2 có tóm tắt, mức lệch nhỏ hơn nhưng vẫn nằm ngoài khoảng seed: tập chính T1 [0,1196; 0,1199] so với 0,1216, tập mở rộng T1 [0,1076; 0,1079] so với 0,1084. nDCG@10 và P@10 ít nhạy hơn (lệch dưới 0,0015). Phá hoà ngẫu nhiên vẫn tất định khi giữ cùng seed.

**Lọc trùng DOI.** Ở bản không gộp (mục 3.7), một bài có nhiều hàng với cùng điểm. `gop_theo_doi` gộp các cột cùng DOI (lấy điểm lớn nhất) trước khi xếp hạng; `loc_trung` lọc một danh sách đã xếp hạng và giữ lần xuất hiện đầu. Hai cách cho cùng danh sách DOI với hai điều kiện: mọi bản sao của một DOI có cùng điểm, và không có hai DOI khác nhau hoà điểm (nếu hoà, thứ tự giữa chúng phụ thuộc khoá phá hoà của mỗi cách). **Chỉ số chỉ được tính sau `gop_theo_doi`**, vì ma trận liên quan và $R_q$ phải đếm trên DOI duy nhất; nếu không, một bài có 1.500 bản sao sẽ được đếm 1.500 lần trong $R_q$. `loc_trung` chỉ dùng để so hai danh sách top *k* (N9). Đánh giá truy hồi dùng kho mỗi bài một hàng nên bước này không đổi gì.

## 2. Ba chỉ số

Với $h_i=1$ nếu kết quả thứ $i$ liên quan:

$$P@10=\frac{1}{10}\sum_{i=1}^{10}h_i,\qquad R@100=\frac{\sum_{i=1}^{100}h_i}{\min(100,R_q)},\qquad nDCG@10=\frac{\sum_{i=1}^{10}h_i/\log_2(i+1)}{\sum_{i=1}^{\min(10,R_q)}1/\log_2(i+1)}.$$

- **nDCG@10** là chỉ số chính cho xếp hạng. Bài liên quan ở hạng $i$ được $1/\log_2(i+1)$ điểm. Mẫu số là DCG lý tưởng, tức khi mọi bài liên quan đứng đầu, nên $nDCG@10\in[0,1]$.
- **R@100** là chỉ số chính cho độ phủ. Mẫu số là $\min(100,R_q)$ chứ không phải $R_q$: tạp chí có 150 bài liên quan mà 100 kết quả đầu đều đúng thì R@100 = 1. Với mẫu $R_q$, giá trị tối đa chỉ là 100/150, và tạp chí lớn bị phạt dù phương pháp không thể làm tốt hơn.
- **P@10** là chỉ số phụ, dùng để so với [2]. Mẫu luôn là 10, kể cả khi có ít hơn 10 kết quả.

**Trường hợp biên.** Truy vấn rỗng (vector truy vấn bằng 0 sau khi biến đổi theo từng mô hình: với tf×idf là không còn từ nào có idf khác 0, với BM25 là mọi từ có df = 0; trên dữ liệu của đề tài hai cách đếm cho cùng số truy vấn) nhận cả ba chỉ số bằng 0 và vẫn được tính vào trung bình (mục 3.6). Không thể để luật phá hoà xếp hạng các tài liệu cùng điểm 0, vì như vậy có thể "trúng" ngẫu nhiên. Truy vấn có $R_q=0$ cũng nhận 0 và được đếm riêng; với hai tập của đề tài trường hợp này không xảy ra (đo được 0 truy vấn). Danh sách ngắn hơn *k* được đệm bằng ô trống, và ô trống tính là không liên quan. Điểm NaN làm chương trình dừng báo lỗi.

**Ví dụ tính tay (5 tài liệu).** Kho d0–d4 thuộc các tạp chí X, Y, X, Y, X. Điểm của cả hai truy vấn là 0,9; 0,8; 0,7; 0,6; 0,5, nên thứ tự là d0, d1, d2, d3, d4. Chiết khấu $1/\log_2(i+1)$ ở hạng 1–5 là 1; 0,630930; 0,5; 0,430677; 0,386853.

| | Truy vấn q0 (tạp chí X) | Truy vấn q1 (tạp chí Y) |
|---|---|---|
| Trúng ở hạng 1–5 | 1, 0, 1, 0, 1 ($R=3$) | 0, 1, 0, 1, 0 ($R=2$) |
| DCG | 1 + 0,5 + 0,386853 = 1,886853 | 0,630930 + 0,430677 = 1,061606 |
| DCG lý tưởng | 1 + 0,630930 + 0,5 = 2,130930 | 1 + 0,630930 = 1,630930 |
| nDCG@10 | 0,885460 | 0,650921 |
| P@10 | 3/10 = 0,3 | 2/10 = 0,2 |
| R@100 | 3/min(100, 3) = 1 | 2/2 = 1 |

Trung bình nDCG@10 là 0,768190. Kiểm tra `test_vi_du_5_tai_lieu` tái tạo đúng các số này với sai số dưới $10^{-6}$. Khi loại trừ d0 vì nó chính là bài truy vấn, q0 trở thành d1, d2, d3, d4 với trúng 0, 1, 0, 1 và $R=2$, nên nDCG@10 = 0,650921.

## 3. Kiểm định thống kê

Các truy vấn cùng tạp chí dùng chung tập tài liệu liên quan nên không độc lập. Vì vậy đơn vị lấy mẫu là **tạp chí** (cụm).

**Bootstrap theo cụm tạp chí.** Mỗi lần lấy lại $G$ tạp chí có hoàn lại, ghép mọi truy vấn của các tạp chí được chọn (một tạp chí được chọn hai lần thì góp hai lần), rồi tính trung bình chênh lệch theo truy vấn. Khoảng tin cậy 95% là phân vị 2,5% và 97,5% của 10.000 giá trị. Cài đặt dùng tổng và số truy vấn của từng tạp chí, nên mỗi lần lấy lại chỉ là phép cộng trên $G$ số. Bootstrap theo truy vấn chỉ được báo cáo kèm. Trong một kiểm tra với dữ liệu giả có chênh lệch giống hệt nhau trong mỗi tạp chí, khoảng theo cụm rộng hơn khoảng theo truy vấn trên 1,8 lần (lý thuyết là $\sqrt{8}\approx2{,}8$ lần, vì 96 truy vấn thực chất chỉ chứa thông tin của 12 cụm).

**Kiểm định hoán vị theo cặp ở mức tạp chí.** Giả thuyết $H_0$: hai phương pháp hoán đổi được. Dưới $H_0$, việc đổi nhãn A/B **cho mọi truy vấn của một tạp chí cùng lúc** không làm thay đổi phân phối. Điều đó tương đương với nhân tổng chênh lệch $s_g$ của tạp chí $g$ với một dấu ngẫu nhiên $\varepsilon_g=\pm1$:

$$T^*=\frac1N\sum_g\varepsilon_g s_g,\qquad p=\frac{1+\#\{|T^*|\ge|T_{obs}|\}}{B+1},\quad B=10.000.$$

Cộng 1 ở tử và mẫu để p không bao giờ bằng 0. Giá trị nhỏ nhất có thể là $1/10.001\approx0{,}0001$. Với $G$ nhỏ, `hoan_vi_cum_chinh_xac` duyệt đủ $2^G$ tổ hợp dấu. Kiểm tra cho thấy bản Monte Carlo lệch bản chính xác dưới 0,02 khi $G=8$. Với 4 tạp chí lệch cùng chiều và bằng nhau, bản chính xác cho đúng $p=2/16=0{,}125$, còn bản Monte Carlo 10.000 lần cho giá trị xấp xỉ trong khoảng $0{,}125\pm0{,}015$.

**Hiệu chỉnh Holm.** Sắp $m$ p-value tăng dần rồi tính $\tilde p_{(i)}=\max_{j\le i}\min\{1,(m-j+1)p_{(j)}\}$. Cách này kiểm soát xác suất mắc ít nhất một sai lầm loại I mà không cần giả thiết các kiểm định độc lập. Ví dụ sách giáo khoa: $p=(0{,}01;\,0{,}04;\,0{,}03;\,0{,}005)$. Sắp tăng rồi nhân với 4, 3, 2, 1 được 0,02; 0,03; 0,06; 0,04. Lấy max cộng dồn được 0,02; 0,03; 0,06; 0,06. Ở mức 0,05, ta bác bỏ hai giả thuyết đầu rồi dừng, nên giả thuyết có $p=0{,}04$ không bị bác bỏ. Holm được áp dụng cho bốn cặp chỉ định trước ở mục 5.3 khi đã có đủ các phương pháp (ngày 19). Chương này chỉ có cặp T2 − T1, nên p ghi dưới đây **chưa hiệu chỉnh**.

**Tham số.** 10.000 lần cho cả bootstrap lẫn hoán vị. Mục 5.3 quy định 10.000 lần cho hoán vị; bootstrap dùng cùng số lần để sai số Monte Carlo của cận khoảng tin cậy nhỏ hơn nhiều so với độ rộng khoảng. Seed là 20261228 cho bootstrap và hoán vị, 0 cho phá hoà. Cả hai đều cố định để tái lập; kiểm tra xác nhận cùng seed cho cùng kết quả.

## 4. Kiểm tra mã: dữ liệu và truy vấn phát triển cũ, chỉ tiêu đề

Tập chính cũ có 8.299 bài. Danh sách truy vấn cũ là `/data/tham_do/ma/truy_van_chinh.csv` (trên máy: `LAB2/thuc_nghiem_tham_do/truy_van_chinh.csv`, nằm ngoài repo). Bỏ cả 2.000 DOI của file này thì kho còn 6.299 bài trước bước 7. Chấm 1.000 truy vấn phát triển cũ, thuộc 65 tạp chí. Tiền xử lý có hai biến thể: **thăm dò** (tách từ thẳng trên tiêu đề thô, stop word scikit-learn giữ lại 20 từ chuyên ngành, giống mã thăm dò) và **chính thức** (7 bước của `src/preprocess.py`).

| Biến thể | Kho × từ | Truy vấn rỗng | Phương pháp | P@10 | R@100 | nDCG@10 | 🔢 nDCG@10 | Lệch |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Thăm dò | 6.164 × 4.679 | 0 | T1 | 0,1602 | 0,0973 | **0,1736** | 0,174 (0,1736) | 0,0000 |
| | | | T2 | 0,1658 | 0,0987 | **0,1816** | 0,182 (0,1814) | +0,0002 |
| Chính thức | 6.109 × 4.618 | 7 | T1 | 0,1487 | 0,0886 | 0,1626 | – | – |
| | | | T2 | 0,1531 | 0,0894 | 0,1692 | – | – |

Bảng trên dùng **nhãn gốc** (không gộp), vì số thăm dò được đo với nhãn gốc. Tập chính cũ có cả hai tên của JAMA (65 bài trong kho và 15 truy vấn mang tên cũ *Journal of the American Medical Association*). Nếu gộp nhãn như mục 6, nDCG@10 tăng +0,0040 (T1) và +0,0038 (T2) ở biến thể thăm dò, +0,0040 và +0,0039 ở biến thể chính thức; số tạp chí của truy vấn giảm từ 65 xuống 64. Chênh T2 − T1 gần như không đổi (nDCG@10 +0,0078 so với +0,0080). Các số sau gộp ghi trong trường `sau_gop` của `danh_gia_t1_t2_phat_trien.json`.

Với biến thể thăm dò, nDCG@10 khớp số thăm dò trong phạm vi cho phép (lệch dưới 0,002). P@10 cũng khớp (0,1602 so với 0,1602 và 0,1658 so với 0,1659). R@100 thấp hơn 0,0005–0,0006: mã thăm dò phá hoà theo thứ tự ngầm của `argpartition`, còn ở đây phá hoà bằng hoán vị ngẫu nhiên. Có 166 truy vấn có ít hơn 100 tài liệu điểm dương, nên phần đuôi top 100 phụ thuộc luật phá hoà. Chênh BM25 − TF-IDF cũng khớp: nDCG@10 +0,0080, khoảng tin cậy theo cụm [+0,0016; +0,0158], so với thăm dò +0,0078 [+0,0011; +0,0159].

**Quy trình chính thức cho số thấp hơn khoảng 0,011, và đây không phải lỗi.** Phép chẩn đoán (`results/danh_gia/_chan_doan_tien_xu_ly.py`, số liệu trong `chan_doan_tien_xu_ly.json`) bật lần lượt các bước làm sạch đã chốt ngày 17/12/2026, trước mọi điểm truy hồi. Với mỗi bước, mức đổi nDCG@10 được tách theo tạp chí của truy vấn (tổng chênh của các truy vấn thuộc tạp chí đó, chia cho 1.000). Để biết nguyên nhân, script đếm số tiêu đề bị bước đó làm đổi danh sách từ và các gốc từ bị bỏ; chỉ lưu số đếm, không lưu tiêu đề.

| Bước thêm vào (chỉ tiêu đề, dữ liệu cũ) | Kho | nDCG@10 T1 | nDCG@10 T2 |
|---|---:|---:|---:|
| Thăm dò | 6.164 | 0,1736 | 0,1816 |
| + Bỏ thẻ và ký tự HTML/XML | 6.164 | 0,1704 | 0,1791 |
| + Khuôn mẫu, tiền tố, email, URL, LaTeX | 6.162 | 0,1674 | 0,1739 |
| + Stop word tiếng Đức (= chính thức, đủ 7 bước) | 6.109 | 0,1626 | 0,1692 |

| Bước | Đổi T1 / T2 | Tạp chí chịu phần lớn mức giảm (tỉ lệ T1 / T2) | Nguyên nhân (số tiêu đề bị đổi trong kho và truy vấn) |
|---|---|---|---|
| Thẻ HTML/XML | −0,0032 / −0,0024 | *The American Historical Review* (60% / 68%), *Advanced Materials Research* (25% / 13%) | Thẻ in nghiêng trong 79 tiêu đề của *American Historical Review* (gốc từ "ital" xuất hiện 188 lần); thẻ chỉ số dưới, chỉ số trên trong 16 tiêu đề của *Advanced Materials Research* |
| Khuôn mẫu, tiền tố, email, URL, LaTeX | −0,0030 / −0,0052 | *Cancer Research* (68% / 76%), *Angewandte Chemie* (18% / 14%), *Review of Scientific Instruments* (7% / 6%) | Tiền tố "Abstract <số>:" của tóm tắt hội nghị in trong *Cancer Research* (105 tiêu đề); trích dẫn bìa "Angew. Chem.", "Frontispiz", "Titelbild" (9 tiêu đề); tiền tố "Note:" (4 tiêu đề). Riêng phần LaTeX, email, URL gần như không đổi gì trên tiêu đề cũ |
| Stop word tiếng Đức | −0,0048 / −0,0047 | *Angewandte Chemie* (53% / 53%), *DMW – Deutsche Medizinische Wochenschrift* (47% / 43%) | Tiêu đề tiếng Đức: 64 bài *DMW* và 57 bài *Angewandte Chemie* (bản tiếng Đức). 6 truy vấn trở thành rỗng (4 *DMW*, 2 *Angewandte*), chiếm 64% / 63% mức giảm của bước này |

**Diễn giải.** Mức giảm không phân bố đều mà dồn vào vài tạp chí có dấu hiệu hình thức riêng. Tính chung cả ba bước, 4 tạp chí (*Angewandte Chemie*, *DMW*, *Cancer Research*, *American Historical Review*) chiếm 85% mức giảm của T1 và 86% của T2. 7 truy vấn trở thành rỗng (4 *DMW*, 3 *Angewandte*) chiếm 34% mức giảm của T1 và 29% của T2. Các dấu hiệu này có ba nguồn khác nhau:

- **Khuôn mẫu của một tạp chí**: tiền tố "Abstract <số>:" của *Cancer Research*, trích dẫn bìa của *Angewandte*, "Note:" của *Review of Scientific Instruments*.
- **Định dạng của một tạp chí**: thẻ in nghiêng của *American Historical Review*, thẻ chỉ số của *Advanced Materials Research*.
- **Ngôn ngữ**: hư từ tiếng Đức chỉ có ở *DMW* và bản tiếng Đức của *Angewandte*.

Với nhãn "cùng tạp chí", mỗi dấu hiệu như vậy giúp đoán đúng tạp chí mà không cần hiểu nội dung. Vì vậy phần điểm mất đi khi bỏ chúng là phần điểm do rò rỉ nhãn, không phải do chủ đề. Trên tiêu đề cũ, nguồn rò rỉ không phải là lệnh LaTeX của APS như dự kiến ở mục 3.4: lệnh LaTeX chủ yếu nằm trong tóm tắt, và đã được xử lý cho dữ liệu có tóm tắt. Một hệ quả là truy vấn rỗng tăng từ 0 lên 7, và chúng nhận điểm 0 theo quy tắc mục 3.6. Quy trình chính thức được giữ nguyên.

## 5. Kết quả thật: tiêu đề kèm tóm tắt, truy vấn phát triển mới

Truy vấn là tiêu đề, tài liệu là tiêu đề kèm tóm tắt (mục 3.6). Kho là tập trừ mọi truy vấn của cả hai phần. Hai file truy vấn được kiểm tra mã SHA-256 trước khi chạy: `truy_van_chinh_v2.csv` cho `2ff40cb65f8dd4a0` và `truy_van_mo_rong_v2.csv` cho `6c04d4470bc5847c`.

| Tập | Kho × từ | Truy vấn (tạp chí) | Rỗng | Phương pháp | P@10 | R@100 | nDCG@10 |
|---|---|---:|---:|---|---:|---:|---:|
| Chính | 5.496 × 11.155 | 500 (70) | 3 | T1 | 0,1716 | 0,1196 | 0,1823 |
| | | | | T2 | 0,1790 | 0,1230 | 0,1886 |
| Mở rộng | 11.677 × 20.553 | 1.000 (283) | 2 | T1 | 0,1022 | 0,1073 | 0,1098 |
| | | | | T2 | 0,1152 | 0,1098 | 0,1276 |

Nhãn đã gộp 4 cặp tạp chí trùng tên (mục 6). Tập chính không có tên nào trong bảng gộp nên số không đổi. Ở tập mở rộng, số trước khi gộp (286 tạp chí) là T1 0,1019 / 0,1078 / 0,1095 và T2 0,1146 / 0,1102 / 0,1271 (P@10 / R@100 / nDCG@10), ghi trong trường `truoc_gop`.

Chênh T2 − T1, khoảng tin cậy 95% theo cụm tạp chí (theo truy vấn ghi kèm) và p hoán vị theo tạp chí, chưa hiệu chỉnh:

| Tập | Chỉ số | T2 − T1 | CI theo tạp chí | CI theo truy vấn | p |
|---|---|---:|---|---|---:|
| Chính | nDCG@10 | +0,0064 | [−0,0053; +0,0177] | [−0,0023; +0,0147] | 0,30 |
| | R@100 | +0,0034 | [+0,0002; +0,0072] | [+0,0010; +0,0058] | 0,058 |
| | P@10 | +0,0074 | [−0,0044; +0,0184] | [−0,0014; +0,0162] | 0,24 |
| Mở rộng | nDCG@10 | +0,0179 | [+0,0109; +0,0255] | [+0,0124; +0,0234] | 0,0001 |
| | R@100 | +0,0025 | [−0,0003; +0,0054] | [+0,0002; +0,0048] | 0,083 |
| | P@10 | +0,0130 | [+0,0070; +0,0196] | [+0,0078; +0,0183] | 0,0001 |

**Nhận xét** (trên truy vấn phát triển, chưa phải kết luận chính thức):

- BM25 cao hơn TF-IDF ở cả hai tập và cả ba chỉ số. Trên tập mở rộng, chênh nDCG@10 là +0,018 và rõ ràng: cả hai khoảng tin cậy đều nằm trên 0, $p\approx0{,}0001$ (giá trị nhỏ nhất đạt được với 10.000 hoán vị). Trên tập chính có tóm tắt, chênh chỉ +0,0064, nhỏ hơn mức +0,008 đo trên tập chính cũ chỉ tiêu đề. Chưa thể nói tóm tắt làm BM25 hơn TF-IDF nhiều hay ít hơn, vì giữa các phép đo này kho, truy vấn, số tạp chí và tiền xử lý đều khác nhau. Phép so đúng là thí nghiệm E1 (ngày 13): cùng tài liệu, cùng truy vấn, chỉ đổi chế độ văn bản.
- Trên tập chính chỉ có 500 truy vấn thuộc 70 tạp chí, và khoảng tin cậy theo tạp chí của nDCG@10 chứa 0. Kết luận ở đây là *chưa đủ bằng chứng*, không phải *không có khác biệt*. Với R@100, khoảng bootstrap theo cụm vừa nằm trên 0 nhưng $p=0{,}058$. Bootstrap phân vị với 70 cụm có thể cho khoảng hơi hẹp, nên đề tài coi kết quả này là chưa chắc chắn.
- Khoảng theo truy vấn hẹp hơn khoảng theo tạp chí ở mọi dòng, đúng như dự kiến khi truy vấn cùng tạp chí tương quan với nhau. Nếu chỉ dùng khoảng theo truy vấn, ta sẽ kết luận quá vội rằng R@100 trên tập mở rộng khác 0 có ý nghĩa.
- Điểm tuyệt đối trên dữ liệu có tóm tắt cao hơn khi chỉ dùng tiêu đề (tập chính: nDCG@10 của T2 là 0,189 so với 0,169). Tuy nhiên kho, tập truy vấn và số tạp chí đều khác nhau, nên đây không phải phép so sánh của thí nghiệm E1. E1 (ngày 13) mới so hai chế độ trên cùng tài liệu và truy vấn.
- Số liệu thăm dò là đo trên truy vấn phát triển và chỉ dùng tiêu đề. Chúng không được dùng làm kết quả chính thức. Kết quả chính thức của T1 và T2 sẽ là lần chấm duy nhất trên tập kiểm thử sau khi khoá cấu hình.

**Thời gian và máy.** Toàn bộ script chạy 22,6 s (gồm cả các lần chấm lại với nhãn còn lại để đối chiếu trước và sau gộp), kể cả đọc dữ liệu, tiền xử lý và 10.000 lần bootstrap, hoán vị cho mỗi chỉ số. Chấm điểm 1.000 truy vấn của tập mở rộng mất khoảng 0,09 s cho mỗi phương pháp; xếp hạng và tính chỉ số khoảng 0,3 s. Máy: Docker trên WSL2 (8 CPU), Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, OpenBLAS 8 luồng (không cố định số luồng). `docker ps` trước và sau mỗi lần chạy không có container nào khác (`results/danh_gia/_may.log`). Số đo thời gian chỉ để tham khảo.

## 6. Hạn chế của nhãn: một tạp chí có hai tên

Nhãn "cùng tạp chí" so sánh tên tạp chí đúng từng ký tự. Một tạp chí ghi dưới hai tên (đổi tên, có hoặc không có "The", tên cũ và tên mới) bị tách thành hai nhãn, nên bài cùng tạp chí bị tính là không liên quan. `results/danh_gia/_nhan_tap_chi_trung_ten.py` tìm các cặp như vậy trong **kho và truy vấn phát triển** của hai tập v2. Truy vấn kiểm thử bị bỏ trước khi đếm. Có ba dấu hiệu để tìm: tên chuẩn hoá trùng nhau, tên này nằm trong tên kia hoặc giống nhau từ 0,9 trở lên, và cùng gốc DOI (docs.json không có ISSN). Kết quả nằm trong `nhan_tap_chi_trung_ten.json`, chỉ gồm tên tạp chí và số đếm.

- **Tập chính (71 tạp chí):** 29 ứng viên, nhưng xem tay không có cặp nào là cùng một tạp chí. Đó là *Physical Review* với *Physical Review A–E* (các tạp chí kế thừa khi *Physical Review* tách năm 1970), và các tạp chí chỉ chung gốc DOI của nhà xuất bản (AIP `10.1063/1`, Trans Tech `10.4028/www`, RSC `10.1039/c`).
- **Tập mở rộng (320 tạp chí):** 135 ứng viên. Xem tay thấy 4 cặp là cùng một tạp chí:

| Tên A (kho / truy vấn phát triển) | Tên B (kho / truy vấn phát triển) | Loại |
|---|---|---|
| Journal of the American Medical Association (38 / 2) | JAMA: The Journal of the American Medical Association (56 / 4) | Hai cách ghi tên |
| The Journal of Neuroscience (20 / 3) | Journal of Neuroscience (21 / 2) | Có hoặc không có "The" |
| The Journal of Infectious Diseases (23 / 0) | Journal of Infectious Diseases (16 / 2) | Có hoặc không có "The" |
| Chemical Communications (62 / 4) | Journal of the Chemical Society, Chemical Communications (21 / 2) | Đổi tên năm 1996 |

Có 19 truy vấn phát triển của tập mở rộng bị ảnh hưởng. Nếu gộp nhãn của 4 cặp này, nDCG@10 đổi +0,0003 (T1) và +0,0005 (T2), R@100 đổi −0,0005 và −0,0004. Các mức này nhỏ hơn nhiều so với độ rộng khoảng tin cậy, và chênh T2 − T1 gần như không đổi. Một số cặp chưa rõ được ghi lại nhưng không gộp khi ước lượng: *Journal of Geophysical Research* với các phân mục *Atmospheres* và *Space Physics*; *Atmospheric Chemistry and Physics* với bản *Discussions*.

**Quyết định (18/12/2026): gộp 4 cặp trên thành một nhãn**, trước khi khoá cấu hình và chỉ dựa trên kho và truy vấn phát triển. Bảng gộp nằm trong `configs/gop_tap_chi.csv` (cột `ten_goc`, `ten_chuan`). Tên chuẩn là tên hiện hành của tạp chí, chọn trong hai tên đã có trong dữ liệu: *JAMA: The Journal of the American Medical Association* (tên hiện hành là *JAMA*), *The Journal of Neuroscience* và *The Journal of Infectious Diseases* (tên chính thức có "The"), *Chemical Communications* (tên từ năm 1996). Các cặp chưa rõ (JGR và các phân mục, ACP và *Discussions*, *Physical Review* và A–E) không gộp. Bảng chỉ đổi nhãn khi đánh giá: không đổi tài liệu, truy vấn (hai file truy vấn giữ nguyên SHA-256), tiền xử lý hay 5 quy tắc tạo tập; số tạp chí ở quy tắc 3 và các thống kê tập dữ liệu vẫn đếm theo tên gốc.

Ảnh hưởng đo được khi chạy lại (`danh_gia_t1_t2_phat_trien.json`, trường `truoc_gop` và `chenh_sau_tru_truoc_gop`):

| Tập | Bài kho / truy vấn đổi nhãn | Tạp chí của truy vấn | Chỉ số | T1 trước → sau | T2 trước → sau | T2 − T1 trước → sau |
|---|---|---|---|---|---|---|
| Chính v2 | 0 / 0 | 70 → 70 | mọi chỉ số | không đổi | không đổi | không đổi |
| Mở rộng v2 | 96 / 8 | 286 → 283 | nDCG@10 | 0,1095 → 0,1098 | 0,1271 → 0,1276 | +0,0176 → +0,0179 |
| | | | R@100 | 0,1078 → 0,1073 | 0,1102 → 0,1098 | +0,0025 → +0,0025 |
| | | | P@10 | 0,1019 → 0,1022 | 0,1146 → 0,1152 | +0,0127 → +0,0130 |

Mức đổi trùng với ước lượng trước khi quyết (nDCG@10 +0,0003 với T1, +0,0005 với T2). Có 19 truy vấn thuộc các tạp chí của 4 cặp, nhưng chỉ 8 truy vấn mang tên gốc bị đổi nhãn; số cụm giảm 3 vì *The Journal of Infectious Diseases* không có truy vấn phát triển. R@100 giảm nhẹ vì $R_q$ của các truy vấn này tăng, nên mẫu $\min(100,R_q)$ tăng nhanh hơn số bài liên quan tìm thấy trong top 100. Kết luận về T2 − T1 ở mục 5 không đổi. Trên dữ liệu cũ của mục 4, gộp làm tăng nDCG@10 khoảng 0,004 vì cả hai tên của JAMA đều đủ bài để vào tập chính cũ; số chính của mục 4 vẫn dùng nhãn gốc để đối chiếu với số thăm dò.

Các script chẩn đoán `_chan_doan_tien_xu_ly.py` và `_nhay_pha_hoa.py` (mục 1, mục 4) chạy trước quyết định này và dùng nhãn gốc; số của chúng giữ nguyên làm số lịch sử.
