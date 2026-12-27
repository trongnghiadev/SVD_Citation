# Kết hợp LSA với so khớp từ (H1, H2, H3), quét tham số, E1 và P1

Chương này cài đặt cách kết hợp điểm LSA với điểm so khớp từ ở đề cương mục 4.6, quét tham số theo quy tắc chọn cấu hình của mục này, rồi đo E1 (chỉ tiêu đề so với tiêu đề kèm tóm tắt) và P1 (có và không stemming). Như các chương trước, phần kết hợp chạy hai lần. Lần thứ nhất là **kiểm tra mã** trên dữ liệu và truy vấn phát triển cũ, chỉ tiêu đề, để đối chiếu với số thăm dò. Lần thứ hai là **kết quả thật** trên tiêu đề kèm tóm tắt với truy vấn phát triển mới, ngưỡng bỏ từ phổ biến 50% (khoá ngày 18/12/2026, chương 13 mục 5.2).

Mã nằm trong `src/retrieval.py` (`chuan_hoa_min_max`, `ket_hop_tuyen_tinh`, `hang_canh_tranh`, `ket_hop_rrf`, `chon_cau_hinh`), kiểm tra trong `tests/test_retrieval_ket_hop.py` (20 kiểm tra). Script chạy là `results/ket_hop/_ket_hop.py` (bốn phần `kiem_tra_ma`, `quet`, `e1`, `p1`) và `results/ket_hop/_khao_sat_alpha.py` (khảo sát phụ). Số liệu nằm trong `kiem_tra_ma.json`, `quet_phat_trien.json`, `e1_phat_trien.json`, `p1_phat_trien.json`, `khao_sat_alpha.json`; chỉ số từng truy vấn trong `theo_truy_van_*_phat_trien.csv` và `e1_theo_truy_van_*_phat_trien.csv`, chỉ gồm các cột `doi`, `tap_chi`, `nhan` và chỉ số, không có văn bản. **Mọi số trong chương này đo trên truy vấn phát triển**, dùng để chọn cấu hình, chưa phải kết quả chính thức. Tập kiểm thử chưa được chấm và chưa được đọc nhãn; script từ chối `--tap kiem_thu` khi repo chưa có tag `khoa-cau-hinh`. Mọi p-value trong chương là p của kiểm định hoán vị theo cặp ở mức tạp chí (10.000 lần), **chưa hiệu chỉnh Holm**; khoảng tin cậy 95% là bootstrap theo cụm tạp chí (10.000 lần), nhãn sau khi gộp 4 cặp tạp chí trùng tên.

**Tóm tắt kết quả** (truy vấn phát triển; chi tiết và giới hạn ở các mục sau):

- Kiểm tra mã: H2 *k* = 100, $\alpha=0{,}2$ trên dữ liệu cũ cho R@100 0,1077, trùng số thăm dò; $\alpha=0$ cho đúng thứ hạng BM25.
- H2 chọn *k* = 100, $\alpha=0{,}5$ ở cả hai tập ($\alpha=0{,}5$ là biên của lưới). H2 − T2 về R@100: +0,041 (chính) và +0,027 (mở rộng), CI trên 0; nDCG@10 cũng tăng.
- H2b (T2 − L1, *k* của L1 chọn riêng): tập chính chưa đủ bằng chứng; tập mở rộng BM25 hơn LSA về nDCG@10.
- E1, H2c: về nDCG@10, tập chính chưa đủ bằng chứng, tập mở rộng được ủng hộ. Về R@100, khoảng cách không "hẹp lại": khi có tóm tắt, LSA đứng trên BM25 ở cả hai tập, với khoảng cách lớn hơn khi chỉ có tiêu đề (đính chính 28/12/2026, mục 6).
- RRF kém kết hợp tuyến tính ở tập mở rộng; bỏ stemming không có lợi.

## 1. Kết hợp tuyến tính sau chuẩn hoá min-max (H1, H2)

Cosine LSA nằm trong $[-1,1]$, còn điểm BM25 không có chặn trên và thang của nó đổi theo truy vấn (truy vấn nhiều từ hiếm có điểm lớn). Cộng thẳng hai điểm thì BM25 lấn át. Vì vậy mỗi nguồn được chuẩn hoá min-max **trên từng truy vấn**, lấy min và max trên mọi tài liệu của kho:

$$\tilde s(d)=\frac{s(d)-\min_{d'}s(d')}{\max_{d'}s(d')-\min_{d'}s(d')},\qquad s_{\text{KH}}=\alpha\,\tilde s_{\text{LSA}}+(1-\alpha)\,\tilde s_{\text{từ}} .$$

H2 dùng BM25 làm $s_{\text{từ}}$, H1 dùng cosine tf×idf. $\alpha$ là trọng số của LSA. Trên mỗi truy vấn, $\tilde s$ là một hàm affine với hệ số dương của $s$, nên không đổi thứ tự. Do đó:

- $\alpha=0$ cho $s_{\text{KH}}=\tilde s_{\text{BM25}}$, cùng thứ hạng với BM25. Quy trình chọn tham số vì vậy luôn có BM25 trong lưới và có thể tự kết luận "LSA không giúp ích".
- $\alpha=1$ cho cùng thứ hạng với LSA thuần.

**Hàng hằng số.** Nếu $\max s=\min s$ trên một truy vấn (gồm truy vấn rỗng có điểm 0 ở mọi tài liệu), mẫu số bằng 0. Chương trình quy ước $\tilde s=0$ ở mọi tài liệu: nguồn đó không phân biệt được tài liệu nào nên không góp gì vào điểm kết hợp. Không sinh NaN hay inf; điểm đầu vào có NaN hoặc inf thì báo lỗi. Một truy vấn chỉ bị coi là rỗng với phương pháp kết hợp khi nó rỗng với **cả hai** nguồn (khi đó cả ba chỉ số bằng 0, như T1). Trên dữ liệu thật, truy vấn rỗng với BM25 cũng rỗng với LSA: 2 truy vấn ở tập chính, 1 ở tập mở rộng.

**Kiểm tra $\alpha=0$** (đề cương mục 5.5, tiêu chí "trùng hoàn toàn"). Một biến đổi đơn điệu tăng vẫn có thể làm hai điểm khác nhau rất ít trở thành bằng nhau sau khi làm tròn, khi đó luật phá hoà có thể đảo thứ tự của chúng. Vì vậy điều kiện được kiểm cả bằng test lẫn trên dữ liệu thật:

- `test_alpha_0_cho_dung_thu_hang_bm25`: trên ba kho tổng hợp có nhiều tài liệu hoà điểm 0 và có truy vấn rỗng, thứ hạng đầy đủ (mọi tài liệu) của H2 với $\alpha=0$ trùng thứ hạng BM25, bằng cả `top_k` lẫn `evaluation.xep_hang`. Kiểm tra tương tự cho H1 so với T1.
- Trên dữ liệu thật: top 100 của H2 ($\alpha=0$) khác top 100 của BM25 ở **0 truy vấn**, với mọi *k*, cả hai tập; H1 ($\alpha=0$) so với T1 cũng 0; dữ liệu cũ cũng 0 (`kiem_tra_alpha_0_so_hang_khac` trong các file json).

**Ví dụ tính tay** (`test_ket_hop_tuyen_tinh_tinh_tay`). Ba tài liệu, cosine LSA $(-0{,}2;\ 0{,}6;\ 0{,}2)$, BM25 $(8;\ 0;\ 2)$. Sau chuẩn hoá: LSA $(0;\ 1;\ 0{,}5)$, BM25 $(1;\ 0;\ 0{,}25)$. Với $\alpha=0{,}2$: $s_{\text{KH}}=(0{,}8;\ 0{,}2;\ 0{,}3)$. Tài liệu 3 vượt tài liệu 2 nhờ BM25 dù LSA xếp tài liệu 2 cao nhất.

**Chi phí.** Mọi phép toán là phép toán phần tử trên ma trận đặc $n_q\times n$ (1.000 × 11.677 ở tập mở rộng, 93 MB float64). Chuẩn hoá mỗi nguồn một lần cho mỗi *k*, sau đó mỗi giá trị $\alpha$ chỉ còn một phép cộng có trọng số (`da_chuan_hoa=True`).

## 2. RRF (H3)

Cách đối chứng là hợp nhất theo hạng nghịch đảo [14] với hằng số $c=60$:

$$s_{\text{RRF}}(d)=\frac1{60+r_{\text{LSA}}(d)}+\frac1{60+r_{\text{BM25}}(d)} .$$

RRF chỉ dùng thứ tự, không cần chuẩn hoá và không có trọng số: hai nguồn được coi ngang nhau. Hạng tính trên toàn bộ kho bằng `hang_canh_tranh`: $r(d)=1+\#\{d':s(d')>s(d)\}$, tức **tài liệu hoà điểm nhận cùng hạng** (kiểu "1, 2, 2, 4"). Quy ước này cần thiết với BM25: mọi tài liệu không chung từ nào với truy vấn có điểm 0, thường là hàng nghìn tài liệu. Nếu phá hoà tuỳ ý, chúng nhận các hạng khác nhau, và chênh lệch $1/(60+r)$ giữa chúng (ví dụ hạng 2.000 so với 3.000: $1{,}6\times10^{-4}$) lớn hơn chênh lệch giữa hai hạng kề nhau của LSA quanh hạng 100 ($3{,}9\times10^{-5}$), nên nhiễu sẽ quyết định thứ tự. Một nguồn có hàng hằng số cho mọi tài liệu hạng 1, tức cộng cùng một hằng số, không đổi thứ tự (`test_rrf_nguon_hang_so_khong_doi_thu_tu`). Mỗi hàng được sắp một lần ($O(n\log n)$) rồi đếm bằng `searchsorted`; test so với định nghĩa đếm trực tiếp trên dữ liệu có nhiều hoà.

## 3. Quy tắc chọn tham số

Theo mục 4.6, cố định trước khi xem tập kiểm thử:

1. Chọn $(k_1,b)$ theo nDCG@10 của riêng BM25, trên lưới $k_1\in\{0{,}6;\ 0{,}9;\ 1{,}2;\ 1{,}5;\ 2{,}0\}$, $b\in\{0{,}25;\ 0{,}5;\ 0{,}75;\ 1\}$ (20 cấu hình, mục 4.2).
2. Với BM25 đã chọn, chọn $(k,\alpha)$ của H2 có R@100 cao nhất trong các cấu hình có nDCG@10 không thấp hơn BM25 quá 0,002. Lưới: $k\in\{100;200;300;500;800\}$ (như L1), $\alpha\in\{0;\ 0{,}1;\ \dots;\ 0{,}5\}$ (30 cấu hình).

`chon_cau_hinh` cài bước 2: so trên giá trị trung bình **đầy đủ (float64), không làm tròn** (số trong bảng và json làm tròn 4 chữ số chỉ để trình bày; mục 5.3: ngưỡng 0,002 chỉ dùng khi chọn cấu hình), hoà R@100 thì lấy nDCG@10 cao hơn, rồi cấu hình có *k* và $\alpha$ nhỏ hơn. Vì lưới có $\alpha=0$, luôn có ít nhất một cấu hình đạt. Lần chạy đầu (cùng ngày) so trên trung bình đã làm tròn 4 chữ số; sau khi rà soát, mọi phép chọn (lưới BM25, H1, H2, H3, cấu hình chọn riêng của H2 ở E1, P1 và khảo sát phụ) được chạy lại trên số đầy đủ. Các cấu hình này không đổi, và các số đếm cấu hình đạt ngưỡng cũng không đổi (30/30 cho H2 và H1 ở cả hai tập, 5/5 và 3/5 cho H3, 15/30 cho H2 chỉ tiêu đề ở E1). Riêng quy tắc lấy *k* cho L1 trong H2b và H2c là quy tắc mới (quyết định ngày 18/12/2026, xem dưới), không phải kết quả của việc chạy lại: lần chạy đầu dùng L1 *k* = 100 ở cả hai tập; theo quy tắc mới, tập chính vẫn là *k* = 100, tập mở rộng đổi sang *k* = 800.

Các điểm đề cương không ghi rõ được xử lý theo các quy ước sau của báo cáo:

- **Mỗi tập chọn riêng** $(k_1,b,k,\alpha)$, vì hai tập là hai kho khác nhau.
- **H1** dùng cùng lưới và cùng quy tắc, với T1 làm tham chiếu ở bước 2 (thay BM25).
- **L1 trong cặp H2b (T2 − L1).** Quyết định ngày 18/12/2026: *k* của L1 được chọn riêng theo nDCG@10 của chính L1 trên truy vấn phát triển, mỗi tập riêng, trên lưới *k* ∈ {100, 200, 300, 500, 800}; hoà nDCG@10 thì lấy R@100 cao hơn, rồi *k* nhỏ hơn; so trên số đầy đủ. T2 − L1 ở mọi *k* được báo kèm làm phân tích độ nhạy (mục 5.2).
- **H3** chỉ có tham số *k*; dùng cùng quy tắc với BM25 làm tham chiếu. Nếu không *k* nào đạt ngưỡng (xảy ra ở dữ liệu cũ), báo cấu hình nDCG@10 cao nhất và ghi chú.

## 4. Kiểm tra mã trên dữ liệu cũ, chỉ tiêu đề

Dữ liệu và truy vấn phát triển cũ (`truy_van_chinh.csv`, 1.000 truy vấn), kho 6.164 tài liệu × 4.679 từ (tiền xử lý thăm dò như chương 12, 13), BM25 mặc định $k_1=1{,}2$, $b=0{,}75$, $\alpha=0{,}2$, nhãn gốc. Số thăm dò lấy từ log `nhat_ky_phan_tich_tuong_ung.txt`, đo trên đúng kho này.

| H2, $\alpha=0{,}2$ | P@10 | R@100 | nDCG@10 | Thăm dò (P@10 / R@100 / nDCG@10) | Lệch |
|---|---:|---:|---:|---|---|
| *k* = 100 | 0,1661 | **0,1077** | 0,1815 | 0,1661 / 0,1077 / 0,1815 | 0 / 0 / 0 |
| *k* = 300 | 0,1648 | 0,1056 | 0,1809 | – / 0,1056 / 0,1808 | R 0; nDCG +0,0001 |
| *k* = 500 | 0,1644 | 0,1049 | 0,1809 | – / 0,1049 / 0,1809 | 0 / 0 |
| *k* = 800 | 0,1645 | 0,1042 | 0,1808 | (bảng 5.6a không có) | – |

🔢 H2 *k* = 100, $\alpha=0{,}2$: R@100 gần 0,108 (bảng 5.6a làm tròn từ 0,1077): **đạt, trùng đến bốn chữ số**. Với tiền xử lý chính thức 7 bước (chế độ chỉ tiêu đề), H2 *k* = 100 cho 0,1528 / 0,0949 / 0,1686, thấp hơn khoảng 0,013 ở cả ba chỉ số, cùng cỡ với độ lệch của T1, T2, L1 ở chương 12, 13 (do khuôn mẫu Cancer Research, thẻ định dạng và tiếng Đức). RRF trên dữ liệu cũ không có *k* nào đạt ngưỡng nDCG@10 (tốt nhất 0,1717 ở *k* = 800, so với BM25 0,1816), khớp nhận xét thăm dò "RRF kém kết hợp tuyến tính" ở mục 5.6a.

## 5. Kết quả thật: quét tham số trên tiêu đề kèm tóm tắt

Kho: tập chính 5.496 tài liệu × 11.220 từ (500 truy vấn phát triển thuộc 70 tạp chí sau gộp tên), tập mở rộng 11.677 × 20.623 (1.000 truy vấn). 29–30% phần tử của ma trận tf có tf > 1 (chỉ tiêu đề: 2%), nên $k_1$ và *b* có tác dụng thật. SVD S2 *k* = 800: tập chính 2.000 bước, 131 s; tập mở rộng 2.150 bước, 263 s (lần chạy cuối); phần dư $\le1{,}1\times10^{-9}\theta_1$.

### 5.1. Bước 1: BM25

| Tập | $(k_1,b)$ chọn | nDCG@10 | R@100 | Mặc định (1,2; 0,75) | Chọn − mặc định, nDCG@10 |
|---|---|---:|---:|---:|---|
| Chính | (1,5; 0,5) | 0,1959 | 0,1247 | 0,1933 | +0,0025 [−0,0015; +0,0064], p = 0,23 |
| Mở rộng | (0,9; 0,75) | 0,1296 | 0,1116 | 0,1291 | +0,0005 [−0,0010; +0,0021], p = 0,50 |

Trên 20 cấu hình, nDCG@10 chỉ dao động 0,1865–0,1959 (chính) và 0,1247–0,1296 (mở rộng). Lợi ích của việc chỉnh $(k_1,b)$ nhỏ và không có ý nghĩa thống kê; một phần là lạc quan do chọn trên chính các truy vấn này.

### 5.2. Bước 2: H2, H1, H3

![H2 theo α và k](../results/ket_hop/h2_theo_alpha_phat_trien.png)

Hình: nDCG@10 và R@100 của H2 theo $\alpha$ cho từng *k*. Đường chấm là BM25 đã chọn, đường gạch là ngưỡng BM25 − 0,002, vòng cam là cấu hình chọn.

| Phương pháp | Chính: nDCG@10 | P@10 | R@100 | Mở rộng: nDCG@10 | P@10 | R@100 |
|---|---:|---:|---:|---:|---:|---:|
| T1: tf×idf | 0,1830 | 0,1712 | 0,1221 | 0,1117 | 0,1039 | 0,1097 |
| T2: BM25 (đã chọn) | 0,1959 | 0,1874 | 0,1247 | 0,1296 | 0,1171 | 0,1116 |
| L1: LSA *k* = 100 | 0,1931 | 0,1938 | 0,1853 | 0,1010 | 0,0979 | 0,1352 |
| L1: LSA, *k* chọn riêng (chính 100; mở rộng 800) | 0,1931 | 0,1938 | 0,1853 | 0,1176 | 0,1097 | 0,1279 |
| H1: tf×idf + LSA (*k* = 100, $\alpha=0{,}5$) | 0,2096 | 0,2010 | 0,1699 | 0,1307 | 0,1207 | 0,1392 |
| **H2: BM25 + LSA (*k* = 100, $\alpha=0{,}5$)** | **0,2141** | **0,2046** | 0,1654 | **0,1372** | **0,1249** | 0,1382 |
| H3: RRF (chính *k* = 100; mở rộng *k* = 300) | 0,2097 | 0,2010 | 0,1689 | 0,1277 | 0,1188 | 0,1335 |

**Cấu hình chọn** cho H2 ở cả hai tập là *k* = 100, $\alpha=0{,}5$. Cả 30 cấu hình H2 đều đạt ngưỡng nDCG@10 ở cả hai tập: khi có tóm tắt, thêm LSA không làm giảm nDCG@10 mà còn tăng. Với mọi *k*, R@100 tăng đều theo $\alpha$, và *k* = 100 cho R@100 cao nhất ở mọi $\alpha$ ở tập chính, và ở tập mở rộng khi $\alpha\ge0{,}2$. **Cấu hình chọn nằm ở biên trên của lưới $\alpha$**: $\alpha=0{,}5$ là điểm chặn của lưới, không phải điểm tối ưu (mục 5.4). Vì vậy lợi ích R@100 của H2 so với T2 dưới đây là con số thận trọng. Ngưỡng của bước 2 neo vào nDCG@10 của BM25, nên khi LSA thuần đã có nDCG@10 gần BM25 (tập chính), mọi cấu hình đều đạt ngưỡng và quy tắc "R@100 cao nhất" đẩy cấu hình về phía LSA.

Chênh lệch (CI 95% theo cụm tạp chí; p chưa Holm). Dòng đánh dấu ★ là bốn cặp chỉ định trước của mục 5.3, sẽ hiệu chỉnh Holm ở ngày 20 trên tập kiểm thử. Dòng H2 − T2 về nDCG@10 là điều kiện của giả thuyết H3 (cận dưới CI > −0,005), không phải cặp Holm.

| So sánh | Chỉ số | Tập chính | Tập mở rộng |
|---|---|---|---|
| ★ T2 − T1 (H2a) | nDCG@10 | +0,0129 [−0,0015; +0,0267], p = 0,099 | +0,0179 [+0,0102; +0,0264], p = 0,0001 |
| ★ T2 − L1, *k* chọn riêng (H2b) | nDCG@10 | +0,0027 [−0,0229; +0,0278], p = 0,84 (*k* = 100) | +0,0120 [+0,0043; +0,0193], p = 0,0023 (*k* = 800) |
| ★ H2 − T2 (H3) | R@100 | **+0,0407 [+0,0316; +0,0509]**, p = 0,0001 | **+0,0266 [+0,0205; +0,0329]**, p = 0,0001 |
| ★ H2 − H1 | nDCG@10 | +0,0045 [−0,0054; +0,0146], p = 0,40 | +0,0066 [+0,0011; +0,0122], p = 0,021 |
| H2 − T2 (điều kiện H3) | nDCG@10 | +0,0182 [+0,0051; +0,0326], p = 0,0095 | +0,0076 [+0,0021; +0,0134], p = 0,0093 |
| H2 − H1 | R@100 | −0,0045 [−0,0079; −0,0016], p = 0,0037 | −0,0011 [−0,0035; +0,0014], p = 0,39 |
| H2 − L1 (*k* = 100) | R@100 | −0,0199 [−0,0289; −0,0118], p = 0,0001 | +0,0029 [−0,0011; +0,0071], p = 0,15 |
| H2 − L1 (*k* chọn riêng) | R@100 | như dòng trên (*k* = 100) | +0,0103 [+0,0034; +0,0163], p = 0,0013 (*k* = 800) |
| H2 − H3 | nDCG@10 | +0,0044 [−0,0018; +0,0109], p = 0,19 | +0,0095 [+0,0049; +0,0143], p = 0,0002 |
| H2 − H3 | R@100 | −0,0035 [−0,0067; −0,0007], p = 0,025 | +0,0047 [−0,0011; +0,0092], p = 0,067 |
| H3 − T2 | R@100 | +0,0442 [+0,0339; +0,0557] | +0,0219 [+0,0149; +0,0307] |

**Độ nhạy của H2b theo *k*.** T2 − L1 về nDCG@10 ở mọi *k* của lưới (số đầy đủ trong trường `so_sanh` của `quet_phat_trien.json`, khoá `T2_tru_L1_k*`; khoá `T2_tru_L1` là phương án chính):

| *k* của L1 | Chính: L1 nDCG@10 | Chính: T2 − L1 | Mở rộng: L1 nDCG@10 | Mở rộng: T2 − L1 |
|---:|---:|---|---:|---|
| 100 | **0,1931** | +0,0027 [−0,0229; +0,0278], p = 0,84 | 0,1010 | +0,0286 [+0,0176; +0,0399], p = 0,0001 |
| 200 | 0,1910 | +0,0048 [−0,0155; +0,0245], p = 0,65 | 0,1062 | +0,0234 [+0,0128; +0,0337], p = 0,0001 |
| 300 | 0,1930 | +0,0028 [−0,0163; +0,0213], p = 0,77 | 0,1113 | +0,0184 [+0,0087; +0,0277], p = 0,0003 |
| 500 | 0,1862 | +0,0096 [−0,0065; +0,0250], p = 0,26 | 0,1145 | +0,0151 [+0,0063; +0,0237], p = 0,0012 |
| 800 | 0,1875 | +0,0084 [−0,0065; +0,0228], p = 0,29 | **0,1176** | +0,0120 [+0,0043; +0,0193], p = 0,0023 |

In đậm là *k* chọn riêng. Kết luận định tính của H2b không đổi theo *k*. Ở tập chính mọi CI chứa 0: chưa đủ bằng chứng BM25 hơn LSA về nDCG@10. Ở tập mở rộng mọi CI nằm trên 0, và mức chênh giảm dần khi *k* tăng (0,029 → 0,012). Ở tập chính, *k* = 100 và *k* = 300 gần như hoà về nDCG@10 (0,1931 so với 0,1930), nên lựa chọn *k* ở tập này không ổn định, nhưng không đổi kết luận.

**Nhận xét** (trên truy vấn phát triển, số chọn trên chính các truy vấn này nên hơi lạc quan):

- **H2 tăng R@100 rõ rệt so với BM25** ở cả hai tập, và nDCG@10 cũng tăng. Điều kiện của giả thuyết H3 ("cận dưới CI của H2 − T2 về nDCG@10 cao hơn −0,005") đạt ở cả hai tập trên truy vấn phát triển. Khác với thăm dò trên tiêu đề (mục 5.6a), nơi kết hợp không có ích ở tập mở rộng.
- **Ở tập chính, H2 có R@100 thấp hơn L1 thuần** (0,1654 so với 0,1853), nhưng nDCG@10 cao hơn (0,2141 so với 0,1931). Ở tập mở rộng, R@100 của H2 và L1 không khác có ý nghĩa (+0,0029 [−0,0011; +0,0071]) còn nDCG@10 của H2 cao hơn hẳn. Chỉ ở tập mở rộng, kết hợp giữ được độ phủ của LSA mà có độ chính xác ở đầu danh sách của BM25; ở tập chính nó đổi một phần R@100 lấy nDCG@10.
- **Đóng góp của BM25 so với tf×idf trong kết hợp** (H2 − H1) nhỏ: +0,005 đến +0,007 về nDCG@10, chỉ có ý nghĩa ở tập mở rộng; ở tập chính H1 còn hơn H2 về R@100.
- **RRF kém tuyến tính ở tập mở rộng** (nDCG@10 −0,0095, có ý nghĩa) và chỉ 3/5 giá trị *k* đạt ngưỡng; ở tập chính hai cách tương đương về nDCG@10, RRF hơn chút về R@100. Kết quả này khớp nhận xét thăm dò rằng RRF coi hai nguồn ngang nhau trong khi một nguồn yếu hơn.

### 5.3. Kiểm tra tái lập

T1 và các giá trị L1 trùng chương 13 ở ngưỡng 50% (T1 chính 0,1830 / 0,1221; L1 *k* = 100 chính 0,1931 / 0,1853; mở rộng 0,1010 / 0,1352). BM25 mặc định trùng T2 ngưỡng 50% của chương 13 (0,1933 và 0,1291).

### 5.4. Khảo sát phụ: $\alpha>0{,}5$

Vì cấu hình chọn nằm ở biên $\alpha=0{,}5$, `_khao_sat_alpha.py` chấm thêm $\alpha\in\{0{,}6;\dots;1{,}0\}$ trên cùng dữ liệu, cùng $(k_1,b)$ và cùng SVD. **Khảo sát này không tham gia chọn cấu hình**; lưới và quy tắc của đề cương giữ nguyên. Cấu hình tốt nhất ngoài biên được tìm bằng cùng quy tắc, trên số đầy đủ. Kiểm tra kèm: $\alpha=1$ cho đúng chỉ số của L1 ở mọi *k* (0 phần tử khác), và các cấu hình $\alpha=0{,}5$ trùng lần quét chính.

| *k* = 100 | $\alpha$ = 0,5 | 0,6 | 0,7 | 0,8 | 0,9 | 1,0 (= L1) |
|---|---:|---:|---:|---:|---:|---:|
| Chính: nDCG@10 | 0,2141 | 0,2101 | 0,2058 | 0,2044 | 0,2037 | 0,1931 |
| Chính: R@100 | 0,1654 | 0,1719 | 0,1771 | 0,1812 | 0,1838 | 0,1853 |
| Mở rộng: nDCG@10 | 0,1372 | 0,1319 | 0,1255 | 0,1179 | 0,1094 | 0,1010 |
| Mở rộng: R@100 | 0,1382 | 0,1400 | 0,1403 | 0,1397 | 0,1373 | 0,1352 |

Nếu lưới kéo dài đến 1, quy tắc chọn sẽ chọn $\alpha=0{,}9$ ở tập chính (R@100 0,1838, nDCG@10 0,2037; so với $\alpha=0{,}5$: R@100 +0,0184 [+0,0109; +0,0267], nDCG@10 −0,0103 [−0,0243; +0,0029]) và $\alpha=0{,}6$ ở tập mở rộng (R@100 +0,0018 [+0,0003; +0,0033], nDCG@10 −0,0053 [−0,0075; −0,0031]). Ở tập chính, quy tắc "R@100 cao nhất miễn nDCG@10 không thua BM25 quá 0,002" đẩy cấu hình về gần LSA thuần, vì LSA thuần ở đây đã có nDCG@10 gần BM25. Quyết định ngày 18/12/2026: giữ lưới $\alpha\le0{,}5$ của đề cương. Lưới đã được cố định trước khi xem điểm, và với $\alpha=0{,}9$ phép kết hợp gần như bỏ BM25, mất ý nghĩa đối với RQ3. Khảo sát $\alpha>0{,}5$ chỉ mô tả, không tham gia chọn cấu hình.

## 6. E1: chỉ tiêu đề so với tiêu đề kèm tóm tắt

**Cách làm.** Cùng tài liệu: kho của mỗi tập chỉ gồm bài còn lại sau bước 7 ở **cả hai** chế độ (tập chính 5.446 bài, bỏ 50 bài chỉ có dưới 2 từ tiêu đề trong từ vựng; tập mở rộng 11.517, bỏ 160; không bài nào bị bỏ vì phần tóm tắt). Từ vựng của mỗi chế độ (bước 6) được học trên toàn kho trước khi lấy giao (5.496 và 11.677 bài), còn $n$, df, idf, avgdl và SVD tính trên kho chung sau khi lấy giao. Cách này giống quan hệ giữa bước 6 và bước 7 của quy trình chính (từ vựng học trước khi bỏ tài liệu), và 50 hay 160 bài bị bỏ chỉ chiếm 0,9% và 1,4% kho. Cùng truy vấn: tiêu đề của các truy vấn phát triển. Chế độ chỉ tiêu đề dùng ngưỡng bỏ từ phổ biến 10% (mục 3.4), chế độ có tóm tắt dùng 50%. Mỗi chế độ có SVD riêng. Bảng chính dùng **cấu hình cố định** đã chọn ở mục 5 cho cả hai chế độ. Riêng L1 dùng *k* chọn riêng ở mỗi chế độ theo quy tắc của H2b (phương án chính, xem H2c bên dưới); L1 *k* = 100 ghi kèm. Cấu hình H2 chọn riêng cho từng chế độ (cùng quy tắc, số đầy đủ) cũng ghi kèm. Hình dùng T2 và H2 cố định, L1 *k* chọn riêng.

![E1](../results/ket_hop/e1_phat_trien.png)

| Tập | Chế độ | T2 nDCG@10 / R@100 | L1 *k* = 100 | L1 *k* chọn riêng | H2 cố định | H2 chọn riêng |
|---|---|---|---|---|---|---|
| Chính | Chỉ tiêu đề | 0,1457 / 0,0887 | 0,0940 / 0,0831 | 0,1256 / 0,0908 (*k* = 800) | 0,1249 / 0,0908 | 0,1480 / 0,0954 (*k* = 100, $\alpha=0{,}2$; BM25 (0,9; 0,5)) |
| Chính | Kèm tóm tắt | 0,1969 / 0,1251 | 0,1946 / 0,1866 | như *k* = 100 | 0,2143 / 0,1657 | như cố định |
| Mở rộng | Chỉ tiêu đề | 0,0970 / 0,0780 | 0,0484 / 0,0515 | 0,0701 / 0,0702 (*k* = 800) | 0,0771 / 0,0661 | 0,0986 / 0,0818 (*k* = 200, $\alpha=0{,}1$; BM25 (0,9; 0,5)) |
| Mở rộng | Kèm tóm tắt | 0,1286 / 0,1124 | 0,1007 / 0,1348 | 0,1176 / 0,1298 (*k* = 800) | 0,1363 / 0,1377 | như cố định |

Chênh "kèm tóm tắt − chỉ tiêu đề" về nDCG@10: T2 cố định +0,051 (chính) và +0,032 (mở rộng); L1 *k* chọn riêng +0,069 và +0,047 (với *k* = 100: +0,101 và +0,052); H2 cố định +0,089 và +0,059; mọi CI nằm trên 0.

**H2c (khoảng cách BM25 − LSA hẹp hơn khi có tóm tắt).** Quyết định ngày 18/12/2026: trong E1, L1 ở mỗi chế độ dùng *k* chọn riêng theo cùng quy tắc như H2b (nDCG@10 của chính L1 trên truy vấn phát triển; hoà thì R@100, rồi *k* nhỏ hơn). Đây là **phương án chính** (trường `H2c_phuong_an_chinh` trong `e1_phat_trien.json`). Phương án L1 *k* = 100 cố định ở cả hai chế độ được giữ làm phân tích độ nhạy. Ở chế độ chỉ tiêu đề, L1 được chọn *k* riêng nhưng T2 vẫn giữ $(k_1,b)$ cố định của chế độ kèm tóm tắt; BM25 chọn riêng ở chỉ tiêu đề tốt hơn khoảng 0,001 nDCG@10 (0,1469 so với 0,1457 ở tập chính, 0,0981 so với 0,0970 ở tập mở rộng), nên cách làm này hơi thiên về phía thu hẹp khoảng cách ít hơn, tức là hướng thận trọng cho H2c. Ở tập chính kèm tóm tắt, L1 *k* = 100 hơn *k* = 300 chỉ $1{,}7\times10^{-6}$ nDCG@10, nên *k* chọn của chế độ này gần như hoà. Khoảng cách T2 (cố định) − L1; hai cột cuối là T2 − L1 ở chỉ tiêu đề trừ T2 − L1 ở kèm tóm tắt, số dương nghĩa là LSA tăng nhiều hơn BM25:

| Tập | L1 | nDCG@10: chỉ tiêu đề | nDCG@10: kèm tóm tắt | Mức LSA cải thiện so với BM25, nDCG@10 | Mức LSA cải thiện so với BM25, R@100 |
|---|---|---:|---:|---|---|
| Chính | **Chính: *k* chọn riêng (800; 100)** | 0,0201 | 0,0023 | +0,0178 [−0,0025; +0,0382], p = 0,093 | **+0,0595 [+0,0432; +0,0774]**, p = 0,0001 |
| Mở rộng | **Chính: *k* chọn riêng (800; 800)** | 0,0269 | 0,0110 | **+0,0159 [+0,0072; +0,0247]**, p = 0,0003 | **+0,0253 [+0,0173; +0,0353]**, p = 0,0001 |
| Chính | Độ nhạy: *k* = 100 cố định | 0,0517 | 0,0023 | +0,0494 [+0,0303; +0,0693], p = 0,0001 | +0,0671 [+0,0504; +0,0854], p = 0,0001 |
| Mở rộng | Độ nhạy: *k* = 100 cố định | 0,0487 | 0,0279 | +0,0208 [+0,0095; +0,0328], p = 0,001 | +0,0489 [+0,0393; +0,0588], p = 0,0001 |

(*k* trong ngoặc: chỉ tiêu đề; kèm tóm tắt.) Về R@100 với *k* chọn riêng, khi chỉ có tiêu đề, BM25 và LSA gần nhau (T2 − L1: −0,0021 ở tập chính, +0,0078 ở tập mở rộng); khi có tóm tắt, LSA hơn BM25 (−0,0615 và −0,0174). Với *k* = 100: từ +0,0056 sang −0,0615 (chính) và từ +0,0265 sang −0,0224 (mở rộng).

**Kết luận về H2c trên truy vấn phát triển** (phương án chính):

- Về nDCG@10: ở tập chính **chưa đủ bằng chứng** (mức thu hẹp +0,018, CI chứa 0); ở tập mở rộng **được ủng hộ** (+0,016, CI trên 0).
- Về R@100: **không diễn đạt được bằng "hẹp lại"**. LSA tăng nhiều hơn BM25 ở cả hai tập (+0,0595 và +0,0253, CI trên 0). Nhưng ở tập chính, LSA đã nhỉnh hơn từ khi chỉ có tiêu đề, và khoảng cách rộng ra (0,0021 → 0,0615); ở tập mở rộng, thứ tự đổi chiều và độ lớn cũng tăng (0,0078 → 0,0174).

**Đính chính (28/12/2026).** Bản trước ghi H2c "được ủng hộ ở cả hai tập" về R@100. Câu đó đọc sai dấu: số dương ở cột cuối nghĩa là LSA cải thiện nhiều hơn BM25, không phải khoảng cách nhỏ đi. Các số đo không đổi; chỉ tên cột và lời diễn giải được sửa.

Phân tích độ nhạy cho thấy nếu giữ *k* = 100 cho L1 chỉ tiêu đề, khoảng cách ở chế độ chỉ tiêu đề lớn hơn nhiều (0,052 so với 0,020 ở tập chính). Phần chênh đó đến từ việc *k* nhỏ không hợp với tiêu đề ngắn, không phải từ việc thiếu tóm tắt. Vì vậy phương án chính so mỗi chế độ ở *k* tốt nhất trong lưới; với chỉ tiêu đề, *k* nằm ở biên 800 và nDCG@10 của L1 vẫn đang tăng (tập chính 0,1164 ở *k* = 500 lên 0,1256 ở *k* = 800; tập mở rộng 0,0608 lên 0,0701).

E1 đổi cùng lúc ba thứ: nội dung tài liệu (thêm tóm tắt), ngưỡng bỏ từ phổ biến (10% → 50%) và do đó từ vựng. Ngưỡng là yếu tố gây nhiễu. Theo chương 13 (mục 5.2), đổi ngưỡng từ 10% sang 50% trên cùng dữ liệu có tóm tắt làm nDCG@10 của T2 và L1 đổi không vượt 0,009 (tập chính) và 0,005 (tập mở rộng) (lớn nhất 0,0084 và 0,0042), nhỏ hơn hoặc cùng cỡ với mức thu hẹp nDCG@10 của phương án chính (+0,018 và +0,016), nên với nDCG@10 yếu tố này không loại trừ được; với R@100 (mức cải thiện +0,060 và +0,025) thì nhỏ hơn nhiều. Số đó đo trên dữ liệu có tóm tắt; ảnh hưởng của ngưỡng trên dữ liệu chỉ tiêu đề chưa được đo. Một giải thích có thể là ma trận có tóm tắt đặc hơn khoảng 8 lần (nnz 41.080 so với 313.169 ở tập chính), nên các cặp từ đồng xuất hiện đủ nhiều để SVD tách được chủ đề; E1 không tách được nguyên nhân này khỏi các yếu tố trên.

**$\alpha$ tốt nhất phụ thuộc cách biểu diễn.** Trên chỉ tiêu đề, cấu hình cố định ($\alpha=0{,}5$) làm nDCG@10 của H2 thấp hơn BM25 cố định khoảng 0,02 ở cả hai tập. Cấu hình chọn riêng có $\alpha=0{,}2$ (chính) và $\alpha=0{,}1$ (mở rộng); chỉ 15/30 cấu hình đạt ngưỡng ở mỗi tập. So với BM25 chọn riêng ở cùng chế độ chỉ tiêu đề, H2 chọn riêng tăng R@100 ít: 0,0883 → 0,0954 (+0,007, tập chính) và 0,0791 → 0,0818 (+0,003, tập mở rộng), gần với kết quả thăm dò ở mục 5.6a. Vì vậy cấu hình khoá cho dữ liệu có tóm tắt không dùng được cho dữ liệu chỉ có tiêu đề.

## 7. P1: không stemming

Tiêu đề kèm tóm tắt, ngưỡng 50%, cấu hình cố định của mục 5; so với bản có stemming (Snowball) trên cùng truy vấn. Bỏ stemming làm từ vựng tăng từ 11.220 lên 16.771 từ (chính) và từ 20.623 lên 29.389 (mở rộng); số tài liệu sau bước 7 không đổi.

| Không stemming − có stemming, nDCG@10 | Tập chính | Tập mở rộng |
|---|---|---|
| T1 | −0,0108 [−0,0213; −0,0010] | −0,0008 [−0,0054; +0,0038] |
| T2 | −0,0172 [−0,0282; −0,0069] | −0,0003 [−0,0048; +0,0042] |
| L1 *k* = 100 | −0,0071 [−0,0199; +0,0058] | +0,0041 [−0,0021; +0,0105] |
| H2 cố định | −0,0189 [−0,0297; −0,0084] | −0,0051 [−0,0105; +0,0005] |

Về R@100, bỏ stemming làm T1, T2 giảm có ý nghĩa ở cả hai tập (−0,004 đến −0,007), L1 và H2 thay đổi không có ý nghĩa. Stemming có ích cho so khớp từ và ảnh hưởng LSA ít hơn. Một giả thuyết (chưa kiểm chứng) là LSA tự gom các biến thể của một từ vì chúng xuất hiện trong cùng ngữ cảnh. Giữ stemming như cấu hình mặc định.

## 8. Thời gian và máy

Laptop Intel i5-10300H, Docker trên WSL2, Python 3.12.16, numpy 2.5.5, scipy 1.18.1, OpenBLAS 4 luồng. `docker ps` không có container nào khác trước và sau mỗi lần chạy (`results/ket_hop/_may.log`). Lần chạy cuối (sau rà soát): kiểm tra mã 186,9 s, quét 455,0 s, E1 677,8 s, P1 594,8 s (tổng 1.918,1 s); khảo sát phụ $\alpha$ 440,2 s. Phần lớn thời gian là SVD *k* = 800 (72–363 s mỗi ma trận). Phần còn lại của lần quét (dựng ma trận, lưới BM25 20 cấu hình, L1 theo *k*, 30 cấu hình H2, 30 H1, 5 H3, kể cả `top_k` và hạng của RRF) mất khoảng 9 s ở tập chính (500 truy vấn) và 31 s ở tập mở rộng (1.000 truy vấn).

## 9. Giới hạn

- Mọi số đo trên truy vấn phát triển, và cấu hình được chọn trên chính các truy vấn đó, nên chênh lệch so với BM25 hơi lạc quan. Kết quả chính thức chỉ có sau khi khoá cấu hình và chạy tập kiểm thử (ngày 20).
- Tập chính chỉ có 500 truy vấn phát triển thuộc 70 tạp chí, nên CI theo cụm rộng (ví dụ T2 − L1 nDCG@10: ±0,025).
- Cấu hình chọn nằm ở biên lưới $\alpha$ (điểm chặn, không phải tối ưu), nên lợi ích R@100 của H2 so với T2 là con số thận trọng; xem mục 5.4.
- H2c về nDCG@10 ở tập chính là *chưa đủ bằng chứng* theo phương án chính (*k* chọn riêng). Kết luận này nhạy với cách lấy *k* của L1: với *k* = 100 cố định thì mức thu hẹp có CI trên 0 (mục 6). E1 còn đổi cùng lúc ngưỡng bỏ từ phổ biến và từ vựng, nên không tách riêng được ảnh hưởng của tóm tắt.
- *k* của L1 chỉ tiêu đề nằm ở biên trên 800 của lưới ở cả hai tập, và nDCG@10 vẫn tăng tại biên. Nếu *k* > 800 tốt hơn, khoảng cách T2 − L1 ở chế độ chỉ tiêu đề sẽ nhỏ hơn, nên mức thu hẹp của H2c theo phương án chính là cận trên. Tương tự, L1 kèm tóm tắt ở tập mở rộng cũng chọn *k* = 800, nên T2 − L1 của H2b ở tập mở rộng có thể nhỏ hơn với *k* lớn hơn. Lưới *k* theo đề cương không được mở rộng, và *k* > 800 không được chạy.
- Nhãn "cùng tạp chí" là nhãn thay thế. Phần lợi R@100 của LSA đã được kiểm tra không dồn vào các tạp chí nghi rò rỉ ở chương 13; chưa kiểm tra lại riêng cho H2.

## 10. Kết luận

Trên truy vấn phát triển, kết hợp tuyến tính BM25 + LSA (H2, *k* = 100, $\alpha=0{,}5$) tăng R@100 so với BM25 ở cả hai tập mà không làm giảm nDCG@10, nên điều kiện của giả thuyết H3 đạt trên tập phát triển. Vì $\alpha=0{,}5$ là điểm chặn của lưới, lợi ích R@100 là con số thận trọng. Ở tập chính, LSA thuần vẫn có R@100 cao hơn H2; ở tập mở rộng, H2 giữ được độ phủ của LSA và có nDCG@10 cao hơn cả hai thành phần. Theo phương án chính của E1, khoảng cách BM25 − LSA về nDCG@10 thu hẹp khi có tóm tắt ở tập mở rộng, còn ở tập chính chưa đủ bằng chứng; về R@100, LSA tăng nhiều hơn BM25 và đứng trên BM25 ở cả hai tập khi có tóm tắt. Các kết luận này sẽ được kiểm lại một lần trên tập kiểm thử sau khi khoá cấu hình, với hiệu chỉnh Holm cho bốn cặp chỉ định trước.
