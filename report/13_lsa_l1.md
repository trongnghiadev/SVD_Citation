# LSA (L1): folding-in, cosine trong không gian *k* chiều và ảnh hưởng của *k*

Chương này cài đặt và đánh giá L1, tức LSA trên ma trận tf×idf (đề cương mục 4.3–4.5, thí nghiệm L1 ở mục 5.1). Truy vấn được đưa vào không gian ẩn bằng folding-in, độ tương tự là cosine trong không gian *k* chiều, và top *k* được lấy bằng `argpartition`. Như mọi phương pháp của tuần 3, L1 chạy hai lần. Lần thứ nhất là **kiểm tra mã** trên dữ liệu và truy vấn phát triển cũ, chế độ chỉ tiêu đề, để đối chiếu với số thăm dò. Lần thứ hai là **kết quả thật** trên tiêu đề kèm tóm tắt với truy vấn phát triển mới, ở cả hai ngưỡng bỏ từ phổ biến 10% và 50% (mục 3.6).

Mã nằm trong `src/retrieval.py` (lớp `LSA`, hàm `diem_lsa`, `top_k`), kiểm tra trong `tests/test_retrieval_lsa.py` (16 kiểm tra). Script chạy là `results/l1/_l1.py`, ví dụ Deerwester là `results/l1/_deerwester.py`, chẩn đoán các thành phần đầu là `results/l1/_chan_doan_thanh_phan.py`, các phép đo bổ sung sau rà soát (tách theo tạp chí, bỏ thành phần 1, khoảng cách giá trị kỳ dị, đối chiếu S4) là `results/l1/_bo_sung.py`. Số liệu nằm trong `results/l1/l1_phat_trien.json`, `deerwester_folding_in.json`, `chan_doan_thanh_phan.json`, `bo_sung.json`, `bo_sung_s4.json`. Chỉ số của từng truy vấn nằm trong `theo_truy_van_*_phat_trien.csv`; file này chỉ có các cột `doi`, `tap_chi`, `nhan` và các cột chỉ số (P@10, R@100, nDCG@10 của từng phương pháp), không có văn bản tiêu đề hay tóm tắt. **Mọi số trong chương này đo trên truy vấn phát triển**, dùng để chọn cấu hình, chưa phải kết quả chính thức. Tập kiểm thử chưa được chấm và chưa được đọc nhãn; script từ chối `--tap kiem_thu` khi repo chưa có tag `khoa-cau-hinh`.

## 1. Folding-in

SVD rút gọn của ma trận tf×idf $A$ ($m$ từ × $n$ tài liệu, cột có độ dài 1) được tính **một lần trên kho**:

$$A\approx A_k=U_k\Sigma_kV_k^T .$$

Truy vấn không nằm trong ma trận (giao thức mục 3.5). Vector tf×idf $q$ của truy vấn dùng cùng công thức và cùng $n$, $df$ của kho (mục 4.1). Để đặt $q$ vào không gian *k* chiều, ta tìm toạ độ $\hat q$ sao cho $U_k\Sigma_k\hat q$ gần $q$ nhất:

$$\hat q=\arg\min_x\|U_k\Sigma_kx-q\|_2=\Sigma_k^{-1}U_k^Tq .$$

Nghiệm có dạng đóng vì các cột của $U_k$ trực chuẩn, nên phương trình chuẩn $\Sigma_kU_k^TU_k\Sigma_kx=\Sigma_kU_k^Tq$ rút gọn thành $\Sigma_kx=U_k^Tq$. Không cần giải hệ phương trình. Kiểm tra `test_folding_in_la_nghiem_binh_phuong_toi_thieu` so công thức này với `numpy.linalg.lstsq`; hai kết quả trùng nhau đến $10^{-12}$.

**Tài liệu của kho rơi đúng vào toạ độ của nó.** Vì $U_k^TA=\Sigma_kV_k^T$, folding-in cột $a_j$ của chính kho cho $\Sigma_k^{-1}U_k^Ta_j=v_j$, đúng hàng $j$ của $V_k$, với mọi *k*. Nghĩa là truy vấn và tài liệu nằm trong cùng một hệ toạ độ, và folding-in là cách nhất quán để thêm một văn bản mới mà không tính lại SVD. Kiểm tra `test_folding_in_tai_lieu_kho_cho_lai_hang_V` xác nhận điều này với cả ba thuật toán S0, S2, S4 trên một ma trận 300 × 200: lệch lớn nhất dưới $10^{-10}$, và cosine của mỗi tài liệu với chính nó bằng 1.

**Độ tương tự.** Theo mục 4.5:

$$s_{\text{LSA}}(q,d_j)=\cos\big(\Sigma_k\hat q,\ \Sigma_kv_j\big).$$

Cả hai vế **có** nhân $\Sigma_k$, nên chiều $i$ được cân theo $\sigma_i$ như trong Deerwester và cộng sự [1]. Vì $\Sigma_k\hat q=U_k^Tq$, chương trình tính thẳng $U_k^Tq$ thay vì chia cho $\sigma_i$ rồi nhân lại. Cách này tránh khuếch đại sai số ở các $\sigma_i$ nhỏ. Toạ độ tài liệu $\Sigma_kv_j$ (hàng của $V_k\Sigma_k$) được chuẩn hoá về độ dài 1 một lần khi dựng không gian. Điểm của mọi truy vấn với mọi tài liệu khi đó là một phép nhân ma trận đặc $(n_q\times k)(k\times n)$. Với 1.000 truy vấn trên tập mở rộng (11.677 tài liệu), phép nhân mất 0,13 s ở *k* = 300 và 0,30 s ở *k* = 800.

**Truy vấn rỗng.** Nếu $\|U_k^Tq\|\le10^{-12}\|q\|$ (kể cả $q=0$ khi không còn từ nào thuộc từ vựng), cosine không xác định. Hệ thống trả điểm 0 cho mọi tài liệu và đánh dấu truy vấn là "không tìm được"; khi đánh giá, cả ba chỉ số của truy vấn này bằng 0, như T1. Trên dữ liệu thật, số truy vấn rỗng của L1 trùng với T1: 3 truy vấn ở tập chính và 2 ở tập mở rộng (ngưỡng 10%).

### Ví dụ Deerwester: c3 và c5

Ma trận đếm 12 từ × 9 tiêu đề của [1] (không tf×idf, như bảng mục 2.4), *k* = 2, truy vấn "human computer interaction". Chỉ "human" và "computer" có trong từ vựng, nên $q$ có hai phần tử bằng 1. Các số dưới đây do `results/l1/_deerwester.py` tính bằng lớp `LSA` với S0 (LAPACK). S2 (GKL) cho cùng cosine, lệch $2{,}8\times10^{-15}$. Dấu của mỗi vector kỳ dị được chuẩn để phần tử lớn nhất của $u_i$ dương; dấu không ảnh hưởng cosine.

- Giá trị kỳ dị: $\sigma_1=3{,}3409$, $\sigma_2=2{,}5417$.
- $U_2^Tq=(0{,}4618;\ -0{,}0700)$, nên $\hat q=\Sigma_2^{-1}U_2^Tq=(0{,}1382;\ -0{,}0276)$.
- Toạ độ $\Sigma_2v_j$ của hai tài liệu không chứa từ nào của truy vấn: c3 $(1{,}5466;\ -0{,}3236)$, c5 $(0{,}9337;\ 0{,}2714)$.

| | c1 | c2 | c3 | c4 | c5 | m1 | m2 | m3 | m4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cosine tần số thô | 0,8165 | 0,2887 | **0** | 0,2887 | **0** | 0 | 0 | 0 | 0 |
| LSA, *k* = 2 | 0,9981 | 0,9375 | **0,9984** | 0,9866 | **0,9076** | −0,1242 | −0,1064 | −0,0988 | 0,0500 |

c3 ("The EPS user interface management system") và c5 ("Relation of user perceived response time to error measurement") không có từ nào chung với truy vấn, nên so khớp từ cho điểm 0. Trong không gian hai chiều, chúng nằm cùng hướng với truy vấn: góc giữa $U_2^Tq$ và $\Sigma_2v_{c3}$ chỉ khoảng 3°, vì "user", "system", "interface" thường đi cùng "human", "computer" trong nhóm c. Nhóm m (lý thuyết đồ thị) nằm gần trục thứ hai và có cosine quanh 0. Bảng trùng với bảng mục 2.4 khi làm tròn hai chữ số (kiểm tra `test_deerwester_c3_c5`).

**Folding-in của chính c3 và c5.** Lấy cột của c3 trong ma trận làm truy vấn: $\Sigma_2^{-1}U_2^Ta_{c3}=(0{,}462918;\ -0{,}127312)$, đúng bằng hàng của c3 trong $V_2$, lệch $6{,}1\times10^{-16}$. Với c5: $(0{,}279469;\ 0{,}106775)$, lệch $2{,}1\times10^{-16}$. Đây là minh hoạ bằng số cho tính chất ở trên.

## 2. SVD dùng cho L1 và cắt theo *k*

**Thuật toán.** L1 dùng S2: Golub–Kahan–Lanczos có tái trực giao toàn phần hai lần, thuật toán chính của mục 4.4. S2 đã được kiểm ở N1 (sai số giá trị kỳ dị cỡ độ chính xác máy) và N2 (bỏ tái trực giao thì sai). Seed 0 cố định vector khởi đầu, nên cùng máy, cùng BLAS và cùng số luồng cho kết quả giống hệt từng bit (`test_tai_lap_theo_seed`). Với seed khác, không gian con vẫn như nhau nên điểm lệch dưới $10^{-6}$ trên ma trận kiểm tra. S2 dừng khi phần dư $\beta_j|e_j^Tx_i|\le10^{-8}\theta_1$ với mọi $i\le k$.

**Tính một lần ở $k_{\max}=800$ rồi cắt.** Theo Eckart–Young, *k* bộ ba đầu của SVD hạng 800 chính là SVD hạng *k*. Vì vậy chỉ cần một SVD cho cả năm giá trị *k* = 100, 200, 300, 500, 800, giống cách làm của mã thăm dò. Việc cắt chỉ xác định rõ khi $\sigma_k>\sigma_{k+1}$, và cần biết các vector tính được gần vector đúng đến đâu. So hai đại lượng **cùng đơn vị (tuyệt đối)** trên từng ma trận: phần dư lớn nhất $r=\max_{i\le800}\beta_j|e_j^Tx_i|$ và khoảng cách $\text{gap}_k=\sigma_k-\sigma_{k+1}$ (giá trị Ritz) tại các điểm cắt *k* = 100, 200, 300, 500. Theo định lý sin Θ của Wedin (dạng bậc nhất), góc giữa không gian con *k* chiều tính được và không gian đúng thoả $\sin\Theta\lesssim r/\text{gap}_k$. Tỉ số $r/\text{gap}_k$ lớn nhất là $4{,}4\times10^{-5}$ (tập chính, ngưỡng 10%, *k* = 500: $r=1{,}5\times10^{-8}$, gap $=3{,}3\times10^{-4}$); ở tập chính ngưỡng 50% là $1{,}5\times10^{-5}$, ở tập mở rộng $3{,}5\times10^{-6}$ và $2{,}4\times10^{-6}$, ở dữ liệu cũ dưới $3\times10^{-10}$ (`cat_k` trong `bo_sung.json`). Các góc này quá nhỏ để đổi thứ hạng.

Kiểm tra phần dư chỉ cho biết mỗi bộ ba tính được gần **một** bộ ba thật; nó không chứng minh S2 không bỏ sót giá trị kỳ dị nào (Lanczos có thể bỏ sót nếu vector khởi đầu gần trực giao với vector kỳ dị tương ứng). Vì vậy S2 được đối chiếu với S4 (ARPACK) ở *k* = 800 trên tập chính, ngưỡng 10% (`bo_sung_s4.json`): 800 giá trị kỳ dị lệch tương đối tối đa $3{,}3\times10^{-15}$, và sin của góc lớn nhất giữa hai không gian $V_k$ là $4{,}2\times10^{-8}$ (*k* = 100) đến $1{,}8\times10^{-7}$ (*k* = 800). Không có giá trị kỳ dị nào bị bỏ sót trên ma trận này. Trong lần đo này S4 mất 55 s, S2 mất 127 s. `test_cat_k_bang_svd_hang_k` xác nhận rằng cắt từ *k* = 30 và tính thẳng *k* = 10 cho cùng điểm (lệch dưới $10^{-9}$).

**Chu kỳ ước lượng phần dư.** Mỗi lần ước lượng phần dư, S2 tìm *k* trị riêng lớn nhất của một ma trận ba đường chéo cỡ $2j$. Với *k* = 800, một lần như vậy mất khoảng 1 s. Ở lần chạy đầu với chu kỳ mặc định 10 bước, phần này chiếm gần nửa thời gian (215 s cho dữ liệu cũ, 1.870 bước). Đổi chu kỳ thành 50 bước, S2 trên cùng ma trận mất 89 s (1.900 bước, phần dư $6\times10^{-15}$) và cho đúng các chỉ số như trước đến bốn chữ số. Cái giá duy nhất là chạy thêm tối đa 49 bước sau khi đã đạt tol.

| Ma trận (từ × tài liệu) | Số bước | Thời gian (s) | Phần dư / $\theta_1$ | $\sigma_1$ | $\sigma_{100}$ | $\sigma_{800}$ |
|---|---:|---:|---:|---:|---:|---:|
| Cũ, tiêu đề, tiền xử lý thăm dò (4.679 × 6.164) | 1.900 | 88,6 | $6{,}0\times10^{-15}$ | 5,94 | 2,64 | 1,51 |
| Chính, có tóm tắt, ngưỡng 10% (11.155 × 5.496) | 2.000 | 149,2 | $1{,}6\times10^{-9}$ | 8,95 | 2,19 | 1,39 |
| Chính, ngưỡng 50% (11.220 × 5.496) | 2.000 | 150,6 | $1{,}0\times10^{-9}$ | 10,31 | 2,18 | 1,38 |
| Mở rộng, ngưỡng 10% (20.553 × 11.677) | 2.150 | 273,2 | $3{,}1\times10^{-10}$ | 12,03 | 2,74 | 1,80 |
| Mở rộng, ngưỡng 50% (20.623 × 11.677) | 2.150 | 279,8 | $1{,}4\times10^{-10}$ | 13,83 | 2,74 | 1,80 |

Máy: laptop 8 luồng, Docker trên WSL2, OpenBLAS 4 luồng, không có container nào khác chạy cùng lúc (`results/l1/_may.log`). Mỗi cấu hình đo một lần.

**Năng lượng giữ lại** $\sum_{i\le k}\sigma_i^2/\|A\|_F^2$ (tập chính, ngưỡng 10%): 14,3% ở *k* = 100; 22,0% ở 200; 28,4% ở 300; 38,8% ở 500; 50,8% ở 800. Sai số tương đối $\|A-A_k\|_F/\|A\|_F$ tương ứng là 0,926; 0,883; 0,846; 0,783; 0,701. Ở tập mở rộng, năng lượng thấp hơn: 11,0% ở *k* = 100 và 38,8% ở *k* = 800. Phổ giảm chậm ($\sigma_{100}/\sigma_1\approx0{,}24$), giống nhận xét ở mục 5.6b cho dữ liệu chỉ tiêu đề.

## 3. Top *k* bằng `argpartition`

`top_k` chọn *k* điểm cao nhất cho mọi truy vấn cùng lúc. Bước 1, `np.argpartition(-S, k-1, axis=1)` lấy *k* chỉ số lớn nhất của mỗi hàng, chưa sắp, với chi phí $O(n)$. Bước 2, chỉ sắp *k* phần tử này theo (điểm giảm, khoá phá hoà tăng), chi phí $O(k\log k)$. Khoá phá hoà là hoán vị ngẫu nhiên cố định của kho, như `evaluation.xep_hang` ở chương trước. `argpartition` chọn tuỳ ý giữa các tài liệu hoà ở biên, nên bước 3 phát hiện các hàng có tài liệu điểm bằng điểm thứ *k* nằm ngoài nhóm được chọn và tính lại riêng các hàng đó bằng `xep_hang`. Hàng toàn 0 của truy vấn rỗng rơi vào nhánh này.

**Kiểm tra.** Trên ma trận điểm ngẫu nhiên liên tục và ma trận điểm nguyên 0–3 (rất nhiều điểm hoà), `top_k` cho đúng top 10 và top 100 của sắp xếp đầy đủ và của `xep_hang` (`test_argpartition_cung_top10_voi_sap_xep_day_du`). Trên điểm L1 thật, ở cả năm *k* và sáu ma trận, số truy vấn có top 100 khác `xep_hang` là 0, và số truy vấn có top 10 khác sắp xếp đầy đủ cũng là 0 (`kiem_tra_top_k` trong JSON).

**Thời gian.** Với 1.000 truy vấn × 11.677 tài liệu, `top_k` mất 0,11–0,25 s, còn vòng lặp `xep_hang` (dùng `np.partition` từng hàng) mất 0,07–0,17 s. Ở cỡ này, `argpartition` không nhanh hơn: cả hai đều $O(n)$ mỗi hàng, và bản vectơ hoá phải chép thêm ma trận $-S$. Ưu điểm của `argpartition` so với sắp xếp đầy đủ ($O(n\log n)$) chỉ rõ khi kho lớn hơn nhiều. Cả hai cách đều nhỏ so với thời gian SVD.

## 4. Kiểm tra mã trên dữ liệu cũ, chỉ tiêu đề

Kho là 8.299 bài của tập chính cũ trừ 2.000 DOI trong `truy_van_chinh.csv`; chấm 1.000 truy vấn phát triển cũ. Nhãn gốc là nhãn chính (số thăm dò được đo với nhãn gốc). Số sau gộp tên tạp chí ghi ở cột cuối (tập chính cũ có cả hai tên của JAMA).

| *k* | 🔢 thăm dò nDCG@10 | Tiền xử lý thăm dò: nDCG@10 / P@10 / R@100 | Lệch | Tiền xử lý chính thức: nDCG@10 / P@10 / R@100 | Thăm dò, sau gộp nDCG@10 |
|---:|---:|---|---:|---|---:|
| 100 | 0,1232 | **0,1232** / 0,1162 / 0,0972 | 0,0000 | 0,1095 / 0,1040 / 0,0852 | 0,1260 |
| 200 | – | 0,1321 / 0,1260 / 0,0996 | – | 0,1189 / 0,1124 / 0,0879 | 0,1347 |
| 300 | 0,1385 | 0,1386 / 0,1296 / 0,1008 | +0,0001 | 0,1259 / 0,1168 / 0,0893 | 0,1420 |
| 500 | 0,1472 | 0,1471 / 0,1385 / 0,1026 | −0,0001 | 0,1356 / 0,1269 / 0,0915 | 0,1512 |
| 800 | 0,158 | 0,1576 / 0,1466 / 0,1024 | −0,0004 | 0,1456 / 0,1348 / 0,0916 | 0,1621 |

Với cùng tiền xử lý như mã thăm dò, L1 tái tạo số 🔢 ở *k* = 100 đến bốn chữ số (0,1232; P@10 0,1162 và R@100 0,0972 cũng trùng log thăm dò), và mọi *k* khác lệch không quá 0,0004, dưới ngưỡng 0,002 của checklist. Mã thăm dò dùng ARPACK, còn ở đây dùng S2, nên sự trùng khớp cũng xác nhận rằng hai thuật toán cho cùng không gian con. Với tiền xử lý chính thức 7 bước, L1 thấp hơn 0,012–0,014. Mức giảm này cùng cỡ với T1 (0,1736 → 0,1626) và T2 (0,1816 → 0,1692), và đã được giải thích ở chương trước bằng các bước chặn rò rỉ (khuôn mẫu Cancer Research, thẻ định dạng AHR, tiếng Đức). Có 7 truy vấn rỗng với tiền xử lý chính thức, so với 0 ở biến thể thăm dò.

## 5. Kết quả thật: tiêu đề kèm tóm tắt, truy vấn phát triển mới

Kho và truy vấn như chương trước: tập chính có 5.496 tài liệu và 500 truy vấn phát triển (70 tạp chí); tập mở rộng có 11.677 tài liệu và 1.000 truy vấn (286 tên tạp chí, 283 nhãn sau khi gộp tên). Nhãn đã gộp tên tạp chí là nhãn chính; ở tập chính, bảng gộp không đổi nhãn nào. T1 và T2 ở ngưỡng 10% tái tạo đúng số của chương trước (tập chính 0,1823 / 0,1886; tập mở rộng 0,1098 / 0,1276).

### 5.1. L1 theo *k* (ngưỡng 10%)

| | *k* | nDCG@10 | P@10 | R@100 |
|---|---:|---:|---:|---:|
| **Tập chính** | T1 | 0,1823 | 0,1716 | 0,1196 |
| | T2 | 0,1886 | 0,1790 | 0,1230 |
| | L1, 100 | **0,1970** | **0,1936** | **0,1846** |
| | L1, 200 | 0,1875 | 0,1856 | 0,1687 |
| | L1, 300 | 0,1847 | 0,1812 | 0,1590 |
| | L1, 500 | 0,1824 | 0,1786 | 0,1488 |
| | L1, 800 | 0,1856 | 0,1804 | 0,1391 |
| **Tập mở rộng** | T1 | 0,1098 | 0,1022 | 0,1073 |
| | T2 | **0,1276** | **0,1152** | 0,1098 |
| | L1, 100 | 0,0985 | 0,0942 | **0,1330** |
| | L1, 200 | 0,1025 | 0,0974 | 0,1319 |
| | L1, 300 | 0,1070 | 0,1021 | 0,1315 |
| | L1, 500 | 0,1120 | 0,1055 | 0,1287 |
| | L1, 800 | 0,1137 | 0,1060 | 0,1247 |

![L1 theo k](../results/l1/l1_theo_k_phat_trien.png)

*Hình. nDCG@10 và R@100 của L1 theo k ở hai ngưỡng bỏ từ phổ biến; T1 và T2 (ngưỡng 10%) là đường ngang tham chiếu. Trục tung không bắt đầu từ 0 để thấy rõ khác biệt nhỏ.*

**Chênh lệch so với baseline** (ngưỡng 10%; khoảng tin cậy 95% bootstrap theo cụm tạp chí, 10.000 lần; p của kiểm định hoán vị theo cặp ở mức tạp chí, **chưa hiệu chỉnh Holm**):

| *k* | Chính: L1 − T2, nDCG@10 | Chính: L1 − T2, R@100 | Mở rộng: L1 − T2, nDCG@10 | Mở rộng: L1 − T2, R@100 |
|---:|---|---|---|---|
| 100 | +0,0083 [−0,0156; +0,0338], p = 0,52 | +0,0616 [+0,0447; +0,0803], p = 0,0001 | −0,0291 [−0,0398; −0,0190], p = 0,0001 | +0,0232 [+0,0153; +0,0312], p = 0,0001 |
| 200 | −0,0011 [−0,0191; +0,0177], p = 0,91 | +0,0457 [+0,0326; +0,0606], p = 0,0001 | −0,0251 [−0,0347; −0,0151], p = 0,0001 | +0,0221 [+0,0134; +0,0315], p = 0,0001 |
| 300 | −0,0040 [−0,0203; +0,0137], p = 0,66 | +0,0360 [+0,0254; +0,0482], p = 0,0001 | −0,0206 [−0,0295; −0,0114], p = 0,0003 | +0,0217 [+0,0130; +0,0318], p = 0,0001 |
| 500 | −0,0062 [−0,0206; +0,0089], p = 0,42 | +0,0258 [+0,0183; +0,0344], p = 0,0001 | −0,0156 [−0,0238; −0,0067], p = 0,0006 | +0,0189 [+0,0110; +0,0287], p = 0,0001 |
| 800 | −0,0030 [−0,0157; +0,0099], p = 0,65 | +0,0161 [+0,0112; +0,0217], p = 0,0001 | −0,0139 [−0,0215; −0,0056], p = 0,0015 | +0,0149 [+0,0078; +0,0240], p = 0,0001 |

So với T1 ở tập chính, L1 − T1 về nDCG@10 là +0,0147 [−0,0098; +0,0401] ở *k* = 100 và gần 0 ở các *k* khác; về R@100 là +0,0650 [+0,0470; +0,0843] ở *k* = 100, giảm dần còn +0,0195 ở *k* = 800. Ở tập mở rộng, L1 − T1 về nDCG@10 đi từ −0,0112 ở *k* = 100 (khoảng tin cậy [−0,0220; −0,0002] vừa không chứa 0, nhưng p hoán vị = 0,052; kết quả sát ngưỡng, không kết luận được) đến +0,0040 [−0,0050; +0,0139] ở *k* = 800; về R@100 luôn dương, từ +0,0257 đến +0,0174, mọi khoảng tin cậy nằm trên 0. Số đầy đủ cho cả ba chỉ số nằm ở trường `so_sanh` trong JSON.

**Nhận xét.**

- **Ở tập chính, có tóm tắt thì LSA thuần không còn kém xa BM25 về nDCG@10.** Trên dữ liệu cũ chỉ tiêu đề, L1 thấp hơn T2 từ 0,058 (*k* = 100) đến 0,024 (*k* = 800) nDCG@10 với tiền xử lý thăm dò (mục 4; với tiền xử lý chính thức là 0,060 đến 0,024). Với tóm tắt, ở tập chính L1 không khác T2 về nDCG@10 (mọi khoảng tin cậy chứa 0, độ rộng khoảng ±0,02 nên *chưa đủ bằng chứng* theo cả hai hướng). Đồng thời, L1 có R@100 cao hơn rõ ở mọi *k*: ở *k* = 100 là 0,185 so với 0,123, tăng 50% tương đối. **Ở tập mở rộng thì khác:** L1 vẫn kém T2 về nDCG@10 có ý nghĩa ở mọi *k* (khoảng tin cậy nằm dưới 0, p ≤ 0,0015), chỉ hơn về R@100. Đây chưa phải phép so sánh E1: số chỉ tiêu đề và số có tóm tắt đo trên kho và truy vấn khác nhau; E1 so cùng kho và cùng truy vấn ở hai chế độ (ngày 13).
- **Chiều của *k* ngược nhau giữa hai chỉ số** (các nhận xét trong ý này dựa trên ngưỡng 10%). R@100 giảm khi *k* tăng ở cả hai tập: *k* nhỏ làm trơn mạnh hơn, gom các bài cùng chủ đề rộng lại với nhau, nên phủ được nhiều bài cùng tạp chí hơn trong 100 kết quả. Khi *k* tăng, LSA tiến dần về tf×idf (ở *k* = rank($A$) thì LSA trùng T1 về thứ hạng), và R@100 tiến về giá trị của T1. nDCG@10 thì khác nhau giữa hai tập. Ở tập chính (70 tạp chí, chủ đề cách xa nhau), *k* = 100 tốt nhất. Ở tập mở rộng (283 nhãn tạp chí, nhiều tạp chí gần nhau), nDCG@10 tăng theo *k*; một cách giải thích là cần nhiều chiều hơn để phân biệt 10 kết quả đầu, khớp với giả thuyết ở mục 5.6a rằng *k* nhỏ không đủ cho tập có nhiều tạp chí. Ở ngưỡng 50%, xu hướng không còn đơn điệu hoàn toàn: R@100 tập mở rộng là 0,1352 ở *k* = 100 và 0,1360 ở *k* = 200; nDCG@10 tập chính là 0,1931 ở *k* = 100 và 0,1930 ở *k* = 300, gần như bằng nhau.
- **Lưới *k* chưa bao phủ điểm tốt nhất của R@100.** R@100 ở tập chính vẫn đang tăng khi *k* giảm tới 100, biên dưới của lưới. Đề cương cố định lưới {100, 200, 300, 500, 800}; *k* = 50 được đo thêm như khảo sát phụ ở mục 5.4.
- **So với thăm dò chỉ tiêu đề**, chiều phụ thuộc vào *k* đã đổi: trên tiêu đề, nDCG@10 tăng đều theo *k* ở cả hai tập (mục 4). Tóm tắt dài hơn cho ma trận đặc hơn (47 phần tử khác 0 mỗi tài liệu ở tập chính so với 7 ở dữ liệu cũ), nên đồng xuất hiện giữa các từ đủ dày để vài trăm chiều đầu mang thông tin chủ đề thật.

### 5.2. Ngưỡng bỏ từ phổ biến: 10% hay 50%

Mục 3.6 yêu cầu so ngưỡng bỏ từ có df > 10% với df > 50% trên truy vấn phát triển rồi khoá. Nâng ngưỡng lên 50% chỉ giữ thêm **65 từ** ở tập chính (11.155 → 11.220) và **70 từ** ở tập mở rộng (20.553 → 20.623). Đây là các từ rất phổ biến trong tóm tắt nên số phần tử khác 0 tăng 21% ở cả hai tập (tập chính 259.640 → 314.956). Không tài liệu nào bị bỏ ở bước 7 với cả hai ngưỡng, nên kho giống nhau và chênh lệch theo cặp truy vấn là hợp lệ.

| Chênh 50% − 10% | Chính: nDCG@10 | Chính: R@100 | Mở rộng: nDCG@10 | Mở rộng: R@100 |
|---|---|---|---|---|
| T1 | +0,0007 [−0,0014; +0,0028] | +0,0025 [+0,0010; +0,0043] | +0,0020 [+0,0005; +0,0035] | +0,0024 [+0,0014; +0,0034] |
| T2 | +0,0047 [−0,0007; +0,0100] | +0,0025 [+0,0001; +0,0052] | +0,0015 [−0,0010; +0,0042] | +0,0020 [+0,0002; +0,0039] |
| L1, *k* = 100 | −0,0038 [−0,0115; +0,0038] | +0,0008 [−0,0028; +0,0040] | +0,0025 [−0,0023; +0,0075] | +0,0023 [−0,0016; +0,0062] |
| L1, *k* = 200 | +0,0035 [−0,0023; +0,0091] | +0,0034 [+0,0007; +0,0060] | +0,0037 [−0,0002; +0,0078] | +0,0041 [+0,0009; +0,0074] |
| L1, *k* = 300 | +0,0084 [+0,0022; +0,0139] | +0,0029 [+0,0007; +0,0051] | +0,0042 [+0,0001; +0,0084] | +0,0031 [+0,0003; +0,0059] |
| L1, *k* = 500 | +0,0038 [−0,0016; +0,0091] | +0,0026 [+0,0003; +0,0051] | +0,0025 [−0,0001; +0,0051] | +0,0032 [+0,0006; +0,0058] |
| L1, *k* = 800 | +0,0019 [−0,0029; +0,0071] | +0,0028 [+0,0006; +0,0054] | +0,0039 [+0,0015; +0,0062] | +0,0032 [+0,0012; +0,0053] |

Giá trị ở ngưỡng 50%: tập chính T1 0,1830 / 0,1221, T2 0,1933 / 0,1255 (nDCG@10 / R@100); tập mở rộng T1 0,1117 / 0,1097, T2 0,1291 / 0,1118. L1 ở ngưỡng 50% có trên hình.

Ngưỡng 50% cho R@100 cao hơn ở cả 14 cặp (phương pháp, tập), với 12 khoảng tin cậy nằm trên 0. nDCG@10 cao hơn ở 13/14 cặp; ngoại lệ duy nhất là L1 *k* = 100 ở tập chính (−0,0038, khoảng tin cậy chứa 0). Mức chênh nhỏ: không cặp nào vượt 0,009 nDCG@10. Một cách giải thích có thể là các từ có df 10–50% trong tóm tắt vẫn mang một ít thông tin phân biệt, khác với tiêu đề, nơi ngưỡng 10% được chọn; chương này chưa kiểm chứng giải thích đó. Chi phí là ma trận đặc hơn 21%; thời gian SVD khác nhau không đáng kể (mỗi cấu hình đo một lần, chênh nằm dưới mức nhiễu). Quyết định ngày 18/12/2026: khoá ngưỡng 50% cho dữ liệu có tóm tắt, ghi bằng hằng `preprocess.TI_LE_DF_TOI_DA_TOM_TAT` (commit 146aad8); ngưỡng 10% (`TI_LE_DF_TOI_DA`) giữ cho chế độ chỉ tiêu đề.

### 5.3. Kiểm tra rò rỉ nhãn

Vì L1 ở *k* nhỏ bất ngờ vượt T2 về R@100, cần kiểm tra xem phần lợi có đến từ tín hiệu gắn với tạp chí hay không: câu khuôn mẫu còn sót trong tóm tắt (bản quyền, tên nhà xuất bản; mục 3.6), hoặc ngôn ngữ (chương trước, mục 4: tóm tắt tiếng Đức của *Angewandte Chemie* và *DMW*). Ba phép đo dưới đây chỉ dùng kho và truy vấn phát triển. Chúng **không chứng minh được là không có rò rỉ**; chúng chỉ cho biết rò rỉ, nếu có, đóng góp bao nhiêu theo những cách đã đo.

**(1) Từ đầu của 30 thành phần đầu** (`_chan_doan_thanh_phan.py`). Script liệt kê 10 từ có trọng số lớn nhất ở hai đầu của 30 vector kỳ dị trái đầu tiên. Các từ khuôn mẫu tiếng Anh gần như không còn trong kho: sau stem, "copyright" có df = 2, "reserv" df = 6, "licens" df = 8 ở tập chính (5.496 tài liệu). Không từ khuôn mẫu tiếng Anh nào trong danh sách kiểm tra nằm trong top 10 của 30 thành phần đầu, trừ "paper" (df = 504), một từ thông dụng của văn bản khoa học. Các thành phần 2 trở đi mang chủ đề: thành phần 2 của tập chính tách y sinh ("patient", "cancer", "tumor") khỏi vật lý chất rắn ("magnet", "film", "spin"); các thành phần sau tách thiên văn, quang học, hoá học. Phép đo này chỉ xem 10 từ đầu của 30 trong 100 thành phần, nên không loại trừ được tín hiệu nằm ở các thành phần hay các từ khác.

**(2) Thành phần 1** (`_bo_sung.py`, SVD hạng 101, S2, seed 0). Ở phép đo (1), một đầu của danh sách từ của $u_1$ toàn là tiếng Đức ("nahezu", "untersuchungen" ở tập chính; "folgenden", "besprochen" ở tập mở rộng), đầu kia là từ tiếng Anh thông dụng ("magnet", "optic", "energi", "electron"). Nhưng mọi phần tử của $u_1$ cùng dấu (11.155/11.155 từ ở tập chính, 20.553/20.553 ở tập mở rộng): $A$ không âm nên theo định lý Perron–Frobenius, vector kỳ dị đầu tiên có thể chọn không âm. "Đầu tiếng Đức" vì thế chỉ là các từ có $|u_{1}|$ nhỏ nhất (nhỏ nhất $1{,}6\times10^{-5}$ so với trung vị $1{,}3\times10^{-3}$ ở tập chính), không phải một đầu đối lập. Đếm theo tài liệu cũng vậy: **mọi tài liệu đều nằm cùng một phía** của trục 1. Cosine giữa $\Sigma v_j$ và trục 1 lớn nhất về phía "tiếng Đức" chỉ là −0,018 (tập chính) và −0,011 (tập mở rộng); về phía tiếng Anh, 25 tài liệu (tập chính) và 127 tài liệu (tập mở rộng) có cosine trên 0,5, rải rác ở nhiều tạp chí (mỗi tạp chí tối đa 2–5 bài). Vậy thành phần 1 gần với hướng trung bình của kho (từ vựng khoa học tiếng Anh chung), và các từ tiếng Đức chỉ là những từ có trọng số gần 0 nhất trên hướng đó. Nói cách khác, tài liệu tiếng Đức gần như **trực giao** với thành phần 1, chứ không phải thành phần 1 là một khối tiếng Đức. Trong 30 tài liệu ít thẳng hàng với trục 1 nhất, tập chính có 18 bài *Angewandte Chemie* và 12 bài *Nursing Standard*; tập mở rộng có 10 bài *DMW*, 5 bài *Chemischer Informationsdienst*, 5 bài *Chemische Berichte*, 4 bài *RöFo*, 3 bài *Angewandte Chemie* và 3 bài *Zeitschrift für anorganische und allgemeine Chemie*, phần lớn là tạp chí tiếng Đức.

Bỏ thành phần 1 rồi chấm lại L1 (dùng thành phần 2–100, so với L1 *k* = 100 đầy đủ):

| Tập | nDCG@10 | Chênh nDCG@10 | R@100 | Chênh R@100 |
|---|---:|---|---:|---|
| Chính | 0,1961 | −0,0008 [−0,0028; +0,0011], p = 0,42 | 0,1847 | +0,0001 [−0,0008; +0,0010], p = 0,80 |
| Mở rộng | 0,0988 | +0,0002 [−0,0009; +0,0014], p = 0,71 | 0,1321 | −0,0009 [−0,0016; −0,0001], p = 0,02 |

Dùng thành phần 2–101 (vẫn 100 chiều) cho kết quả tương tự (chênh nDCG@10 0,0000 và +0,0005; R@100 +0,0003 và −0,0006, mọi khoảng tin cậy chứa 0). Không truy vấn nào có cosine trên 0,5 với trục 1. Vậy ưu thế R@100 của L1 không phụ thuộc vào thành phần 1.

**(3) Tách chênh L1 (*k* = 100) − T2 theo tạp chí** (từ `theo_truy_van_*_phat_trien.csv`, không chấm lại). "Tạp chí nghi" là các tạp chí đã biết có tóm tắt tiếng Đức hoặc khuôn mẫu: *Angewandte Chemie* (hai tên), *Cancer Research*, *DMW*, *The American Historical Review* (so đúng tên).

| | Chính: R@100 | Chính: nDCG@10 | Mở rộng: R@100 | Mở rộng: nDCG@10 |
|---|---|---|---|---|
| Chênh trung bình | +0,0616 | +0,0083 | +0,0232 | −0,0291 |
| Số tạp chí chênh dương / âm | 59 / 11 (trên 70) | 37 / 33 | 153 / 97 (trên 283) | 72 / 150 |
| Truy vấn của tạp chí nghi | 26 (5,2%) | 26 | 27 (2,7%) | 27 |
| Phần đóng góp của tạp chí nghi | 6,0% | 23% | 6,6% | 0,8% |
| Chênh khi bỏ tạp chí nghi [CI cụm] | +0,0610 [+0,0440; +0,0806] | +0,0068 [−0,0184; +0,0337] | +0,0223 [+0,0142; +0,0307] | −0,0297 [−0,0406; −0,0191] |
| Phần của 10 tạp chí đóng góp nhiều nhất | 51% | – | 35% | – |

Phần lợi về R@100 trải trên phần lớn tạp chí (59/70 ở tập chính). Các tạp chí đóng góp nhiều nhất ở tập chính là *The Journal of the Acoustical Society of America* (18 truy vấn, +0,14), *Procedia – Social and Behavioral Sciences* (+0,34), *Nursing Standard* (+0,23) và *Cancer Research* (13 truy vấn, +0,11; 4,7% tổng). Ở tập mở rộng, *DMW* (6 truy vấn, +0,18) đóng góp 4,6% tổng chênh R@100, và tạp chí nghi đóng góp 6,6% tổng trong khi chỉ chiếm 2,7% số truy vấn, tức hưởng lợi nhiều hơn trung bình. Bỏ hẳn các tạp chí nghi, chênh R@100 gần như không đổi. Ở tập chính, tạp chí nghi chiếm 23% của chênh nDCG@10, nhưng tổng chênh này nhỏ và không có ý nghĩa thống kê.

**Kết luận.** Theo ba phép đo trên, ưu thế R@100 của L1 không dồn vào các tạp chí có tóm tắt tiếng Đức hay khuôn mẫu đã biết (6–7% tổng chênh) và không phụ thuộc vào thành phần 1. Tuy vậy, ngôn ngữ vẫn là **nguồn rò rỉ tiềm năng**, thống nhất với chương trước: tài liệu tiếng Đức tạo thành một nhóm riêng trong không gian LSA (gần như trực giao với hướng chung), và một truy vấn tiếng Đức nhiều khả năng tìm được bài cùng tạp chí nhờ ngôn ngữ chứ không nhờ chủ đề. Ở tập mở rộng, tạp chí nghi hưởng lợi nhiều hơn trung bình. Các phép đo chưa loại được tín hiệu ngôn ngữ nằm ở các thành phần khác; muốn loại hẳn thì phải chấm lại khi bỏ các tài liệu và truy vấn không phải tiếng Anh, việc này chưa làm.

### 5.4. Khảo sát phụ *k* = 50

Theo quyết định của sinh viên ngày 18/12/2026, *k* = 50 được thêm làm **khảo sát phụ** để xem xu hướng ngoài biên dưới của lưới, vì R@100 ở tập chính còn tăng khi *k* giảm tới 100 (mục 5.1). Lưới chính {100, 200, 300, 500, 800} giữ nguyên. Số *k* = 50 **không dùng để chọn *k* chính**, vì đề cương mục 5.1 cố định lưới. Script là `results/l1/_khao_sat_k50.py` (chạy bằng `_chay_khao_sat_k50.sh`), số liệu ở `results/l1/khao_sat_k50.json` và `_khao_sat_k50.log`, chỉ số từng truy vấn ở `theo_truy_van_k50_*_phat_trien.csv`. Các số trong `l1_phat_trien.json` không bị sửa.

**Cách làm.** Giao thức giống hệt mục 5: tiêu đề kèm tóm tắt, truy vấn phát triển, nhãn sau gộp, cùng khoá phá hoà, CI bootstrap theo cụm tạp chí và p hoán vị 10.000 lần, **chưa hiệu chỉnh Holm**. SVD được tính lại đúng như lần chạy chính (S2, seed 0, $k_{\max}=800$, cùng máy, 4 luồng BLAS), rồi lấy 50 bộ ba đầu. Vì phép tính tái lập từng bit, T1, T2 và L1 *k* = 100 trong lần chạy này trùng với `l1_phat_trien.json` ở cả bốn cấu hình (lệch 0 ở mọi chỉ số). Đối chiếu thêm, S2 tính thẳng *k* = 50 (190–200 bước, 1–7 s) cho giá trị kỳ dị lệch tương đối tối đa $2{,}4\times10^{-15}$, sin góc lớn nhất giữa hai không gian $V_{50}$ từ $3{,}3\times10^{-8}$ đến $1{,}4\times10^{-7}$, và 100 kết quả đầu trùng nhau với mọi truy vấn.

**Điều kiện cắt ở *k* = 50** (cùng đơn vị tuyệt đối). Khoảng cách $\sigma_{50}-\sigma_{51}$ là 0,0168 và 0,0080 ở tập chính (ngưỡng 10% và 50%), 0,0082 và 0,0119 ở tập mở rộng. Đây là những khoảng cách lớn hơn ở *k* = 100 (0,0019–0,0035). Phần dư ước lượng lớn nhất của S2 trên cả 800 bộ ba là $2{,}0\times10^{-9}$ đến $1{,}5\times10^{-8}$. Phần dư thật $\|Av_i-\sigma_iu_i\|+\|A^Tu_i-\sigma_iv_i\|$ của 51 bộ ba đầu không vượt $1{,}7\times10^{-13}$. Tỉ số $r/\text{gap}$ (lấy $r$ là giá trị lớn hơn trong hai phần dư) lớn nhất là $1{,}3\times10^{-6}$ (tập chính, ngưỡng 50%), nên việc cắt ở *k* = 50 xác định rõ.

| Tập, ngưỡng | Phương pháp | nDCG@10 | P@10 | R@100 |
|---|---|---:|---:|---:|
| Chính, 10% | T2 | 0,1886 | 0,1790 | 0,1230 |
| | L1, *k* = 100 | 0,1970 | 0,1936 | 0,1846 |
| | L1, *k* = 50 | 0,1952 | 0,1904 | 0,1901 |
| Chính, 50% (khoá) | T2 | 0,1933 | 0,1844 | 0,1255 |
| | L1, *k* = 100 | 0,1931 | 0,1938 | 0,1853 |
| | L1, *k* = 50 | 0,1983 | 0,1974 | 0,1921 |
| Mở rộng, 10% | T2 | 0,1276 | 0,1152 | 0,1098 |
| | L1, *k* = 100 | 0,0985 | 0,0942 | 0,1330 |
| | L1, *k* = 50 | 0,0927 | 0,0913 | 0,1284 |
| Mở rộng, 50% (khoá) | T2 | 0,1291 | 0,1162 | 0,1118 |
| | L1, *k* = 100 | 0,1010 | 0,0979 | 0,1352 |
| | L1, *k* = 50 | 0,0928 | 0,0903 | 0,1290 |

Chênh lệch (CI 95% bootstrap theo cụm tạp chí; p hoán vị ở mức tạp chí, chưa Holm):

| Tập, ngưỡng | So sánh | nDCG@10 | P@10 | R@100 |
|---|---|---|---|---|
| Chính, 10% | L1 50 − L1 100 | −0,0018 [−0,0146; +0,0109], p = 0,79 | −0,0032 [−0,0152; +0,0083], p = 0,63 | +0,0055 [−0,0026; +0,0131], p = 0,19 |
| | L1 50 − T2 | +0,0066 [−0,0187; +0,0337], p = 0,65 | +0,0114 [−0,0130; +0,0377], p = 0,41 | +0,0671 [+0,0492; +0,0864], p = 0,0001 |
| Chính, 50% | L1 50 − L1 100 | +0,0052 [−0,0062; +0,0156], p = 0,35 | +0,0036 [−0,0081; +0,0143], p = 0,55 | +0,0068 [−0,0009; +0,0138], p = 0,09 |
| | L1 50 − T2 | +0,0050 [−0,0202; +0,0304], p = 0,71 | +0,0130 [−0,0107; +0,0368], p = 0,31 | +0,0665 [+0,0488; +0,0855], p = 0,0001 |
| Mở rộng, 10% | L1 50 − L1 100 | −0,0058 [−0,0106; −0,0011], p = 0,021 | −0,0029 [−0,0084; +0,0023], p = 0,31 | −0,0046 [−0,0108; +0,0009], p = 0,12 |
| | L1 50 − T2 | −0,0349 [−0,0459; −0,0242], p = 0,0001 | −0,0239 [−0,0335; −0,0147], p = 0,0001 | +0,0186 [+0,0098; +0,0276], p = 0,0002 |
| Mở rộng, 50% | L1 50 − L1 100 | −0,0082 [−0,0145; −0,0019], p = 0,012 | −0,0076 [−0,0138; −0,0017], p = 0,014 | −0,0062 [−0,0124; −0,0006], p = 0,031 |
| | L1 50 − T2 | −0,0363 [−0,0476; −0,0256], p = 0,0001 | −0,0259 [−0,0356; −0,0164], p = 0,0001 | +0,0173 [+0,0083; +0,0263], p = 0,0006 |

Để đối chiếu, L1 *k* = 100 − T2 ở ngưỡng 50% là −0,0002 [−0,0237; +0,0241] nDCG@10 và +0,0598 [+0,0438; +0,0774] R@100 ở tập chính; −0,0281 [−0,0390; −0,0173] và +0,0235 [+0,0155; +0,0318] ở tập mở rộng. L1 − T1 ở *k* = 50 có trong trường `so_sanh` của JSON.

**Nhận xét.**

- **Tập chính:** R@100 tăng thêm khi *k* giảm từ 100 xuống 50 (+0,0055 ở ngưỡng 10%, +0,0068 ở ngưỡng 50%), nhưng cả hai khoảng tin cậy đều chứa 0. nDCG@10 và P@10 không khác *k* = 100. Khoảng cách tới T2 về R@100 gần như không đổi (+0,067 so với +0,060–0,062 ở *k* = 100). Vậy ở tập chính, đoạn từ 50 đến 100 khá phẳng: chưa đủ bằng chứng rằng *k* nhỏ hơn 100 tốt hơn.
- **Tập mở rộng:** *k* = 50 kém *k* = 100 ở cả ba chỉ số. Ở ngưỡng 50%, cả ba khoảng tin cậy nằm dưới 0; ở ngưỡng 10%, chỉ khoảng của nDCG@10 nằm dưới 0. R@100 của tập mở rộng đạt đỉnh ở *k* = 100–200, không ở biên dưới. Điều này khớp với nhận xét ở mục 5.1: tập có nhiều tạp chí gần nhau cần nhiều chiều hơn.
- **Hệ quả cho lưới *k*.** Kết quả không cho thấy lưới chính đã bỏ lỡ một điểm tốt hơn hẳn: tập chính phẳng trong đoạn 50–100, còn tập mở rộng giảm rõ khi xuống dưới 100. Lưới {100, 200, 300, 500, 800} vì vậy giữ nguyên. Các p ở đây chưa hiệu chỉnh cho nhiều phép so sánh, và *k* = 50 được thêm sau khi đã xem kết quả trên cùng bộ truy vấn phát triển. Vì thế các p quanh 0,01–0,03 ở tập mở rộng chỉ nên đọc như mô tả xu hướng.
- **Thời gian.** SVD $k_{\max}=800$ lần này mất 155–327 s, chậm hơn lần chạy chính 3–17% (cùng máy, `docker ps` rỗng trước và sau khi chạy; đo một lần, nằm trong mức dao động của laptop). Tính thẳng *k* = 50 chỉ mất 1–7 s.

## 6. Giới hạn

- Mọi số đo trên truy vấn phát triển; *k* và ngưỡng được xem trên cùng bộ truy vấn này nên số tốt nhất hơi lạc quan.
- p chưa hiệu chỉnh Holm. Holm áp dụng ở ngày 20 (tập kiểm thử) cho bốn cặp chỉ định trước (trong đó có T2 − L1 về nDCG@10).
- Thời gian SVD đo một lần trên laptop, 4 luồng BLAS, không có tải khác.
- Tập chính và tập mở rộng không độc lập (tập chính là tập con của tập mở rộng), nên hai kết quả không phải hai bằng chứng độc lập.

## 7. Đề xuất và quyết định

1. Ngưỡng bỏ từ phổ biến cho dữ liệu có tóm tắt: đã khoá **50%** ngày 18/12/2026 (mục 5.2), hằng `preprocess.TI_LE_DF_TOI_DA_TOM_TAT` (commit 146aad8); mục 3.4 và 3.6 của đề cương cần ghi theo.
2. Thêm *k* = 50 làm khảo sát phụ: đã thực hiện sau khi sinh viên đồng ý ngày 18/12/2026, kết quả ở mục 5.4. Lưới chính giữ nguyên.
3. Ghi vào mục 6.2 của đề cương giới hạn về tài liệu không phải tiếng Anh (mục 5.3): ngôn ngữ tương quan với tạp chí; cân nhắc một phép thử bỏ tài liệu và truy vấn không phải tiếng Anh khi so sánh chính thức.
