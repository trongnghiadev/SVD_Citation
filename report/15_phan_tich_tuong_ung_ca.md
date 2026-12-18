# Phân tích tương ứng (CA1, CA2) và làm trơn điểm trên đồ thị (T3)

Chương này cài đặt phân tích tương ứng (correspondence analysis, CA) theo đề cương mục 4.11, dùng nó thay cho LSA (CA1) và kết hợp nó với BM25 như H2 (CA2). Phần mở rộng T3 (đề cương mục 4.8) làm trơn điểm BM25 trên đồ thị 20 láng giềng bằng gradient liên hợp. Như các chương trước, mỗi phương pháp chạy hai lần: **kiểm tra mã** trên dữ liệu và truy vấn phát triển cũ, chỉ tiêu đề, tiền xử lý thăm dò, để đối chiếu với số thăm dò; và **kết quả thật** trên tiêu đề kèm tóm tắt, truy vấn phát triển mới, ngưỡng bỏ từ phổ biến 50%.

Mã nằm trong `src/ca.py` (`thanh_phan_ca`, `toan_tu_ca`, `ma_tran_ca_dac`, lớp `CA`) và `src/do_thi.py` (`do_thi_lang_gieng`, `gradient_lien_hop`, `lam_tron_t3`); kiểm tra trong `tests/test_ca.py` (13 kiểm tra) và `tests/test_do_thi.py` (6 kiểm tra). Script chạy là `results/ca/_ca.py` (ba phần `kiem_tra_ma`, `quet`, `t3`), gọi qua `results/ca/_chay_ca.sh` (4 luồng BLAS, ghi `docker ps` trước và sau vào `results/ca/_may.log`). Số liệu nằm trong `results/ca/kiem_tra_ma.json` và `results/ca/ca_phat_trien.json`, do script sinh. Chỉ số từng truy vấn nằm trong `results/ca/theo_truy_van_{chinh,mo_rong}_phat_trien.csv`, chỉ gồm các cột `doi`, `tap_chi`, `nhan` và chỉ số. Từ các file này tính lại được mọi khoảng tin cậy và p-value trong chương.

**Mọi số trong chương này đo trên truy vấn phát triển**, dùng để chọn cấu hình, chưa phải kết quả chính thức. Tập kiểm thử chưa được chấm và chưa được đọc nhãn; script từ chối `--tap kiem_thu` khi repo chưa có tag `khoa-cau-hinh`. Khoảng tin cậy 95% là bootstrap theo cụm tạp chí (10.000 lần), p là kiểm định hoán vị theo cặp ở mức tạp chí (10.000 lần), **chưa hiệu chỉnh Holm**. Holm cho hai cặp bổ trợ sẽ làm riêng ở ngày 20, trên tập kiểm thử. Nhãn liên quan là "cùng tạp chí" sau khi gộp tên trùng (`nhan_danh_gia`; tập chính 70 nhãn, tập mở rộng 283 nhãn).

**Tóm tắt kết quả** (truy vấn phát triển; chi tiết và giới hạn ở các mục sau):

- Phép nhân $Sx$ dạng thưa lệch dạng đặc $4{,}4\times10^{-15}$ trên 800 tài liệu cũ (🔢 $3{,}4\times10^{-15}$). 20 giá trị kỳ dị tính bằng ARPACK trên toán tử lệch LAPACK $2{,}7\times10^{-15}$ (🔢 $2{,}8\times10^{-15}$). S2 không đạt kiểm tra này trên ma trận cũ, vì ma trận đó có giá trị kỳ dị 1 bội 7 (mục 2.4). Trên kho chính thức, đồ thị liên thông và S2 lệch $1{,}1\times10^{-15}$; trên toán tử của cả kho chính, 50 giá trị kỳ dị đầu của S2 lệch ARPACK $1{,}3\times10^{-15}$.
- Kiểm tra mã trên dữ liệu cũ: CA1 *k* = 100 cho nDCG@10 0,1797 và R@100 0,1422, trùng số thăm dò. CA2 *k* = 100, $\alpha=0{,}2$ cho nDCG@10 0,1922 (thăm dò 0,1921). T3 *a* = 0,5 cho R@100 0,1128, trùng số thăm dò.
- CA1 chọn *k* = 100 ở tập chính (biên dưới của lưới) và *k* = 300 ở tập mở rộng. CA2 chọn $\alpha=0{,}5$ ở cả hai tập. Đây là **điểm chặn** của lưới $\alpha\le0{,}5$, không phải điểm tối ưu.
- Cặp bổ trợ CA1 − L1 (nDCG@10): ở tập chính +0,029, **bằng chứng yếu, chưa đủ để kết luận** (CI [+0,001; +0,058] vừa trên 0, p = 0,059). Ở tập mở rộng +0,013, CI [+0,001; +0,024], p = 0,036. Cả hai chưa hiệu chỉnh Holm.
- Cặp bổ trợ CA2 − T2 (R@100): +0,069 [+0,055; +0,085] ở tập chính và +0,055 [+0,045; +0,065] ở tập mở rộng, p = 0,0001 ở cả hai.
- Khảo sát phụ *k* = 50 (không tham gia chọn *k*): ở tập chính, CA1 và CA2 tại *k* = 50 không khác *k* = 100 có ý nghĩa (CI chứa 0); ở tập mở rộng, *k* = 50 kém *k* = 100 ở cả CA1 và CA2 (CI dưới 0).
- T3 (BM25 làm trơn trên đồ thị) chọn *a* = 0,7 ở cả hai tập theo nDCG@10 của riêng T3. T3 − T2 về R@100: +0,027 [+0,020; +0,035] (chính) và +0,027 [+0,020; +0,035] (mở rộng). R@100 của T3 thấp hơn CA2 ở cả hai tập; thấp hơn H2 ở tập chính và ngang H2 ở tập mở rộng (0,1383 so với 0,1382).

## 1. Phân tích tương ứng dạng thưa

### 1.1. Ma trận cần phân tích

Theo đề cương mục 4.11, gọi $F$ là ma trận **tài liệu × từ** không âm. Ở đây $F$ là số đếm thô của từ trong tài liệu, sau 7 bước tiền xử lý, như mã thăm dò (mục 5.6h). Đặt $P=F/\sum F$; $r=P\mathbf 1$ (tổng hàng, "khối lượng" của tài liệu) và $c=P^T\mathbf 1$ (tổng cột, khối lượng của từ). CA phân tích

$$S=D_r^{-1/2}\,(P-rc^T)\,D_c^{-1/2}\approx U_k\Sigma_kV_k^T .$$

Mỗi phần tử $s_{ij}=(p_{ij}-r_ic_j)/\sqrt{r_ic_j}$ là phần dư chuẩn hoá của kiểm định $\chi^2$ độc lập giữa tài liệu và từ. Phần $r_ic_j$ là tần suất kỳ vọng nếu từ phân bố đều theo độ dài tài liệu; CA chỉ giữ phần lệch khỏi kỳ vọng đó. Khác với LSA, trọng số không đến từ tf×idf mà từ phép chuẩn hoá theo tổng hàng và tổng cột.

### 1.2. Không dựng $S$

$S$ là ma trận **đặc**, vì mọi phần tử của $rc^T$ đều khác 0. Ở kho chính thức có tóm tắt, $S$ dạng đặc float64 cần khoảng 0,49 GB ở tập chính ($5.496\times11.220$) và 1,93 GB ở tập mở rộng ($11.677\times20.623$). Số 3,62 GB ở đề cương mục 4.11 đo trên ma trận chỉ có tiêu đề của thăm dò (31.897 × 14.197), là ma trận khác. Phần bị trừ chỉ có hạng 1. Đặt $T=D_r^{-1/2}PD_c^{-1/2}$; $T$ có cùng mẫu phần tử khác 0 với $F$. Vì $D_r^{-1/2}rc^TD_c^{-1/2}=\sqrt r\,\sqrt c^{\,T}$:

$$Sx=Tx-\sqrt r\,(\sqrt c^{\,T}x),\qquad S^Ty=T^Ty-\sqrt c\,(\sqrt r^{\,T}y).$$

Mỗi phép nhân gồm một phép nhân ma trận thưa với vector, $O(\mathrm{nnz})$, cộng một tích vô hướng và một phép cộng vector, $O(m+n)$. `thanh_phan_ca` tính $r$, $c$, $T$ và $T^T$ (CSR) một lần. `toan_tu_ca` trả một `svd.ToanTu` gồm bốn hàm `matvec`, `rmatvec`, `matmat`, `rmatmat` theo hai công thức trên; với khối nhiều cột, số hạng hạng 1 là tích ngoài $\sqrt r\,(\sqrt c^{\,T}X)$. $T$ ở dạng CSR chiếm khoảng 3,8 MB ở tập chính và 8,7 MB ở tập mở rộng (kho có tóm tắt; 12 byte mỗi phần tử khác 0, cộng `indptr`). Số 3 MB ở đề cương mục 4.11 là của ma trận chỉ có tiêu đề, thưa hơn nhiều.

S2 (Golub–Kahan–Lanczos, `svd.golub_kahan_lanczos`) đã được viết ở ngày 7 để nhận một toán tử thay cho ma trận, nên chạy thẳng trên `toan_tu_ca` mà không sửa dòng nào. Cùng thiết lập như LSA ở chương 13: seed 0, tol $10^{-8}$ theo $\theta_1$, tính một lần ở $k_{\max}=800$ rồi cắt, trần $J=4k_{\max}$ bước, ước lượng phần dư mỗi 50 bước.

Quy ước khi khối lượng bằng 0: nếu $r_i=0$ (tài liệu không còn từ nào) hoặc $c_j=0$, đặt $D^{-1/2}=0$ ở vị trí đó, tức hàng hay cột tương ứng của $S$ bằng 0, không sinh NaN. Kho thật không có trường hợp này, vì sau bước 7 mỗi tài liệu còn ít nhất 2 từ và mọi từ của từ vựng có $df\ge2$.

### 1.3. Nghiệm tầm thường

$T\sqrt c=D_r^{-1/2}P\mathbf 1=D_r^{-1/2}r=\sqrt r$ và $T^T\sqrt r=\sqrt c$. Vậy $T$ có giá trị kỳ dị 1 với cặp vector $(\sqrt r,\sqrt c)$, và 1 là giá trị kỳ dị lớn nhất của $T$. Cặp này chỉ phản ánh khối lượng của tài liệu và của từ, không mang thông tin chủ đề. $S=T-\sqrt r\sqrt c^{\,T}$ trừ đúng thành phần này. Trên dữ liệu đo được: $\|T\sqrt c-\sqrt r\|_\infty=4{,}2\times10^{-17}$ (dữ liệu cũ) và $1{,}5\times10^{-16}$ (kho chính thức), $\sigma_{\max}(T)=1$ đến sai số làm tròn. Ở kho chính thức, $\sigma_1(S)$ bằng 0,798 (tập chính) và 0,867 (tập mở rộng), nhỏ hơn 1.

### 1.4. Toạ độ và truy vấn

- **Toạ độ tài liệu** (toạ độ chính): $D_r^{-1/2}U_k\Sigma_k$.
- **Truy vấn** $q$ (vector đếm trên từ vựng của kho) là một hàng bổ sung: $f_q=\dfrac{q}{\sum_jq_j}\,D_c^{-1/2}V_k$.
- **Độ tương tự**: cosine giữa $f_q$ và toạ độ tài liệu, như LSA.

Hai toạ độ nằm trong cùng một hệ. Áp công thức truy vấn cho chính hồ sơ $P_{i\cdot}/r_i$ của tài liệu $i$ trong kho:

$$\frac{P_{i\cdot}}{r_i}D_c^{-1/2}V_k=r_i^{-1/2}S_{i\cdot}V_k+\sqrt c^{\,T}V_k=r_i^{-1/2}U_{i\cdot}\Sigma_k ,$$

vì $SV_k=U_k\Sigma_k$ và $\sqrt c^{\,T}V_k=0$ (các vector kỳ dị của $S$ trực giao với nghiệm tầm thường). Đây là công thức chuyển của CA. Vì vậy truy vấn không cần trừ $c$ và không nhân thêm $\Sigma_k$. Truy vấn chỉ phụ thuộc hồ sơ $q/\sum q$, nên lặp lại cả truy vấn không đổi điểm. Truy vấn bị coi là rỗng khi $\sum q=0$ (không có từ nào trong từ vựng) hoặc khi $\|f_q\|$ không vượt $10^{-12}$ lần chuẩn của $\tilde qD_c^{-1/2}$; khi đó điểm bằng 0 ở mọi tài liệu. Kho chính thức có 2 truy vấn rỗng ở tập chính và 1 ở tập mở rộng, đúng các truy vấn rỗng với BM25.

## 2. Kiểm tra tính đúng đắn

### 2.1. Ví dụ 3 × 3 tính tay

`test_bang_3x3_tinh_tay` dùng $F=\begin{pmatrix}1&1&0\\0&1&1\\1&0&1\end{pmatrix}$. Tổng bằng 6 nên $r=c=(1/3,1/3,1/3)$, và $S=3(P-1/9)=F/2-1/3$: phần tử có $F=1$ bằng $1/6$, phần tử có $F=0$ bằng $-1/3$. $F$ là ma trận vòng với trị riêng $1+\omega^j$ ($\omega=e^{2\pi i/3}$). $j=0$ cho trị riêng 2 với vector $\mathbf 1$, chính là nghiệm tầm thường, bị trừ hết. $j=1,2$ cho $|1+\omega|=1$. Do đó giá trị kỳ dị của $S$ là $(1/2,\ 1/2,\ 0)$. Test kiểm $S$ dạng đặc, $S$ dựng từ toán tử thưa và ba giá trị kỳ dị, sai số dưới $10^{-15}$.

### 2.2. Các kiểm tra khác trong `tests/test_ca.py`

| Kiểm tra | Tiêu chí | Kết quả |
|---|---|---|
| $Sx$, $S^Ty$, $SX$, $S^TY$ thưa so với đặc (ma trận ngẫu nhiên 150 × 90) | lệch < $10^{-12}$ | đạt |
| $T\sqrt c=\sqrt r$, $T^T\sqrt r=\sqrt c$, $\sigma_{\max}(T)=1$, $S\sqrt c=0$ | lệch < $10^{-13}$ | đạt |
| Hàng 0 và cột 0 | $S$ hữu hạn, hàng và cột đó bằng 0 | đạt |
| 20 giá trị kỳ dị của S2 trên toán tử so với LAPACK trên $S$ đặc (ma trận cao và ngang) | lệch < $10^{-12}$ | đạt |
| Công thức chuyển: chiếu hồ sơ tài liệu như truy vấn cho lại toạ độ chính (S0 và S2); $\sqrt c^{\,T}V_k=0$ | lệch < $10^{-10}$ | đạt |
| Cosine của `CA.diem` so với tính trực tiếp | lệch < $10^{-12}$ | đạt |
| Truy vấn rỗng; truy vấn nhân hằng số; thưa và đặc cho cùng kết quả | | đạt |
| Cắt *k* từ SVD lớn so với tính lại | lệch < $10^{-8}$ | đạt |
| S2 chỉ gọi phép nhân của toán tử (đếm bằng `svd.dem_phep_nhan`) | số lần nhân khớp | đạt |

### 2.3. Ma trận đặc trên 800 tài liệu

Script lấy 800 tài liệu đầu của kho (theo thứ tự DOI), bỏ các cột bằng 0, dựng $S$ đặc từ định nghĩa rồi so với toán tử thưa:

| Đại lượng | Dữ liệu cũ, chỉ tiêu đề (800 × 2.033) | Kho chính thức, tập chính (800 × 6.415) | 🔢 |
|---|---:|---:|---:|
| $\max\lvert Sx_{\text{thưa}}-Sx_{\text{đặc}}\rvert$ | $4{,}4\times10^{-15}$ | $1{,}4\times10^{-15}$ | $3{,}4\times10^{-15}$ |
| $\max\lvert S^Ty_{\text{thưa}}-S^Ty_{\text{đặc}}\rvert$ | $1{,}3\times10^{-15}$ | $8{,}9\times10^{-16}$ | |
| 20 giá trị kỳ dị, ARPACK (S4) trên toán tử so với LAPACK | $2{,}7\times10^{-15}$ | $1{,}2\times10^{-15}$ | $2{,}8\times10^{-15}$ |
| 20 giá trị kỳ dị, S2 trên toán tử so với LAPACK | $4{,}2\times10^{-2}$ | $1{,}1\times10^{-15}$ | |
| Số thành phần liên thông của đồ thị tài liệu – từ | 8 | 1 | |
| Số giá trị kỳ dị bằng 1 của $S$ (LAPACK / S2) | 7 / 5 | 0 / 0 | |
| S2, sau khi bỏ các giá trị bằng 1 | $2{,}2\times10^{-15}$ | $1{,}1\times10^{-15}$ | |
| Công thức chuyển (hồ sơ tài liệu so với toạ độ chính) | $9{,}2\times10^{-14}$ | $1{,}0\times10^{-13}$ | |

Véc-tơ $x$, $y$ ở đây là véc-tơ ngẫu nhiên khác với lần thăm dò, nên độ lệch $4{,}4\times10^{-15}$ và $3{,}4\times10^{-15}$ cùng cỡ độ chính xác máy, không trùng từng chữ số.

### 2.4. Giá trị kỳ dị bội và S2

Kết quả S2 trên 800 tài liệu cũ là một điểm cần ghi lại. Nếu đồ thị hai phía tài liệu – từ có $p$ thành phần liên thông, $T$ là ma trận khối chéo (sau khi hoán vị hàng và cột), và mỗi khối có nghiệm tầm thường riêng với giá trị kỳ dị 1. Vậy $T$ có giá trị kỳ dị 1 bội $p$, và $S$ chỉ trừ một bản nên còn bội $p-1$. 800 tài liệu cũ chỉ có tiêu đề, nên đồ thị tách thành 8 thành phần và $S$ có 7 giá trị kỳ dị bằng 1.

Lanczos với một véc-tơ khởi đầu, trong số học chính xác, chỉ thấy **một** bản của mỗi giá trị kỳ dị bội: không gian Krylov của một véc-tơ chỉ chứa một hướng trong mỗi không gian riêng. Trong số học dấu phẩy động, sai số làm tròn đưa thêm các hướng khác vào, nên S2 thấy được 5 trong 7 bản. Vì thiếu 2 bản, danh sách 20 giá trị lớn nhất bị lệch vị trí, và độ lệch lớn nhất là 0,042. Bỏ các giá trị bằng 1 thì các giá trị còn lại của S2 trùng LAPACK đến $2{,}2\times10^{-15}$. ARPACK (S4) khởi động lại ngầm nhiều lần và thấy đủ 7 bản; lần thăm dò cũng dùng ARPACK, nên số 🔢 $2{,}8\times10^{-15}$ là số của S4. Kiểm tra theo tiêu chí của đề cương mục 5.5 vì vậy được báo bằng S4, kèm kết quả S2 và lý do.

Hai kho chính thức đều **liên thông** (một thành phần), $\sigma_1(S)<1$, nên vấn đề này không xảy ra khi chạy CA1, CA2. S2 hội tụ với phần dư lớn nhất $3{,}9\times10^{-12}\theta_1$ (tập chính, 2.400 bước) và $2{,}2\times10^{-12}\theta_1$ (tập mở rộng, 2.700 bước). Script tính số thành phần liên thông của kho sau khi chạy S2 và **dừng có thông báo** nếu có hơn một thành phần hoặc có giá trị kỳ dị trên 0,999, thay vì chấm điểm với một không gian có thể thiếu hướng. Số thành phần liên thông ghi vào json. Ngoài ra, trên toán tử của **cả kho chính** (5.496 × 11.220), 50 giá trị kỳ dị đầu của S2 được đối chiếu với ARPACK (S4): lệch lớn nhất $1{,}3\times10^{-15}$, tương đối $2{,}5\times10^{-15}$ (trường `doi_chieu_S2_S4_kho_day_du`; S4 mất 0,8 s).

## 3. Kiểm tra mã trên dữ liệu cũ

Cấu hình đối chiếu: kho 6.164 tài liệu × 4.679 từ, chỉ tiêu đề, tiền xử lý thăm dò (tiêu đề thô, stop word scikit-learn giữ 20 từ, $df\ge2$, $df\le10\%$); 1.000 truy vấn phát triển cũ (`/data/tham_do/ma/truy_van_chinh.csv`); BM25 mặc định $(k_1,b)=(1{,}2;\ 0{,}75)$; nhãn gốc, như số thăm dò. SVD của CA bằng S2 ở *k* = 500 (1.850 bước, hội tụ), rồi cắt.

| Cấu hình | Thăm dò (log) P@10 / R@100 / nDCG@10 | Đo được | Lệch lớn nhất |
|---|---|---|---:|
| CA1 *k* = 100 | 0,1720 / 0,1422 / 0,1797 | 0,1720 / 0,1422 / 0,1797 | 0 |
| CA1 *k* = 300 | 0,1617 / 0,1291 / 0,1710 | 0,1617 / 0,1291 / 0,1711 | 0,0001 |
| CA1 *k* = 500 | 0,1554 / 0,1175 / 0,1653 | 0,1553 / 0,1175 / 0,1652 | 0,0001 |
| CA2 *k* = 100, $\alpha=0{,}2$ | 0,1770 / 0,1194 / 0,1921 | 0,1770 / 0,1194 / 0,1922 | 0,0001 |
| CA2 *k* = 300, $\alpha=0{,}2$ | 0,1709 / 0,1125 / 0,1862 | 0,1709 / 0,1125 / 0,1863 | 0,0001 |
| CA2 *k* = 500, $\alpha=0{,}2$ | 0,1705 / 0,1084 / 0,1858 | 0,1705 / 0,1084 / 0,1858 | 0 |

Số của bảng là giá trị làm tròn 4 chữ số; độ lệch tính trên số làm tròn. Các lệch 0,0001 có thể đến từ khác biệt giữa S2 và ARPACK, và giữa cách phá hoà của `top_k` và `argpartition` trong mã thăm dò; chương này không tách riêng hai nguồn đó. Với $\alpha=0$, top 100 của CA2 trùng top 100 của BM25 ở mọi truy vấn và mọi *k*.

## 4. Kết quả thật: CA1 và CA2

### 4.1. Thiết lập

Tiêu đề kèm tóm tắt, ngưỡng $df\le50\%$ (`TI_LE_DF_TOI_DA_TOM_TAT`), truy vấn là tiêu đề của các bài phát triển. Tập chính có 5.496 tài liệu, 11.220 từ, 500 truy vấn, 70 nhãn; tập mở rộng có 11.677 tài liệu, 20.623 từ, 1.000 truy vấn, 283 nhãn. Mỗi tập chọn cấu hình riêng, và mọi phép so sánh khi chọn dùng giá trị trung bình đầy đủ (float64); json chỉ làm tròn khi ghi.

- BM25: $(k_1,b)$ chọn lại trên lưới 5 × 4 theo nDCG@10 của riêng BM25, được $(1{,}5;\ 0{,}5)$ ở tập chính và $(0{,}9;\ 0{,}75)$ ở tập mở rộng, trùng chương 14.
- L1 và H2 được dựng lại trong cùng lần chạy để có cặp CA1 − L1 và so sánh CA2 − H2 trên cùng kho. Cấu hình chọn trùng chương 14: L1 *k* = 100 (chính) và *k* = 800 (mở rộng); H2 *k* = 100, $\alpha=0{,}5$ ở cả hai tập. Chỉ số trùng đến 4 chữ số (trường `doi_chieu_ngay_13` trong json).
- CA1 dùng lưới *k* ∈ {100, 200, 300, 500, 800}. *k* được chọn theo **cùng quy tắc như L1 trong H2b** (mục 5.3): nDCG@10 cao nhất của riêng CA1; hoà thì lấy R@100 cao hơn, rồi *k* nhỏ hơn.
- CA2 $=\alpha\,\tilde s_{\text{CA}}+(1-\alpha)\,\tilde s_{\text{BM25}}$ với min-max theo từng truy vấn, như H2. Lưới gồm *k* như trên và $\alpha\in\{0;\ 0{,}1;\ \dots;\ 0{,}5\}$. $(k,\alpha)$ chọn theo bước 2 mục 4.6: R@100 cao nhất trong các cấu hình có nDCG@10 không thấp hơn BM25 quá 0,002; hoà thì lấy nDCG@10 cao hơn, rồi *k* và $\alpha$ nhỏ hơn.

### 4.2. CA1 và L1 theo *k*

| *k* | Chính: L1 nDCG@10 / R@100 | Chính: CA1 nDCG@10 / R@100 | Mở rộng: L1 nDCG@10 / R@100 | Mở rộng: CA1 nDCG@10 / R@100 |
|---:|---|---|---|---|
| 100 | **0,1931** / 0,1853 | **0,2218** / 0,2154 | 0,1010 / 0,1352 | 0,0929 / 0,1276 |
| 200 | 0,1910 / 0,1722 | 0,2166 / 0,2069 | 0,1062 / 0,1360 | 0,1200 / 0,1650 |
| 300 | 0,1930 / 0,1619 | 0,2191 / 0,1975 | 0,1113 / 0,1346 | **0,1303** / 0,1733 |
| 500 | 0,1862 / 0,1514 | 0,2099 / 0,1806 | 0,1145 / 0,1319 | 0,1255 / 0,1698 |
| 800 | 0,1875 / 0,1419 | 0,1962 / 0,1628 | **0,1176** / 0,1279 | 0,1186 / 0,1567 |
| T2 (BM25 đã chọn) | 0,1959 / 0,1247 | | 0,1296 / 0,1116 | |

Số in đậm là *k* được chọn (hình `results/ca/ca1_theo_k_phat_trien.png`). Ở tập chính, CA1 chọn *k* = 100, là **biên dưới** của lưới. *k* nhỏ hơn có thể cho nDCG@10 cao hơn, nhưng lưới không xét. Ở tập mở rộng, CA1 chọn *k* = 300, nằm trong lưới. L1 chọn *k* = 100 ở tập chính (biên dưới) và *k* = 800 ở tập mở rộng (biên trên), như chương 14.

Ở tập chính, CA1 cao hơn L1 về cả nDCG@10 và R@100 ở mọi *k*. Ở tập mở rộng, CA1 thấp hơn L1 ở *k* = 100 và cao hơn ở *k* ≥ 200. So với thăm dò trên dữ liệu chỉ có tiêu đề (mục 5.6h): ở tập chính, hướng chênh trùng thăm dò (CA1 cao hơn L1 ở mọi *k* đã thử). Ở tập mở rộng *k* = 100, hướng chênh ngược thăm dò (thăm dò: CA1 0,0378 so với LSA 0,0316 về nDCG@10; ở đây CA1 thấp hơn L1). Thăm dò cũng ghi "CA1 một mình không hơn BM25 ở nDCG@10"; ở tập chính có tóm tắt, CA1 − T2 về nDCG@10 là +0,026 [+0,005; +0,050], khác với thăm dò; ở tập mở rộng là +0,001 [−0,009; +0,011]. Chương này không giải thích nguyên nhân của các khác biệt đó. Thí nghiệm này chỉ so hai phương pháp; nó không tách được bước nào của CA (dùng số đếm thô, chuẩn hoá theo khối lượng hay trừ nghiệm tầm thường) tạo ra chênh lệch.

### 4.3. CA2 theo *k* và $\alpha$

Cả 30 cấu hình của CA2 đều đạt ngưỡng nDCG@10 ở cả hai tập. Ở mọi *k*, R@100 tăng đơn điệu theo $\alpha$ trên lưới (hình `results/ca/ca2_theo_alpha_phat_trien.png`; lưới đầy đủ ở trường `luoi_CA2` của json). Một vài giá trị đại diện:

| Cấu hình | Chính: nDCG@10 / R@100 | Mở rộng: nDCG@10 / R@100 |
|---|---|---|
| CA2 *k* = 100, $\alpha=0{,}2$ | 0,2151 / 0,1514 | 0,1357 / 0,1272 |
| CA2 *k* = 100, $\alpha=0{,}5$ | **0,2320 / 0,1937** | 0,1418 / 0,1414 |
| CA2 *k* = 200, $\alpha=0{,}5$ | 0,2249 / 0,1863 | 0,1501 / 0,1634 |
| CA2 *k* = 300, $\alpha=0{,}5$ | 0,2232 / 0,1774 | **0,1493 / 0,1662** |
| H2 đã chọn (*k* = 100, $\alpha=0{,}5$) | 0,2141 / 0,1654 | 0,1372 / 0,1382 |
| T2 | 0,1959 / 0,1247 | 0,1296 / 0,1116 |

Cấu hình chọn: tập chính *k* = 100, $\alpha=0{,}5$; tập mở rộng *k* = 300, $\alpha=0{,}5$. $\alpha=0{,}5$ là **điểm chặn** của lưới $\alpha\le0{,}5$ đã giữ theo quy ước 18/12/2026 (đề cương mục 4.6), không phải điểm tối ưu: R@100 vẫn đang tăng ở biên. Ở tập chính, *k* = 100 cũng là biên dưới của lưới *k*. Ở tập chính, CA1 một mình có R@100 (0,2154) cao hơn CA2 đã chọn (0,1937); tình huống này giống L1 và H2 ở chương 14. Quy tắc chọn không xét $\alpha>0{,}5$, nên cấu hình gần CA1 hơn không có trong lưới.

### 4.4. Khảo sát phụ *k* = 50

Quyết định ngày 18/12/2026: thêm *k* = 50 cho CA1 và CA2 ($\alpha\in\{0;\ \dots;\ 0{,}5\}$), như khảo sát phụ của L1 ở chương 13. Khảo sát chỉ trên truy vấn phát triển và **không tham gia chọn *k***. Không gian *k* = 50 cắt từ cùng SVD *k* = 800. Điều kiện để cắt đúng: phần dư ước lượng tuyệt đối lớn nhất của S2 ($3{,}1\times10^{-12}$ ở tập chính, $1{,}9\times10^{-12}$ ở tập mở rộng) nhỏ hơn rất nhiều so với khoảng cách $\sigma_{50}-\sigma_{51}$ ($1{,}7\times10^{-3}$ và $1{,}3\times10^{-3}$); tỉ số phần dư / khoảng cách là $1{,}8\times10^{-9}$ và $1{,}5\times10^{-9}$ (trường `svd_ca.k_phu`).

| Cấu hình | Chính: nDCG@10 / R@100 | Mở rộng: nDCG@10 / R@100 |
|---|---|---|
| CA1 *k* = 50 | 0,2067 / 0,2111 | 0,0540 / 0,0667 |
| CA1 *k* = 100 | 0,2218 / 0,2154 | 0,0929 / 0,1276 |
| CA2 *k* = 50, $\alpha=0{,}5$ | 0,2298 / 0,1911 | 0,1348 / 0,1237 |
| CA2 *k* = 100, $\alpha=0{,}5$ | 0,2320 / 0,1937 | 0,1418 / 0,1414 |

| So sánh | Chỉ số | Tập chính | Tập mở rộng |
|---|---|---|---|
| CA1 *k* = 50 − *k* = 100 | nDCG@10 | −0,0150 [−0,0326; +0,0021], p = 0,104 | −0,0389 [−0,0517; −0,0265], p = 0,0001 |
| | R@100 | −0,0043 [−0,0181; +0,0082], p = 0,517 | −0,0608 [−0,0755; −0,0471], p = 0,0001 |
| CA2 *k* = 50 − *k* = 100 ($\alpha=0{,}5$) | nDCG@10 | −0,0022 [−0,0110; +0,0057], p = 0,611 | −0,0070 [−0,0113; −0,0031], p = 0,0005 |
| | R@100 | −0,0027 [−0,0101; +0,0040], p = 0,474 | −0,0177 [−0,0239; −0,0119], p = 0,0001 |

$\alpha=0{,}5$ được dùng cho cả hai *k* vì đó là $\alpha$ đã chọn của CA2 ở cả hai tập. Ở tập chính, *k* = 50 và *k* = 100 không khác nhau có ý nghĩa ở cả CA1 lẫn CA2. Biên dưới *k* = 100 vì vậy không che một cấu hình *k* = 50 tốt hơn rõ trên truy vấn phát triển. Ở tập mở rộng, *k* = 50 kém *k* = 100 ở mọi so sánh, CI dưới 0. Lưới α đầy đủ ở *k* = 50 nằm ở trường `luoi_CA2_k_phu` của json.

### 4.5. Hai cặp bổ trợ và các so sánh kèm

Đề cương mục 5.3 chỉ định trước hai cặp bổ trợ: CA1 − L1 với nDCG@10 và CA2 − T2 với R@100. Hai cặp này sẽ hiệu chỉnh Holm riêng ở ngày 20. Bảng dưới báo chênh lệch trung bình, CI 95% theo cụm tạp chí và p hoán vị chưa hiệu chỉnh. Chỉ số in đậm là chỉ số chỉ định trước của cặp; các chỉ số khác báo kèm.

| So sánh | Chỉ số | Tập chính | Tập mở rộng |
|---|---|---|---|
| **CA1 − L1** (*k* chọn riêng: 100 − 100; 300 − 800) | **nDCG@10** | **+0,0287 [+0,0007; +0,0579], p = 0,0586** | **+0,0127 [+0,0011; +0,0237], p = 0,0358** |
| | R@100 | +0,0301 [+0,0111; +0,0490], p = 0,0018 | +0,0454 [+0,0305; +0,0600], p = 0,0001 |
| **CA2 − T2** | **R@100** | **+0,0690 [+0,0545; +0,0849], p = 0,0001** | **+0,0546 [+0,0450; +0,0650], p = 0,0001** |
| | nDCG@10 | +0,0361 [+0,0248; +0,0492], p = 0,0001 | +0,0197 [+0,0138; +0,0258], p = 0,0001 |
| CA2 − H2 (mô tả) | nDCG@10 | +0,0179 [+0,0023; +0,0338], p = 0,0270 | +0,0121 [+0,0054; +0,0188], p = 0,0011 |
| | R@100 | +0,0283 [+0,0167; +0,0409], p = 0,0002 | +0,0281 [+0,0188; +0,0379], p = 0,0001 |
| CA1 − T2 (mô tả) | nDCG@10 | +0,0259 [+0,0047; +0,0500], p = 0,0289 | +0,0007 [−0,0090; +0,0105], p = 0,8932 |
| | R@100 | +0,0907 [+0,0695; +0,1141], p = 0,0001 | +0,0617 [+0,0492; +0,0746], p = 0,0001 |

p = 0,0001 là giá trị nhỏ nhất có thể có với 10.000 hoán vị, $1/(10.000+1)$ làm tròn. Đọc bảng:

- **CA1 − L1, nDCG@10.** Ở tập chính, CI bootstrap vừa nằm trên 0 (cận dưới +0,0007), còn p hoán vị là 0,059. Hai phương pháp cho kết luận khác nhau đúng quanh ngưỡng 5%, nên bằng chứng ở tập chính chỉ ở mức **yếu**, chưa đủ để kết luận. Ở tập mở rộng, CI nằm trên 0 và p = 0,036, trước khi hiệu chỉnh Holm. Hai cặp bổ trợ chưa được Holm, và đây là truy vấn phát triển đã dùng để chọn *k*, nên chênh lệch có thể lạc quan hơn trên tập kiểm thử.
- **CA2 − T2, R@100.** CI nằm xa trên 0 ở cả hai tập, và nDCG@10 cũng tăng. Cấu hình chọn nằm ở biên $\alpha=0{,}5$.
- **CA2 − H2** không phải cặp chỉ định trước. CA2 cao hơn H2 ở cả hai chỉ số và cả hai tập trên truy vấn phát triển. CA2 được chọn trên cùng các truy vấn này, nên so sánh chỉ có tính mô tả.

**Độ nhạy theo *k*** (CA1 − L1 ở cùng *k*, nDCG@10):

| *k* | Tập chính | Tập mở rộng |
|---:|---|---|
| 100 | +0,0287 [+0,0007; +0,0579], p = 0,059 | −0,0082 [−0,0206; +0,0036], p = 0,186 |
| 200 | +0,0256 [+0,0008; +0,0529], p = 0,063 | +0,0138 [+0,0017; +0,0252], p = 0,023 |
| 300 | +0,0260 [+0,0036; +0,0521], p = 0,042 | +0,0190 [+0,0063; +0,0312], p = 0,004 |
| 500 | +0,0237 [+0,0026; +0,0469], p = 0,047 | +0,0109 [−0,0014; +0,0222], p = 0,075 |
| 800 | +0,0087 [−0,0091; +0,0270], p = 0,364 | +0,0010 [−0,0099; +0,0114], p = 0,853 |

Về R@100, CA1 − L1 ở cùng *k* dương với CI trên 0 ở mọi *k* của tập chính và ở *k* ≥ 200 của tập mở rộng (trường `CA1_tru_L1_k*` trong json). Ở tập mở rộng, kết luận của cặp CA1 − L1 phụ thuộc *k*: chênh âm (CI chứa 0) ở *k* = 100 và dương ở *k* = 200, 300.

## 5. Chi phí tính toán

Đo một lần cho mỗi cấu hình, trên laptop i5-10300H, 4 luồng BLAS. `docker ps` trước và sau khi chạy không có container nào khác (`results/ca/_may.log`).

| Tập | SVD của L1 (S2, *k* = 800) | SVD của CA (S2 trên toán tử, *k* = 800) |
|---|---|---|
| Chính | 139 s, 2.000 bước (70 ms/bước) | 199 s, 2.400 bước (83 ms/bước) |
| Mở rộng | 251 s, 2.150 bước (117 ms/bước) | 384 s, 2.700 bước (142 ms/bước) |

Số trong bảng là của lần chạy cuối (`ca_phat_trien.json`). Lần chạy trước đó với cùng mã SVD cho 154 s / 204 s (chính) và 221 s / 336 s (mở rộng), nên mức dao động giữa hai lần chạy cỡ 10–15%. CA cần nhiều bước hơn LSA để đạt cùng tol, và thời gian mỗi bước của CA cũng cao hơn ở cả hai tập trong lần đo này (83 so với 70 ms ở tập chính, 142 so với 117 ms ở tập mở rộng). Mỗi lần đo chỉ chạy một lần, nên chênh lệch thời gian mỗi bước không đủ để kết luận về nguyên nhân. Khoảng cách tương đối $(\sigma_k-\sigma_{k+1})/\sigma_k$ của CA ở *k* = 100 là $8{,}1\times10^{-4}$ (chính) và $4{,}5\times10^{-3}$ (mở rộng). Thăm dò dùng ARPACK và cũng thấy CA chậm hơn LSA (31 s so với 22 s); chương này không đo riêng vì sao CA cần thêm bước.

## 6. (+) T3: làm trơn điểm BM25 trên đồ thị

### 6.1. Phương pháp

$S_G=D^{-1/2}WD^{-1/2}$ là ma trận kề đã chuẩn hoá đối xứng của đồ thị 20 láng giềng gần nhất theo cosine tf×idf. $W=\max(W_0,W_0^T)$, với $W_0$ nối mỗi tài liệu tới 20 tài liệu khác có cosine lớn nhất. Ma trận cosine $n\times n$ không được giữ toàn bộ: script tính theo khối 2.000 hàng, chọn 20 phần tử bằng `argpartition`, rồi bỏ khối. Điểm T3 là nghiệm của

$$(I-aS_G)\,x=b ,$$

với $b$ là điểm BM25 (đã chọn $(k_1,b)$) của truy vấn trên kho. $S_G$ đồng dạng với ma trận ngẫu nhiên hàng $D^{-1}W$, nên mọi trị riêng nằm trong $[-1,1]$. Vì vậy $I-aS_G$ đối xứng xác định dương với $0\le a<1$, và số điều kiện không quá $(1+a)/(1-a)$. Hệ được giải bằng **gradient liên hợp** cho mọi truy vấn cùng lúc (500 vế phải ở tập chính, 1.000 ở tập mở rộng; 1.000 ở dữ liệu cũ) (`gradient_lien_hop`). Mỗi cột có hệ số $\alpha,\beta$ riêng, còn phép nhân $S_GP$ làm chung cho cả khối. Dừng khi phần dư tương đối lớn nhất nhỏ hơn $10^{-6}$. Nghiệm có dạng $x=\sum_ta^tS_G^tb$: điểm BM25 lan sang tài liệu láng giềng với hệ số giảm theo $a^t$.

### 6.2. Kiểm tra

- CG so với `scipy.sparse.linalg.spsolve` trên ma trận nhỏ (120 tài liệu, 20 láng giềng, $a\in\{0{,}1;\ 0{,}5;\ 0{,}9\}$, 4 vế phải trong đó một vế bằng 0): sai số tương đối dưới $10^{-10}$ với tol $10^{-12}$; vế phải 0 cho nghiệm 0 (`test_cg_bang_spsolve`).
- Đồ thị dựng theo khối trùng cách dựng đặc trực tiếp, đối xứng, đường chéo 0, trị riêng trong $[-1,1]$.
- Số vòng CG tăng theo *a*, đúng như số điều kiện tăng.
- Dữ liệu cũ (kho 6.164 tài liệu, BM25 mặc định): *a* = 0,5 cho P@10 0,1699, R@100 0,1128 và nDCG@10 0,1846; thăm dò là 0,1699 / 0,1128 / 0,1847 (🔢 R@100 gần 0,113). Với các *a* khác, R@100 trùng thăm dò, nDCG@10 lệch không quá 0,0004.

### 6.3. Kết quả trên tiêu đề kèm tóm tắt

| *a* | Vòng CG (chính / mở rộng) | Chính: nDCG@10 / R@100 | T3 − T2, R@100 (chính) | Mở rộng: nDCG@10 / R@100 | T3 − T2, R@100 (mở rộng) |
|---:|---|---|---|---|---|
| 0,1 | 5 / 5 | 0,1996 / 0,1299 | +0,0052 [+0,0027; +0,0089] | 0,1324 / 0,1198 | +0,0082 [+0,0041; +0,0144] |
| 0,2 | 6 / 6 | 0,2030 / 0,1328 | +0,0081 [+0,0052; +0,0121] | 0,1347 / 0,1230 | +0,0114 [+0,0071; +0,0178] |
| 0,3 | 7 / 7 | 0,2062 / 0,1360 | +0,0113 [+0,0078; +0,0156] | 0,1383 / 0,1261 | +0,0145 [+0,0098; +0,0212] |
| 0,5 | 9 / 9 | 0,2092 / 0,1426 | +0,0179 [+0,0129; +0,0234] | 0,1406 / 0,1326 | +0,0210 [+0,0154; +0,0284] |
| 0,7 | 13 / 13 | 0,2133 / 0,1518 | +0,0271 [+0,0198; +0,0352] | 0,1420 / 0,1383 | +0,0267 [+0,0196; +0,0353] |
| 0,9 | 20 / 21 | 0,2038 / 0,1538 | +0,0291 [+0,0174; +0,0420] | 0,1312 / 0,1363 | +0,0246 [+0,0154; +0,0351] |

Dựng đồ thị mất 1,2 s ở tập chính (146.668 phần tử khác 0) và 5,0 s ở tập mở rộng (313.662). Giải toàn bộ hệ mất 0,7–2,2 s ở tập chính (500 vế phải) và 3,3–12,2 s ở tập mở rộng (1.000 vế phải), một lần đo.

**Chọn *a*.** Quyết định ngày 18/12/2026: T3 tham gia chọn cấu hình, với *a* chọn theo quy tắc đã ghi ở checklist ngày 15: nDCG@10 cao nhất của riêng T3; hoà thì lấy R@100 cao hơn, rồi *a* nhỏ hơn; so trên số đầy đủ, mỗi tập riêng. Kết quả: ***a* = 0,7 ở cả hai tập**, không nằm ở biên lưới. Lần thăm dò (mục 5.6f) chọn *a* bằng kiểm định chéo 5 phần; ở đây *a* được chọn thẳng trên truy vấn phát triển như các tham số khác của giao thức. Bảng trên với mọi *a* là phân tích độ nhạy.

| Cấu hình chọn | Chính | Mở rộng |
|---|---|---|
| T3, *a* = 0,7: nDCG@10 / R@100 | 0,2133 / 0,1518 | 0,1420 / 0,1383 |
| T3 − T2, nDCG@10 | +0,0175 [+0,0080; +0,0271], p = 0,0009 | +0,0124 [+0,0059; +0,0191], p = 0,0004 |
| T3 − T2, R@100 | +0,0271 [+0,0198; +0,0352], p = 0,0001 | +0,0267 [+0,0196; +0,0353], p = 0,0001 |

T3 − T2 được báo riêng; nó không thuộc bốn cặp chính hay hai cặp bổ trợ của mục 5.3, và p chưa hiệu chỉnh. Không cần SVD, T3 tăng R@100 so với BM25 ở mọi *a*, cả hai tập. R@100 của T3 đã chọn thấp hơn CA2 ở cả hai tập (0,1518 so với 0,1937; 0,1383 so với 0,1662); so với H2, thấp hơn ở tập chính (0,1518 so với 0,1654) và ngang ở tập mở rộng (0,1383 so với 0,1382).

## 7. Giới hạn

- Mọi số đo trên truy vấn phát triển, là các truy vấn đã dùng để chọn cấu hình. Chênh lệch trên tập kiểm thử có thể nhỏ hơn.
- CA2 chọn $\alpha=0{,}5$ ở biên lưới ở cả hai tập; CA1 và CA2 ở tập chính chọn *k* = 100 ở biên dưới lưới *k*. Cấu hình chọn là điểm chặn của lưới đã định trước.
- Nhãn liên quan là "cùng tạp chí", không phải đánh giá liên quan của người đọc.
- Thời gian đo một lần mỗi lần chạy; hai lần chạy cùng mã lệch nhau 10–15%.
- Khảo sát *k* = 50 và bảng T3 theo mọi *a* là phân tích phụ trên cùng truy vấn phát triển, không phải kiểm định chỉ định trước.
- Với kho không liên thông, S2 có thể bỏ sót các bản của giá trị kỳ dị bội (mục 2.4). Hai kho chính thức liên thông; nếu dữ liệu đổi làm kho không liên thông, script dừng thay vì chấm điểm.
- CA dùng số đếm thô, như thăm dò. Biến thể CA trên tf×idf không được chạy lại ở chương này.
