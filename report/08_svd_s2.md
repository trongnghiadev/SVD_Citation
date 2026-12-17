# Thuật toán Golub–Kahan–Lanczos (S2)

S1 (chương trước) chỉ giữ khối vector của vòng lặp cuối cùng và bỏ đi mọi vector trung gian. Với phổ giảm chậm như ma trận văn bản, S1 phải chạy 126 vòng (khoảng 122 s) mới đưa sai số $\sigma$ của *k* = 300 xuống $1{,}6\times10^{-5}$. Thuật toán Golub–Kahan–Lanczos (GKL) [8] giữ **toàn bộ** các vector đã sinh ra, tức cả không gian Krylov, và trích nghiệm tốt nhất từ không gian đó. Đề cương (mục 4.4) chọn GKL có tái trực giao làm thuật toán chính. Mã nguồn nằm trong `src/svd.py` (hàm `golub_kahan_lanczos`), các kiểm tra trong `tests/test_svd.py`, phép đo trong `results/svd/_do_s2.py` và số liệu trong `results/svd/s2.json`.

## Song chéo hoá Golub–Kahan

Bắt đầu từ một vector đơn vị $v_1\in\mathbb R^n$ (ngẫu nhiên, seed cố định) và đặt $\beta_0=0$. Bước thứ $j$ gồm:

$$u=Av_j-\beta_{j-1}u_{j-1},\quad \alpha_j=\|u\|,\quad u_j=u/\alpha_j;\qquad
w=A^Tu_j-\alpha_jv_j,\quad \beta_j=\|w\|,\quad v_{j+1}=w/\beta_j .$$

Sau $j$ bước, trong số học chính xác, $U_j=[u_1,\dots,u_j]$ và $V_j=[v_1,\dots,v_j]$ có các cột trực chuẩn và thoả hai hệ thức

$$AV_j=U_jB_j,\qquad A^TU_j=V_jB_j^T+\beta_j\,v_{j+1}e_j^T,\qquad
B_j=\begin{pmatrix}\alpha_1&\beta_1&&\\&\alpha_2&\ddots&\\&&\ddots&\beta_{j-1}\\&&&\alpha_j\end{pmatrix}.$$

$B_j$ là ma trận **hai đường chéo trên** cỡ $j\times j$. Cột của $V_j$ là cơ sở trực chuẩn của không gian Krylov $\mathcal K_j(A^TA,v_1)=\operatorname{span}\{v_1,A^TAv_1,\dots,(A^TA)^{j-1}v_1\}$. Không gian này chứa vector $(A^TA)^{j-1}v_1$ của phương pháp luỹ thừa một vector, và chứa thêm mọi đa thức bậc nhỏ hơn $j$ của $A^TA$ tác động lên $v_1$. S1 thì khác: nó lặp trên một **khối** $l$ vector. Hai cách không lồng vào nhau, nên không có bất đẳng thức tổng quát nào so sánh chúng với cùng số phép nhân. Trên ma trận của đề tài, phần kết quả dưới đây cho thấy S2 cần ít phép nhân hơn nhiều; đó là quan sát thực nghiệm. Ngược lại, Krylov một vector có một điểm yếu mà khối không có: nó không thấy giá trị kỳ dị bội (ví dụ dưới đây: với ma trận 3 × 3 có $\sigma=2,1,1$ và *k* = 3, S2 chỉ trả 2 giá trị là 2 và 1, còn S1 trả đủ 3; kiểm tra `test_s2_khong_thay_sigma_boi`). Mỗi bước chỉ cần **một** phép nhân $Av$ và **một** phép nhân $A^Tu$ với vector.

**Ví dụ tính tay.** Với $A=\begin{pmatrix}1&1&0\\0&1&1\\1&0&1\end{pmatrix}$ (giá trị kỳ dị 2, 1, 1) và $v_1=e_1$: bước 1 cho $u=(1,0,1)$, $\alpha_1=\sqrt2$, $w=A^Tu_1-\alpha_1v_1=(0,\tfrac1{\sqrt2},\tfrac1{\sqrt2})$, $\beta_1=1$. Bước 2 cho $u=Av_2-\beta_1u_1=(0,\sqrt2,0)$, $\alpha_2=\sqrt2$, $w=A^Tu_2-\alpha_2v_2=0$, nên $\beta_2=0$. Khi đó $B_2=\begin{pmatrix}\sqrt2&1\\0&\sqrt2\end{pmatrix}$, $B_2^TB_2$ có trị riêng 4 và 1, tức $\theta=(2,1)$, đúng bằng hai giá trị kỳ dị khác nhau của $A$. Không gian Krylov cạn sau 2 bước, vì $\sigma=1$ là giá trị bội và Lanczos chỉ "thấy" mỗi giá trị khác nhau một lần (kiểm tra `test_s2_vi_du_tay_3x3`).

## Vector Ritz và ước lượng phần dư

Gọi $B_j=X\Theta Y^T$ là SVD của ma trận nhỏ (LAPACK `gesdd`, $O(j^3)$) và đặt $\tilde u_i=U_jx_i$, $\tilde v_i=V_jy_i$. Thay vào hai hệ thức:

$$A\tilde v_i=U_jB_jy_i=\theta_i\tilde u_i,\qquad
A^T\tilde u_i-\theta_i\tilde v_i=\beta_j\,(e_j^Tx_i)\,v_{j+1}.$$

Như vậy, khi $U_j$ và $V_{j+1}$ trực chuẩn, phần dư của bộ ba Ritz thứ $i$ bằng **đúng** $\beta_j|e_j^Tx_i|$, trong đó $x_i$ là vector kỳ dị **trái** của $B_j$ (hàng cuối của $X$, đúng như $X[j,i]$ trong giả mã ở mục 4.4 của đề cương). Đại lượng này không cần thêm phép nhân nào với $A$. Hàm dừng khi

$$\beta_j\,|e_j^Tx_i|\le \mathrm{tol}\cdot\theta_1\quad\text{với mọi } i\le k,$$

với tol mặc định $10^{-8}$, hoặc khi đạt số bước tối đa. Phép kiểm tra chạy sau mỗi 10 bước (khi $j\ge k$). Để không phải tính SVD đầy đủ $O(j^3)$ ở mỗi lần kiểm tra, mã dùng tính chất sau: ma trận đối xứng $\begin{pmatrix}0&B\\B^T&0\end{pmatrix}$ có trị riêng $\pm\theta_i$ và vector riêng $(x_i;y_i)/\sqrt2$. Khi xếp lại ẩn theo thứ tự $y_1,x_1,\dots,y_j,x_j$, nó trở thành ma trận ba đường chéo cỡ $2j$ (đường chéo bằng 0, đường phụ $\alpha_1,\beta_1,\alpha_2,\dots,\alpha_j$). Hàm `eigh_tridiagonal` lấy riêng $k$ trị riêng lớn nhất cùng vector riêng với chi phí khoảng $O(jk)$. Sau đó $|e_j^Tx_i|=\sqrt2\,|z_i[2j]|$. Kiểm tra `test_s2_uoc_luong_phan_du_khop_phan_du_that` xác nhận ước lượng này khớp với SVD đặc của $B_j$, và $\beta_j|e_j^Tx_i|$ khớp với phần dư thật $\|A^T\tilde u_i-\theta_i\tilde v_i\|$ (trên ma trận Gauss 200 × 100 dừng ở 30 bước, phần dư của 10 bộ ba từ $3\times10^{-8}\theta_1$ đến $5\times10^{-2}\theta_1$, sai lệch tương đối lớn nhất giữa ước lượng và phần dư thật là $1{,}2\times10^{-9}$).

**Ma trận ngang.** Khi $m<n$, $U$ cạn sau $m$ bước trong khi $V$ chưa cạn. Nếu dừng ở trần $j=m$ với $B_m$ vuông thì mất số hạng $\beta_me_m$ và các $\sigma$ cuối sai (ví dụ ma trận 6 × 40 với *k* = 6). Mã vì vậy chạy GKL trên $A^T$ (ma trận cao) rồi đổi vai $U$ và $V$. Khi đạt số bước tối đa mà phần dư chưa xuống dưới tol, hàm vẫn trả kết quả nhưng phát cảnh báo.

**Hết không gian Krylov.** Nếu $\beta_j\approx0$ thì $A^TU_j=V_jB_j^T$ đúng, nên $\operatorname{span}(V_j)$ bất biến dưới $A^TA$ và các $\theta_i$ là giá trị kỳ dị đúng. Thuật toán dừng (ví dụ: ma trận 40 × 6 đủ hạng cột dừng sau đúng 6 bước). Nếu $\alpha_{j+1}\approx0$ (hay gặp khi $A$ có hạng thấp: $U$ không thể có nhiều hướng hơn hạng) thì $AV_{j+1}=U_j\,[B_j\,|\,\beta_je_j]$ đúng, và mã lấy SVD của ma trận $j\times(j+1)$ đó. Ngưỡng "≈ 0" là $10^{-12}$ nhân với ước lượng $\|A\|$ (giá trị lớn nhất của các $\alpha$, $\beta$ đã gặp). Coi một số nhỏ như vậy bằng 0 tương đương làm nhiễu $A$ một lượng cùng cỡ, tức một sai số lùi rất nhỏ.

## Vì sao mất trực giao sinh ra giá trị kỳ dị "ma"

Truy hồi ở trên chỉ trừ hai vector gần nhất ($u_{j-1}$ và $v_j$). Trực giao với các vector cũ hơn chỉ được bảo đảm trong số học chính xác. Paige [P1] phân tích Lanczos đối xứng trong số học dấu phẩy động, và GKL chính là Lanczos trên ma trận Golub–Kahan nói ở trên. Kết quả của ông là: thành phần của vector mới dọc theo một vector Ritz $\tilde v_i$ có độ lớn cỡ

$$|\tilde v_i^Tv_{j+1}|\;\approx\;\frac{O(\varepsilon_{\text{máy}}\|A\|)}{\beta_j\,|e_j^Tx_i|}.$$

Như vậy mất trực giao **không** tích luỹ đều. Nó bùng lên đúng lúc một giá trị Ritz hội tụ (phần dư ở mẫu số tiến về 0). Khi đó $v_{j+1}$ chứa lại hướng $\tilde v_i$ đã tìm thấy, thuật toán "tìm lại" hướng đó, và $\theta_i$ xuất hiện thêm một lần nữa trong phổ của $B_j$. Đó là giá trị kỳ dị "ma": bản sao của một giá trị đúng, không phải giá trị mới. Các bản sao đẩy những $\sigma$ thật nhỏ hơn ra khỏi danh sách *k* giá trị đầu, nên giá trị thứ $i$ trả về không còn là $\sigma_i$.

Phép đo từng bước trên ma trận tập chính (không tái trực giao, seed 0, `results/svd/s2.json`, mục `tung_buoc`; Hình `results/svd/s2_sigma_ma.png`) cho thấy đúng thứ tự nhân quả đó:

- $\theta_1$ hội tụ rất nhanh, vì $\sigma_1/\sigma_2=1{,}63$: sai số tương đối dưới $10^{-8}$ từ bước 7 và chạm độ chính xác máy ở bước 10.
- Ngay sau đó $\max|U_j^TU_j-I|$ tăng theo cấp số nhân, từ $2{,}2\times10^{-16}$ (bước 2) lên $4{,}3\times10^{-9}$ (bước 10), $7{,}0\times10^{-3}$ (bước 15) và 0,83 (bước 18). Ở 400 bước nó bằng 0,93.
- Bản sao đầu tiên của $\theta_1$ xuất hiện ở bước 21.

**Tái trực giao toàn phần hai lần.** Sau khi tính $u$ (và $w$), mã trừ hình chiếu lên **mọi** vector cũ: $u\leftarrow u-U_j(U_j^Tu)$. Đây là Gram–Schmidt cổ điển (CGS), một phép nhân ma trận–vector, nhanh hơn trừ từng vector một. CGS một lần không đủ khi $u$ gần nằm trong không gian cũ, vì phép trừ triệt tiêu và phần còn lại mang sai số tương đối lớn. Làm lại lần thứ hai đưa mất trực giao về cỡ $\varepsilon_{\text{máy}}$, và phân tích sai số làm tròn của CGS lặp cho thấy hai lần là đủ ("twice is enough") khi ma trận cột không quá suy biến [P2]. Chi phí mỗi bước là $O((m+n)j)$, nên tổng chi phí là $O(j\,\mathrm{nnz}+(m+n)j^2)$ như bảng 4.4 của đề cương. Khi cờ `tai_truc_giao=False`, hàm vẫn chạy và trả kết quả của truy hồi ba số hạng, không tự bật lại tái trực giao, để có thể quan sát hiện tượng ở trên.

## Giao diện hàm nhân ma trận

`golub_kahan_lanczos` không đòi ma trận. Nó nhận một **toán tử** `ToanTu(shape, matvec, rmatvec, dtype)`, trong đó `matvec(x)` $=Ax$ và `rmatvec(y)` $=A^Ty$, và mỗi bước gọi đúng một lần mỗi hàm. Hàm `toan_tu(A)` bọc sẵn ma trận thưa (lưu $A$ và $A^T$ dạng CSR), ma trận đặc và `scipy.sparse.linalg.LinearOperator`. Giao diện này dùng cho phân tích tương ứng (đề cương mục 4.11, ngày 14). Ở đó ma trận $D_r^{-1/2}(P-rc^T)D_c^{-1/2}$ là ma trận đặc nếu dựng ra, nhưng nhân với vector chỉ cần một phép nhân thưa trừ đi một số hạng hạng 1. Kiểm tra `test_s2_toan_tu_va_ma_tran_cung_ket_qua` cho thấy ma trận thưa, ma trận đặc, `LinearOperator` và hai hàm tự viết cho cùng số bước, cùng số phép nhân ($2j$) và cùng $\sigma$ (lệch dưới $10^{-12}$). Riêng hai hàm tự viết trên cùng mảng đặc cho kết quả giống hệt từng bit.

## Kiểm tra tính đúng đắn

Có 22 kiểm tra mới trong `tests/test_svd.py` (kể cả các trường hợp tham số hoá). Toàn bộ bộ kiểm tra của dự án: 296 kiểm tra đều qua.

| Kiểm tra | Kết quả |
|---|---|
| Deerwester 12 × 9, *k* = 2 (🔢 $\sigma_1=3{,}34$; $\sigma_2=2{,}54$) | 3,34; 2,54; dừng vì $\beta_9=0$; sai số $\sigma<10^{-13}$ |
| Ví dụ tính tay 3 × 3, $v_1=e_1$ | $\alpha=(\sqrt2,\sqrt2)$, $\beta=(1,0)$, $\theta=(2,1)$; $U_2$, $V_2$ đúng như tính tay |
| Gauss 200 × 100 (như ngày 6), *k* = 5 và 10, tol $10^{-12}$ | sai số $\sigma$ so với LAPACK $<10^{-12}$; góc không gian con $<10^{-8}$ |
| Phổ $0{,}95^i$, 300 × 200, *k* = 10, tol $10^{-10}$ | dừng theo phần dư trước khi hết không gian Krylov, sai số $\sigma<10^{-12}$ |
| Ước lượng $\beta_j\lvert e_j^Tx_i\rvert$ so với phần dư thật (Gauss, 30 bước) | khớp, sai lệch tương đối $\le1{,}2\times10^{-9}$ (ngưỡng kiểm tra $10^{-8}$) |
| Toán tử hàm so với ma trận | cùng kết quả (xem mục trên) |
| $\beta\approx0$ (40 × 6) và $\alpha\approx0$ (hạng 5) | dừng đúng bước 6 và bước 5, $\sigma$ chính xác; xin *k* = 7 > hạng thì chỉ trả 5 bộ ba |
| Tắt tái trực giao, 600 × 300 có ba $\sigma$ trội, 120 bước | có σ "ma" ($\sigma_1=100$ lặp lại ở vị trí 2); có tái trực giao thì không có bản sao nào |
| Ma trận ngang 6 × 40 (*k* = 6) và 8 × 50 (*k* = 8), cao 40 × 6 (*k* = 6) | sai số $\sigma$ so với LAPACK $<10^{-12}$; ma trận ngang chạy trên $A^T$ rồi đổi $U\leftrightarrow V$ |
| tol > 0 mà chạm trần số bước | vẫn trả kết quả, kèm `RuntimeWarning`; tol = 0 (số bước cố định) không cảnh báo |
| $\sigma$ bội (3 × 3, *k* = 3) | S2 trả 2 giá trị, S1 trả 3 (xem trên) |
| Seed, float32, tham số sai | cùng seed giống hệt từng bit; float32 cho cơ sở float32 |

## Kết quả trên ma trận chính thức

Ma trận: tf×idf của tập chính, tiêu đề kèm tóm tắt, chỉ gồm kho, 11.155 × 5.496 (như các chương trước). Tham chiếu là phổ S0 của chương trước (không chạy lại). Máy: Intel Core i5-10300H (4 nhân, 8 luồng), Docker, OpenBLAS 8 luồng. Lúc bắt đầu đo không có container nào khác đang chạy. Thời gian là trung vị của 3 lần chạy seed 0, kèm khoảng của mọi lần chạy (seed 0–4).

**Bảng 8.1.** S2 có tái trực giao (tol $10^{-8}$) so với S1 (chương trước) và S0

| | Bước / vòng | Phép nhân với vector | Thời gian | Sai số $\sigma$ | Phần dư | Mất trực giao | Độ vượt tối ưu |
|---|---:|---:|---|---:|---:|---:|---:|
| S2, *k* = 100 | 380 (370–390) | 760 | 5,1 s (4,0–5,4) | $2{,}0\times10^{-15}$ | $1{,}2\times10^{-9}$ | $2{,}4\times10^{-15}$ | ≈ 0 |
| S1, *k* = 100, ε = $10^{-6}$ | 68 | 138 × 120 = 16.560 | 18,5 s (12,4–19,4) | $6{,}5\times10^{-6}$ | $2{,}2\times10^{-4}$ | $3{,}1\times10^{-15}$ | $1{,}3\times10^{-8}$ |
| S2, *k* = 300 | 930 (920–930) | 1.860 | 36,0 s (34,1–43,1) | $1{,}8\times10^{-15}$ | $3{,}1\times10^{-9}$ | $4{,}6\times10^{-15}$ | ≈ 0 |
| S1, *k* = 300, ε = $10^{-6}$ | 126 | 254 × 320 = 81.280 | 122,0 s (110,2–124,3) | $1{,}6\times10^{-5}$ | $1{,}9\times10^{-4}$ | $3{,}3\times10^{-15}$ | $3{,}2\times10^{-8}$ |
| S0 (toàn phổ) | – | – | 152,8 s | 0 | $8{,}5\times10^{-15}$ | $\le4\times10^{-15}$ | 0 |

Sai số $\sigma$ của S2 qua 5 seed nằm trong $1{,}7$–$2{,}5\times10^{-15}$ (*k* = 100) và $1{,}7$–$5{,}3\times10^{-15}$ (*k* = 300). Phần dư nằm trong $2{,}0\times10^{-10}$–$4{,}3\times10^{-9}$ và $1{,}4$–$9{,}6\times10^{-9}$. Độ vượt tối ưu đo được là $-9{,}7\times10^{-17}$ và $-2{,}9\times10^{-16}$, tức bằng 0 trong phạm vi làm tròn của chỉ số này.

Nhận xét:

- **S2 chính xác tới độ chính xác máy với số phép nhân ít hơn hàng chục lần.** Ở *k* = 300, S2 dùng 1.860 phép nhân với vector, còn S1 dùng 81.280. Sai số $\sigma$ của S2 là $1{,}8\times10^{-15}$, của S1 là $1{,}6\times10^{-5}$. Về thời gian, trung vị của S2 là 36 s so với 122 s của S1 và 153 s của S0. Các con số này đo trên một laptop và dao động giữa các lần chạy (với *k* = 300: 34–43 s), nên chỉ nên đọc là "nhanh hơn S1 khoảng 3 lần, nhanh hơn S0 khoảng 4 lần", không phải tỉ số chính xác.
- **Phần dư lớn hơn sai số $\sigma$ khoảng sáu bậc** ($1{,}2\times10^{-9}$ so với $2\times10^{-15}$ ở *k* = 100). Điều này phù hợp với lý thuyết: sai số giá trị Ritz bị chặn bởi bình phương phần dư chia cho khoảng cách đến giá trị kỳ dị gần nhất, còn vector chỉ đúng tới bậc nhất. Ước lượng $\beta_j|e_j^Tx_i|$ khớp với phần dư thật đo bằng `do_chat_luong` tới 6–7 chữ số ($1{,}1567729\times10^{-9}$ so với $1{,}1567733\times10^{-9}$).
- **Phần dư không giảm đều.** Với *k* = 300, ước lượng phần dư lớn nhất (tương đối theo $\theta_1$) giảm rất chậm và dao động: $1{,}2\times10^{-2}$ ở bước 300, $5{,}0\times10^{-3}$ ở bước 800, $2{,}8\times10^{-3}$ ở bước 830, $2{,}2\times10^{-3}$ ở bước 850, $9{,}4\times10^{-4}$ ở bước 860 rồi lại $2{,}6\times10^{-3}$ ở bước 870. Sau đó nó rơi nhanh: $4{,}2\times10^{-4}$ (890), $3{,}0\times10^{-5}$ (900), $6{,}0\times10^{-8}$ (920) và $3{,}1\times10^{-9}$ ở bước 930. Bộ ba có phần dư lớn nhất không cố định ở $i=k$. Qua 64 lần kiểm tra, chỉ số của nó nằm trong khoảng 161–300 và chỉ 2 lần bằng 300; ở 12 lần kiểm tra cuối, nó nằm trong khoảng 290–300 (`lich_su_chi_so_max` trong `s2.json`). Như vậy phần dư lớn nhất thuộc về các giá trị Ritz cuối danh sách, nơi phổ dày ($\sigma_{300}=1{,}800$, $\sigma_{301}=1{,}798$). Giả thuyết là các giá trị này chỉ tách được khi không gian Krylov đủ lớn; chưa kiểm chứng riêng. Hệ quả thực tế là không thể dự đoán số bước cần thiết từ những bước đầu.
- **Tái trực giao chiếm phần lớn thời gian.** 400 bước không tái trực giao mất 1,1 s (3 lần: 1,5; 1,1; 1,1 s), có tái trực giao mất 6,0 s (5,5; 6,0; 7,3 s). Phần trội là $O((m+n)j^2)$ của phép trừ hình chiếu, còn phép nhân thưa chỉ tốn $O(j\,\mathrm{nnz})$.

## Giá trị kỳ dị "ma" khi tắt tái trực giao (🔢 90/100 ở 400 bước)

**Định nghĩa đo.** Số 🔢 lấy từ bản thăm dò (`20_do_huong_toi_uu.py`, đề cương mục 4.12 và 5.6j): chạy 400 bước không tái trực giao, lấy 100 giá trị kỳ dị lớn nhất $\theta_1\ge\dots\ge\theta_{100}$ của $B_{400}$, rồi đếm số cặp kề nhau có $|\theta_{i+1}-\theta_i|<10^{-8}\theta_1$. Một giá trị đúng xuất hiện $c$ lần sẽ góp $c-1$ vào số đếm. Hàm `phan_tich_sigma_ma` tính đúng đại lượng này (`cap_trung_ke_nhau`). Khi có phổ đúng, hàm tính thêm: số vị trí $i$ có $\theta_i\ne\sigma_i$ (lệch quá $10^{-8}\sigma_1$), số bản sao, số $\theta$ không khớp $\sigma$ thật nào, và số $\sigma$ thật khác nhau có mặt trong 100 giá trị đầu. Với tập chính, phổ đúng là S0; với ma trận thăm dò, không có S0 (ma trận đặc 49 GB), nên "phổ đúng" ở đây là S2 có tái trực giao, seed 0, tol $10^{-10}$, dừng sau 350 bước với phần dư $1{,}1\times10^{-12}$; tỉ số $\sigma_{100}/\sigma_1=0{,}390$ của nó khớp số thăm dò bằng ARPACK. Trong cả hai phổ này, không có hai giá trị nào trong 100 giá trị đầu gần nhau hơn ngưỡng. Vì vậy mọi cặp trùng đếm được đều là bản sao.

**Bảng 8.2.** σ "ma" trong 100 giá trị đầu của $B_{400}$

| Ma trận | Không tái trực giao | Có tái trực giao |
|---|---|---|
| Tập chính (chính thức), 11.155 × 5.496, seed 0 | **90** cặp trùng; 99/100 vị trí sai; 90 bản sao, 3 chưa hội tụ; chỉ 7 σ thật khác nhau | 0 cặp trùng; 100/100 đúng |
| Tập chính, seed 1–4 | 91; 92; 91; 93 | – |
| 103 GB gộp, tiêu đề (thăm dò), 157.173 × 39.339, seed 0 | 91 trong lần đo chính; 87–91 qua 6 lần chạy đối chiếu | 0 cặp trùng; 100/100 khớp tham chiếu S2 (tol $10^{-10}$), không phải S0 |

Số đo khớp với 🔢 90/100. Trên ma trận chính thức, seed 0 cho đúng 90, và các lần chạy lặp lại cho cùng kết quả từng bit. Năm seed cho 90–93. Ma trận thăm dò được dựng lại bằng chính mã thăm dò từ Parquet. Script đối chiếu `results/svd/_doi_chieu_tham_do_ma.py` được chạy 6 lần, mỗi lần trong một tiến trình mới, và ghi từng lần vào `results/svd/doi_chieu_tham_do_ma.json`. Trong cả 6 lần, hàm `gkl` của bản thăm dò và hàm `golub_kahan_lanczos` sinh ra **cùng từng bit** các $\alpha$, $\beta$ trên cùng ma trận và cùng $v_1$, nên hai mã cho cùng số đếm. Nhưng số đếm thay đổi giữa các lần: 91, 90, 90, 91, 88, 87. Nguyên nhân là mã thăm dò dựng ma trận với thứ tự hàng và cột không cố định: 6 lần chạy cho 6 mã băm SHA-256 khác nhau của CSR, trong khi kích thước, số phần tử khác 0 và $\|W\|_F^2$ như nhau (232.005.846, chỉ lệch ở chữ số cuối do thứ tự cộng). Khi không tái trực giao, chênh lệch làm tròn do thứ tự cộng khác nhau bị khuếch đại sau vài trăm bước: $\alpha_{400}$ trong 6 lần đó trải từ 285 đến 632. Ma trận chính thức được dựng tất định, nên cho 90 ở mọi lần chạy. Vì vậy số 90 nên hiểu là "khoảng 90", không phải một hằng số. Kết luận thì không đổi: hơn 90% trong 100 giá trị đầu là bản sao, và chỉ 7–8 giá trị kỳ dị thật có mặt.

Theo số bước (Hình `results/svd/s2_sigma_ma.png`, bên trái), số cặp trùng trên tập chính tăng gần như tuyến tính: 1 cặp ở bước 25, 20 ở bước 100, 57 ở bước 200, 85 ở bước 300 và 90 ở bước 400. Số $\sigma$ thật có mặt trong 100 giá trị đầu đạt nhiều nhất 32 ở bước 200, rồi **giảm** còn 7 ở bước 400. Như vậy chạy thêm bước mà không tái trực giao còn làm kết quả kém đi, vì các bản sao lấn chỗ của các $\sigma$ thật. Có tái trực giao thì không có bản sao ở bất kỳ mốc nào, và cả 100 giá trị đều đúng từ bước 375.

## Đánh giá S2 làm tham chiếu cho tập mở rộng

Ma trận tập mở rộng kèm tóm tắt (kho, 20.553 × 11.677) chiếm 1,9 GB khi đặc, nên S0 không chạy được trong giới hạn 6 GB của container (chương trước). Phép đo dưới đây chỉ nhằm đánh giá S2 có thể thay S0 làm tham chiếu cho tập này hay không. Việc chọn tham chiếu chưa được chốt.

**Bảng 8.3.** S2 có tái trực giao trên tập mở rộng (không có S0)

| | *k* = 100 | *k* = 300 |
|---|---|---|
| Số bước (tol $10^{-8}$; seed 1; tol $10^{-10}$) | 370; 370; 380 | 980; 970; 990 |
| Thời gian (3 lần; trung vị) | 10,6; 10,6; 10,0 s → 10,6 s | 64,3; 68,4; 64,3 s → 64,3 s |
| Phần dư (tương đối theo $\theta_1$) | $7{,}9\times10^{-10}$ | $2{,}6\times10^{-10}$ |
| Mất trực giao | $2{,}6\times10^{-15}$ | $3{,}0\times10^{-15}$ |
| $\sigma$ lệch giữa seed 0 và seed 1 | $2{,}7\times10^{-15}$ | $1{,}9\times10^{-15}$ |
| $\sigma$ lệch giữa tol $10^{-8}$ và $10^{-10}$ | $2{,}1\times10^{-15}$ | $1{,}4\times10^{-15}$ |
| Bộ nhớ đỉnh trong một lần gọi (tracemalloc) | 281 MB | 595 MB |
| $\sigma_1$; $\sigma_k$; năng lượng giữ lại | 12,03; 2,745; 11,0% | 12,03; 2,276; 21,5% |

Hai lần chạy độc lập (khác vector khởi đầu) và hai ngưỡng dừng cho cùng $\sigma$ tới $3\times10^{-15}$. Phần dư của mọi lần chạy (seed 0, seed 1, tol $10^{-10}$) không quá $5{,}1\times10^{-9}\theta_1$, nên mỗi $\theta_i$ cách một giá trị kỳ dị thật không quá lượng đó. Trên tập chính, cùng cấu hình này khớp S0 ở mọi vị trí $i\le300$ qua cả 5 seed, sai số $\sigma$ không quá $5{,}3\times10^{-15}$ và phần dư không quá $9{,}6\times10^{-9}$. Bộ nhớ chủ yếu dùng cho $U$ và $V$ cấp phát trước theo số bước tối đa (492 MB khi trần là 2.000 bước, trong khi phần thực dùng ở 980 bước chỉ 241 MB), nên còn xa giới hạn 6 GB. Vì vậy S2 có tái trực giao đủ điều kiện làm tham chiếu cho tập mở rộng, kèm hai điều kiện kiểm chứng: phần dư nhỏ hơn $10^{-8}$ và hai seed cho cùng phổ. Cũng cần ghi rõ một hạn chế: phần dư nhỏ chỉ bảo đảm mỗi $\theta_i$ gần **một** giá trị kỳ dị thật. Nó không bảo đảm Lanczos không bỏ sót một giá trị kỳ dị (chẳng hạn giá trị bội, như ví dụ 3 × 3). Phép so khớp hai seed nhằm phát hiện trường hợp hội tụ nhầm khi $v_1$ tình cờ gần như thiếu thành phần theo một hướng kỳ dị: khi đó hướng ấy xuất hiện rất muộn, và một seed khác sẽ cho phổ khác. Phép so khớp này không phát hiện được $\sigma$ bội, vì với mọi $v_1$, Lanczos một vector chỉ thấy mỗi giá trị bội một lần. Trên tập chính, 100 $\sigma$ đầu của S0 không có hai giá trị nào trùng nhau tới ngưỡng $10^{-8}\sigma_1$ (bảng 8.2), nên rủi ro này nhỏ, nhưng không loại trừ được hoàn toàn khi thiếu S0.

## Tài liệu bổ sung

Hai nguồn sau được trích trong chương này nhưng chưa có trong danh mục tài liệu của đề cương:

- [P1] Paige, C. C. (1971). *The computation of eigenvalues and eigenvectors of very large sparse matrices* (Luận án tiến sĩ). University of London.
- [P2] Giraud, L., Langou, J., Rozložník, M., & van den Eshof, J. (2005). Rounding error analysis of the classical Gram–Schmidt orthogonalization process. *Numerische Mathematik*, 101, 87–100.
