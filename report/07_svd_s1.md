# SVD rút gọn, ma trận xấp xỉ tối ưu và thuật toán lặp không gian con (S1)

## SVD và ma trận xấp xỉ tối ưu

Mọi ma trận thực $A$ cỡ $m\times n$ (ở đây $m$ từ, $n$ tài liệu) có phân tích giá trị kỳ dị

$$A=U\Sigma V^T=\sum_{i=1}^{r}\sigma_i\,u_iv_i^T,\qquad \sigma_1\ge\sigma_2\ge\dots\ge\sigma_r>0,$$

trong đó $U=[u_1,\dots,u_r]$ và $V=[v_1,\dots,v_r]$ có các cột trực chuẩn và $r$ là hạng của $A$. Mỗi bộ ba thoả $Av_i=\sigma_iu_i$ và $A^Tu_i=\sigma_iv_i$, nên $u_i$ là vector riêng của $AA^T$ và $v_i$ là vector riêng của $A^TA$, cùng với trị riêng $\sigma_i^2$. Chuẩn Frobenius bất biến qua phép nhân với ma trận trực giao, nên $\|A\|_F^2=\sum_i\sigma_i^2$. Với ma trận tf×idf đã chuẩn hoá cột, $\|A\|_F^2=n$ (chương tf×idf), tức tổng bình phương mọi giá trị kỳ dị bằng số tài liệu.

LSA giữ $k$ số hạng đầu: $A_k=U_k\Sigma_kV_k^T$. **Định lý Eckart–Young** [7] (đề cương mục 4.3) khẳng định $A_k$ là ma trận gần $A$ nhất trong mọi ma trận có hạng không quá $k$:

$$\min_{\operatorname{rank}(B)\le k}\|A-B\|_F=\|A-A_k\|_F=\sqrt{\sum_{i>k}\sigma_i^2}.$$

Lý do có thể tóm tắt như sau. Đẳng thức thứ hai suy ra trực tiếp từ $A-A_k=\sum_{i>k}\sigma_iu_iv_i^T$ và tính bất biến của chuẩn Frobenius. Để thấy không ma trận hạng $k$ nào tốt hơn, xét $B$ bất kỳ có hạng $\le k$. Bất đẳng thức Weyl cho giá trị kỳ dị của tổng, $\sigma_{i+j-1}(X+Y)\le\sigma_i(X)+\sigma_j(Y)$, áp dụng với $X=A-B$, $Y=B$ và $j=k+1$ (khi đó $\sigma_{k+1}(B)=0$), cho $\sigma_{i+k}(A)\le\sigma_i(A-B)$ với mọi $i$. Bình phương rồi cộng theo $i$:

$$\|A-B\|_F^2=\sum_i\sigma_i(A-B)^2\ \ge\ \sum_i\sigma_{i+k}(A)^2=\sum_{i>k}\sigma_i^2 .$$

Như vậy SVD rút gọn không chỉ là một cách nén, mà là **lời giải chính xác** của bài toán xấp xỉ hạng thấp theo chuẩn Frobenius. Hệ quả cho cài đặt là sai số tối ưu chỉ phụ thuộc phổ: $\|A-A_k\|_F^2=\|A\|_F^2-\sum_{i\le k}\sigma_i^2$, nên chỉ cần $k$ giá trị kỳ dị đầu và $\|A\|_F$ là biết được "đáy" mà mọi thuật toán xấp xỉ có thể đạt tới, không phải dựng $A_k$ đặc. Cần nhớ rằng đây là **tối ưu xấp xỉ**, khác với **tối ưu truy hồi** (giá trị $k$ cho tìm kiếm tốt nhất), và hai loại tối ưu này không nhất thiết trùng nhau (đề cương mục 4.3).

## Nghiệm tham chiếu S0

S0 là SVD đặc của LAPACK, driver `gesdd` (chia để trị), gọi qua `scipy.linalg.svd(..., full_matrices=False)` trong `src/svd.py` (hàm `s0_tham_chieu`). Ma trận thưa được đổi sang đặc float64 trước. Ma trận chính thức của tập chính, chế độ tiêu đề kèm tóm tắt, chỉ gồm kho, cỡ 11.155 × 5.496, chiếm 0,49 GB khi đặc, nên vừa bộ nhớ của container (giới hạn 6 GB). Vì vậy S0 tính **toàn bộ phổ** và độc lập với mọi thuật toán lặp. Không dùng `scipy.sparse.linalg.svds` làm tham chiếu, vì đó là thuật toán S4 cần được so sánh. Ma trận của tập mở rộng kèm tóm tắt (20.553 × 11.677) khi đặc chiếm 1,9 GB, và `gesdd` cần thêm vài lần dung lượng đó cho $U$, $V$ và vùng làm việc, nên chưa đo S0 trên tập này.

**Bảng 7.1.** Phổ của ma trận tf×idf tập chính (kho, tiêu đề kèm tóm tắt), theo S0

| Đại lượng | Giá trị |
|---|---:|
| Kích thước, số phần tử khác 0 | 11.155 × 5.496; 259.640 (mật độ 0,42%) |
| $\|A\|_F^2$ | 5.496 |
| $\sigma_1$; $\sigma_2$ | 8,952; 5,496 |
| $\sigma_{100}$; $\sigma_{300}$ | 2,189; 1,800 |
| $\sigma$ nhỏ nhất; hạng số | 0,144; 5.496 (đủ hạng) |
| *k* = 100: năng lượng giữ lại; $\|A-A_k\|_F/\|A\|_F$ | 14,3%; 0,926 |
| *k* = 300: năng lượng giữ lại; $\|A-A_k\|_F/\|A\|_F$ | 28,4%; 0,846 |
| Thời gian S0 (3 lần; trung vị) | 149,0; 152,8; 161,3 s; **152,8 s** |

Phổ giảm chậm: $\sigma_{300}$ vẫn bằng khoảng 20% của $\sigma_1$, và 300 chiều chỉ giữ 28% năng lượng. Điều này quyết định tốc độ của S1 ở phần sau. Kiểm tra chính S0 bằng các chỉ số dưới đây cho phần dư $8{,}5\times10^{-15}$ và mất trực giao $\le4{,}0\times10^{-15}$, đúng cỡ độ chính xác máy.

## Thuật toán S1: lặp không gian con với QR

S1 là dạng khối của phương pháp luỹ thừa. Nếu nhân lặp một vector ngẫu nhiên với $AA^T$, thành phần theo $u_1$ tăng nhanh nhất, nên vector tiến về $u_1$. Để tìm $k$ hướng cùng lúc, S1 nhân một **khối** $l=k+p$ vector ($p=20$ cột dư, đề cương mục 4.4), và sau mỗi phép nhân trực chuẩn hoá khối bằng QR. Nếu bỏ QR, mọi cột đều tiến về $u_1$ và thông tin về các hướng sau bị làm tròn xoá mất. QR giữ một cơ sở trực chuẩn của cả **không gian con**, nên các cột hội tụ về $u_1,\dots,u_l$ thay vì cùng về $u_1$.

Cài đặt trong `src/svd.py`, hàm `lap_khong_gian_con`:

1. **Khởi tạo.** $\Omega\in\mathbb R^{n\times l}$ có phần tử chuẩn tắc độc lập, sinh bằng `numpy.random.default_rng(seed)`; $Q=\operatorname{qr}(A\Omega)$. Nếu $k+p>\min(m,n)$ thì $l$ được cắt về $\min(m,n)$.
2. **Mỗi vòng** $t=1,2,\dots$: $Z=\operatorname{qr}(A^TQ)$ (cơ sở trực chuẩn cho không gian hàng), rồi $QR=\operatorname{qr}(AZ)$ (cơ sở cho không gian cột). Hai nửa vòng cộng lại là một lần nhân với $AA^T$, kèm hai lần trực chuẩn hoá.
3. **Ước lượng và dừng.** Vì $Q$ trực chuẩn, $R=Q^TAZ$ có cùng giá trị kỳ dị với $AZ$; $k$ giá trị kỳ dị đầu của ma trận nhỏ $R$ ($l\times l$) là ước lượng của $\sigma_1,\dots,\sigma_k$. Dừng khi $\max_{i\le k}|\sigma_i^{(t)}-\sigma_i^{(t-1)}|/\sigma_i^{(t)}<\varepsilon$ hoặc khi đạt số vòng tối đa.
4. **Rayleigh–Ritz.** Chiếu $A$ lên không gian con tìm được: $B=Q^TA$, tính bằng $(A^TQ)^T$, cỡ $l\times n$. SVD đặc của ma trận nhỏ này cho $B=\hat U\tilde\Sigma\tilde V^T$, và $\tilde U=Q\hat U$. Trả về $k$ bộ ba đầu. Bước này cho $\tilde A=QQ^TA$ thu về hạng $k$ tốt nhất trong không gian con, và trả cả $\tilde V$ mà không cần thêm vòng nào.

Hàm nhận $A$ thưa (`scipy.sparse`) hoặc đặc. Với ma trận thưa, $A^T$ được lưu sẵn dạng CSR một lần, vì nhân CSR với khối vector nhanh hơn nhân dạng CSC (đề cương mục 5.6d). QR là Householder (`scipy.linalg.qr`, dạng rút gọn), nên mỗi cơ sở trực chuẩn đến cỡ độ chính xác máy. Chi phí mỗi vòng là $O(\mathrm{nnz}\cdot l)$ cho hai phép nhân ma trận thưa và $O((m+n)l^2)$ cho hai phép QR. Hàm trả về $\tilde U,\tilde\sigma,\tilde V^T$, số vòng, cờ hội tụ, số lần nhân $A$ hoặc $A^T$ với một khối ($2t+2$), và lịch sử của ước lượng $\sigma$ cùng đại lượng dừng ở mỗi vòng.

**Tốc độ hội tụ.** Mỗi vòng nhân với $AA^T$ nên góc giữa hướng thứ $i$ tìm được và $u_i$ giảm theo tỉ số $(\sigma_{l+1}/\sigma_i)^2$ mỗi vòng (đề cương mục 4.4). Sai số của giá trị kỳ dị là đại lượng bậc hai theo góc, nên giảm theo $\rho_i=(\sigma_{l+1}/\sigma_i)^4$. Hướng chậm nhất là $i=k$. $p$ cột dư thay $\sigma_{k+1}$ bằng $\sigma_{l+1}$ nhỏ hơn và làm $\rho$ nhỏ đi. Hệ quả trực tiếp: với phổ giảm chậm như Bảng 7.1, $\rho$ gần 1 và S1 cần nhiều vòng.

## Các chỉ số chất lượng

Hàm `do_chat_luong` trong `src/svd.py` tính bốn chỉ số của đề cương mục 5.2 cho mọi thuật toán, để dùng lại ở S2, S3, S6:

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| Sai số giá trị kỳ dị | $\max_{i\le k}\lvert\tilde\sigma_i-\sigma_i\rvert/\sigma_i$ | Lệch so với S0; cũng lưu từng $i$ |
| Phần dư | $\max_i(\lVert A\tilde v_i-\tilde\sigma_i\tilde u_i\rVert+\lVert A^T\tilde u_i-\tilde\sigma_i\tilde v_i\rVert)/\sigma_1$ | Kiểm tra định nghĩa của SVD, không cần nghiệm tham chiếu |
| Mất trực giao | $\max(\lVert\tilde U^T\tilde U-I\rVert_{\max},\lVert\tilde V^T\tilde V-I\rVert_{\max})$ | Ổn định số |
| Độ vượt tối ưu | $\lVert A-\tilde A_k\rVert_F/\lVert A-A_k\rVert_F-1$ | Cách ma trận tối ưu bao xa |

Mẫu số của độ vượt tối ưu là chặn Eckart–Young, lấy từ $\|A\|_F^2-\sum_{i\le k}\sigma_i^2$ với $\sigma_i$ của S0. Tử số được tính mà không dựng $\tilde A_k$ đặc (11.155 × 5.496), và không giả định $\tilde U,\tilde V$ trực chuẩn, để chỉ số vẫn đúng với thuật toán bị mất trực giao như GKL không tái trực giao ở ngày sau:

$$\|A-\tilde A_k\|_F^2=\|A\|_F^2-2\sum_i\tilde\sigma_i\,\tilde u_i^TA\tilde v_i+\big\langle\tilde\Sigma\tilde U^T\tilde U\tilde\Sigma,\ \tilde V^T\tilde V\big\rangle_F .$$

Chi phí chỉ là một tích $A\tilde V$ và hai ma trận Gram $k\times k$. Hiệu số được viết lại dưới dạng $(e^2-o^2)/(o(e+o))$, với $e$ là tử số và $o$ là mẫu số. Dạng này chỉ tránh phép trừ sau khi lấy căn ($e/o-1$); nó không tránh được triệt tiêu trong $e^2-o^2$, vì cả hai đều bằng $\|A\|_F^2$ trừ đi một lượng cỡ năng lượng giữ lại $E\|A\|_F^2$. Sai số làm tròn của chỉ số vì vậy cỡ $\varepsilon_{\text{máy}}/(2(1-E))$. Với ma trận văn bản ở đây $E$ chỉ 14–28%, nên với nghiệm đúng chỉ số ra cỡ $\pm10^{-16}$ (có thể âm); khi $E$ tiến tới 1 sai số này lớn dần. Khi $\|A-A_k\|_F^2\le10\,k\,\varepsilon_{\text{máy}}\|A\|_F^2$, tức $A$ có hạng không quá $k$ trong phạm vi làm tròn, chặn Eckart–Young bằng 0 và chỉ số không xác định; hàm trả `nan` (kiểm tra: Deerwester với $k=9$ bằng hạng).

Các chỉ số đo các khía cạnh khác nhau. Phần dư là đại lượng **bậc nhất** theo sai số của vector kỳ dị, còn sai số giá trị kỳ dị là đại lượng **bậc hai** theo sai số đó. Vì vậy phần dư thường lớn hơn sai số $\sigma$ nhiều: ở phần kết quả, với *k* = 100, ε = 10⁻⁴ sai số $\sigma$ là $7{,}0\times10^{-4}$ còn phần dư $2{,}1\times10^{-3}$; với ε = 10⁻⁶ là $6{,}5\times10^{-6}$ và $2{,}2\times10^{-4}$. Độ vượt tối ưu thì xấp xỉ $\sum_{i\le k}\sigma_i^2\delta_i/\|A-A_k\|_F^2$, với $\delta_i$ là sai số tương đối của $\tilde\sigma_i$ (với Rayleigh–Ritz, $\|A-\tilde A_k\|_F^2=\|A\|_F^2-\sum_i\tilde\sigma_i^2$), tức bậc nhất theo sai số $\sigma$.

## Kiểm tra tính đúng đắn

Các kiểm tra trong `tests/test_svd.py` đều qua (toàn bộ bộ kiểm tra: 272 kiểm tra qua):

- **9 tiêu đề của Deerwester** (ma trận đếm 12 × 9 ở đề cương mục 2.4; "system" xuất hiện 2 lần trong c4). Với $k=2$, $p=4$ ($l=6$), S1 hội tụ ở ngưỡng $10^{-12}$ sau 7 vòng, cho $\sigma_1=3{,}3409$, $\sigma_2=2{,}5417$, khớp 🔢 3,34 và 2,54. Với $p=20$, $l$ bị cắt về 9 và kết quả trùng. Chiếu truy vấn "human computer interaction" vào không gian 2 chiều cho cosine của c3 và c5 là 1,00 và 0,91, như bảng ở mục 2.4, dù hai tài liệu này không chứa từ nào của truy vấn. S0 trên cùng ma trận dựng lại $A$ với sai số dưới $10^{-13}$.
- **So với `numpy.linalg.svd`** trên ma trận Gauss 200 × 100 (seed 42), $k\in\{5,10\}$, 100 vòng: sai số giá trị kỳ dị và phần dư dưới $10^{-12}$ (đo được $\le6\times10^{-15}$), góc chính lớn nhất giữa không gian con tìm được và không gian con của numpy dưới $10^{-8}$ cho cả $U$ và $V$ (với $U$ đo được $\le1{,}2\times10^{-13}$), từng cặp $|\tilde u_i^Tu_i|>1-10^{-10}$. Sai số giảm theo số vòng (1, 3, 10, 30 vòng), và với ngưỡng $10^{-8}$ thì hàm dừng sớm, lịch sử khớp số vòng, số lần nhân bằng $2t+2$.
- **Chỉ số chất lượng trên ví dụ biết trước.** $A=U\Sigma V^T$ dựng sẵn (60 × 40): nghiệm đúng cho cả bốn chỉ số cỡ $10^{-14}$, chặn Eckart–Young và năng lượng đúng định nghĩa. Nghiệm sai có kiểm soát: nhân $\sigma$ với 1,01 cho sai số giá trị kỳ dị đúng 0,01 và phần dư đúng 0,02; lấy nhầm hướng $k+1$ thay hướng $k$ cho độ vượt tối ưu đúng bằng giá trị tính trực tiếp từ ma trận đặc; cộng $10^{-6}u_2$ vào $u_1$ cho mất trực giao $10^{-6}$, và tử số khai triển vẫn khớp cách tính trực tiếp khi $\tilde U$ không trực chuẩn.
- **Thưa và đặc** cho cùng kết quả (lệch dưới $10^{-12}$ tương đối ở $\sigma$, dưới $10^{-9}$ ở vector, cùng dấu vì cùng $\Omega$). **Cùng seed** cho kết quả giống hệt từng bit; khác seed cho kết quả khác.

## Kết quả trên ma trận chính thức

Ma trận tf×idf của kho tập chính, chế độ tiêu đề kèm tóm tắt (Bảng 7.1), float64. S1 dùng $p=20$, tối đa 300 vòng, hai ngưỡng dừng $\varepsilon\in\{10^{-4},10^{-6}\}$ và $k\in\{100,300\}$ (đề cương mục 5.1, thí nghiệm N1). Mỗi cấu hình chạy với seed 0 ba lần để lấy thời gian trung vị, và thêm seed 1–4 mỗi seed một lần để thấy độ phân tán. Máy: Intel Core i5-10300H (4 nhân, 8 luồng), Docker Desktop trên WSL2, OpenBLAS 8 luồng; không có container nào khác chạy lúc bắt đầu đo, và hai lần kiểm tra giữa chừng cũng chỉ thấy container đo. Số liệu và lịch sử hội tụ nằm trong `results/svd/s1.json`, mã đo trong `results/svd/_do_s1.py`.

**Bảng 7.2.** S1 so với S0 (seed 0; trong ngoặc là khoảng nhỏ nhất–lớn nhất qua 5 seed)

| Cấu hình | Số vòng | Thời gian trung vị (s) | Sai số $\sigma$ | Phần dư | Mất trực giao | Độ vượt tối ưu |
|---|---:|---:|---:|---:|---:|---:|
| *k* = 100, ε = 10⁻⁴ | 31 (31–36) | 20,6 | 7,0×10⁻⁴ (6,0–7,6×10⁻⁴) | 2,1×10⁻³ | 2,0×10⁻¹⁵ | 3,7×10⁻⁶ (2,7–3,7×10⁻⁶) |
| *k* = 100, ε = 10⁻⁶ | 68 (68–78) | 18,5 | 6,5×10⁻⁶ (5,3–7,7×10⁻⁶) | 2,2×10⁻⁴ | 3,1×10⁻¹⁵ | 1,3×10⁻⁸ (1,2–2,0×10⁻⁸) |
| *k* = 300, ε = 10⁻⁴ | 48 (41–48) | 33,4 | 1,1×10⁻³ (1,1–1,5×10⁻³) | 1,9×10⁻³ | 2,6×10⁻¹⁵ | 7,0×10⁻⁶ (7,0×10⁻⁶–1,2×10⁻⁵) |
| *k* = 300, ε = 10⁻⁶ | 126 (116–148) | 122,0 | 1,6×10⁻⁵ (1,5–1,9×10⁻⁵) | 1,9×10⁻⁴ | 3,3×10⁻¹⁵ | 3,2×10⁻⁸ (2,6–4,1×10⁻⁸) |
| S0 (toàn bộ phổ) | – | 152,8 | 0 | 8,5×10⁻¹⁵ | ≤ 4,0×10⁻¹⁵ | ≈ 0 |

![Hội tụ của S1](../results/svd/s1_hoi_tu.png)

**Hình 7.1.** Sai số giá trị kỳ dị so với S0 (trái) và đại lượng dùng để dừng (phải) theo vòng lặp, seed 0. Đường chấm là vòng dừng khi $\varepsilon=10^{-4}$.

**Nhận xét.**

- **Tốc độ hội tụ khớp lý thuyết.** Ở pha tuyến tính (nửa sau lịch sử), sai số giảm mỗi vòng theo hệ số 0,880–0,887 với *k* = 100 và 0,937–0,947 với *k* = 300, so với $\rho=(\sigma_{l+1}/\sigma_k)^4$ tính từ phổ của S0 là 0,884 và 0,942. Phổ giảm chậm ($\sigma_{321}/\sigma_{300}=0{,}985$) là lý do *k* = 300 cần gần gấp đôi số vòng của *k* = 100.
- **ε không phải là sai số.** Tiêu chí dừng đo thay đổi giữa hai vòng, không đo khoảng cách tới nghiệm đúng. Khi sai số giảm theo cấp số nhân với hệ số $\rho$, thay đổi ở vòng cuối là $\varepsilon\approx e_{t-1}-e_t=e_t(1-\rho)/\rho$, nên sai số còn lại khi dừng xấp xỉ $\varepsilon\rho/(1-\rho)$, tức khoảng 7,6 lần ε với *k* = 100 ($\rho=0{,}884$) và 16,4 lần với *k* = 300 ($\rho=0{,}942$). Số đo: *k* = 100 cho 7,0 lần (ε = 10⁻⁴) và 6,5 lần (ε = 10⁻⁶); *k* = 300 cho 10,7 lần (ε = 10⁻⁴, khi chưa vào hẳn pha tuyến tính) và 16,4 lần (ε = 10⁻⁶). Khuyến nghị: muốn sai số $\sigma$ khoảng $\delta$ thì chọn $\varepsilon\approx(1-\rho)\,\delta$.
- **Sai số tập trung ở cuối phổ.** Với seed 0, giá trị kỳ dị sai nhiều nhất là $\sigma_k$ (hoặc $\sigma_{k-1}$ ở *k* = 300, ε = 10⁻⁶); trung vị sai số trên $k$ giá trị chỉ $3\times10^{-9}$ (*k* = 100, ε = 10⁻⁴) và cỡ $10^{-15}$ với ε = 10⁻⁶. Các hướng đầu, vốn chi phối cosine trong LSA, đã gần như chính xác.
- **Xấp xỉ gần tối ưu dù $\sigma$ còn sai.** Độ vượt tối ưu xấp xỉ $\sum_i\sigma_i^2\delta_i/\|A-A_k\|_F^2$, bậc nhất theo sai số $\sigma$, nhưng nhỏ hơn sai số giá trị kỳ dị lớn nhất hai đến ba bậc vì hai lẽ: $\sigma_k^2$ rất nhỏ so với $\|A-A_k\|_F^2$ (ví dụ $\sigma_{300}^2=3{,}2$ so với $3.937$; phần dư chiếm 92% của $\|A\|_F$ ở *k* = 100 và 85% ở *k* = 300), và sai số dồn vào vài $\sigma$ cuối, các $\sigma$ đầu gần như đúng. Phần dư lớn hơn sai số $\sigma$ vì là đại lượng bậc nhất theo sai số vector.
- **Ổn định số.** Mất trực giao luôn cỡ $10^{-15}$, vì mỗi nửa vòng đều trực chuẩn hoá lại bằng QR Householder. Đây là điểm khác với GKL không tái trực giao sẽ xét ở thuật toán S2.
- **Chi phí.** Với ε = 10⁻⁴, tỉ số thời gian S0/S1 (theo trung vị seed 0) là 7,4 lần ở *k* = 100 và 4,6 lần ở *k* = 300. Nếu tính trên mọi lần chạy của 5 seed thì tỉ số dao động 4–25 lần ở *k* = 100 (các lần chạy dài từ 6,4 đến 35,4 s, do nhiễu của máy) và 4–5 lần ở *k* = 300, nên con số 7 lần ở *k* = 100 không ổn định. Đổi lại, S1 chỉ đạt sai số cỡ $10^{-3}$. Muốn sai số $10^{-5}$ ở *k* = 300 thì thời gian gần bằng S0, trong khi S0 cho toàn bộ phổ chính xác đến độ chính xác máy. Trên ma trận này S1 vì vậy chỉ là thuật toán cơ sở; ma trận lớn hơn (tập mở rộng, N9) mới là nơi S0 không khả thi.
- **Hạn chế của phép đo thời gian.** Thời gian chênh lệch đáng kể giữa các lần chạy cùng cấu hình (12,4–19,4 s cho *k* = 100, ε = 10⁻⁶), và cấu hình 68 vòng có trung vị thấp hơn cấu hình 31 vòng. Ở *k* = 100 mỗi vòng chỉ tốn vài trăm mili giây, nên nhiễu của máy (WSL2, OpenBLAS 8 luồng trên 4 nhân vật lý) chiếm phần lớn. Các so sánh thời gian ở mức một bậc là đáng tin; chênh lệch dưới khoảng 30% giữa các cấu hình *k* = 100 thì chưa.

Để đối chiếu, bản thăm dò trên ma trận chỉ có tiêu đề (5.607 × 8.171, không phải ma trận chính thức) ghi S1 với ε = 10⁻⁴, *k* = 300 cần 36 vòng, đạt sai số $\sigma$ $1{,}4\times10^{-3}$ và độ vượt tối ưu $1{,}1\times10^{-5}$ (đề cương mục 5.6c). Kết quả trên ma trận có tóm tắt cùng bậc độ lớn.
