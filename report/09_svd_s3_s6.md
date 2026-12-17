# SVD ngẫu nhiên (S3), CountSketch và Block Krylov (S6)

Hai chương trước dùng hai cách khác nhau để lấy *k* giá trị kỳ dị lớn nhất: lặp không gian con S1 chỉ giữ khối vector cuối cùng, còn Golub–Kahan–Lanczos S2 giữ toàn bộ không gian Krylov của một vector. Chương này thêm hai thuật toán ngẫu nhiên làm việc với **khối** vector: SVD ngẫu nhiên S3 của Halko, Martinsson và Tropp [9], có thể dùng ma trận Gauss hoặc ma trận CountSketch [59], và Block Krylov ngẫu nhiên S6 của Musco và Musco [58]. Mã nguồn nằm trong `src/svd.py` (các hàm `svd_ngau_nhien`, `ma_tran_countsketch`, `block_krylov`), các kiểm tra trong `tests/test_svd.py`, phép đo trong `results/svd/_do_s3_s6.py` và `results/svd/_doi_chieu_s6_tham_do.py`, số liệu trong `results/svd/s3_s6.json` và `results/svd/doi_chieu_s6_tham_do.json`.

## S3: SVD ngẫu nhiên có lặp luỹ thừa

Giả mã ở mục 4.4 của đề cương, với $l=k+p$ và $p=20$ cột dư:

```text
Q = qr(A Ω),  Ω ngẫu nhiên n × l
lặp q lần:  Z = qr(Aᵀ Q);  Q = qr(A Z)
Q_b, R = qr(Aᵀ Q);  W, S, Zᵀ = svd(R)
trả về Q Z[:, 1..k], S[1..k], Q_b W[:, 1..k]
```

Bước cuối là **Rayleigh–Ritz**. Từ $A^TQ=Q_bR$ và $R=WSZ^T$ suy ra $Q^TA=ZS(Q_bW)^T$, nên $QQ^TA=(QZ)\,S\,(Q_bW)^T$. Lấy *k* bộ ba đầu tiên cho đúng xấp xỉ hạng *k* tốt nhất của $QQ^TA$, tức phép chiếu của $A$ lên không gian $\operatorname{span}(Q)$. Ma trận $R$ chỉ cỡ $l\times l$, nên SVD của nó rất rẻ.

Sau *q* vòng, về mặt toán học $Q$ là cơ sở của $(AA^T)^qA\Omega$. Giá trị kỳ dị thứ *j* của $(AA^T)^qA$ là $\sigma_j^{2q+1}$, vì vậy các hướng ứng với $\sigma_j$ lớn được khuếch đại mạnh hơn hẳn các hướng đuôi. Trong số học dấu phẩy động, nếu nhân liền *q* lần rồi mới trực chuẩn hoá thì mọi cột đều tiến về $u_1$ và thông tin về các giá trị kỳ dị nhỏ hơn khoảng $\varepsilon_{\text{máy}}^{1/(2q+1)}\|A\|$ bị làm tròn mất (Halko [9], mục 4.5). Vì thế mã làm QR **sau mỗi phép nhân** với $A$ và với $A^T$, đúng như giả mã. Với cách làm này S3 chính là S1 với số vòng cố định *q* và không có tiêu chí dừng. Mỗi lần chạy S3 cần $2q+2$ phép nhân với khối *l* cột, tức $(2q+2)\,l$ cột. Ví dụ *l* = 120 và *q* = 0 tốn 240 cột.

S3 không cần xử lý riêng ma trận ngang: $Q$ nằm trong $\mathbb R^m$, $Q_b$ nằm trong $\mathbb R^n$, và $l\le\min(m,n)$. Ma trận đầu vào không phải float64 (ví dụ float32) được đổi sang float64 **một lần** ở đầu hàm. Nếu để nguyên, mỗi phép nhân ma trận thưa float32 với khối float64 sẽ tạo một bản float64 tạm của ma trận, lặp lại ở mọi vòng.

## Vì sao phổ giảm chậm làm S3 kém

Halko và cộng sự [9] chứng minh hai kết quả mà phần này dựa vào.

1. **Khi không lặp** (*q* = 0), với $\Omega$ Gauss và $p\ge2$ (phần phân tích sai số trung bình ở mục 10 của [9]), sai số kỳ vọng theo chuẩn phổ thoả
$$\mathbb E\,\|A-QQ^TA\|\le\Big(1+\sqrt{\tfrac{k}{p-1}}\Big)\sigma_{k+1}+\frac{e\sqrt{k+p}}{p}\Big(\sum_{j>k}\sigma_j^2\Big)^{1/2}.$$
Số hạng thứ hai chứa **toàn bộ đuôi** của phổ, không chỉ $\sigma_{k+1}$.
2. **Khi có lặp luỹ thừa** (mục 9.3 và 10.4 của [9]), đặt $B=(AA^T)^qA$ và gọi $Q$ là cơ sở trực chuẩn của $B\Omega$. Khi đó $\|A-QQ^TA\|\le\|B-QQ^TB\|^{1/(2q+1)}$. Áp dụng kết quả 1 cho $B$, có giá trị kỳ dị $\sigma_j^{2q+1}$, ta được cận chứa $\sigma_{k+1}^{2q+1}$ và $\big(\sum_{j>k}\sigma_j^{2(2q+1)}\big)^{1/2}$, rồi lấy căn bậc $2q+1$.

Ma trận văn bản có phổ giảm chậm. Trên ma trận thăm dò, $\sigma_{100}/\sigma_1=0{,}390$ và *k* = 100 chỉ giữ 10,75% năng lượng. Đuôi $\sum_{j>k}\sigma_j^2$ vì vậy gồm hàng chục nghìn giá trị gần bằng nhau, và căn của nó lớn hơn $\sigma_{k+1}$ rất nhiều lần. Với *q* = 0, số hạng đuôi chiếm ưu thế. Mỗi vòng luỹ thừa thay $\sigma_j^2$ bằng $\sigma_j^{2(2q+1)}$, tức nâng trọng số của hướng *j* lên theo tỉ số $(\sigma_j/\sigma_{k+1})^{2q+1}$. Khi các $\sigma_j$ của đuôi gần bằng $\sigma_{k+1}$, tỉ số này gần 1, nên phần đuôi gần như không bị dập đi và phải cần nhiều vòng. Lý luận ở đây chỉ giải thích **chiều hướng**. Cận trên là cận cho chuẩn phổ và cho giá trị kỳ vọng, còn đề tài đo độ vượt tối ưu theo chuẩn Frobenius, nên không thể dùng cận để dự đoán con số cụ thể.

Có một hệ quả dễ bị bỏ qua. Độ vượt tối ưu $\|A-\tilde A_k\|_F/\|A-A_k\|_F-1$ có mẫu số rất lớn (89% năng lượng nằm ngoài *k* = 100), nên "4% vượt tối ưu" có thể che giấu sai số rất lớn trên từng giá trị kỳ dị. Với Rayleigh–Ritz thì $\|A-\tilde A_k\|_F^2-\|A-A_k\|_F^2=\sum_{i\le k}(\sigma_i^2-\tilde\sigma_i^2)$, nên độ vượt tối ưu xấp xỉ bằng $\sum_{i\le k}(\sigma_i^2-\tilde\sigma_i^2)/(2\|A-A_k\|_F^2)$. Bảng kết quả bên dưới cho thấy đúng điều đó: khi *q* = 0, độ vượt tối ưu khoảng 4% nhưng có giá trị kỳ dị lệch tới 53%.

## S6: Block Krylov ngẫu nhiên

S3 chỉ giữ khối **cuối** $(AA^T)^qA\Omega$. S6 giữ **mọi** khối, mỗi khối có *b* cột:

```text
X_0 = trực chuẩn(A Ω),  Ω ngẫu nhiên n × b;   K = [X_0]
với t = 1..q:
    Y = A (Aᵀ X_{t-1})
    Y = Y − K (Kᵀ Y), làm hai lần                 # trực giao với mọi khối cũ (CGS2)
    X_t = QR có chọn trụ của Y, bỏ cột suy biến
    K = [K, X_t]
Rayleigh–Ritz trên K (m × b(q+1)), như S3
```

$\operatorname{span}(K)$ là không gian Krylov khối $\operatorname{span}\{A\Omega,(AA^T)A\Omega,\dots,(AA^T)^qA\Omega\}$. Vì $X_{t-1}$ đã trực chuẩn và là cơ sở của khối trước (sai khác một phép biến đổi khả nghịch trong khối), $Y$ sinh ra cùng không gian với khối tiếp theo. Việc chuẩn hoá từng khối chỉ để tránh tràn số và tránh các cột dồn về $u_1$. Ở checklist, khối được viết là $A^T\Omega,(A^TA)A^T\Omega,\dots$ vì ở đó $A$ là ma trận tài liệu × từ của bản thăm dò. Theo quy ước của `src/` (hàng là từ, cột là tài liệu), ma trận đó chính là $A^T$, nên hai cách viết chỉ cùng một thuật toán.

Không gian Krylov chứa $P(AA^T)A\Omega$ với **mọi** đa thức $P$ bậc không quá *q*. Trong số đó có đa thức Chebyshev đã co giãn, vốn tách các $\sigma_i\ge\sigma_k$ khỏi phần đuôi tốt hơn nhiều so với đơn thức $x^q$ mà S3 dùng. Rayleigh–Ritz tự chọn được tổ hợp tốt nhất trong không gian mà không cần biết $P$. Musco và Musco [58] dùng lập luận này để chứng minh rằng Block Krylov chỉ cần số vòng tỉ lệ với $1/\sqrt{\epsilon}$ (thay vì $1/\epsilon$ như lặp không gian con) để đạt sai số $(1+\epsilon)$ lần tối ưu, và kết quả không phụ thuộc khoảng cách giữa các giá trị kỳ dị. Phân tích của họ dùng khối có ít nhất *k* cột. Cấu hình *b* = 20 < *k* = 100 của đề cương (lấy từ bản thăm dò) **nằm ngoài** phạm vi định lý, nên hiệu quả của nó ở đây là quan sát thực nghiệm.

**Trực giao hoá và khối suy biến.** Khối mới được trừ hình chiếu lên mọi khối cũ **hai lần** (Gram–Schmidt cổ điển theo khối, lặp lại; "twice is enough" [P2], chương S2). Sau đó mã làm QR **có chọn trụ** và chỉ giữ các cột có $|R_{ii}|>10^{-12}\max_j\|y_j\|$. Lý do: khi $A$ có hạng thấp, hoặc khi $b(q+1)$ vượt hạng của $A$, khối mới có thể không còn hướng mới nào. QR Householder thông thường khi đó sẽ trả các vector tuỳ ý **không** trực giao với cơ sở cũ. Các cột giữ lại được chiếu thêm một lần và QR lại, vì một cột có chuẩn sát ngưỡng sẽ bị phóng đại phần dư dọc theo cơ sở cũ khi chuẩn hoá. Nếu khối mới suy biến hoàn toàn thì không gian Krylov đã bất biến dưới $AA^T$ và Ritz là giá trị kỳ dị đúng: hàm dừng với `ly_do_dung = "het_krylov"`. Nếu cơ sở đã đủ *m* cột thì hàm dừng với `"het_chieu"`.

**Chi phí.** S6 cần $2q+1$ phép nhân với khối *b* cột, cộng một phép nhân $A^T$ với $b(q+1)$ cột trong bước Rayleigh–Ritz, tổng cộng $b(3q+2)$ cột. Với *b* = 20 và *q* = 18 là 1.120 cột, khớp cột cuối của bảng 5.6j trong đề cương. Cơ sở chiếm $8\,m\,b(q+1)$ byte.

## CountSketch

CountSketch [59] thay $\Omega$ Gauss bằng ma trận thưa cỡ $n\times l$. Mỗi hàng của nó có **đúng một** phần tử khác 0, bằng $\pm1$ (dấu đều), đặt ở một cột chọn đều. Khi đó $A\Omega$ có cột *c* bằng tổng có dấu của các tài liệu rơi vào ô *c*. Với $A$ thưa, phép nhân chỉ tốn một lượt qua các phần tử khác 0, không phụ thuộc *l*. Mã không bao giờ dựng $\Omega$ đặc khi $A$ là ma trận: với ma trận thưa thì nhân thưa × thưa, với ma trận đặc thì tính $(\Omega^TA^T)^T$. Chỉ khi $A$ là toán tử mới phải dựng $\Omega$ đặc. Phần còn lại giống S3.

## Kiểm tra

Kiểm tra mới trong `tests/test_svd.py` (toàn bộ 321 kiểm tra của repo đều đạt):

- **Deerwester**, 🔢 σ₁ = 3,34; σ₂ = 2,54. S3 với *l* = 6, *q* = 10 và S6 với *b* = 3 đều đạt sai số σ dưới $10^{-10}$. S6 dừng `het_krylov` khi cơ sở 9 cột đã phủ không gian cột hạng 9.
- **So với LAPACK** trên ma trận 300 × 200 có $\sigma_i=0{,}8^i$ (phổ giảm nhanh), *k* = 10. S3 Gauss và S3 CountSketch với *q* = 6, và S6 với *b* = 10, *q* = 6, đều có sai số σ, phần dư và độ vượt tối ưu dưới $10^{-10}$.
- **Sai số giảm khi *q* tăng** trên ma trận 400 × 300 có $\sigma_i=(i+1)^{-0{,}3}$ (phổ giảm chậm). Độ vượt tối ưu trung bình qua 5 seed giảm ngặt khi *q* = 0, 1, 2, 4.
- **S6 tốt hơn S3 với cùng 400 cột nhân** (S3: *l* = 40, *q* = 4; S6: *b* = 20, *q* = 6). Độ vượt tối ưu trung bình của S6 nhỏ hơn một nửa của S3. Một kiểm tra khác đếm số cột thật sự đi qua toán tử: *b* = 20, *q* = 18 cho đúng 1.120 cột.
- **CountSketch**: mỗi hàng đúng một phần tử ±1; tần suất các cột qua kiểm định χ²; tỉ lệ dấu dương gần 1/2. Trên ma trận thưa ngẫu nhiên, độ vượt tối ưu trung bình qua 10 seed của CountSketch lệch dưới 25% so với Gauss cùng *l*. Ba nhánh tính (thưa × thưa, thưa × đặc, toán tử) cho cùng kết quả.
- **Trường hợp biên**: ma trận ngang và ma trận cao; *k* = min(*m*, *n*) (S6 dừng `het_chieu`); ma trận hạng 5 với *b* = 4 (khối suy biến, cơ sở vẫn trực chuẩn tới $10^{-13}$, *k* = 8 > hạng thì trả 5 bộ ba); giá trị kỳ dị bội (S6 thấy đủ σ = 2, 1, 1, còn S2 chỉ thấy 2, 1); cùng seed cho kết quả giống từng bit; ma trận, `LinearOperator` và toán tử chỉ có hàm nhân vector cho cùng kết quả; đầu vào float32; tham số sai.

## Kết quả trên ma trận thăm dò (103 GB đã gộp, *k* = 100)

**Ma trận.** Ma trận tiêu đề của toàn bộ 103 GB đã gộp (157.173 tài liệu × 39.339 từ, 1.062.415 phần tử khác 0) được dựng bằng phần đầu của mã thăm dò `19_ma_tran_103gb.py`. Ở ngày 7, thứ tự hàng và cột của ma trận này thay đổi giữa các tiến trình. Lần này thứ tự được **cố định**: hàng sắp theo (DOI, loại, tiêu đề), cột sắp theo từ gốc, và trọng số được tính lại bằng đúng công thức của mã thăm dò trên ma trận đếm đã sắp. Ma trận thu được lệch ma trận thăm dò (đã hoán vị tương ứng) nhiều nhất $1{,}4\times10^{-14}$ và có SHA-256 cố định `9042f5a3…`. Theo quy ước của `src/`, ma trận dùng để tính là $A=W^T$ (39.339 × 157.173, ma trận ngang).

**Tham chiếu.** Không thể tính S0 cho ma trận này (dạng đặc cần 49 GB). Tham chiếu vì vậy là **S2 có tái trực giao** với tol $10^{-10}$, **không phải S0**. Hai seed (0 và 1) cùng dừng theo phần dư sau 350 bước, phần dư $1{,}2\times10^{-12}$ và $2{,}2\times10^{-12}$, mất trực giao dưới $3\times10^{-15}$, và σ của hai seed lệch nhau tối đa $2{,}6\times10^{-15}$. Để kiểm chứng thêm, lệnh ARPACK của bản thăm dò được chạy lại trên cùng ma trận: σ lệch tham chiếu S2 tối đa $1{,}8\times10^{-15}$. Năng lượng giữ lại ở *k* = 100 là 10,75%, $\sigma_{100}/\sigma_1=0{,}390$, khớp bản thăm dò.

Mỗi cấu hình chạy 5 seed (0–4). Bảng ghi giá trị trung bình, trong ngoặc là khoảng min–max. "σ lệch nhiều nhất" là $\max_{i\le k}|\tilde\sigma_i-\sigma_i|/\sigma_i$. Định nghĩa này trùng với $\max_i(1-\tilde\sigma_i/\sigma_i)$ của bản thăm dò, vì giá trị Ritz không vượt giá trị kỳ dị thật.

| Cấu hình | Số cột nhân | Độ vượt tối ưu (%) | σ lệch nhiều nhất (%) | Thời gian, trung vị (min–max), s |
|---|---:|---:|---:|---:|
| S3 Gauss, *q* = 0 | 240 | 4,261 (4,253–4,279) | 52,96 (52,81–53,16) | 6,68 (6,32–8,35) |
| S3 Gauss, *q* = 1 | 480 | 1,074 (1,070–1,081) | 19,45 (19,13–19,94) | 15,54 (11,66–16,68) |
| S3 Gauss, *q* = 2 | 720 | 0,4204 (0,4179–0,4236) | 10,38 (10,26–10,58) | 23,41 (22,64–23,86) |
| S3 Gauss, *q* = 4 | 1.200 | 0,1199 (0,1159–0,1230) | 4,63 (4,37–4,93) | 39,59 (37,28–48,30) |
| S3 Gauss, *q* = 5 | 1.440 | 0,0743 (0,0710–0,0769) | 3,40 (3,17–3,66) | 47,31 (44,05–48,87) |
| **S6, *b* = 20, *q* = 18** | 1.120 | **0,00069 (0,00058–0,00080)** | **0,166 (0,116–0,248)** | 22,94 (21,99–23,75) |
| CountSketch, *l* = 120, *q* = 0 | 240 | 4,252 (4,237–4,273) | 52,97 (52,77–53,17) | 8,38 (6,96–9,04) |
| CountSketch, *l* = 120, *q* = 2 | 720 | 0,4201 (0,4136–0,4242) | 10,09 (9,89–10,28) | 22,75 (21,48–22,96) |

**Đối chiếu với 🔢 theo cùng thống kê.** Mỗi số của bảng thăm dò (đề cương 5.6j) là **trung vị của 3 lần chạy** với seed 0, 1, 2, lấy riêng cho từng chỉ số. Bảng dưới so số đó (lấy từ log thăm dò, đủ 4 chữ số) với trung vị seed 0–2 của phép đo này (`trung_vi_seed_0_2` trong `s3_s6.json`, tính lại từ các lần chạy đã lưu, không đo lại).

| Cấu hình | Vượt tối ưu (%): thăm dò | Vượt tối ưu (%): trung vị seed 0–2 | σ lệch (%): thăm dò | σ lệch (%): trung vị seed 0–2 |
|---|---:|---:|---:|---:|
| S3 Gauss, *q* = 0 | 4,2643 | 4,2548 | 52,94 | 52,87 |
| S3 Gauss, *q* = 1 | 1,0724 | 1,0718 | 19,13 | 19,40 |
| S3 Gauss, *q* = 2 | 0,4165 | 0,4188 | 9,99 | 10,30 |
| S3 Gauss, *q* = 4 | 0,1141 | 0,1177 | 4,31 | 4,54 |
| S6, *b* = 20, *q* = 18 | 0,0005 | 0,00068 | 0,1174 | 0,1176 |
| CountSketch, *l* = 120, *q* = 0 | 4,2631 | 4,2387 | 53,10 | 52,95 |
| CountSketch, *l* = 120, *q* = 2 | 0,4302 | 0,4238 | 10,59 | 10,05 |

![Độ vượt tối ưu của S3 theo *q*](../results/svd/s3_s6_vuot_theo_q.png)

Các giá trị S3 *q* = 0, 1, 2, CountSketch *q* = 0 và σ lệch của S6 (0,1174% so với 0,1176%) khớp số thăm dò tới vài phần nghìn tương đối hoặc tới chữ số được ghi trong đề cương. Độ vượt tối ưu của S6 (0,0005% so với 0,00068%) và của S3 *q* = 4 (0,1141% so với 0,1177%) ở bản thăm dò thấp hơn; CountSketch *q* = 2 (0,4302%, đếm 600 cột vì không tính phép phác thảo) cao hơn. Để tìm nguyên nhân cho S6, `results/svd/_doi_chieu_s6_tham_do.py` tách từng nguồn khác biệt:

- **Không do tham chiếu.** ARPACK và S2 cho cùng độ vượt tối ưu tới mọi chữ số in ra.
- **Không do cài đặt.** Chạy nguyên văn hàm `krylov` của bản thăm dò trên ma trận cố định thứ tự cho σ trùng `block_krylov` tới $3{,}2\times10^{-15}$, và trung vị 3 seed cũng là 0,00068%.
- **Phân bố qua nhiều seed.** Với 20 seed, S6 cho độ vượt tối ưu từ 0,00044% đến 0,00097% (trung bình 0,00066%, độ lệch chuẩn 0,00013%); 3 trong 20 seed dưới 0,00055%. Trung vị của sáu nhóm 3 seed nằm trong khoảng 0,00046–0,00079%, và 1 trong 6 nhóm (0,00046%) cho số in ra 0,0005%. Số 🔢 vì vậy nằm ở **đuôi dưới** của phân bố, chưa đủ cơ sở để gọi là sai, nhưng cũng không phải giá trị điển hình.
- **Giả thuyết chưa kiểm chứng.** Ở bản thăm dò, thứ tự hàng thay đổi theo tiến trình, nên "seed *i*" ở đó ghép $\Omega$ với tài liệu khác so với ở đây; ba lần chạy thăm dò tương đương ba lần rút $\Omega$ khác. Giả thuyết này không kiểm chứng được vì không tái tạo được thứ tự hàng của lần chạy thăm dò, và cũng chưa giải thích được vì sao S3 *q* = 4 của bản thăm dò cũng thấp hơn trung vị 5 seed ở đây.

Tiêu chí "Xong khi" của checklist được thoả: sai số giảm khi *q* tăng ở cả 5 seed, và S6 vượt tối ưu dưới 0,01% (tối đa 0,00097% qua 20 seed).

**Thời gian.** Các phép đo chạy trên laptop Intel Core i5-10300H (4 nhân, 8 luồng), Docker Desktop WSL2, giới hạn 6 GB, OpenBLAS 8 luồng, và không có container nào khác chạy lúc bắt đầu đo. Thời gian của S3 cao hơn bảng thăm dò (*q* = 0: 6,68 s so với 1,86 s; *q* = 4: 39,6 s so với 32,6 s). S6 cũng vậy: 22,94 s so với 6,73 s. Nguyên nhân là bước Rayleigh–Ritz ở đây làm QR Householder của $A^TQ$ (với S6 là $A^TK$), theo đúng giả mã đề cương. Ma trận này có 157.173 hàng: 120 cột với S3 (theo đề cương 5.6j, riêng QR cỡ này mất khoảng 5,5 s) và 380 cột với S6. Đo riêng trên ma trận thăm dò (`thoi_gian_s6` trong `doi_chieu_s6_tham_do.json`, trung vị 3 lần): QR của $A^TK$ cỡ 157.173 × 380 mất 13,8 s trong tổng 23,3 s của một lần gọi S6, còn cách của bản thăm dò (ma trận Gram $Y^TY$ rồi trị riêng) chỉ mất 0,35 s. Cách Gram không cần QR nhưng bình phương số điều kiện, chấp nhận được vì chỉ cần các giá trị kỳ dị lớn. Thay QR bằng CholeskyQR2 là một hướng của mục 4.12, chưa làm ở đây. Các số thời gian chỉ nên dùng để so sánh tương đối trong cùng bảng.

## Kết quả trên ma trận chính thức (tập chính, *k* = 100 và 300)

Ma trận tf×idf của kho tập chính, tiêu đề kèm tóm tắt (11.155 × 5.496, 259.640 phần tử khác 0). Tham chiếu là S0 (`results/svd/s0_sigma.npy`). Mỗi cấu hình chạy 5 seed. Riêng *k* = 300, S6 dùng *b* = 60, *q* = 18. Đây là lựa chọn tạm (cơ sở 1.140 cột, cùng tỉ lệ 3,8*k* như *b* = 20, *q* = 18 ở *k* = 100), chưa có trong đề cương, chỉ để có số chuẩn bị cho N1.

| *k* | Cấu hình | Số cột nhân | Độ vượt tối ưu (%) | σ lệch nhiều nhất (%) | Phần dư lớn nhất | Thời gian, trung vị (min–max), s |
|---:|---|---:|---:|---:|---:|---:|
| 100 | S3, *q* = 0 | 240 | 4,73 (4,72–4,75) | 41,5 (40,8–42,0) | 0,58 | 0,30 (0,29–0,84) |
| 100 | S3, *q* = 1 | 480 | 1,55 (1,54–1,55) | 19,0 (18,8–19,1) | 0,12 | 0,55 (0,50–2,52) |
| 100 | S3, *q* = 2 | 720 | 0,666 (0,658–0,669) | 11,1 (10,8–11,3) | 0,056 | 0,81 (0,78–2,19) |
| 100 | S3, *q* = 4 | 1.200 | 0,204 (0,199–0,208) | 5,19 (5,02–5,43) | 0,033 | 1,21 (1,17–2,02) |
| 100 | S3, *q* = 5 | 1.440 | 0,130 (0,126–0,134) | 3,83 (3,67–4,02) | 0,027 | 2,09 (1,45–2,66) |
| 100 | **S6, *b* = 20, *q* = 18** | 1.120 | **0,0036 (0,0027–0,0050)** | 0,41 (0,30–0,54) | 0,011 | 3,74 (2,99–5,15) |
| 100 | CountSketch, *q* = 0 | 240 | 4,75 (4,73–4,77) | 40,5 (39,5–41,0) | 0,59 | 0,72 (0,31–1,74) |
| 300 | S3, *q* = 0 | 640 | 9,15 (9,12–9,16) | 37,3 (37,2–37,3) | 0,39 | 0,96 (0,80–2,09) |
| 300 | S3, *q* = 2 | 1.920 | 1,36 (1,34–1,37) | 11,4 (11,4–11,5) | 0,043 | 2,36 (2,16–8,44) |
| 300 | S3, *q* = 4 | 3.200 | 0,444 (0,438–0,451) | 5,89 (5,83–5,95) | 0,026 | 5,25 (3,96–5,81) |
| 300 | **S6, *b* = 60, *q* = 18** | 3.360 | **0,00098 (0,00092–0,00108)** | 0,106 (0,082–0,163) | 0,0054 | 14,92 (14,49–22,93) |
| 300 | CountSketch, *q* = 0 | 640 | 9,14 (9,10–9,16) | 37,4 (37,2–37,5) | 0,40 | 0,81 (0,77–4,08) |

Phần dư được tính tương đối theo $\sigma_1$. Mất trực giao của mọi cấu hình đều dưới $5\times10^{-15}$. Các dòng còn lại (S3 *q* = 1, 5 và CountSketch *q* = 2 ở *k* = 300) có trong `s3_s6.json`.

**So với S1 và S2 trên cùng ma trận** (số của ngày 6–7 trong `s1.json` và `s2.json`, đo ở lượt khác). S2 với tol $10^{-8}$ ở *k* = 100 dừng sau 380 bước, tức 760 phép nhân với vector. Nó mất 5,08 s (trung vị 3 lần) và đạt sai số σ $2\times10^{-15}$. S1 với $\varepsilon=10^{-6}$ ở *k* = 100 cần 138 phép nhân khối 120 cột (68 vòng). Như vậy:

- Trên ma trận này, **S2 vẫn là lựa chọn chính xác nhất cho mỗi cột nhân**: 760 cột cho độ chính xác máy, trong khi S6 dùng 1.120 cột mới đạt độ vượt tối ưu 0,0036% và σ lệch 0,4%.
- **S6 hơn S3 rất xa với cùng chi phí**: 1.120 cột của S6 cho độ vượt tối ưu (trung bình 5 seed) nhỏ hơn khoảng 56 lần so với S3 *q* = 4 (1.200 cột) ở *k* = 100, và nhỏ hơn khoảng 453 lần ở *k* = 300 (3.360 so với 3.200 cột). Trên ma trận 103 GB, tỉ số này là khoảng 173 lần.
- **CountSketch** cho cùng sai số với Gauss ở mọi cấu hình đã đo, nhưng trong phép đo này nó còn **chậm hơn** Gauss: 8,38 s so với 6,68 s ở *q* = 0 trên ma trận 103 GB, và 0,72 s so với 0,30 s ở tập chính *k* = 100 (trung vị 5 seed). Lợi thế lý thuyết (phép phác thảo chỉ tốn một lượt qua phần tử khác 0) không thể hiện ra, vì QR và Rayleigh–Ritz chiếm phần lớn chi phí, còn tích thưa × thưa rồi đổi sang ma trận đặc trong scipy không nhanh hơn tích thưa × đặc.
- Thời gian của S6 có hai phần lớn, tuỳ ma trận. Trên ma trận 103 GB, phần lớn nhất là QR Householder của $A^TK$ (157.173 × 380) trong bước Rayleigh–Ritz, như đã nói ở trên. Trên tập chính *k* = 300, $A^TK$ chỉ cỡ 5.496 × 1.140, còn cơ sở trong $\mathbb R^{11.155}$ lớn dần tới 1.140 cột, nên trực giao hoá CGS2 (chi phí tăng theo bình phương cỡ cơ sở) mới là phần chính; vì vậy ở *k* = 300 S6 chậm hơn S3 *q* = 4. Nhận định thứ hai là suy luận từ cỡ ma trận, chưa đo tách riêng. So sánh thời gian chính thức thuộc N1 (ngày 9), khi mọi thuật toán được đo trong cùng một lượt.

## Nhận xét

1. Kết quả khớp lý thuyết về chiều hướng: phổ giảm chậm làm S3 cần nhiều vòng, và mỗi vòng giảm độ vượt tối ưu ít dần. Vòng thứ nhất giảm khoảng 4 lần (4,26% xuống 1,07%), vòng thứ hai khoảng 2,5 lần (xuống 0,42%), còn hai vòng tiếp theo cộng lại chỉ giảm khoảng 3,5 lần (0,12% ở *q* = 4).
2. Độ vượt tối ưu tính theo chuẩn Frobenius là chỉ số "dễ dãi" với ma trận văn bản. Ở *q* = 2, S3 chỉ vượt 0,42% nhưng có giá trị kỳ dị lệch 10%. Vì LSA dùng $\Sigma_k$ để chiếu truy vấn và tài liệu, sai số từng σ có thể quan trọng hơn, và cần được kiểm chứng bằng chất lượng truy hồi (N1, N10) chứ không chỉ bằng độ vượt tối ưu.
3. Giữ mọi khối Krylov (S6) thay vì chỉ khối cuối (S3) là thay đổi nhỏ trong mã nhưng giảm độ vượt tối ưu 56–453 lần với số cột nhân tương đương (56 lần ở tập chính *k* = 100, 173 lần ở ma trận 103 GB, 453 lần ở tập chính *k* = 300). Điều này phù hợp với lập luận đa thức Chebyshev của [58], dù cấu hình *b* < *k* nằm ngoài phạm vi định lý của họ.

## Tài liệu bổ sung

Chương này không trích nguồn mới ngoài danh mục của đề cương ([9], [58], [59]). [P2] (Giraud và cộng sự, 2005) đã được liệt kê ở chương S2.
