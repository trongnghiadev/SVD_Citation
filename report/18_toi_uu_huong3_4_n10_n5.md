# Tối ưu tính toán số hướng 3 và hướng 4 (N4), các hướng bổ sung (N10) và cấu hình gộp (N5)

Chương này tiếp chương 17 (hướng 1 và 2) theo checklist ngày 17 và đề cương mục 4.7, 4.12, 5.1 (dòng N4, N5, N10), 5.6j. Phần 1 đo hướng 3 (SVD ngẫu nhiên, chiếu Johnson–Lindenstrauss, lấy mẫu tài liệu rồi folding-in). Phần 2 đo hướng 4 (truy vấn theo lô, `argpartition`, CholeskyQR2). Phần 3 là N10 trên ma trận tiêu đề của toàn bộ 103 GB (SpMM, float32, QR, TSQR, Frequent Directions), nơi có các số thăm dò 🔢 cần đối chiếu. Phần 4 là N5: gộp các tối ưu đã đạt ngưỡng. Phần 5 tổng hợp bảng tối ưu của cả bảy hướng, gồm cả những tối ưu không hiệu quả và khuyết điểm ở mục 4.12.

**Mọi số về truy hồi trong chương đo trên truy vấn phát triển, với cấu hình đã khoá ở `configs/khoa.json`.** Không bước nào đọc truy vấn hay nhãn của tập kiểm thử. N4, N5 và N10 là phân tích mô tả: không chọn hay đổi tham số nào của cấu hình khoá. Cấu hình chấm ngày 20 vẫn là bản khoá (S2, float64), chạy bằng mã và image của tag.

Mã: `src/toi_uu.py` (hàm mới; không sửa hàm nào đã khoá), kiểm tra `tests/test_toi_uu.py`; script `results/n4/_n4_huong3.py`, `results/n4/_n4_huong4.py`, `results/n10/_do_n10.py`, `results/n5/_do_n5.py`, `results/n4/_chay_ngay17.sh`, `results/n4/_ve_ngay17.py`. Số liệu: `results/n4/huong3.json`, `results/n4/huong4.json`, `results/n10/n10.json`, `results/n5/n5.json` và các log `_*.log` cùng thư mục; hình `results/n4/n4_huong3_danh_doi.png`, `results/n10/n10_qr_dieu_kien.png`.

**Máy.** Laptop Intel Core i5-10300H (4 nhân, 8 luồng), Docker Desktop trên WSL2, giới hạn bộ nhớ container 6 GiB, OpenBLAS cố định 4 luồng (kiểm bằng `threadpoolctl`, ghi trong mục `may` của mỗi json). Không có container nào khác chạy trong lúc đo: `docker ps` trước và sau mỗi lượt, kèm mã thoát, ghi ở `results/n4/_may.log`, `results/n10/_may.log`, `results/n5/_may.log`. Thời gian là trung vị nhiều lần chạy, ghi rõ số lần ở từng bảng; phương pháp có yếu tố ngẫu nhiên chạy 5 seed (0–4). Đơn vị bộ nhớ: MiB = $2^{20}$ byte. **Không so chéo số của hai lượt đo khác nhau**: cùng một phép đo có thể lệch vài chục phần trăm giữa các lượt (chương 17, mục 2.1); mỗi bảng dưới đây chỉ chứa số của một lượt, trừ khi ghi rõ.

**Nguyên tắc chấp nhận** (mục 4.7): nDCG@10 và R@100 không giảm quá 0,002 so với cấu hình khoá. Chương này áp dụng chặt: phải đạt ở **từng tập và từng seed**, cho cả L1 và H2.

**Tóm tắt.**

- **Hướng 3.** Ở tập chính (*k* = 100), không phương pháp nào của hướng 3 đạt nguyên tắc 0,002 ở mọi seed. S3 *q* = 2 và *q* = 4 nhanh hơn S2 4,8 và 3,3 lần nhưng có seed làm R@100 giảm 0,002–0,004. S6 nhanh hơn 3,1 lần nhưng có một seed làm nDCG@10 của L1 giảm 0,0025. Ở tập mở rộng (*k* = 800), S3 *q* = 2 (nhanh hơn 19 lần), *q* = 4 (8,9 lần) và S6 *b* = 60 (16 lần) đạt ở mọi seed. Chiếu JL kém cả TF-IDF (*d* = 800: nDCG@10 của L1 thấp hơn T1 0,010–0,014), cho thấy lợi ích của LSA đến từ cấu trúc ngữ nghĩa chứ không từ việc giảm chiều. Lấy mẫu 20–60% rồi folding-in chỉ nhanh hơn 1,1–1,9 lần và không đạt ở tỉ lệ nào.
- **Hướng 4.** Truy vấn theo lô nhanh hơn từng truy vấn 12–26 lần (truy vấn đặc) đến 48–101 lần (truy vấn thưa); `argpartition` nhanh hơn sắp xếp đầy đủ 10–15 lần; cả hai cho cùng kết quả và đã có sẵn trong mã chấm. CholeskyQR2 nhanh hơn QR Householder 2,8–5,1 lần với khối 120 cột và 1,8 lần với 820 cột, không lần nào phải quay về Householder trên dữ liệu thật.
- **N10** (ma trận 157.173 × 39.339). SpMM nhanh hơn nhân từng cột 5,0–7,3 lần, float32 thêm 1,6–2,6 lần. CholeskyQR2 nhanh hơn Householder 10–12 lần (0,40–0,48 so với 4,93 s), thất bại từ số điều kiện khoảng $10^9$ (🔢 $10^{10}$), và bản có quay về luôn cho $Q$ trực giao $\le2\times10^{-15}$. Thay QR trong SVD ngẫu nhiên làm nó nhanh hơn 5,4 lần với cùng sai số. TSQR không nhanh hơn Householder; Frequent Directions chậm hơn ARPACK 7–22 lần khi so trong cùng lượt. Các 🔢 về QR, SpMM, float32, TSQR khớp về kết luận và bậc độ lớn. FD khớp kết luận "không nhanh hơn" nhưng kém chính xác hơn bản thăm dò (*l* = 400, khối 2.000: vượt 0,195% so với 🔢 0,099%), chưa rõ nguyên nhân. Riêng S6: sai số khớp nhưng thời gian chậm hơn thăm dò 3 lần, nên kết luận của thăm dò "S6 nhanh hơn ARPACK" (6,7 so với 22,3 s) **không còn đúng** trên máy này (20,4 so với 16,5 s).
- **N5.** Chỉ tính đúng *k* cần + S4 ARPACK + nén int8/float32 đạt nguyên tắc ở cả hai tập và mọi seed. Ở tập chính, SVD + chấm mất 1,22 s so với 139,3 s của mã chấm. Ở tập mở rộng (*k* = 800), S4 chỉ nhanh hơn 1,6 lần, còn S6 nhanh hơn 13,7 lần và vẫn đạt. Cấu hình chấm ngày 20 không đổi.

## 1. Hướng 3: chiếu ngẫu nhiên và lấy mẫu

### 1.1. Thiết lập

Kho và cấu hình của từng tập như khi chấm tự động (chương 16): tập chính 11.220 từ × 5.496 tài liệu, L1 *k* = 100, H2 (*k* = 100; α = 0,5); tập mở rộng 20.623 × 11.677, L1 *k* = 800, H2 (100; 0,5). Mỗi tập chỉ cần SVD ở $k_{can}=\max(k_{L1},k_{H2})$: 100 ở tập chính, 800 ở tập mở rộng; L1 và H2 cắt từ đó.

- **Bản chính xác** (tham chiếu chất lượng) là `svd_lsa` của mã chấm: S2, seed 0, $k_{\max}$ = 800 rồi cắt. Script kiểm trung bình P@10, R@100, nDCG@10 của L1 và H2 trùng số đã commit ở `results/ket_hop/quet_phat_trien.json` trước khi đo tiếp; cả hai tập đều trùng.
- **Tham chiếu thời gian** là S2 tính đúng $k_{can}$ bộ ba (tol $10^{-8}$, trần 3.200 bước như `svd_lsa`). Tập chính: 3 lần (tất định), 400 bước, cho đúng chỉ số của bản chính xác. Tập mở rộng: $k_{can}=k_{\max}$, nên dùng chính lần `svd_lsa` (một lần).
- **S3** (`src.svd.svd_ngau_nhien`, Gauss, *p* = 20) với *q* = 0, 2, 4; **S6** (`src.svd.block_krylov`): *b* = 20, *q* = 18 ở tập chính (cơ sở 400 cột), *b* = 60, *q* = 18 ở tập mở rộng (1.140 cột, đủ cho *k* = 800).
- **JL** (`src.toi_uu.ChieuJL`): $R$ Gauss $m\times d$ chia $\sqrt d$, *d* = 100, 300, 800; điểm LSA của L1 và của H2 được **thay** bằng cosine trong không gian chiếu. Vì JL xấp xỉ cosine TF-IDF chứ không phải LSA, bảng ghi thêm chênh so với T1.
- **Lấy mẫu rồi folding-in** (`src.toi_uu.lsa_lay_mau`): chọn ngẫu nhiên 20%, 40%, 60% số tài liệu của kho; S2 (seed 0, như bản khoá) trên các cột được chọn; rồi đặt mọi tài liệu vào không gian *k* chiều bằng $v_j=\Sigma_k^{-1}U_k^Ta_j$. df, idf vẫn tính trên cả kho; chỉ SVD dùng mẫu. Ngẫu nhiên chỉ ở bước chọn mẫu (seed 0–4).

Thời gian chỉ gồm phần tính SVD hoặc chiếu (với lấy mẫu: cắt cột, S2 và folding-in), không gồm chấm điểm. Bộ nhớ đỉnh đo bằng `tracemalloc` trong một lần chạy thêm (seed 0, không tính giờ): chỉ gồm mảng cấp phát trong lời gọi, không gồm $A$ đã có. Sai số σ là $\max_{i\le k}|\tilde\sigma_i-\sigma_i|/\sigma_i$ so với bản chính xác. Độ vượt tối ưu ở $k_{can}$ tính bằng $\|A\|_F^2-\|U^TA\|_F^2$, đúng cho mọi xấp xỉ dạng chiếu $UU^TA$ (cả folding-in).

### 1.2. Tập chính (*k* = 100)

Một lượt (`results/n4/huong3.json`, khoá `chinh`). Tham chiếu: S2 ở *k* = 100 mất 4,29 s (4,07–4,49; 3 lần); `svd_lsa` ở *k* = 800 mất 154,8 s (một lần). Bản chính xác: L1 nDCG@10 0,1931, R@100 0,1853; H2 0,2141 và 0,1654; T1 0,1830 và 0,1221. Các cột chỉ số là **chênh trung bình qua 5 seed** so với bản chính xác, trong ngoặc là chênh của seed kém nhất.

| Phương pháp | Giây (trung vị) | Nhanh hơn S2 ở *k* = 100 | Bộ nhớ đỉnh (MiB) | Sai số σ | Vượt tối ưu | L1 nDCG@10 | L1 R@100 | H2 nDCG@10 | H2 R@100 | Đạt ở mọi seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| S3, *q* = 0 | 0,340 | 12,6 | 36,3 | 0,415 | 0,049 | −0,0263 (−0,0286) | −0,0648 (−0,0667) | −0,0126 (−0,0171) | −0,0287 (−0,0297) | không |
| S3, *q* = 2 | 0,897 | 4,8 | 41,4 | 0,109 | 0,0066 | +0,0061 (+0,0047) | −0,0021 (−0,0043) | +0,0002 (−0,0030) | −0,0030 (−0,0043) | không |
| S3, *q* = 4 | 1,305 | 3,3 | 41,4 | 0,051 | 0,0020 | +0,0026 (−0,0008) | −0,0007 (−0,0028) | +0,0004 (−0,0008) | −0,0013 (−0,0021) | không |
| S6, *b* = 20, *q* = 18 | 1,389 | 3,1 | 106,6 | 0,0034 | $2{,}9\times10^{-5}$ | −0,0005 (−0,0025) | +0,0002 (−0,0003) | +0,0006 (−0,0001) | −0,0001 (−0,0005) | H2 |
| JL, *d* = 100 | 0,041 | 104,3 | 17,1 | – | – | −0,1280 (−0,1341) | −0,1442 (−0,1454) | −0,0276 (−0,0313) | −0,0544 (−0,0556) | không |
| JL, *d* = 300 | 0,148 | 29,1 | 51,0 | – | – | −0,0654 (−0,0702) | −0,1226 (−0,1236) | −0,0240 (−0,0254) | −0,0492 (−0,0509) | không |
| JL, *d* = 800 | 0,495 | 8,7 | 135,7 | – | – | −0,0237 (−0,0280) | −0,0961 (−0,0970) | −0,0210 (−0,0246) | −0,0446 (−0,0452) | không |
| Mẫu 20% (1.099 tài liệu) | 2,548 | 1,7 | 118,0 | – | 0,022 | −0,0153 (−0,0182) | −0,0167 (−0,0211) | −0,0086 (−0,0154) | −0,0090 (−0,0100) | không |
| Mẫu 40% (2.198 tài liệu) | 2,816 | 1,5 | 242,1 | – | 0,011 | −0,0044 (−0,0142) | −0,0075 (−0,0119) | −0,0051 (−0,0097) | −0,0050 (−0,0068) | không |
| Mẫu 60% (3.298 tài liệu) | 3,273 | 1,3 | 373,8 | – | 0,0060 | +0,0038 (−0,0011) | −0,0001 (−0,0039) | −0,0008 (−0,0044) | −0,0011 (−0,0038) | không |

Bộ nhớ đỉnh của S2 tham chiếu là 428,4 MiB, nhưng con số này phản ánh việc `golub_kahan_lanczos` cấp phát trước cơ sở cho trần 3.200 bước ($(m+n)\cdot3.200\cdot8$ byte); phần thực sự dùng sau 400 bước chỉ khoảng 51 MiB. Lấy mẫu cũng chịu cùng hiệu ứng (trần là số tài liệu mẫu), nên cột bộ nhớ của các dòng lấy mẫu chỉ so được với nhau.

### 1.3. Tập mở rộng (*k* = 800)

Một lượt (`results/n4/huong3.json`, khoá `mo_rong`). Tham chiếu thời gian: `svd_lsa` (S2 ở *k* = 800, 2.150 bước) mất 261,5 s, một lần; bộ nhớ đỉnh của nó không đo trong lượt này. Bản chính xác: L1 nDCG@10 0,1176, R@100 0,1279; H2 0,1372 và 0,1382; T1 0,1117 và 0,1097. Cột như bảng 1.2; L1 ở *k* = 800, H2 ở *k* = 100 cắt từ cùng một SVD.

| Phương pháp | Giây (trung vị) | Nhanh hơn S2 ở *k* = 800 | Bộ nhớ đỉnh (MiB) | Sai số σ | Vượt tối ưu | L1 nDCG@10 | L1 R@100 | H2 nDCG@10 | H2 R@100 | Đạt ở mọi seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| S3, *q* = 0 | 4,894 | 53,4 | 499,3 | 0,401 | 0,136 | +0,0077 (+0,0063) | −0,0031 (−0,0044) | −0,0004 (−0,0011) | −0,0074 (−0,0090) | không |
| S3, *q* = 2 | 13,790 | 19,0 | 572,3 | 0,123 | 0,017 | +0,0023 (+0,0014) | +0,0033 (+0,0030) | −0,0001 (−0,0005) | −0,0003 (−0,0007) | L1, H2 |
| S3, *q* = 4 | 29,311 | 8,9 | 572,3 | 0,065 | 0,0054 | +0,0011 (+0,0008) | +0,0018 (+0,0012) | +0,0001 (0,0000) | −0,0001 (−0,0002) | L1, H2 |
| S6, *b* = 60, *q* = 18 | 15,942 | 16,4 | 776,2 | 0,368 | 0,027 | +0,0029 (+0,0023) | +0,0035 (+0,0028) | 0,0000 (0,0000) | 0,0000 (0,0000) | L1, H2 |
| JL, *d* = 100 | 0,135 | 1938,5 | 33,8 | – | – | −0,0835 (−0,0874) | −0,1016 (−0,1026) | −0,0160 (−0,0168) | −0,0408 (−0,0428) | không |
| JL, *d* = 300 | 0,492 | 531,1 | 100,9 | – | – | −0,0415 (−0,0430) | −0,0795 (−0,0807) | −0,0131 (−0,0143) | −0,0347 (−0,0358) | không |
| JL, *d* = 800 | 1,107 | 236,2 | 268,7 | – | – | −0,0162 (−0,0190) | −0,0510 (−0,0522) | −0,0114 (−0,0125) | −0,0298 (−0,0306) | không |
| Mẫu 20% (2.335 tài liệu) | 140,292 | 1,9 | 631,2 | – | 0,085 | −0,0063 (−0,0089) | −0,0023 (−0,0068) | −0,0058 (−0,0072) | −0,0076 (−0,0088) | không |
| Mẫu 40% (4.671 tài liệu) | 198,467 | 1,3 | 875,3 | – | 0,047 | −0,0026 (−0,0045) | +0,0024 (+0,0016) | −0,0029 (−0,0037) | −0,0035 (−0,0039) | không |
| Mẫu 60% (7.006 tài liệu) | 231,108 | 1,1 | 954,7 | – | 0,025 | −0,0008 (−0,0034) | +0,0023 (+0,0018) | −0,0016 (−0,0023) | −0,0019 (−0,0027) | không |

S2 trên mẫu chạy 1.850 bước (mẫu 20%), 2.050–2.100 bước (40%) và 2.100–2.150 bước (60%), gần bằng S2 trên cả kho (2.150 bước), và đều hội tụ.

### 1.4. Nhận xét

**JL không thay được LSA và cũng không bằng TF-IDF.** Ở cả hai tập và mọi *d*, JL làm L1 giảm mạnh: nDCG@10 giảm 0,024–0,128 ở tập chính và 0,016–0,084 ở tập mở rộng; R@100 giảm 0,05–0,14. So với T1 (TF-IDF cosine, chính đại lượng JL xấp xỉ), JL vẫn kém: *d* = 800 thấp hơn T1 0,014 (tập chính) và 0,010 (tập mở rộng) nDCG@10, 0,033 R@100 ở cả hai tập; *d* nhỏ hơn thì kém hơn nữa. Điều này khớp với lý thuyết: JL giữ tích vô hướng với nhiễu cỡ $1/\sqrt d$, nên chỉ là TF-IDF có nhiễu; nó không gom các từ cùng chủ đề như LSA. Thăm dò (đề cương 5.6d) cũng thấy JL *d* = 300 có R@100 thấp hơn LSA cùng số chiều. Kết quả này tách được hai tác dụng: lợi ích của LSA trên các tập này **không** đến từ việc giảm chiều, mà từ cấu trúc ngữ nghĩa do SVD tìm ra. H2 bị ảnh hưởng ít hơn L1 (nDCG@10 giảm 0,011–0,028), vì phần BM25 vẫn giữ nguyên.

**Lấy mẫu rồi folding-in không có lợi.** Ở tập chính, mẫu 20–60% chỉ nhanh hơn S2 ở *k* = 100 từ 1,3 đến 1,7 lần, mà không mẫu nào đạt ngưỡng ở mọi seed (mẫu 60%: L1 nDCG@10 trung bình +0,004 nhưng seed kém nhất −0,001, R@100 seed kém nhất −0,004). Ở tập mở rộng (*k* = 800), mẫu 20% vẫn tốn 140 s (S2 trên mẫu cần 1.850 bước, gần bằng 2.150 bước trên cả kho), chỉ nhanh hơn 1,9 lần, và ở mọi tỉ lệ mẫu đều có seed làm nDCG@10 hoặc R@100 của H2 giảm quá 0,002 (seed kém nhất −0,0023 đến −0,0088). Giải thích theo cấu trúc thuật toán (chưa đo tách thời gian từng phần): chi phí của S2 có phần lớn là tái trực giao $O((m+n)j)$ mỗi bước, với $m$ (số từ) giữ nguyên khi lấy mẫu tài liệu, và số bước $j$ phụ thuộc *k* và phổ chứ không phụ thuộc nhiều vào số tài liệu. Mặt khác, các chủ đề chỉ có ở tài liệu ngoài mẫu không góp vào $U_k$. Bộ nhớ đỉnh tăng theo tỉ lệ mẫu do cấp phát trước theo trần bước.

**SVD ngẫu nhiên: kết luận phụ thuộc *k*.** Ở tập chính (*k* = 100), S3 không đạt ngưỡng với *q* nào. *q* = 0 mất nhiều chất lượng (L1 R@100 −0,065). *q* = 2 và *q* = 4 lại làm nDCG@10 của L1 **tăng** (+0,006 và +0,003) nhưng R@100 giảm, và có seed giảm quá 0,002 (*q* = 4: R@100 của L1 −0,0028, của H2 −0,0021). Ở tập mở rộng (*k* = 800), S3 *q* = 2 và *q* = 4 đạt ngưỡng ở mọi seed và nhanh hơn S2 19 và 8,9 lần, dù sai số σ còn 12% và 6,5%. Block Krylov S6 cũng đạt ngưỡng ở tập mở rộng (nhanh hơn 16 lần), và ở tập chính đạt với H2 nhưng có một seed làm nDCG@10 của L1 giảm 0,0025 (đúng như chương 17, mục 3.2). Chênh của H2 ở tập mở rộng với S6 bằng 0: 100 bộ ba đầu của S6 đã hội tụ, sai số σ lớn (37%) nằm ở các bộ ba gần 800.

Ở tập mở rộng, nhiều phương pháp xấp xỉ cho L1 cao hơn bản chính xác (S3 *q* = 0 tăng nDCG@10 0,008 nhưng giảm R@100; S6 tăng cả hai khoảng 0,003). Đây là thêm một ví dụ cho nhận xét của đề cương 5.6c: xấp xỉ $A_k$ tốt hơn không đồng nghĩa tìm kiếm tốt hơn. Giả thuyết (chưa kiểm chứng): khi các hướng đuôi chưa hội tụ, không gian con lệch về phía các hướng có năng lượng lớn hơn, làm thay đổi trọng số tương đối giữa các chủ đề. Các mức tăng này nhỏ, chỉ trên truy vấn phát triển, sau khi cấu hình đã khoá; chúng không phải căn cứ để đổi thuật toán.

**Kết luận hướng 3.** Không tối ưu nào của hướng 3 đạt ngưỡng ở **cả hai** tập. JL và lấy mẫu bị loại ở mọi cấu hình. S3 (*q* ≥ 2) và S6 chỉ đạt ở tập mở rộng, nơi *k* = 800 làm S2 rất đắt (261,5 s) và cũng là nơi chúng có lợi nhất (16–19 lần). Vì vậy N5 (mục 4) dùng S6 cho tập mở rộng như một biến thể, và đo thêm S4 ARPACK (chính xác) để so.

## 2. Hướng 4: tối ưu phép toán ma trận

Số liệu: `results/n4/huong4.json`, một lượt mỗi tập. Tập chính được chạy hai lượt: lượt 1 (log 04:01) chưa có biến thể "truy vấn đặc"; script được bổ sung biến thể đó rồi chạy lại toàn bộ tập chính (lượt 2, log 05:49), và json giữ lượt 2. Các bảng dưới chỉ dùng số của lượt 2 (tập chính) và lượt duy nhất của tập mở rộng; số của lượt 1 chỉ được nhắc trong lời bình để cho thấy độ dao động.

### 2.1. Truy vấn theo lô

Điểm LSA của mọi truy vấn phát triển với mọi tài liệu ($S=\hat Z\hat D^T$, $\hat Z$ là truy vấn đã chiếu và chuẩn hoá, $\hat D$ là toạ độ tài liệu đã chuẩn hoá). "Từng truy vấn" là vòng lặp Python: với mỗi truy vấn $q$, $z=U_k^Tq$, chuẩn hoá, $s=\hat Dz$ (hai phép nhân ma trận–vector). "Theo lô" là một phép nhân thưa × đặc $Q^TU_k$ rồi một `gemm`. Mỗi cách đo với ma trận truy vấn thưa (CSC, như mã chấm) và đặc. Từng truy vấn: trung vị 3 lần; theo lô và `LSA.diem` của mã chấm: trung vị 7 lần; cả hai sau 1 lần khởi động.

| Tập, *k* | Từng truy vấn, $Q$ thưa | Từng truy vấn, $Q$ đặc | Theo lô, $Q$ thưa | Theo lô, $Q$ đặc | `LSA.diem` (mã chấm) | Hệ số (thưa; đặc) |
|---|---:|---:|---:|---:|---:|---:|
| Chính, 100 (500 × 5.496) | 1.508 ms (772–2.124) | 580 ms | 15,0 ms | 49,8 ms | 27,4 ms | 101; 11,7 |
| Mở rộng, 100 (1.000 × 11.677) | 2.532 ms | 2.259 ms | 52,3 ms | 143,7 ms | 61,0 ms | 48; 15,7 |
| Mở rộng, 800 | 16.398 ms | 15.690 ms | 252,5 ms | 614,4 ms | 243,8 ms | 65; 25,5 |

Hai cách cho cùng điểm (lệch lớn nhất $1{,}2\times10^{-15}$) và cùng top 100 ở mọi truy vấn; theo lô trùng hoàn toàn với `LSA.diem` của mã chấm (lệch 0). Hệ số "thưa" (48–101 lần) gồm cả chi phí Python của việc cắt từng cột của ma trận thưa; hệ số "đặc" (12–26 lần) gần hơn với lợi ích của riêng BLAS-3 so với BLAS-2: một `gemm` đọc $\hat D$ một lần cho mọi truy vấn và dùng 4 luồng, còn 500–1.000 phép `gemv` đọc lại $\hat D$ cho mỗi truy vấn. Theo lô với $Q$ đặc chậm hơn với $Q$ thưa 2,4–3,3 lần vì $Q^TU_k$ đặc nhân cả các số 0 (mỗi truy vấn chỉ có vài chục từ trên 11.220–20.623). Mã chấm đã dùng theo lô với $Q$ thưa, nên tối ưu này **đã có sẵn** trong cấu hình khoá.

Độ dao động của lượt 2 ở tập chính lớn (từng truy vấn thưa 772–2.124 ms); lượt 1 cùng phép đo cho 555 ms so với 11,1 ms theo lô (50 lần). Hệ số giữa các lượt vì vậy chỉ tin được ở bậc độ lớn: theo lô nhanh hơn từng truy vấn **hàng chục lần**.

### 2.2. `argpartition` so với sắp xếp đầy đủ

Lấy top 100 từ ma trận điểm L1 (500 × 5.496 ở tập chính; 1.000 × 11.677 ở tập mở rộng), cùng quy tắc hoà của mã chấm (điểm giảm dần, hoà thì theo `khoa_hoa` tăng). `argpartition` và partition từng hàng: trung vị 7 lần; sắp xếp đầy đủ: trung vị 3 lần.

| Cách | Tập chính (ms) | Tập mở rộng (ms) | Cùng kết quả với mã chấm |
|---|---:|---:|---|
| `argpartition` trên cả ma trận, rồi sắp 100 phần tử (`retrieval.top_k`, mã chấm) | **27,3** | **89,6** | (tham chiếu) |
| Partition từng hàng (vòng lặp) | 37,3 | 81,8 | có |
| Sắp xếp đầy đủ từng hàng, có quy tắc hoà (`lexsort`) | 282,4 | 1.329,6 | có |
| `np.argsort` cả ma trận, không xử lý hoà | 146,4 | 704,5 | không: 2 hàng (chính), 1 hàng (mở rộng) khác |

Sắp xếp đầy đủ có quy tắc hoà chậm hơn `argpartition` 10 lần (tập chính) và 15 lần (tập mở rộng). Độ phức tạp $O(n\log n)$ so với $O(n+k\log k)$ giải thích vì sao sắp xếp đầy đủ chậm hơn, nhưng không giải thích được hệ số tăng từ 10 lên 15 lần ($\log n$ chỉ tăng khoảng 9% từ 5.496 lên 11.677); phần chênh có thể do dao động hoặc do chi phí vòng lặp Python theo từng hàng (1.000 hàng so với 500), chưa đo tách. `np.argsort` nhanh hơn `lexsort` nhưng cho kết quả khác ở các truy vấn có điểm hoà quanh hạng 100, nên không dùng được nếu muốn tái lập. Mã chấm đã dùng `argpartition`; tối ưu này cũng **đã có sẵn**.

### 2.3. CholeskyQR2 trên ma trận của hai tập

QR của $Y=AG$ ($G$ Gauss, *l* = *k* + 20 cột) như trong S3. Trung vị 7 lần sau 1 lần khởi động. Số điều kiện của $Y$ nhỏ (2,1–6,4), nên CholeskyQR2 luôn thành công, không lần nào quay về Householder.

| Tập, cỡ $Y$ | Householder (ms) | CholeskyQR2 không kiểm (ms) | CholeskyQR2 có kiểm trực giao (ms) | Hệ số (có kiểm) | Mất trực giao (Householder; CQR2) |
|---|---:|---:|---:|---:|---|
| Chính, 11.220 × 120 | 121,2 | 37,4 | 42,7 | 2,8 | $8{,}9\times10^{-16}$; $6{,}7\times10^{-16}$ |
| Mở rộng, 20.623 × 120 | 298,2 | 50,8 | 58,0 | 5,1 | $8{,}9\times10^{-16}$; $8{,}9\times10^{-16}$ |
| Mở rộng, 20.623 × 820 | 1.928,3 | 897,4 | 1.062,0 | 1,8 | $1{,}3\times10^{-15}$; $1{,}1\times10^{-15}$ |

Thay QR trong S3 (*q* = 2, *p* = 20; 6 phép QR mỗi lần chạy; seed 0–4, hai bản chạy xen kẽ cùng seed):

| Tập, *k* | S3 Householder (s) | S3 CholeskyQR2 (s) | Hệ số | Lệch σ giữa hai bản | Top 100 của L1 trùng | Quay về Householder |
|---|---:|---:|---:|---:|---|---|
| Chính, 100 | 1,56 (0,90–3,46) | 0,46 (0,41–1,37) | 3,4 | $2{,}6\times10^{-15}$ | 5/5 seed | 0 lần |
| Mở rộng, 800 | 15,16 (12,55–22,89) | 10,36 (9,84–10,87) | 1,5 | $2{,}7\times10^{-15}$ | 5/5 seed | 0 lần |

CholeskyQR2 cho cùng kết quả với Householder đến sai số máy, nên chỉ số truy hồi trùng hoàn toàn. Mức lợi giảm khi khối rộng hơn (5,1 lần ở 120 cột, 1,8 lần ở 820 cột cùng tập): khi *l* lớn, các phép BLAS-3 của Householder dạng khối cũng hiệu quả, còn CholeskyQR2 phải tính $Y^TY$ cỡ $l^2m$ hai lần. Ở tập mở rộng, S3 chỉ nhanh hơn 1,5 lần. Ước tính thô (chưa đo tách): S3 với *q* = 2 có 6 phép QR, một nửa cỡ 20.623 × 820 (Householder 1,93 s mỗi phép) và một nửa cỡ 11.677 × 820, nên QR chiếm khoảng một nửa đến 60% trong 15,16 s; thay bằng CholeskyQR2 (1,06 s ở cỡ 20.623 × 820) dự đoán tiết kiệm khoảng 4–5 s, phù hợp với hiệu đo được 4,8 s. Vậy QR vẫn chiếm phần lớn thời gian; S3 chỉ nhanh hơn 1,5 lần vì riêng CholeskyQR2 chỉ nhanh hơn Householder 1,8 lần ở khối 820 cột. Ở N10 (mục 3), ma trận cao hơn nhiều (157.173 hàng), QR chiếm phần lớn thời gian, nên lợi ích lớn hơn (5,4 lần cho S3, 10–12 lần cho riêng QR). Lượt 2 ở tập chính có dao động lớn (Householder 0,90–3,46 s); lượt 1 cho 0,484 so với 0,336 s (1,4 lần). Trong script, với mỗi seed bản Householder luôn chạy trước bản CholeskyQR2 và không có lần khởi động riêng, nên lần chậm nhất (3,46 s) có thể do chạy lạnh và thứ tự chạy có thể thiên lệch nhẹ có lợi cho CholeskyQR2. Vì vậy chỉ kết luận CholeskyQR2 nhanh hơn trong S3 ở tập chính (1,4–3,4 lần tuỳ lượt), không kết luận hệ số chính xác.

## 3. N10: các hướng bổ sung trên ma trận 103 GB

Ma trận là $W=C^{1/2}A$ của N9 (chương 11): tiêu đề của toàn bộ 103 GB sau khi gộp bản sao, 157.173 hàng (bộ DOI, loại, tiêu đề) × 39.339 cột (từ), nnz 1.062.415, CSR 12,8 MiB. SHA-256 của ba mảng CSR trùng ngày 8, nên đây đúng là ma trận của bản thăm dò `20_do_huong_toi_uu.py`, nơi có các số 🔢 của đề cương 5.6j. Phần này không dùng truy vấn hay nhãn. Toàn bộ phần 3.1–3.4 thuộc **một lượt** (`results/n10/n10.json`, các khoá `spmm`, `qr`, `dieu_kien`, `svd`), trừ các bảng ghi "lượt 2" và bảng Frequent Directions của lượt 3 (khoá `fd_lai`).

### 3.1. Nhân ma trận thưa với khối vector (SpMM) và float32

$WQ$ với $Q$ trực chuẩn cỡ 39.339 × 120 (seed 3). Trung vị 7 lần sau 2 lần khởi động; kết quả mọi cách trùng nhau (lệch 0 với float64, lệch tương đối $1{,}8\times10^{-7}$ với float32).

| Cách nhân | ms (trung vị; min–max) | 🔢 thăm dò (ms) |
|---|---:|---:|
| Từng cột (120 phép nhân ma trận–vector) | 871 (763–938) | 676 |
| Một khối (SpMM), float64 | 174 (156–291) | 105 |
| Một khối, float32 | 68 (67–79) | 62 |
| Chia hàng 2 / 4 / 8 luồng, float64 | 154 / 141 / 173 | 124 / 103 / 107 |

Một khối nhanh hơn từng cột 5,0 lần: SpMM đọc mỗi phần tử khác 0 của $W$ một lần cho cả 120 vector (dữ liệu nằm trong cache), còn 120 phép nhân ma trận–vector đọc lại $W$ 120 lần. float32 nhanh hơn float64 2,6 lần vì nửa số byte phải đọc. Chia hàng thành 2–8 phần chạy trên các luồng Python: ở lượt 1, chia 4 luồng (141 ms, 131–149 ms) nhanh hơn một khối một luồng (174 ms, 156–291 ms) khoảng 1,2 lần, khoảng min–max không chồng nhau; chia 2 và 8 luồng không nhanh hơn rõ. Ở lượt 2 (dưới), mọi cách chia đều chậm hơn một khối. Kết luận: chia luồng Python không cho lợi ổn định.

**Lượt 2** (`spmm_lan2`, chạy lại phần SpMM sau khoảng 2 giờ, cùng điều kiện máy, cùng giao thức) để kiểm độ ổn định, vì số tuyệt đối của lượt 1 cao hơn 🔢:

| Cách nhân | ms (trung vị; min–max), lượt 2 |
|---|---:|
| Từng cột | 1.054 (939–1.237) |
| Một khối, float64 | 144 (124–344) |
| Một khối, float32 | 90 (84–197) |
| Chia hàng 2 / 4 / 8 luồng | 277 / 206 / 322 |

Lượt 2 cho hệ số khối/từng cột 7,3 lần và float32/float64 1,6 lần. Hai lượt cùng kết luận: một khối nhanh hơn từng cột 5–7 lần, float32 nhanh hơn 1,6–2,6 lần, chia luồng Python không nhanh hơn (ở lượt 2 còn chậm hơn). Thời gian tuyệt đối của một khối float64 (144–174 ms) cao hơn 🔢 105 ms ở cả hai lượt; xem mục 6.

### 3.2. QR của khối cao gầy: Householder, CholeskyQR2, TSQR

$Y=WG$ (157.173 × 120, $G$ Gauss seed 9, số điều kiện 1,5) và $Y_x=YP_1\,\mathrm{diag}(1,\dots,10^{-10})\,P_2$ với $P_1,P_2$ trực giao ngẫu nhiên (số điều kiện đo được $1{,}0\times10^{10}$), như bản thăm dò. Trung vị 7 lần sau 1 lần khởi động. "Mất trực giao" là $\|Q^TQ-I\|_{\max}$.

| Cách | $Y$: giây (min–max) | Mất trực giao | $Y_x$ ($\kappa=10^{10}$): giây | Mất trực giao | 🔢 ($Y$ / $Y_x$) |
|---|---:|---:|---:|---:|---|
| Householder (`scipy.linalg.qr`) | 4,93 (4,73–5,12) | $1{,}6\times10^{-15}$ | 4,97 | $2{,}0\times10^{-15}$ | 5,46 / 5,36 s |
| Householder (`numpy.linalg.qr`, như thăm dò) | 6,37 (5,19–6,93) | $1{,}6\times10^{-15}$ | 5,13 | $1{,}6\times10^{-15}$ | |
| CholeskyQR2, không quay về | 0,48 (0,34–0,62) | $1{,}3\times10^{-15}$ | **thất bại** (`potrf` báo ma trận con chính cấp 92 không xác định dương) | – | 0,55 s / thất bại |
| CholeskyQR2 có kiểm trực giao và quay về | 0,40 (0,38–0,50) | $1{,}3\times10^{-15}$ | 3,98 (quay về Householder) | $2{,}0\times10^{-15}$ | |
| TSQR 8 khối, BLAS 4 luồng | 4,61 (3,70–4,96) | $1{,}6\times10^{-15}$ | 3,96 | $1{,}6\times10^{-15}$ | 5,79 / 6,23 s |
| TSQR 4 khối, BLAS 1 luồng mỗi khối | 5,00 (4,89–6,97) | $1{,}9\times10^{-15}$ | 5,36 | $1{,}8\times10^{-15}$ | |

Trên $Y$, CholeskyQR2 nhanh hơn Householder 10–12 lần (4,93 so với 0,48 s không kiểm, 0,40 s có kiểm; thăm dò 10 lần), với độ trực giao ngang nhau. Bản có kiểm trực giao phải nhân thêm $Q^TQ$ (một `gemm` 120 × 157.173 × 120) nhưng lại có trung vị thấp hơn bản không kiểm (0,40 so với 0,48 s): hai số nằm trong khoảng dao động của nhau (0,34–0,62 s), nên không kết luận bản nào nhanh hơn. Trên $Y_x$, Cholesky của $Y^TY$ thất bại vì ma trận Gram có số điều kiện $\kappa^2\approx10^{20}$, vượt $1/u\approx10^{16}$, nên mất tính xác định dương trong số học máy. Hàm `cholesky_qr2` bắt lỗi, quay về Householder và trả $Q$ trực giao $2{,}0\times10^{-15}$, dưới ngưỡng $10^{-12}$ của đề cương 5.5. Khi quay về, thời gian là Householder cộng phần Cholesky thất bại; trung vị 3,98 s thấp hơn lần đo Householder riêng (4,97 s) trong cùng lượt, tức dao động giữa các phép đo nối tiếp còn lớn hơn phần chi phí thêm.

Vì sao Householder chậm như vậy: QR Householder của LAPACK (`geqrf`) xử lý từng dải cột; phần phân rã dải là phép toán ma trận–vector trên toàn bộ 157.173 hàng, giới hạn bởi băng thông bộ nhớ. CholeskyQR2 chỉ gồm $Y^TY$ (`syrk`/`gemm`), Cholesky của ma trận 120 × 120 và giải tam giác nhiều vế (`trsm`), đều là BLAS-3. Đây là giải thích theo lý thuyết; chương này không đo tách thời gian từng bước của `geqrf`.

TSQR không nhanh hơn Householder rõ rệt trên máy này: 4,61 so với 4,93 s trên $Y$ (khoảng min–max chồng nhau), và chậm hơn CholeskyQR2 khoảng 10 lần. Cho mỗi khối 1 luồng BLAS (song song bằng 4 luồng Python) cũng không nhanh hơn (5,00 s). Như đề cương 4.12 dự đoán, TSQR chỉ có lợi khi chia khối qua nhiều máy, GPU, hoặc khi dữ liệu không vừa bộ nhớ. Ưu điểm của nó là ổn định: trên $Y_x$ vẫn trực giao $1{,}6\times10^{-15}$.

**Quét số điều kiện** (`dieu_kien`, hình `results/n10/n10_qr_dieu_kien.png`): cùng $Y$, nhân thêm số điều kiện $\kappa$.

| $\kappa$ (đo) | CholeskyQR một lần | CholeskyQR2 không quay về | CholeskyQR2 có quay về |
|---|---:|---:|---|
| 1,5 | $2{,}7\times10^{-15}$ | $1{,}1\times10^{-15}$ | CholeskyQR2, $1{,}1\times10^{-15}$ |
| $1{,}0\times10^{2}$ | $2{,}1\times10^{-13}$ | $2{,}0\times10^{-15}$ | CholeskyQR2, $2{,}0\times10^{-15}$ |
| $1{,}0\times10^{4}$ | $1{,}0\times10^{-9}$ | $2{,}9\times10^{-15}$ | CholeskyQR2, $2{,}9\times10^{-15}$ |
| $1{,}0\times10^{6}$ | $1{,}2\times10^{-5}$ | $2{,}4\times10^{-15}$ | CholeskyQR2, $2{,}4\times10^{-15}$ |
| $1{,}0\times10^{7}$ | $8{,}9\times10^{-4}$ | $2{,}1\times10^{-15}$ | CholeskyQR2, $2{,}1\times10^{-15}$ |
| $1{,}0\times10^{8}$ | 0,11 | $2{,}0\times10^{-15}$ | CholeskyQR2, $2{,}0\times10^{-15}$ |
| $1{,}0\times10^{9}$ | thất bại | thất bại | quay về Householder, $1{,}6\times10^{-15}$ |
| $1{,}0\times10^{10}$ | thất bại | thất bại | quay về Householder, $2{,}0\times10^{-15}$ |
| $1{,}0\times10^{12}$ | thất bại | thất bại | quay về Householder, $1{,}6\times10^{-15}$ |

CholeskyQR một lần mất trực giao tăng đúng theo $\kappa^2u$ (từ $10^{-13}$ ở $\kappa=10^2$ đến 0,11 ở $10^8$). Lần lặp thứ hai đưa mọi trường hợp chạy được về cỡ $10^{-15}$. Cholesky bắt đầu thất bại ở khoảng $10^9$, phù hợp với lý thuyết: thất bại khi $\kappa^2u\gtrsim1$, tức $\kappa\gtrsim u^{-1/2}\approx10^8$ [21]. Vậy số 🔢 "thất bại ở $10^{10}$" đúng, nhưng ngưỡng thật trên ma trận này nằm giữa $10^8$ và $10^9$. Trên ma trận quét, không trường hợp nào để Cholesky chạy được mà $Q$ lại không trực giao, nên nhánh "quay về vì mất trực giao" của hàm chưa được kích hoạt bởi dữ liệu thật; nhánh này chỉ được kiểm bằng `tests/test_toi_uu.py`.

### 3.3. SVD *k* = 100: thay QR trong SVD ngẫu nhiên, Block Krylov, Frequent Directions

Tham chiếu: ARPACK (`src.svd.s4_arpack`, tol 0) một lần, 16,5 s; năng lượng giữ lại 10,75% và $\sigma_{100}/\sigma_1=0{,}3905$, trùng 🔢 (10,75%; 0,390). S3 và S6 chạy seed 0–4, báo trung vị thời gian và trung bình sai số qua seed. "Vượt tối ưu" là $\|W-\tilde W_k\|_F/\|W-W_k\|_F-1$. Với S3 và S6, xấp xỉ trả về là $\tilde U_k\tilde\Sigma_k\tilde V_k^T=\tilde U_k\tilde U_k^TW$ (vì $\tilde U_k$ nằm trong không gian của cơ sở và $\tilde\Sigma_k\tilde V_k^T=\tilde U_k^TW$), nên sai số tính bằng $\|W\|_F^2-\|\tilde U_k^TW\|_F^2$, và cũng bằng $\|W\|_F^2-\sum_{i\le k}\tilde\sigma_i^2$ như cách đo của thăm dò. Frequent Directions **không** thuộc dạng này; nó được đo riêng ở bảng sau.

| Phương pháp | Thời gian (s) | Vượt tối ưu | $\sigma$ lệch nhiều nhất | Cột nhân | 🔢 (thời gian; vượt; $\sigma$ lệch) |
|---|---:|---:|---:|---:|---|
| S3 *l* = 120, *q* = 2, QR Householder | 15,07 (14,92–18,53) | 0,41% | 10,2% | 720 | 17,5 s; 0,42%; 10,0% |
| S3 *l* = 120, *q* = 2, **CholeskyQR2** | **2,79** (2,74–3,10) | 0,41% | 10,2% | 720 | – |
| S6 *b* = 20, *q* = 18 (`src.svd.block_krylov`) | 20,35 (18,89–25,57) | 0,0007% | 0,17% | 1.120 | 6,7 s; 0,0005%; 0,12% |

**Frequent Directions** (FD, tất định, mỗi cấu hình một lần). Xấp xỉ FD trả về là kết quả Rayleigh–Ritz trên không gian hàng của phác thảo: $U_k\Sigma_k(PW_k)^T=U_kU_k^TWPP^T$, với $P$ cơ sở trực chuẩn của các hàng của $B$. Sai số của nó là $\|W\|_F^2-\sum_{i\le k}\sigma_i^2$ (vì $\langle W,X\rangle=\|X\|_F^2$ với $X$ này; kiểm bằng `tests/test_toi_uu.py`), đúng cách đo của bản thăm dò. Phép chiếu $U_kU_k^TW$ có sai số nhỏ hơn, vì bỏ qua phần $\|U_k^TW(I-PP^T)\|_F^2$. Hai lượt đo đầu (`svd`, `fd_khoi2000`) đã ghi nhầm sai số chiếu; vì vậy FD được đo lại trong một lượt riêng (lượt 3, khoá `fd_lai`), ghi cả hai độ đo, với tham chiếu ARPACK trong cùng lượt (17,1 s).

| Cấu hình (lượt 3) | Tổng (s) | Chậm hơn ARPACK cùng lượt | Vượt tối ưu của xấp xỉ RR | (Sai số chiếu lên $U_k$) | $\sigma$ lệch (sau RR) | $\sigma$ lệch (phác thảo) | Số lần co | $\sum\delta/\|W\|_F^2$ | 🔢 (thời gian; vượt; $\sigma$ lệch) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *l* = 120, khối 120 | 203,6 | 11,9 lần | 3,54% | (2,38%) | 69,3% | 95,1% | 1.310 | 0,57% | – |
| *l* = 400, khối 400 | 299,3 | 17,5 lần | 1,56% | (0,87%) | 30,7% | 91,6% | 393 | 0,17% | – |
| *l* = 120, khối 2.000 | 219,3 | 12,8 lần | 1,48% | (1,01%) | 46,6% | 95,6% | 79 | 0,14% | 192,8 s; 1,17%; 30,9% |
| *l* = 400, khối 2.000 | 385,3 | 22,5 lần | 0,195% | (0,098%) | 8,8% | 80,0% | 79 | 0,084% | 431,2 s; 0,099%; 5,9% |

FD tất định: sai số chiếu và $\sigma$ lệch của lượt 3 trùng từng chữ số với lượt 1 (khối = *l*) và lượt 2 (khối 2.000). Thời gian thì dao động giữa các lượt: ở lượt 1, khối = *l* mất 121,4 s (*l* = 120) và 231,4 s (*l* = 400) với ARPACK 16,5 s (chậm hơn 7,4 và 14 lần); ở lượt 2, khối 2.000 mất 244,5 s và 354,1 s với ARPACK 31,1 s (chậm hơn 7,9 và 11,4 lần). Thời gian ARPACK trên cùng ma trận dao động 16,5–31,1 s giữa ba lượt, nên chỉ so FD với ARPACK trong cùng lượt: **FD chậm hơn 7–22 lần tuỳ lượt và cấu hình**.

Với khối 2.000 hàng, FD chỉ co 79 lần thay vì 1.310 hay 393 lần, tổng lượng bị trừ $\sum\delta$ nhỏ hơn (0,14% so với 0,57% của $\|W\|_F^2$ ở *l* = 120; 0,084% so với 0,17% ở *l* = 400) và sai số giảm theo (3,54% → 1,48%; 1,56% → 0,195%), cùng chiều với cận của Liberty [60] (cận đó chặn $\|W^TW-B^TB\|_2$ bởi $\sum\delta$, không phải trực tiếp sai số xấp xỉ, và tỉ lệ giảm của hai đại lượng không bằng nhau). Đổi lại, mỗi lần co phải tính phân rã trị riêng của Gram cỡ $(l+2.000)^2$, nên thời gian không giảm.

**So với 🔢.** Với cùng độ đo (sai số của xấp xỉ RR) và cùng cỡ khối, bản FD ở đây kém chính xác hơn bản thăm dò: *l* = 400 vượt 0,195% so với 0,099% (gấp 2 lần), *l* = 120 vượt 1,48% so với 1,17%; $\sigma$ lệch cũng lớn hơn (8,8% so với 5,9%; 46,6% so với 30,9%). Lượt 1–2 (khoá `svd`, `fd_khoi2000` trong `n10.json`) ghi sai số chiếu lên $U_k$ (0,098% với *l* = 400, khối 2.000); việc con số này gần 🔢 0,099% chỉ là ngẫu nhiên, vì 🔢 là sai số của xấp xỉ RR. Đã đối chiếu với mã thăm dò `20_do_huong_toi_uu.py`: cùng quy tắc co ($\delta=w_{l+1}$), cùng cỡ khối, cùng thứ tự hàng (SHA của ma trận trùng), cùng cách tính sai số và $\sigma$ lệch. Khác biệt còn lại trong mã: bản thăm dò lập đủ Gram $[B;X][B;X]^T$, bản ở đây dùng $BB^T$ đường chéo; và QR trong Rayleigh–Ritz bằng `scipy` thay vì `numpy`. Khác biệt về Gram khó là nguyên nhân: các hàng của $B$ trực giao về lý thuyết, và một phép thử trên ma trận ngẫu nhiên 20.000 × 800 (*l* = 100, khối 100 và 1.000) cho phần ngoài đường chéo của $BB^T$ cỡ $10^{-16}$ và vượt tối ưu của hai cách trùng đến chữ số cuối (chưa đo trên chính $W$). Các khả năng khác, chưa kiểm: số 🔢 có thể đến từ một lần chạy khác với lần được ghi (đề cương 5.6j nói có một lần chạy bị dừng giữa chừng), hoặc ma trận hay thứ tự hàng mà bản thăm dò đưa vào FD khác với ở đây. Nguyên nhân chưa xác định.

**Thay QR trong cùng một thuật toán.** S3 với CholeskyQR2 cho cùng sai số với S3 Householder đến chữ số ghi trong bảng (cùng dãy số ngẫu nhiên) nhưng nhanh hơn 5,4 lần. Lượt này không ghi số lần quay về Householder trên $W$; trên ma trận của hai tập (mục 2.3) số lần quay về là 0 ở mọi seed. Hiệu thời gian, 12,3 s, chính là phần tiết kiệm được ở 6 phép QR cỡ 157.173 × 120 hoặc 39.339 × 120 mỗi lần chạy. Điều này đo trực tiếp nhận xét của đề cương 4.12 và 5.6j: "trong cùng một thuật toán, QR chiếm phần lớn thời gian". Các khối ở đây có số điều kiện nhỏ, vì mỗi khối là $A$ nhân với một cơ sở trực chuẩn, nên CholeskyQR2 an toàn.

**S6 chậm hơn thăm dò 3 lần.** Sai số của S6 trùng 🔢 (0,0007% so với 0,0005%; $\sigma$ lệch 0,17% so với 0,12%), nhưng thời gian là 20,4 s so với 6,7 s. Bản `src.svd.block_krylov` (ngày 8) làm nhiều việc hơn bản thăm dò ở mỗi khối: trực giao hoá hai lần với toàn bộ cơ sở cũ, QR có chọn trụ để bỏ cột suy biến, rồi chiếu và QR thêm một lần; bước Rayleigh–Ritz cuối có một QR Householder cỡ 39.339 × 400. Đây là giả thuyết về nguyên nhân; chương này chưa đo tách thời gian từng bước của S6.

**Frequent Directions** không nhanh hơn trên máy này và kém chính xác hơn mọi phương pháp có vòng lặp: chậm hơn ARPACK 7–22 lần (so trong cùng lượt), chậm hơn S3 dùng CholeskyQR2 hàng chục lần, sai số lớn hơn. Giá trị kỳ dị lấy thẳng từ phác thảo lệch 80–96%, vì mỗi lần co đều trừ $\delta$ khỏi mọi giá trị; Rayleigh–Ritz (một lượt thêm qua dữ liệu) giảm lệch xuống 9–69%. Ưu điểm duy nhất là chỉ cần **một** lượt qua các hàng và bộ nhớ phác thảo $O(lm)$ (36 MiB với *l* = 120, 120 MiB với *l* = 400), không phụ thuộc số hàng. Thời gian bản cài đặt Python chủ yếu ở phần phác thảo (196–369 s), Rayleigh–Ritz chỉ 8–21 s.

### 3.4. Kết luận N10

| Hướng | Nhanh hơn trên máy này? | Ghi chú |
|---|---|---|
| SpMM (một khối) thay từng cột | Có, 5,0 lần | Cùng kết quả |
| float32 cho SpMM | Có, 2,6 lần so với float64 khối | Sai số tương đối $1{,}8\times10^{-7}$ |
| Chia hàng theo luồng Python | Không ổn định (lượt 1: 4 luồng nhanh hơn 1,2 lần; lượt 2: mọi cách chia chậm hơn) | Xem lượt 2 |
| CholeskyQR2 thay Householder | Có, 10–12 lần | Thất bại từ $\kappa\approx10^9$; quay về Householder giữ trực giao $10^{-15}$ |
| CholeskyQR2 trong S3 | Có, 5,4 lần | Cùng sai số |
| TSQR | Không (ngang Householder, chậm hơn CholeskyQR2 khoảng 10 lần) | Ổn định ở $\kappa=10^{10}$ |
| Frequent Directions | Không (chậm hơn ARPACK 7–22 lần trong cùng lượt) | Một lượt, bộ nhớ $O(lm)$; tốt nhất (*l* = 400, khối 2.000) vượt 0,195%, kém bản thăm dò |

## 4. N5: cấu hình gộp

### 4.1. Định nghĩa

N5 gộp các tối ưu đã đạt ngưỡng ở chương 17 và mục 1–3, rồi **đo lại cả chuỗi trong cùng một lượt**; không nhân các hệ số tăng tốc riêng lẻ với nhau. Thành phần:

1. **Chỉ tính đúng $k_{can}$** bộ ba (hướng 2 theo nghĩa "không tính thừa"): mã chấm tính *k* = 800 rồi cắt về 100 ở tập chính; N5 dừng S2 ở *k* = 100 (cùng thuật toán, seed và dung sai).
2. **Thuật toán SVD** (hướng 3 và 6), ba lựa chọn: S2 (như khoá), S4 ARPACK (`src.svd.s4_arpack`: trị riêng của $A^TA$ qua toán tử, không lập ma trận, seed chỉ đổi vector đầu), S6 Block Krylov (*b* = 20, *q* = 18 ở tập chính; *b* = 60, *q* = 18 ở tập mở rộng, như mục 1).
3. **Nén khi chấm** (hướng 1, chương 17): toạ độ tài liệu int8 có thang theo hàng, $U_k$ và truy vấn float32, ma trận BM25 float32; truy vấn theo lô và `argpartition` (hướng 4, đã có sẵn trong mã chấm).

Mỗi SVD được chấm hai cách: "chỉ SVD" (chấm float64 như mã chấm) và "gộp" (chấm nén). Thời gian SVD là trung vị 5 seed (S4, S6) hoặc 3 lần (S2, tất định); thời gian chấm là trung vị 5 lần sau 1 lần khởi động, gồm chiếu truy vấn, điểm LSA của L1 và H2, chuẩn hoá điểm LSA, kết hợp và top-100 cho mọi truy vấn phát triển. Điểm BM25 và bản chuẩn hoá của nó được tính sẵn một lần ngoài phần đo (như ma trận lưu sẵn), cả ở bản float64 lẫn float32; vì vậy lợi ích tốc độ của BM25 float32 **chưa được đo**, chỉ có lợi ích bộ nhớ. Số liệu: `results/n5/n5.json`, một lượt mỗi tập.

### 4.2. Kết quả

Chênh chỉ số so với cấu hình khoá: trung bình qua seed (seed kém nhất trong ngoặc); "đạt" là không giảm quá 0,002 ở mọi seed, cho cả L1 và H2 (và T2 khi chấm BM25 bằng float32).

**Tập chính** (*k*<sub>can</sub> = 100; 500 truy vấn). Khoá: `svd_lsa` 139,1 s; S2 ở *k* = 100 3,46 s (3,41–4,11); chấm float64 154 ms.

| Cấu hình | SVD (s) | Chấm (ms) | SVD + chấm (s) | L1 nDCG@10 | L1 R@100 | H2 nDCG@10 | H2 R@100 | Đạt |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Khoá (`svd_lsa`, chấm float64) | 139,1 | 154 | 139,3 | 0 | 0 | 0 | 0 | – |
| Chỉ nén (SVD khoá) | – | 139 | – | −0,0000 | +0,0000 | +0,0004 | +0,0001 | có (T2 float32 trùng) |
| S2 ở *k*<sub>can</sub> + nén | 3,46 | 130 | 3,59 | −0,0000 | +0,0000 | +0,0004 | +0,0001 | có |
| **S4 ARPACK + nén** | **1,08** (0,98–1,34) | 138 | **1,22** | −0,0000 (mọi seed) | +0,0000 | +0,0004 | +0,0001 | **có** |
| S6 *b* = 20, *q* = 18 + nén | 1,16 (1,13–1,43) | 142 | 1,30 | −0,0007 (−0,0027) | +0,0002 (−0,0003) | +0,0006 (−0,0003) | −0,0001 (−0,0004) | không (L1) |

S4 cho cùng chỉ số với S2 ở mọi seed (lệch $<10^{-16}$ khi chấm float64): ARPACK hội tụ đến cùng không gian con. Cấu hình gộp tốt nhất ở tập chính là **S4 + chỉ tính *k* = 100 + nén**: SVD + chấm 1,22 s, so với 139,3 s của mã chấm (nhanh hơn khoảng 114 lần) và 3,59 s của S2 tính đúng *k* = 100. Phần lớn mức tăng đến từ "không tính thừa" (139,1 → 3,46 s, 40 lần); đổi S2 sang S4 thêm 3,2 lần.

**Tập mở rộng** (*k*<sub>can</sub> = 800 = $k_{\max}$; 1000 truy vấn). Khoá: `svd_lsa` 256,9 s (một lần; cũng chính là S2 ở *k*<sub>can</sub>); chấm float64 847 ms.

| Cấu hình | SVD (s) | Chấm (ms) | SVD + chấm (s) | L1 nDCG@10 | L1 R@100 | H2 nDCG@10 | H2 R@100 | Đạt |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Khoá (`svd_lsa`, chấm float64) | 256,9 | 847 | 257,8 | 0 | 0 | 0 | 0 | – |
| Chỉ nén (SVD khoá) | – | 578 | – | +0,0005 | +0,0001 | +0,0001 | −0,0001 | có |
| S4 ARPACK + nén | 156,3 (122,4–184,2) | 954 | 157,3 | +0,0005 (mọi seed) | +0,0001 | +0,0001 | −0,0001 | có |
| **S6 *b* = 60, *q* = 18 + nén** | **18,7** (14,9–24,0) | 811 | **19,5** | +0,0030 (+0,0022) | +0,0035 (+0,0028) | +0,0001 | −0,0001 | **có** |

Ở *k* = 800, ARPACK chỉ nhanh hơn S2 1,6 lần, còn S6 nhanh hơn 13,7 lần và đạt ngưỡng ở mọi seed. Vậy cấu hình gộp hiệu quả **phụ thuộc tập**: S4 ở tập chính (*k* nhỏ), S6 ở tập mở rộng (*k* lớn). Không có một cấu hình chung đạt ngưỡng ở cả hai tập mà vẫn nhanh nhất ở cả hai; S4 là cấu hình chung duy nhất vừa đạt ở cả hai tập vừa nhanh hơn S2 ở cả hai tập (vì nó chính xác), với SVD + chấm 1,22 s và 157 s. S2 *k*<sub>can</sub> + nén cũng đạt ở cả hai tập nhưng không nhanh hơn ở tập mở rộng.

Thời gian chấm nén trong bảng tập mở rộng dao động từ 578 đến 954 ms giữa các dòng, dù cả ba dòng cùng thực hiện đúng một phép tính trên dữ liệu cùng kích thước. Vậy độ dao động giữa các lần đo nối tiếp trong lượt này cỡ ±25%, lớn hơn hiệu của nén so với float64 (847 ms). Chương này **không** kết luận nén làm chấm nhanh hơn trên tập mở rộng; lợi ích chắc chắn của nén là bộ nhớ.

**Bộ nhớ khi chấm** (tính từ kích thước mảng, `results/n5/n5.json`, khoá `bo_nho`):

| Tập, *k* | Toạ độ tài liệu: float64 → int8 | $U_k$: float64 → float32 | BM25 CSR: float64 → float32 |
|---|---|---|---|
| Chính, 100 | 4,19 → 0,55 MiB | 8,56 → 4,28 MiB | 3,65 → 2,45 MiB |
| Mở rộng, 100 | 8,91 → 1,16 MiB | 15,73 → 7,87 MiB | 8,30 → 5,56 MiB |
| Mở rộng, 800 | 71,27 → 8,95 MiB | 125,87 → 62,94 MiB | 8,30 → 5,56 MiB |

### 4.3. Kết luận N5

- Đạt yêu cầu "không giảm quá 0,002" ở mọi tập và mọi seed: S2 *k*<sub>can</sub> + nén, S4 + nén (cả hai tập), S6 + nén (chỉ tập mở rộng).
- Đây là phân tích tối ưu tính toán. **Cấu hình chấm ngày 20 vẫn là cấu hình khoá** (S2, `svd_lsa`, float64), chạy bằng mã và image của tag `khoa-cau-hinh`; N5 không thay nó. Các chênh dương nhỏ (S6 ở tập mở rộng +0,003) đo trên truy vấn phát triển sau khi khoá, nên không được dùng để chọn lại thuật toán.

## 5. Bảng tối ưu theo bảy hướng

Gộp chương 17 (hướng 1, 2), chương này (hướng 3, 4, N10, N5) và các chương trước khi có số đo chính thức. "Hiệu quả" nghĩa là nhanh hơn hoặc nhẹ hơn rõ rệt **và** đạt nguyên tắc 0,002 (khi tối ưu có thể đổi kết quả). Hệ số chỉ so trong cùng một lượt đo.

| Hướng | Kỹ thuật | Đối chứng | Kết quả đo | Hiệu quả? | Khuyết điểm, ghi chú | Nguồn |
|---|---|---|---|---|---|---|
| 1 | CSR, chỉ số int32 | Đặc float64 | Bộ nhớ nhỏ hơn 129–221 lần; $Ax$ nhanh hơn 75–123 lần; S2 nhanh hơn 8–16 lần; cùng kết quả | **Có** (đã trong cấu hình khoá) | Nhân thưa của SciPy chạy một luồng | Ch. 17, 2.1–2.2 |
| 1 | Chỉ số int64 | int32 | Thời gian như nhau; bộ nhớ +34% | Không | Chỉ cần khi nnz ≥ $2^{31}$ | Ch. 17, 2.1 |
| 1 | Lưu sẵn $A^T$ | `A.T` (CSC) | Tuỳ tập: chậm hơn 1,2–1,3 lần (chính), nhanh hơn 1,3–1,7 lần (mở rộng) với khối; S2 không đổi | Không rõ | Gấp đôi bộ nhớ CSR | Ch. 17, 2.1–2.2 |
| 1 | float32 (SVD và chấm) | float64 | σ lệch $\le4{,}4\times10^{-8}$; chỉ số trùng hoàn toàn; S2 nhanh hơn 1,6 lần; chấm nhanh hơn 2–3 lần; bộ nhớ ½ | **Có** | Phải kiểm bằng float64 | Ch. 17, 2.3 |
| 1 | Toạ độ tài liệu int8 | float64 | Bộ nhớ nhỏ hơn 7,7 lần; chỉ số đổi $\le5{,}3\times10^{-4}$ | **Có** về bộ nhớ | Không nhanh hơn float32 ở *k* = 100 (NumPy không có `gemm` int8) | Ch. 17, 2.4; mục 4 |
| 2 | S2 (GKL tái trực giao) | S0 | 42 lần ở *k* = 100, 6 lần ở *k* = 300; σ lệch $10^{-15}$; chỉ số trùng S0 | **Có** (cấu hình khoá) | Tái trực giao $O((m+n)j)$ mỗi bước | Ch. 17, 3 |
| 2 | S1 (luỹ thừa khối) | S0 | 10–17 lần ở *k* = 100; chậm hơn S2 | Không (so với S2) | Phổ giảm chậm, nhiều phép nhân | Ch. 17, 3 |
| 2 | Chỉ tính đúng *k* cần | S2 ở *k* = 800 rồi cắt | 40 lần ở tập chính (139,1 → 3,46 s); cùng kết quả | **Có** | Không áp dụng ở tập mở rộng (*k* = 800) | Mục 4 |
| 3 | SVD ngẫu nhiên S3 (*q* = 0, 2, 4) | LSA chính xác | Chính: 3,3–12,6 lần, không đạt; mở rộng: *q* = 2 nhanh hơn 19 lần, đạt | Chỉ khi *k* lớn | σ lệch 5–42%; kết quả phụ thuộc *k* và tập | Mục 1 |
| 3 | Block Krylov S6 | LSA chính xác | Chính: 3,1 lần, L1 không đạt (một seed −0,0025); mở rộng: 16 lần, đạt | Chỉ khi *k* lớn | Cơ sở lớn, nhiều bộ nhớ | Mục 1, 4 |
| 3 | Chiếu JL (*d* = 100, 300, 800) | LSA, TF-IDF | 9–1.939 lần nhanh hơn; L1 nDCG@10 giảm 0,016–0,128; kém cả T1 | Không | Chỉ xấp xỉ TF-IDF có nhiễu | Mục 1 |
| 3 | Lấy mẫu 20–60% rồi folding-in | LSA chính xác | 1,1–1,9 lần; không đạt ở mọi tỉ lệ | Không | Số bước S2 hầu như không giảm; chủ đề ngoài mẫu bị mất | Mục 1 |
| 4 | Truy vấn theo lô | Từng truy vấn | 12–26 lần ($Q$ đặc), 48–101 lần ($Q$ thưa); cùng điểm | **Có** (đã trong mã chấm) | – | Mục 2.1 |
| 4 | `argpartition` | Sắp xếp đầy đủ | 10–15 lần; cùng kết quả kể cả quy tắc hoà | **Có** (đã trong mã chấm) | `argsort` không xử lý hoà cho kết quả khác | Mục 2.2 |
| 4 | Nhân theo khối (SpMM) | Từng cột | 5,0 lần (lượt 1), 7,3 lần (lượt 2) trên ma trận N10 | **Có** | Một luồng | Mục 3.1 |
| 4 | CholeskyQR2, có quay về | QR Householder | QR: 2,8–5,1 lần (hai tập), 10–12 lần (N10); trong S3: tập chính 1,4 (lượt 1) đến 3,4 lần (lượt 2), tập mở rộng 1,5 lần, N10 5,4 lần; cùng kết quả | **Có** | Thất bại từ $\kappa\approx10^9$; quay về Householder | Mục 2.3, 3.2 |
| 4 (bổ sung) | TSQR | Householder | Ngang Householder (4,6 so với 4,9 s) | Không | Ổn định ở $\kappa=10^{10}$; chỉ có lợi khi chia nhiều máy/GPU | Mục 3.2 |
| 4 (bổ sung) | Frequent Directions + Rayleigh–Ritz | ARPACK | Chậm hơn ARPACK 7–22 lần (cùng lượt); vượt tối ưu 0,195–3,54% (tuỳ *l*, cỡ khối) | Không | Một lượt, bộ nhớ $O(lm)$; σ từ phác thảo lệch 80–96% | Mục 3.3 |
| 5 | Nhớ đệm stemming | Stemming từng token | Riêng stemming nhanh hơn 11 lần; cả tiền xử lý 2,6 lần (tập chính), 2,3 lần (tập mở rộng, dao động 2,2–3,8 giữa các vòng); cùng kết quả | **Có** (đã trong mã tiền xử lý) | Phần làm sạch và tách từ không được lợi | [Ch. 21](21_toi_uu_huong5_7.md), 1 |
| 5 | Feature hashing | Từ điển đầy đủ | Chỉ bỏ được từ điển 1–2 MiB; dựng ma trận không nhanh hơn đáng kể. Bản không lọc ở $2^{18}$ ô: tập chính đạt ngưỡng ở mọi phương pháp; tập mở rộng T1, T2 đạt, L1, H2 không đạt (chưa đo trên $2^{18}$) | Không | Không đọc ngược được từ hàng ra từ; va chạm. Ở $2^{18}$ ô, SVD của bản không lọc chậm hơn 1,7 lần, bản lọc theo ô gần bằng từ điển | [Ch. 21](21_toi_uu_huong5_7.md), 2 |
| 6 | Trị riêng của $A^TA$ không lập ma trận (S4 ARPACK, S5 toán tử) | Lập $A^TA$ rồi `eigh` | *k* = 100: S5 toán tử 1,30 s, S4 1,22 s so với S5 đặc 21,6 s; S4 cho cùng chỉ số với S2 | **Có** | Ở *k* = 800 S4 chỉ nhanh hơn S2 1,6 lần | N1 (ch. 10); mục 4 |
| 6 | Folding-in dạng đóng | Bình phương tối thiểu | Dùng trong mã chấm cho truy vấn và cho lấy mẫu (mục 1) | – | Không đo riêng thời gian | – |
| 7 | float32 (SpMM, SVD) | float64 | SpMM nhanh hơn 1,6–2,6 lần; S2 1,6 lần | **Có** | Như hướng 1 | Mục 3.1; ch. 17 |
| 7 | Chia hàng SpMM theo 2/4/8 luồng Python | Một khối một luồng | Lượt 1: 141–173 ms so với 174 ms; lượt 2: 206–322 ms so với 144 ms | Không | GIL và băng thông bộ nhớ | Mục 3.1 |
| 7 | Số luồng BLAS 1/2/4/8 | 1 luồng | SVD với 4 luồng: 0,83–1,45 lần (lượt 1), 0,91–1,17 lần (lượt 2), không nhanh hơn đáng kể ở *k* = 100 trong cả hai lượt; cả quy trình chấm: tối đa 1,26 và 1,16 lần; chỉ số không đổi. Số "ma" của GKL không tái trực giao với 1/4/8 luồng: 93/92/90 | Giữ 4 luồng | 8 luồng chậm hơn 4 với mọi SVD và cả quy trình chấm ở cả hai lượt, có lúc chậm hơn nhiều | [Ch. 21](21_toi_uu_huong5_7.md), 3; ch. 11 |
| 7 | GPU (RTX 2060, T4) | CPU | **Chưa đo chính thức** (RTX 2060 chỉ có số thăm dò, đề cương 5.6e; T4 nằm ở ngày làm bù) | – | – | – |

**Cấu hình gộp** (N5, mục 4): chỉ tính *k* cần + S4 ARPACK + nén (int8, float32) + theo lô + `argpartition` đạt nguyên tắc ở cả hai tập và mọi seed: SVD + chấm 1,22 s ở tập chính (khoá 139,3 s), 157 s ở tập mở rộng (khoá 257,8 s). Với tập mở rộng, thay S4 bằng S6 cho 19,5 s và vẫn đạt.

## 6. Đối chiếu số thăm dò 🔢

Số 🔢 lấy từ checklist ngày 17 và đề cương 5.6j, 4.12. Điều kiện đo của thăm dò (5.6j): trung vị 3 lần (Lanczos, Frequent Directions một lần), **khi các container khác trên máy vẫn chạy**, không cố định số luồng BLAS, QR bằng `np.linalg.qr`. Chương này: 4 luồng BLAS cố định, không container nào khác, trung vị 5–7 lần sau khởi động, QR bằng `scipy.linalg.qr`. Vì vậy chỉ so được xu hướng và bậc độ lớn; thời gian tuyệt đối không so trực tiếp.

| Số 🔢 | Thăm dò | Chính thức | Nhận xét |
|---|---|---|---|
| CholeskyQR2 thất bại ở số điều kiện $10^{10}$ | Thất bại | Thất bại (`potrf`, ma trận con chính cấp 92) ở $\kappa=1{,}0\times10^{10}$; quét $\kappa$: chạy được đến $10^8$, thất bại từ $10^9$ | **Khớp**. Ngưỡng thật nằm giữa $10^8$ và $10^9$, đúng lý thuyết $\kappa\gtrsim u^{-1/2}$. Bản có quay về cho $Q$ trực giao $2\times10^{-15}$ |
| CholeskyQR2 0,55 s so với Householder 5,46 s | 10 lần | 0,40 s (có quay về; 0,48 s không quay về) so với 4,93 s (`scipy`), 6,37 s (`numpy`, như thăm dò) | **Khớp** về bậc: 10–12 lần (so với `scipy`), 13–16 lần (so với `numpy`) |
| SpMM khối 105 ms so với từng cột 676 ms | 6,4 lần | Lượt 1: 174 ms so với 871 ms (5,0 lần); lượt 2: 144 ms so với 1.054 ms (7,3 lần) | **Khớp** về hệ số (5–7 lần). Thời gian tuyệt đối cao hơn 🔢 1,4–1,7 lần ở cả hai lượt, dù điều kiện đo ở đây "sạch" hơn. Chưa xác định nguyên nhân; giả thuyết (chưa đo): khác phiên bản SciPy giữa lúc thăm dò và image hiện tại, hoặc trạng thái nhiệt/nguồn của laptop |
| float32 62 ms | 1,7 lần so với khối f64 | Lượt 1: 68 ms (2,6 lần); lượt 2: 90 ms (1,6 lần) | **Khớp** về bậc (1,6–2,6 lần); sai số tương đối $1{,}8\times10^{-7}$ |
| Chia 2/4/8 luồng 124/103/107 ms, "không nhanh hơn" | Không nhanh hơn | Lượt 1: 154/141/173 so với 174 ms; lượt 2: 277/206/322 so với 144 ms | **Khớp** kết luận: không nhanh hơn một cách ổn định |
| TSQR 8 khối 5,79 / 6,23 s, ngang Householder | Ngang | 4,61 / 3,96 s, Householder 4,93 / 4,97 s | **Khớp** kết luận: không nhanh hơn trên máy này |
| ARPACK 22,3 s; năng lượng 10,75%; $\sigma_{100}/\sigma_1$ 0,390 | | 16,5 s (lượt 1), 31,1 s (lượt 2), 17,1 s (lượt 3); 10,75%; 0,3905 | **Khớp** về sai số (trùng). Thời gian dao động 16,5–31,1 s giữa các lượt trên cùng máy, nên không so được với 🔢 |
| S3 *l* = 120, *q* = 2: 17,5 s; 0,42%; 10,0% | | 15,07 s; 0,41%; 10,2% | **Khớp** |
| S6 *b* = 20, *q* = 18: 6,7 s; 0,0005%; 0,12% | | 20,35 s; 0,0007%; 0,17% | Sai số **khớp**; thời gian **lệch 3 lần** (nguyên nhân chưa đo tách). Kết luận thăm dò "S6 nhanh hơn ARPACK" (6,7 so với 22,3 s) **không đúng** trên máy này: trong cùng lượt S6 20,4 s chậm hơn ARPACK 16,5 s |
| Frequent Directions *l* = 400 + RR, khối 2.000: 431 s; 0,099%; 5,9% | | Lượt 3: 385 s; **0,195%**; 8,8% (*l* = 120: 219 s; 1,48%; 46,6%, 🔢 193 s; 1,17%; 30,9%) | Kết luận "không nhanh hơn" khớp. Cùng độ đo nhưng sai số **lớn hơn 🔢 1,3–2 lần**; nguyên nhân chưa xác định (mục 3.3) |

## 7. Hạn chế

- **Dao động thời gian lớn.** Máy là laptop dùng chung: không có container nào khác chạy (kiểm bằng `docker ps` trước và sau mỗi lượt), nhưng các ứng dụng của người dùng trên Windows vẫn mở. Cùng một phép đo dao động đến khoảng ±25–50% giữa các lần nối tiếp (thời gian chấm ở mục 4.2: 578–954 ms cho cùng phép tính; S3 Householder ở mục 2.3: 0,90–3,46 s) và giữa các lượt. Vì vậy chương này chỉ kết luận khi hệ số lớn hơn nhiều so với dao động, và ghi min–max hoặc số của hai lượt khi có.
- **Một lần chạy.** `svd_lsa` (tham chiếu thời gian ở tập mở rộng), ARPACK trên ma trận N10 (một lần mỗi lượt; ba lượt cho 16,5, 31,1 và 17,1 s) và Frequent Directions chỉ chạy một lần mỗi cấu hình.
- **Bộ nhớ đỉnh** đo bằng `tracemalloc`, chỉ gồm mảng NumPy cấp phát trong lời gọi; không gồm bộ nhớ của thư viện C ngoài bộ cấp phát Python (ARPACK) và bị ảnh hưởng bởi cấp phát trước theo trần bước của S2.
- **Nguyên nhân chưa đo tách.** S6 chậm hơn thăm dò 3 lần, FD kém chính xác hơn thăm dò 1,3–2 lần với cùng độ đo (nguyên nhân chưa xác định), thời gian của FD theo từng bước, và phần trăm thời gian QR trong S3 chưa được đo tách; các giải thích ở mục 2.3, 3.2, 3.3 là theo cấu trúc thuật toán.
- **Chỉ truy vấn phát triển.** Mọi số truy hồi là trên truy vấn phát triển sau khi cấu hình đã khoá. Các mức tăng nhỏ của phương pháp xấp xỉ (S3, S6) không được dùng để chọn lại thuật toán; cấu hình chấm ngày 20 vẫn là cấu hình khoá.
- Hướng 5 và thời gian theo số luồng BLAS đo sau, ở [chương 21](21_toi_uu_huong5_7.md). **Chưa đo** GPU (hướng 7), CountSketch và chọn *k* tự động trong khuôn khổ chương này.
