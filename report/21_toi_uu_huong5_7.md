# Tối ưu tính toán số hướng 5 (chuyển đổi dữ liệu text) và hướng 7, phần CPU (số luồng BLAS) (N4)

Chương này đo hai phần của N4 còn để lại ở chương 18: hướng 5 (nhớ đệm stemming; feature hashing [18] so với từ điển đầy đủ) và phần CPU của hướng 7 (thời gian SVD và chấm điểm theo số luồng BLAS). Kế hoạch: checklist, ngày làm bù 09/01; đề cương mục 4.7 (dòng 5 và 7), 5.1 (dòng N4), 5.6d (số thăm dò 🔢).

**Mọi số về truy hồi đo trên truy vấn phát triển, với cấu hình đã khoá ở `configs/khoa.json`.** Không bước nào đọc truy vấn hay nhãn của tập kiểm thử. Đây là phân tích mô tả: không chọn hay đổi tham số nào. Cấu hình chấm ngày 20 vẫn là bản khoá.

Mã: `src/bam_tu.py` (stemming, feature hashing), `src/do_luong.py` (đặt số luồng, đồng hồ, tăng tốc); kiểm tra `tests/test_bam_tu.py`, `tests/test_do_luong.py`. Script: `results/n4/_n4_huong5_chat_luong.py`, `_n4_huong5_thoi_gian.py`, `_n4_huong7_luong.py`, `_n4_huong7_bo_sung.py`, `_chay_huong7.sh`, `_ve_huong5_7.py` (cùng thư mục). Mọi bảng số của chương do `_bang_huong5_7.py` tính từ json, mỗi ô chỉ làm tròn một lần; thêm `--kiem` thì script so báo cáo với json. Số liệu: `results/n4/huong5_chat_luong.json`, `huong5_thoi_gian.json`, `huong7_luong.json`, `huong7_bo_sung.json`, `_may.log` và các log `_n4_huong5_*.log`, `_n4_huong7_luong.log`.

**Máy và cách đo.** Laptop Intel Core i5-10300H (4 nhân vật lý, 8 luồng logic), cắm điện; Docker Desktop trên WSL2, container thấy đủ 8 CPU logic, giới hạn bộ nhớ 6 GiB. Hướng 5 dùng 4 luồng BLAS. Trong các lượt đo thời gian không có container nào khác chạy (`docker ps` trước và sau mỗi lượt, kèm mã thoát, ở `results/n4/_may.log`), nhưng các ứng dụng của người dùng trên Windows vẫn mở. Mỗi **vòng** chạy mọi việc cần so đúng một lần theo một hoán vị ngẫu nhiên riêng, sau một vòng khởi động bỏ đi. Cách này **giảm** ảnh hưởng của việc máy nóng dần hay chậm dần, nhưng không loại hết: với ít vòng, vị trí của các việc trong vòng không cân bằng (mục 3.2). Số trong bảng là trung vị (min–max). MiB = $2^{20}$ byte. Không so chéo hai lượt đo khác nhau.

**Tóm tắt.**

- **Nhớ đệm stemming: có lợi, đã có trong bản khoá.** Riêng bước stemming nhanh hơn 11 lần; cả tiền xử lý nhanh hơn 2,6 lần ở tập chính và 2,3 lần ở tập mở rộng (số sau dao động nhiều, từ 2,2 đến 3,8 lần giữa các vòng). Kết quả giống hệt.
- **Feature hashing: không có lợi trên kho này.** Lý do đúng cho mọi bản băm: từ điển chỉ chiếm 1–2 MiB, dựng ma trận không nhanh hơn đáng kể, và mất khả năng đọc ngược từ hàng ra từ. Về chất lượng, với ngưỡng 0,002 ở mọi seed, bản băm không lọc cần $2^{18}$ ô ở tập chính; ở tập mở rộng, tại $2^{18}$ ô T1 và T2 đạt, L1 và H2 chưa đạt (chưa đo trên $2^{18}$).
- **Số luồng BLAS: không giúp SVD ở *k* = 100; ở *k* = 800 nhiều nhất chỉ giúp ít.** Hệ số tăng tốc với 4 luồng ở hai lượt đo: S2 1,00 và 1,00; S4 0,99 và 1,10; S6 0,83 và 0,91 (tập chính); S6 1,20 và 1,17 (tập mở rộng). S2 ở *k* = 800 cho 1,45 rồi 1,01 nên không kết luận được. Cả quy trình chấm điểm: 1,01 và 0,98 (chính), 1,26 và 1,15 (mở rộng). Ở cả hai lượt, 8 luồng chậm hơn 4 với mọi SVD và với cả quy trình chấm. Kết quả truy hồi không đổi theo số luồng.
- Không kết quả nào ở đây làm thay đổi cấu hình khoá.

## 1. Hướng 5: nhớ đệm stemming

### 1.1. Cách làm

Bước 5 của tiền xử lý đưa mỗi từ về gốc bằng Snowball. Một từ như "patients" xuất hiện hàng nghìn lần nhưng gốc của nó luôn là "patient". Mã khoá (`preprocess.goc_tu`) giữ kết quả trong một bảng `lru_cache` không giới hạn: lần đầu gọi Snowball, các lần sau tra bảng. Đối chứng là gọi Snowball cho **mọi** token (`bam_tu.goc_tung_token`).

- Đầu vào của "bước 5" là mọi token còn lại sau khi bỏ stop word, của toàn bộ kho.
- Đệm được **xoá trước mỗi lần đo** ("đệm trống"), đúng tình huống chạy lần đầu.
- Đo thêm bước 1–5 (làm sạch đến stemming) và cả bảy bước (`TienXuLy.hoc`), vì stemming chỉ là một phần.
- Hai cách cho cùng danh sách từ ở cả hai tập (so từng phần tử), và bảy bước cho cùng từ vựng với bản khoá. Vì vậy chỉ số truy hồi không đổi; không cần đo.

### 1.2. Kết quả

|  | Tập chính | Tập mở rộng |
|---|---:|---:|
| Số token vào bước 5 | 526.765 | 1.218.548 |
| Số từ khác nhau (số lần thật sự gọi Snowball) | 36.428 | 67.778 |
| Tỉ lệ trúng đệm | 93,1% | 94,4% |
| Số gốc từ khác nhau | 25.938 | 50.830 |
| Bộ nhớ của bộ đệm | 4,32 MiB (124 byte mỗi mục) | 8,25 MiB (128 byte mỗi mục) |
| Danh sách từ kết quả: không đệm → có đệm | 28,10 → 6,15 MiB | 64,94 → 13,36 MiB |

Thời gian (giây; 7 vòng xen kẽ):

| Phần đo | Tập | Từng token | Có đệm (trống lúc đầu) | Tỉ số hai trung vị | Tỉ số trong từng vòng: trung vị (min–max) |
|---|---|---:|---:|---:|---:|
| Riêng bước 5 | Chính | 5,45 (5,37–5,70) | 0,49 (0,47–0,59) | **11,1 lần** | 10,95 (9,28–11,50) |
|  | Mở rộng | 12,78 (12,07–18,22) | 1,11 (0,91–1,64) | **11,5 lần** | 11,67 (8,89–16,42) |
| Bước 1–5 | Chính | 7,89 (7,85–7,99) | 2,95 (2,82–3,02) | **2,7 lần** | 2,67 (2,60–2,83) |
|  | Mở rộng | 20,42 (17,48–25,05) | 6,40 (6,08–7,35) | **3,2 lần** | 3,16 (2,77–4,09) |
| Cả bảy bước | Chính | 8,15 (8,05–9,71) | 3,10 (2,95–3,18) | **2,6 lần** | 2,75 (2,54–3,05) |
|  | Mở rộng | 21,25 (18,00–44,96) | 9,13 (6,53–11,77) | **2,3 lần** | 2,63 (2,19–3,82) |

Khi đệm đã đầy (chạy lại trong cùng tiến trình, đo riêng 7 lần ngay sau các vòng trên), bước 5 còn 0,085 s ở tập chính và 0,158 s ở tập mở rộng.

### 1.3. Nhận xét

- **Nhớ đệm có lợi rõ và không đổi kết quả.** Nó đã có sẵn trong cấu hình khoá.
- **Mức lợi của cả quy trình khoảng 2,6 lần, không phải 11 lần.** Bước 5 chiếm khoảng 60–67% thời gian bảy bước khi không đệm. Phần còn lại (biểu thức chính quy làm sạch HTML, LaTeX, tách từ) không được lợi gì, nên giới hạn mức tăng của cả quy trình, đúng như định luật Amdahl.
- **Số 2,3 lần của tập mở rộng bị nhiễu.** Thời gian bảy bước ở tập này dao động mạnh (không đệm 18–45 s). Tỉ số tính trong từng vòng đi từ 2,19 đến 3,82, trung vị 2,63, gần với tập chính (trung vị 2,75).
- Tỉ lệ trúng 93–94% đặt trần khoảng 14–18 lần cho riêng bước 5 (chỉ còn 5,6–6,9% số lần gọi Snowball). Đo được 11 lần vì tra bảng cũng tốn thời gian.
- **Bộ đệm không làm tốn thêm bộ nhớ tính tổng cộng.** Bảng chiếm 4–8 MiB, nhưng danh sách từ kết quả nhỏ đi 22–52 MiB, vì các lần lặp của cùng một từ dùng chung một chuỗi thay vì mỗi lần tạo một chuỗi mới.

## 2. Hướng 5: feature hashing so với từ điển đầy đủ

### 2.1. Cách làm

Từ điển gán cho mỗi từ một hàng riêng của ma trận, nên phải giữ bảng `{từ: hàng}`. Feature hashing (Weinberger và cộng sự [18]) bỏ bảng này: từ $w$ vào **ô** $h(w)$ do một hàm băm quyết định, với $D=2^b$ ô. Hai từ khác nhau có thể rơi vào cùng ô (va chạm), khi đó mô hình coi chúng là một từ.

- **Hàm băm.** MurmurHash3 32 bit của chuỗi UTF-8 (`sklearn.utils.murmurhash3_32`), coi là số nguyên có dấu $g$, $h(w)=|g|\bmod D$. Đây là quy tắc của `FeatureHasher` trong scikit-learn; ở seed 0 hai bên cho cùng ma trận (có kiểm tra tự động). Scikit-learn không cho đổi seed, nên phần này gọi thẳng hàm băm với seed 0–4.
- **Không dấu.** Bản gốc [18] nhân thêm dấu ngẫu nhiên $\pm1$ để tích vô hướng không bị chệch. Ở đây băm **số đếm** rồi mới tính trọng số, nên phải bỏ dấu. Nếu có dấu, tf của ô là $\sum\pm tf_w$, có thể âm hoặc bằng 0 dù từ có mặt; khi đó $1+\ln tf$ không xác định, df đếm thiếu, và BM25 mất tính không âm (phân số $tf(k_1+1)/(tf+K)$ có thể âm hoặc có mẫu bằng 0). Cái giá: va chạm luôn **cộng thêm** điểm, không triệt tiêu nhau về trung bình. Bản có dấu không được đo.
- **Thứ tự tính.** Cộng tf vào ô trước, rồi tính df, idf, tf×idf và BM25 **trên các ô** bằng đúng công thức của cấu hình khoá. df của ô là số tài liệu có ít nhất một từ của ô.
- **Truy vấn** qua cùng hàm băm. Từ của truy vấn không có trong kho thì từ điển bỏ qua, còn hàm băm vẫn cho nó một ô, nên nó có thể khớp nhầm với từ khác.

**Tách hai nguyên nhân.** Hàm băm không giữ df của từng từ, nên không làm được bước 6 (bỏ từ có df < 2 hoặc df > 50% số tài liệu). So thẳng "băm" với "từ điển khoá" sẽ trộn hai thay đổi: có va chạm, và không còn lọc từ. Vì vậy có năm bản:

| Bản | Từ được giữ | Va chạm | Dùng để |
|---|---|---|---|
| Từ điển (đối chứng, bản khoá) | df từ 2 đến 50% | Không | Mốc so |
| Từ điển, không lọc | Mọi từ | Không | Đo riêng tác động của việc bỏ lọc |
| Băm, từ đã lọc | df từ 2 đến 50% | Có | Đo riêng va chạm (vẫn cần từ điển, chỉ để chẩn đoán) |
| **Băm, không lọc** | Mọi từ | Có | Bản thật sự không cần từ điển |
| **Băm, lọc theo ô** | Mọi từ, rồi bỏ **ô** có df < 2 hoặc > 50% | Có | Lọc được mà không cần từ điển |

Ở cả hai tập **không từ nào có df trên 50%**, nên "bỏ lọc" ở đây đúng bằng "giữ thêm các từ chỉ có ở một tài liệu". Số từ như vậy: 14.718 trên 25.938 (tập chính), 30.207 trên 50.830 (tập mở rộng), tức 57–59% số từ nhưng chỉ khoảng 5% số lượt xuất hiện ở tập chính (4,3% ở tập mở rộng).

**Chấm.** T1, T2, L1, H2 với tham số khoá của từng tập, 5 seed hàm băm, $b$ = 10–20 cho T1 và T2; L1 và H2 cần SVD nên chỉ đo ở $b$ = 12, 14, 16, 18 (tập chính thêm 20). Phần chất lượng này không đo thời gian; ở tập mở rộng nó chạy ba tiến trình song song, nên trường `giay` trong `huong5_chat_luong.json` không dùng để so. Tập chính dùng S2 như bản khoá, ở *k* = 100. Tập mở rộng cần *k* = 800 cho 61 ma trận; ở đó dùng S4 (ARPACK) vì S2 mất 3–6 phút mỗi lần. Trên bản đối chứng, S4 cho mọi chỉ số trùng S2 và cùng danh sách top 100 ở cả 1.000 truy vấn, cho L1 lẫn H2. Nguyên tắc chấp nhận như chương 18: nDCG@10 và R@100 không giảm quá 0,002 so với bản khoá ở **mọi** seed.

**Kiểm bản đối chứng.** Trước khi đo tiếp, script chấm bản từ điển bằng đúng `svd_lsa` của mã khoá và so P@10, R@100, nDCG@10 của T1, T2, L1, H2 với `results/ket_hop/quet_phat_trien.json`: trùng cả 12 số ở cả hai tập.

### 2.2. Va chạm

Tỉ lệ từ có ít nhất một từ khác cùng ô, trung bình 5 seed; trong ngoặc là giá trị kỳ vọng $1-(1-1/D)^{m-1}$ nếu hàm băm phân bố đều:

| Số ô | Chính, 11.220 từ đã lọc | Chính, 25.938 từ | Mở rộng, 20.623 từ đã lọc | Mở rộng, 50.830 từ |
|---|---:|---:|---:|---:|
| $2^{12}$ | 93,6% (93,5%) | 99,8% (99,8%) | 99,3% (99,3%) | 100,0% (100,0%) |
| $2^{14}$ | 49,2% (49,6%) | 79,4% (79,5%) | 71,7% (71,6%) | 95,5% (95,5%) |
| $2^{16}$ | 15,5% (15,7%) | 32,4% (32,7%) | 26,7% (27,0%) | 53,9% (54,0%) |
| $2^{18}$ | 4,0% (4,2%) | 9,3% (9,4%) | 7,4% (7,6%) | 17,6% (17,6%) |
| $2^{20}$ | 0,9% (1,1%) | 2,4% (2,4%) | 1,8% (1,9%) | 4,6% (4,7%) |

Số đo khớp công thức xác suất đến 1 điểm phần trăm, nên MurmurHash3 phân bố gần đều trên từ vựng này. Muốn dưới 10% số từ va chạm thì số ô phải gấp khoảng 10 lần số từ.

### 2.3. Chất lượng

![Chênh chỉ số của bản băm không lọc theo số ô](../results/n4/n4_huong5_bam.png)

**Tập chính, băm mọi từ, không lọc.** Chênh so với bản khoá, trung bình 5 seed (seed kém nhất):

| Số ô | T1 nDCG@10 | T1 R@100 | T2 nDCG@10 | T2 R@100 | L1 nDCG@10 | L1 R@100 | H2 nDCG@10 | H2 R@100 | Đạt ngưỡng |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Bản khoá (trị số)* | 0,1830 | 0,1221 | 0,1959 | 0,1247 | 0,1931 | 0,1853 | 0,2141 | 0,1654 | – |
| *Từ điển, không lọc* | +0,0025 | +0,0009 | +0,0038 | +0,0002 | +0,0016 | +0,0010 | +0,0029 | +0,0001 | T1, T2, L1, H2 |
| $2^{10}$ | −0,0872 (−0,0898) | −0,0485 (−0,0507) | −0,0880 (−0,0928) | −0,0477 (−0,0501) | – | – | – | – | Không |
| $2^{11}$ | −0,0711 (−0,0773) | −0,0364 (−0,0399) | −0,0637 (−0,0678) | −0,0337 (−0,0355) | – | – | – | – | Không |
| $2^{12}$ | −0,0557 (−0,0592) | −0,0247 (−0,0263) | −0,0447 (−0,0456) | −0,0220 (−0,0234) | −0,0302 (−0,0321) | −0,0349 (−0,0381) | −0,0376 (−0,0399) | −0,0315 (−0,0345) | Không |
| $2^{13}$ | −0,0376 (−0,0423) | −0,0144 (−0,0150) | −0,0268 (−0,0311) | −0,0124 (−0,0130) | – | – | – | – | Không |
| $2^{14}$ | −0,0241 (−0,0261) | −0,0075 (−0,0087) | −0,0146 (−0,0181) | −0,0068 (−0,0076) | −0,0076 (−0,0118) | −0,0095 (−0,0119) | −0,0086 (−0,0129) | −0,0082 (−0,0097) | Không |
| $2^{15}$ | −0,0139 (−0,0156) | −0,0034 (−0,0046) | −0,0057 (−0,0070) | −0,0032 (−0,0038) | – | – | – | – | Không |
| $2^{16}$ | −0,0075 (−0,0087) | −0,0013 (−0,0018) | −0,0014 (−0,0034) | −0,0016 (−0,0022) | −0,0009 (−0,0029) | −0,0018 (−0,0024) | −0,0002 (−0,0020) | −0,0025 (−0,0030) | Không |
| $2^{17}$ | −0,0020 (−0,0040) | −0,0002 (−0,0008) | +0,0013 (+0,0008) | −0,0007 (−0,0010) | – | – | – | – | T2 |
| $2^{18}$ | +0,0001 (−0,0013) | +0,0003 (−0,0001) | +0,0026 (+0,0024) | −0,0002 (−0,0007) | +0,0005 (−0,0012) | +0,0002 (−0,0013) | +0,0018 (+0,0004) | −0,0002 (−0,0009) | T1, T2, L1, H2 |
| $2^{19}$ | +0,0013 (+0,0004) | +0,0005 (+0,0002) | +0,0033 (+0,0027) | 0,0000 (−0,0002) | – | – | – | – | T1, T2 |
| $2^{20}$ | +0,0022 (+0,0019) | +0,0008 (+0,0006) | +0,0036 (+0,0034) | +0,0001 (0,0000) | +0,0017 (+0,0004) | +0,0007 (−0,0002) | +0,0026 (+0,0024) | +0,0001 (−0,0002) | T1, T2, L1, H2 |

**Tập mở rộng, băm mọi từ, không lọc.** Chênh so với bản khoá, trung bình 5 seed (seed kém nhất):

| Số ô | T1 nDCG@10 | T1 R@100 | T2 nDCG@10 | T2 R@100 | L1 nDCG@10 | L1 R@100 | H2 nDCG@10 | H2 R@100 | Đạt ngưỡng |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Bản khoá (trị số)* | 0,1117 | 0,1097 | 0,1296 | 0,1116 | 0,1176 | 0,1279 | 0,1372 | 0,1382 | – |
| *Từ điển, không lọc* | +0,0026 | −0,0002 | +0,0008 | +0,0006 | −0,0011 | +0,0004 | 0,0000 | −0,0022 | T1, T2, L1 |
| $2^{10}$ | −0,0569 (−0,0610) | −0,0556 (−0,0564) | −0,0632 (−0,0679) | −0,0524 (−0,0528) | – | – | – | – | Không |
| $2^{11}$ | −0,0474 (−0,0501) | −0,0442 (−0,0456) | −0,0447 (−0,0482) | −0,0386 (−0,0397) | – | – | – | – | Không |
| $2^{12}$ | −0,0366 (−0,0400) | −0,0320 (−0,0334) | −0,0300 (−0,0316) | −0,0260 (−0,0267) | −0,0249 (−0,0282) | −0,0350 (−0,0370) | −0,0267 (−0,0294) | −0,0305 (−0,0314) | Không |
| $2^{13}$ | −0,0271 (−0,0288) | −0,0201 (−0,0210) | −0,0188 (−0,0196) | −0,0155 (−0,0173) | – | – | – | – | Không |
| $2^{14}$ | −0,0183 (−0,0205) | −0,0118 (−0,0128) | −0,0118 (−0,0124) | −0,0082 (−0,0088) | −0,0090 (−0,0122) | −0,0140 (−0,0156) | −0,0110 (−0,0120) | −0,0123 (−0,0138) | Không |
| $2^{15}$ | −0,0112 (−0,0136) | −0,0061 (−0,0069) | −0,0065 (−0,0070) | −0,0035 (−0,0048) | – | – | – | – | Không |
| $2^{16}$ | −0,0063 (−0,0069) | −0,0034 (−0,0043) | −0,0038 (−0,0043) | −0,0013 (−0,0022) | −0,0044 (−0,0071) | −0,0043 (−0,0062) | −0,0038 (−0,0046) | −0,0051 (−0,0056) | Không |
| $2^{17}$ | −0,0021 (−0,0028) | −0,0018 (−0,0023) | −0,0016 (−0,0021) | −0,0003 (−0,0005) | – | – | – | – | Không |
| $2^{18}$ | +0,0001 (−0,0003) | −0,0008 (−0,0010) | −0,0006 (−0,0009) | +0,0002 (+0,0001) | −0,0017 (−0,0026) | −0,0004 (−0,0009) | −0,0014 (−0,0023) | −0,0029 (−0,0033) | T1, T2 |
| $2^{19}$ | +0,0014 (+0,0009) | −0,0006 (−0,0009) | +0,0002 (−0,0003) | +0,0004 (+0,0003) | – | – | – | – | T1, T2 |
| $2^{20}$ | +0,0020 (+0,0017) | −0,0004 (−0,0006) | +0,0006 (+0,0004) | +0,0006 (+0,0004) | – | – | – | – | T1, T2 |

P@10 của bản băm không lọc (trung bình 5 seed; trong ngoặc là chênh so với bản khoá):

| Số ô | Chính: T1 | T2 | L1 | H2 | Mở rộng: T1 | T2 | L1 | H2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Bản khoá* | 0,1712 | 0,1874 | 0,1938 | 0,2046 | 0,1039 | 0,1171 | 0,1097 | 0,1249 |
| $2^{12}$ | 0,1199 (−0,0513) | 0,1430 (−0,0444) | 0,1608 (−0,0330) | 0,1681 (−0,0365) | 0,0681 (−0,0358) | 0,0884 (−0,0287) | 0,0852 (−0,0245) | 0,1003 (−0,0246) |
| $2^{14}$ | 0,1509 (−0,0203) | 0,1723 (−0,0151) | 0,1850 (−0,0088) | 0,1959 (−0,0087) | 0,0869 (−0,0170) | 0,1055 (−0,0116) | 0,1014 (−0,0083) | 0,1144 (−0,0105) |
| $2^{16}$ | 0,1648 (−0,0064) | 0,1859 (−0,0015) | 0,1909 (−0,0029) | 0,2041 (−0,0005) | 0,0984 (−0,0055) | 0,1129 (−0,0042) | 0,1057 (−0,0040) | 0,1215 (−0,0034) |
| $2^{18}$ | 0,1708 (−0,0004) | 0,1892 (+0,0018) | 0,1914 (−0,0024) | 0,2049 (+0,0003) | 0,1038 (−0,0001) | 0,1160 (−0,0011) | 0,1082 (−0,0015) | 0,1232 (−0,0017) |

Hai bản còn lại, nDCG@10 (trung bình; trong ngoặc là seed kém nhất). Cột "Đạt" xét cả nDCG@10 và R@100:

| Tập | Bản | Số ô | T1 | T2 | L1 | H2 | Đạt |
|---|---|---|---:|---:|---:|---:|---|
| Chính | Lọc theo ô | $2^{12}$ | −0,0557 (−0,0592) | −0,0446 (−0,0456) | −0,0302 (−0,0322) | −0,0376 (−0,0398) | Không |
| Chính | Lọc theo ô | $2^{14}$ | −0,0236 (−0,0254) | −0,0155 (−0,0188) | −0,0078 (−0,0112) | −0,0098 (−0,0146) | Không |
| Chính | Lọc theo ô | $2^{16}$ | −0,0072 (−0,0093) | −0,0036 (−0,0047) | −0,0027 (−0,0056) | −0,0023 (−0,0047) | Không |
| Chính | Lọc theo ô | $2^{18}$ | −0,0016 (−0,0034) | −0,0002 (−0,0008) | −0,0014 (−0,0044) | −0,0002 (−0,0012) | T2, H2 |
| Chính | Lọc theo ô | $2^{20}$ | +0,0002 (−0,0008) | +0,0003 (−0,0001) | −0,0005 (−0,0011) | +0,0002 (−0,0007) | T1, T2, L1, H2 |
| Chính | Từ đã lọc | $2^{12}$ | −0,0382 (−0,0450) | −0,0360 (−0,0399) | −0,0272 (−0,0320) | −0,0329 (−0,0353) | Không |
| Chính | Từ đã lọc | $2^{14}$ | −0,0108 (−0,0124) | −0,0103 (−0,0129) | −0,0089 (−0,0096) | −0,0081 (−0,0106) | Không |
| Chính | Từ đã lọc | $2^{16}$ | −0,0032 (−0,0040) | −0,0021 (−0,0026) | −0,0036 (−0,0049) | −0,0022 (−0,0038) | Không |
| Chính | Từ đã lọc | $2^{18}$ | −0,0001 (−0,0023) | −0,0004 (−0,0007) | −0,0019 (−0,0032) | −0,0007 (−0,0023) | T2 |
| Chính | Từ đã lọc | $2^{20}$ | +0,0002 (−0,0002) | 0,0000 (−0,0003) | −0,0001 (−0,0013) | +0,0001 (−0,0004) | T1, T2, L1, H2 |
| Mở rộng | Lọc theo ô | $2^{12}$ | −0,0366 (−0,0400) | −0,0300 (−0,0316) | −0,0249 (−0,0282) | −0,0267 (−0,0294) | Không |
| Mở rộng | Lọc theo ô | $2^{14}$ | −0,0184 (−0,0208) | −0,0118 (−0,0127) | −0,0090 (−0,0124) | −0,0108 (−0,0118) | Không |
| Mở rộng | Lọc theo ô | $2^{16}$ | −0,0062 (−0,0071) | −0,0041 (−0,0052) | −0,0042 (−0,0066) | −0,0041 (−0,0053) | Không |
| Mở rộng | Lọc theo ô | $2^{18}$ | −0,0010 (−0,0016) | −0,0010 (−0,0016) | −0,0009 (−0,0021) | −0,0015 (−0,0022) | T1, T2 |
| Mở rộng | Lọc theo ô | $2^{20}$ | −0,0003 (−0,0008) | −0,0002 (−0,0004) | – | – | T1, T2 |
| Mở rộng | Từ đã lọc | $2^{12}$ | −0,0302 (−0,0339) | −0,0246 (−0,0275) | −0,0229 (−0,0257) | −0,0238 (−0,0267) | Không |
| Mở rộng | Từ đã lọc | $2^{14}$ | −0,0122 (−0,0141) | −0,0080 (−0,0088) | −0,0079 (−0,0103) | −0,0084 (−0,0103) | Không |
| Mở rộng | Từ đã lọc | $2^{16}$ | −0,0036 (−0,0038) | −0,0027 (−0,0039) | −0,0034 (−0,0053) | −0,0025 (−0,0033) | Không |
| Mở rộng | Từ đã lọc | $2^{18}$ | −0,0007 (−0,0017) | −0,0007 (−0,0012) | −0,0009 (−0,0019) | −0,0005 (−0,0012) | T1, T2, L1, H2 |
| Mở rộng | Từ đã lọc | $2^{20}$ | 0,0000 (−0,0004) | −0,0001 (−0,0001) | – | – | T1, T2 |

- **Không có một điểm gãy rõ.** Mức giảm nhỏ dần theo số ô: với T1, mỗi lần gấp đôi số ô thì phần giảm nDCG@10 còn lại khoảng 80% ở $2^{11}$ và hơn một nửa ở $2^{16}$. Ở $2^{12}$ ô, T1 mất 30% (chính) và 33% (mở rộng) nDCG@10.
- **Bản không cần từ điển đạt ngưỡng ở mọi phương pháp từ $2^{18}$ ô, và chỉ ở tập chính.** Đó là gấp 10 lần số từ của kho. Ở $2^{16}$ ô, trung bình trông gần đủ (T2, L1, H2 của tập chính giảm không quá 0,0025) nhưng seed kém nhất vượt ngưỡng ở cả bốn phương pháp.
- **Ở tập mở rộng, tại $2^{18}$ ô bản không lọc đạt với T1 và T2, không đạt với L1 và H2.** L1 và H2 **chưa được đo trên $2^{18}$ ô** ở tập này, nên không biết có mức nào đạt hay không. Với H2, việc bỏ lọc tự nó đã làm R@100 giảm 0,0022, chưa cần va chạm nào; tăng số ô vì vậy không chắc giải quyết được. Bản lọc theo ô ở $2^{18}$ trượt ngưỡng sát nút (seed kém nhất: L1 −0,0021 nDCG@10; H2 −0,0022 nDCG@10 và −0,0021 R@100).

**Va chạm hay mất bước lọc?** nDCG@10 ở $2^{18}$ ô, trung bình 5 seed:

| So sánh | Chính: T1 | T2 | L1 | H2 | Mở rộng: T1 | T2 | L1 | H2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Chỉ bỏ lọc (từ điển không lọc − bản khoá) | +0,0025 | +0,0038 | +0,0016 | +0,0029 | +0,0026 | +0,0008 | −0,0011 | 0,0000 |
| Chỉ va chạm, từ đã lọc | −0,0001 | −0,0004 | −0,0019 | −0,0007 | −0,0007 | −0,0007 | −0,0009 | −0,0005 |
| Va chạm, mọi từ, kể cả từ truy vấn ngoài kho (băm − từ điển không lọc) | −0,0024 | −0,0012 | −0,0010 | −0,0011 | −0,0026 | −0,0014 | −0,0005 | −0,0014 |
| Cả hai (băm không lọc − bản khoá) | +0,0001 | +0,0026 | +0,0005 | +0,0018 | +0,0001 | −0,0006 | −0,0017 | −0,0014 |

Dòng thứ ba không chỉ có va chạm giữa các từ của kho. Nó gồm cả từ của truy vấn **không có trong kho**: từ điển bỏ các từ này, còn hàm băm vẫn cho chúng một ô. Đếm từ khác nhau trong từng truy vấn rồi cộng lại, đó là 279 trên 4.216 lượt từ (tập chính) và 487 trên 8.622 (tập mở rộng). Dòng thứ hai không có phần này, vì truy vấn đã được lọc theo từ điển.

Ở mức này va chạm luôn làm giảm trung bình; bỏ lọc phần lớn làm tăng nhẹ. Một phần kết quả "đạt" của bản không lọc ở tập chính là do hai tác động ngược dấu bù nhau, không phải do va chạm vô hại. Dòng "bỏ lọc" **không** được dùng để đổi ngưỡng df: cấu hình đã khoá, chênh lệch nhỏ, chưa kiểm định và không cùng dấu ở mọi phương pháp.

### 2.4. Thời gian và bộ nhớ

Từ danh sách từ sau bước 5 đến ma trận tf×idf (giây; 7 vòng xen kẽ, hàm băm seed 0):

| Cách | Tập chính | Tập mở rộng |
|---|---:|---:|
| Từ điển (bản khoá) | 0,179 (0,170–0,216) | 0,446 (0,404–0,749) |
| Từ điển, không lọc | 0,192 (0,185–0,237) | 0,575 (0,485–0,785) |
| Băm không lọc, $2^{12}$ | 0,183 (0,178–0,195) | 0,429 (0,396–0,781) |
| Băm không lọc, $2^{14}$ | 0,176 (0,174–0,205) | 0,424 (0,385–0,543) |
| Băm không lọc, $2^{16}$ | 0,185 (0,177–0,195) | 0,442 (0,402–0,673) |
| Băm không lọc, $2^{18}$ | 0,193 (0,185–0,223) | 0,457 (0,416–0,625) |
| Băm lọc theo ô, $2^{18}$ | 0,193 (0,186–0,232) | 0,484 (0,449–0,617) |
| scikit-learn, chỉ đếm tf: `CountVectorizer` | 0,180 (0,167–0,210) | 0,412 (0,375–0,501) |
| scikit-learn, chỉ đếm tf: `FeatureHasher` $2^{18}$ | 0,144 (0,140–0,159) | 0,359 (0,329–0,445) |

Cách viết trong `src` không nhanh hơn từ điển một cách rõ rệt ở số ô nào (chênh trong khoảng dao động). Với scikit-learn, nơi vòng lặp băm viết bằng Cython, băm nhanh hơn 1,15–1,25 lần, tức tiết kiệm 0,04–0,05 s. So với 3–9 s của cả bảy bước tiền xử lý, mức này không đáng kể.

Bộ nhớ (MiB, tính từ kích thước mảng; từ điển đo bằng `tracemalloc`), bản băm là bản không lọc:

| Thành phần | Chính: từ điển | $2^{14}$ | $2^{16}$ | $2^{18}$ | Mở rộng: từ điển | $2^{14}$ | $2^{16}$ | $2^{18}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bảng `{từ: hàng}` | 1,20 | 0 | 0 | 0 | 1,89 | 0 | 0 | 0 |
| Ma trận tf×idf (CSR) | 3,65 | 3,83 | 4,02 | 4,77 | 8,30 | 8,61 | 8,81 | 9,56 |
| Mảng idf | 0,09 | 0,13 | 0,50 | 2,00 | 0,16 | 0,13 | 0,50 | 2,00 |
| $U_k$ của LSA, đủ mọi ô (*k* = 100 / 800) | 8,6 | 12,5 | 50,0 | 200,0 | 125,9 | 100,0 | 400,0 | 1.600,0 |
| $U_k$ sau khi bỏ hàng của ô trống | 8,6 | 10,0 | 16,4 | 18,8 | 125,9 | 95,5 | 216,3 | 281,5 |

**Với bản không lọc, phần tiết kiệm được (từ điển, 1–2 MiB) nhỏ hơn phần tốn thêm.** Từ $2^{16}$ ô, riêng $U_k$ đã lớn hơn bản từ điển 1,7–23 lần, tuỳ tập, số ô và có bỏ hàng trống hay không; bỏ hàng trống thì lại phải giữ một bảng ô → hàng. Bản lọc theo ô ở $2^{18}$ ô, sau khi bỏ hàng trống, có $U_k$ gần bằng bản từ điển (8,7 so với 8,6 MiB; 130,0 so với 125,9 MiB). Lúc dựng, từ điển cần thêm một bảng đếm df tạm thời 2,1 và 4,2 MiB, cũng nhỏ.

Thời gian S2 ở *k* = 100 (giây; 5 vòng xen kẽ, mọi ma trận đều hội tụ sau 400 bước):

| Ma trận | Chính: số hàng khác 0 | Thời gian | Mở rộng: số hàng khác 0 | Thời gian |
|---|---:|---:|---:|---:|
| Từ điển (bản khoá) | 11.220 | 4,08 (3,39–11,29) | 20.623 | 6,35 (6,01–6,92) |
| Từ điển, không lọc | 25.938 | 7,62 (6,34–9,16) | 50.830 | 11,61 (11,21–12,97) |
| Băm không lọc, $2^{12}$ | 4.088 | 2,50 (1,99–7,11) | 4.096 | 3,56 (3,42–4,00) |
| Băm không lọc, $2^{14}$ | 13.061 | 4,58 (3,77–5,59) | 15.650 | 5,55 (5,29–6,53) |
| Băm không lọc, $2^{16}$ | 21.474 | 6,44 (5,22–7,91) | 35.431 | 8,90 (8,66–9,54) |
| Băm không lọc, $2^{18}$ | 24.707 | 6,92 (5,98–10,38) | 46.125 | 11,00 (10,60–11,86) |
| Băm lọc theo ô, $2^{16}$ | 11.486 | 4,01 (3,39–5,30) | 21.406 | 6,58 (6,41–7,47) |
| Băm lọc theo ô, $2^{18}$ | 11.362 | 4,11 (3,38–4,19) | 21.296 | 6,59 (6,30–7,15) |

Số bước như nhau, nên thời gian đi theo số hàng: mỗi bước tái trực giao tốn $O((m+n)j)$. Băm làm SVD nhanh hơn rõ ở $2^{12}$ ô (1,6–1,8 lần), nơi chất lượng giảm mạnh nhất; ở $2^{14}$ ô chỉ nhanh hơn ở tập mở rộng (5,55 so với 6,35 s, 1,1 lần). Ở $2^{16}$–$2^{18}$ ô, bản **không lọc** chậm hơn bản khoá 1,4–1,7 lần vì ma trận có thêm hàng của các từ hiếm, còn bản **lọc theo ô** gần bằng bản khoá (ở $2^{18}$: 4,11 so với 4,08 s; 6,59 so với 6,35 s).

### 2.5. Nhận xét

- **Trên kho này, feature hashing không có lợi.** Ba lý do sau đúng cho mọi bản băm: (1) phần bỏ được chỉ là từ điển 1–2 MiB; (2) dựng ma trận không nhanh hơn đáng kể (bản scikit-learn đếm nhanh hơn 1,15–1,25 lần nhưng chỉ bớt 0,04–0,05 s); (3) không đọc ngược được từ hàng ra từ, tức không giải thích được chủ đề LSA hay từ trùng trong demo.
- **Thêm vào đó, muốn giữ chất lượng thì cần khoảng $2^{18}$ ô.** Khi đó bản không lọc có SVD chậm hơn 1,7 lần và $U_k$ lớn hơn 2,2 lần sau khi bỏ hàng trống; bản lọc theo ô tránh được hai điều này nhưng chưa đạt ngưỡng ở mọi phương pháp.
- **Số ô nhỏ thì nhẹ và nhanh hơn, nhưng mất chất lượng.** Đánh đổi rõ nhất ở $2^{12}$ ô: SVD nhanh hơn 1,6–1,8 lần, nDCG@10 giảm 16–33%.
- Lọc theo ô là cách rẻ để giữ kích thước SVD gần bản khoá mà không cần từ điển, nhưng nó giữ lại các từ hiếm tình cờ chung ô với từ khác và chỉ đạt ngưỡng đầy đủ ở $2^{20}$ ô (tập chính).
- **Kết luận: giữ từ điển đầy đủ.** Feature hashing hợp với dữ liệu dạng luồng hoặc từ vựng lớn hơn nhiều bậc, nơi từ điển mới thật sự tốn bộ nhớ; điều này là lập luận từ [18], không đo ở đây.

## 3. Hướng 7, phần CPU: số luồng BLAS

### 3.1. Cách làm

NumPy và SciPy mang theo **hai bản OpenBLAS riêng**. `do_luong.dat_luong(p)` đặt cả hai về *p* luồng bằng `threadpoolctl` rồi đọc lại số luồng thật; ở mọi lượt, số đọc lại đúng bằng số yêu cầu (1, 2, 4, 8). Mọi mức chạy trong cùng một tiến trình, trong mỗi vòng theo thứ tự xáo ngẫu nhiên (seed của vòng cố định). Trước mỗi lần bấm giờ, script chờ các luồng quay chờ của lần trước nghỉ hẳn (`cho_lang`), nếu không chúng làm bẩn cả đồng hồ lẫn tỉ số CPU.

- **Tăng tốc** $S_p=T_1/T_p$, **hiệu suất** $E_p=S_p/p$, tính từ trung vị trong cùng lượt.
- **CPU/đồng hồ**: thời gian CPU của tiến trình chia thời gian thật, tức số luồng bận trung bình. Tỉ số cao mà $S_p$ không tăng nghĩa là luồng bận nhưng không làm xong việc sớm hơn.
- **Số lần đo.** Tập chính: SVD 7 lần, chấm điểm 15 lần, phép nền 9 lần. Tập mở rộng, *k* = 800: **S2 chỉ 3 lần** (3–6 phút mỗi lần), S6 5 lần, chấm 15 lần, phép nền 9 lần.
- S6 dùng cấu hình của chương 18: *b* = 20, *q* = 18 ở *k* = 100; *b* = 60, *q* = 18 ở *k* = 800.

**Phần nào chạy bằng BLAS.** Tích ma trận thưa với vectơ hay khối vectơ của SciPy là vòng lặp C++ **một luồng**, không qua BLAS. BM25 (nhân thưa với thưa), chuẩn hoá và cộng điểm khi kết hợp, `argpartition` khi lấy top *k* cũng một luồng. Phần dùng BLAS/LAPACK: tái trực giao ($U^Ty$ rồi $y-U(\cdot)$, `gemv`/`gemm`), QR của khối, SVD ma trận nhỏ, chấm LSA theo lô (`gemm`). Phép đo CPU/đồng hồ xác nhận: nhân thưa, BM25, kết hợp và top *k* luôn ở 1,0 dù đặt 8 luồng.

### 3.2. Hai lượt đo

Lượt 1 cho kết quả bất thường ở 8 luồng: riêng QR chậm hơn 1 luồng 5,6 lần ở tập chính. Phép đo bổ sung (mục 3.3, mọi số luồng từ 1 đến 8) không lặp lại được điều đó, nên toàn bộ phép đo được chạy lại cùng tối, lúc máy có vẻ nhàn rỗi (quan sát lúc đó, không lưu số). Nguyên nhân của lượt 1 không rõ. **Các bảng chi tiết ở mục 3.3–3.5 dùng lượt 2**; lượt 1 giữ nguyên trong `huong7_luong.json` (khoá `chinh`, `mo_rong`; lượt 2 là `chinh_luot2`, `mo_rong_luot2`). Bảng dưới đặt hệ số tăng tốc $S_p=T_1/T_p$ của hai lượt cạnh nhau (dưới 1 là chậm hơn 1 luồng):

| Phần đo | $S_4$ chính, lượt 1 | $S_4$ chính, lượt 2 | $S_4$ mở rộng, lượt 1 | $S_4$ mở rộng, lượt 2 | $S_8$ chính, lượt 1 | $S_8$ chính, lượt 2 | $S_8$ mở rộng, lượt 1 | $S_8$ mở rộng, lượt 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nhân thưa $AX$ (một luồng) | 1,01 | 1,02 | 1,07 | 1,01 | 1,04 | 1,01 | 1,14 | 1,02 |
| BM25 (một luồng) | 1,08 | 0,96 | 0,83 | 1,04 | 1,02 | 0,96 | 0,85 | 1,03 |
| Kết hợp (một luồng) | 1,02 | 1,01 | 1,20 | 1,08 | 1,04 | 1,02 | 1,00 | 1,06 |
| $y-U(U^Ty)$, BLAS-2 | 1,04 | 1,00 | 1,10 | 1,00 | 0,59 | 0,87 | 0,66 | 0,92 |
| $U^TY$, BLAS-3 | 1,91 | 2,13 | 1,88 | 2,02 | 1,89 | 2,69 | 2,22 | 2,46 |
| QR Householder | 1,60 | 1,66 | 1,17 | 1,14 | 0,18 | 1,74 | 0,28 | 1,01 |
| QR chọn trụ | 1,15 | 1,51 | 1,11 | 1,07 | 0,18 | 1,47 | 0,26 | 0,98 |
| SVD S2 | 1,00 | 1,00 | 1,45 | 1,01 | 0,35 | 0,80 | 1,30 | 0,92 |
| SVD S4 | 0,99 | 1,10 | – | – | 0,17 | 0,83 | – | – |
| SVD S6 | 0,83 | 0,91 | 1,20 | 1,17 | 0,21 | 0,35 | 0,77 | 0,72 |
| Chấm LSA | 1,13 | 1,35 | 1,51 | 1,67 | 0,55 | 1,03 | 1,33 | 1,28 |
| Chấm toàn bộ | 1,01 | 0,98 | 1,26 | 1,15 | 0,81 | 0,92 | 1,22 | 1,03 |

**Độ dao động.** Ba dòng đầu là phép chỉ chạy một luồng, nên hệ số đúng phải là 1. Ở lượt 1 chúng đi từ 0,83 đến 1,20, ở lượt 2 từ 0,96 đến 1,08. Vì vậy ở lượt 1, chênh lệch dưới khoảng 20% không nói lên điều gì; kết luận của chương chỉ dựa trên phần **đứng vững ở cả hai lượt**.

- Với 4 luồng, hai lượt **cùng hướng ở phần lớn các dòng, nhưng độ lớn khác nhau**. Khác nhiều nhất là S2 ở *k* = 800: 1,45 lần ở lượt 1, 1,01 lần ở lượt 2. Ở lượt 1, hai trong ba lần đo 1 luồng mất 294–295 s, lần thứ ba 207 s cho cùng một việc.
- Mức 8 luồng khác nhau rất mạnh giữa hai lượt, nhất là ở QR (0,18 và 1,74 ở tập chính).
- Lượt 2 đều hơn nhưng không phải lúc nào cũng nhanh hơn: các lần S2 nhanh nhất ở *k* = 800 của lượt 1 khoảng 200 s, của lượt 2 khoảng 240 s. Vì vậy chỉ so các số trong cùng một lượt.

**Hai lượt không độc lập về thứ tự chạy.** Seed xáo cố định theo số thứ tự vòng, nên lượt 2 chạy đúng dãy hoán vị của lượt 1. Với S2 ở *k* = 800 chỉ có 3 vòng, và dãy này không cân bằng: ở cả 3 vòng, lần 1 luồng chạy ngay trước lần 2 luồng, và lần 4 luồng luôn chạy trước lần 8 luồng. Nếu vị trí trong vòng có ảnh hưởng thì cả hai lượt bị lệch cùng kiểu, và việc hai lượt giống nhau không loại trừ được điều đó.

### 3.3. Các phép nền

Đo riêng trên ma trận cỡ thật (ms, trung vị 9 lần):

| Phép | Loại | Chính: 1 | 2 | 4 | 8 luồng | Mở rộng: 1 | 2 | 4 | 8 luồng |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $Ax$ và $A^Ty$ thưa, 100 lần | Thưa | 79,7 | 80,1 | 80,7 | 80,8 | 202 | 198 | 196 | 194 |
| $AX$ thưa, 100 cột, 10 lần | Thưa | 143 | 144 | 140 | 142 | 593 | 589 | 588 | 581 |
| $y-U(U^Ty)$, 400 cột, 50 lần | BLAS-2 | 248 | 243 | 250 | 287 | 472 | 455 | 471 | 516 |
| $U^TY$, 400 × 100, 10 lần | BLAS-3 | 224 | 141 | 105 | 83,3 | 404 | 268 | 200 | 164 |
| QR Householder, 100 cột, 3 lần | LAPACK | 265 | 194 | 160 | 153 | 840 | 761 | 739 | 836 |
| QR chọn trụ, 100 cột, 3 lần | LAPACK | 256 | 190 | 170 | 174 | 818 | 785 | 764 | 831 |

Mọi số luồng từ 1 đến 8, ma trận ngẫu nhiên cỡ tập chính, một lượt riêng (`huong7_bo_sung.json`; ms, trung vị 9 lần):

| Phép | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $y-U(U^Ty)$ | 254 | 245 | 246 | 250 | 252 | 250 | 264 | 281 |
| $U^TY$ | 223 | 138 | 115 | 108 | 100 | 91 | 85 | 84 |
| QR Householder | 271 | 205 | 191 | 181 | 172 | 190 | 174 | 185 |

- **Nhân ma trận–ma trận (BLAS-3) được lợi rõ nhất, ở cả hai lượt**: 1,9–2,1 lần với 4 luồng, 1,9–2,7 lần với 8 luồng.
- **Nhân ma trận–vectơ (BLAS-2) không được lợi rõ** dù cả 4 luồng đều bận (CPU/đồng hồ 4,0): với 2 và 4 luồng, lượt 2 cho 1,00–1,04 lần; lượt 1 cho 1,04–1,05 (chính) và 1,10–1,12 lần (mở rộng), nằm trong độ dao động của lượt đó. Cách hiểu hợp lý nhất: mỗi phần tử của $U$ chỉ được dùng một lần cho mỗi lượt đọc, mà $U$ ở đây chiếm 34 và 63 MiB, lớn hơn bộ đệm L3 8 MB, nên tốc độ bị chặn bởi băng thông bộ nhớ chung của các nhân. Đây là **giả thuyết**; băng thông không được đo.
- QR Householder 100 cột: 1,6–1,7 lần với 4 luồng ở tập chính, chỉ 1,1–1,2 lần ở tập mở rộng (cả hai lượt). QR chọn trụ: 1,15 và 1,51 lần ở tập chính, 1,1 lần ở tập mở rộng.
- Nhân thưa không đổi theo số luồng ở lượt 2, đúng như dự kiến với phép chạy một luồng; ở lượt 1 nó dao động đến 1,14 lần.

### 3.4. SVD

Tập chính, *k* = 100 (giây, trung vị 7 lần, trong ngoặc là min–max):

| Thuật toán | 1 luồng | 2 luồng | 4 luồng (bản khoá) | 8 luồng | $S_2$ ($E_2$) | $S_4$ ($E_4$) | $S_8$ ($E_8$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S2 | 3,57 (3,51–3,66) | 3,52 (3,47–3,73) | 3,56 (3,50–3,72) | 4,45 (4,37–4,99) | 1,01 (51%) | 1,00 (25%) | 0,80 (10%) |
| S4 | 1,21 (1,19–1,36) | 1,11 (1,08–1,18) | 1,10 (1,07–1,65) | 1,46 (1,42–1,61) | 1,09 (55%) | 1,10 (27%) | 0,83 (10%) |
| S6 | 1,11 (1,08–1,12) | 1,14 (1,11–1,24) | 1,23 (1,18–1,30) | 3,20 (3,11–4,21) | 0,98 (49%) | 0,91 (23%) | 0,35 (4%) |

Tập mở rộng, *k* = 800 (S2 3 lần, S6 5 lần):

| Thuật toán | 1 luồng | 2 luồng | 4 luồng (bản khoá) | 8 luồng | $S_2$ ($E_2$) | $S_4$ ($E_4$) | $S_8$ ($E_8$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S2 | 243,9 (242,6–256,2) | 240,7 (238,7–252,5) | 241,1 (240,7–255,2) | 265,0 (263,0–293,5) | 1,01 (51%) | 1,01 (25%) | 0,92 (12%) |
| S6 | 14,48 (14,37–16,20) | 12,36 (12,29–13,89) | 12,35 (12,07–14,76) | 20,23 (18,09–22,15) | 1,17 (59%) | 1,17 (29%) | 0,72 (9%) |

| Tập, thuật toán | Lượt | Nhân thưa, 1 luồng | Ước lượng phần dư, 1 luồng | Cận Amdahl ở 4 luồng | Đo được ở 4 luồng | CPU/đồng hồ ở 4 luồng |
|---|---:|---:|---:|---:|---:|---:|
| Chính, S2 | 1 | 10,4% | 3,5% | 2,83 | 1,00 | 4,1 |
| Chính, S4 | 1 | 30,7% | – | 2,08 | 0,99 | 4,1 |
| Chính, S6 | 1 | 18,8% | – | 2,56 | 0,83 | 6,5 |
| Chính, S2 | 2 | 10,6% | 3,6% | 2,80 | 1,00 | 4,0 |
| Chính, S4 | 2 | 33,5% | – | 1,99 | 1,10 | 4,1 |
| Chính, S6 | 2 | 18,1% | – | 2,59 | 0,91 | 6,5 |
| Mở rộng, S2 | 1 | 1,7% | 25,1% | 2,22 | 1,45 | 3,2 |
| Mở rộng, S6 | 1 | 10,7% | – | 3,03 | 1,20 | 4,7 |
| Mở rộng, S2 | 2 | 1,8% | 26,4% | 2,17 | 1,01 | 3,2 |
| Mở rộng, S6 | 2 | 10,9% | – | 3,02 | 1,17 | 4,7 |

Cận Amdahl $1/(s+(1-s)/p)$ lấy *s* là tỉ lệ thời gian một luồng của các phần **không** chia được: nhân thưa, và với S2 thêm bước ước lượng phần dư (`uoc_luong_phan_du`). Bước này tìm *k* trị riêng của một ma trận ba đường chéo, lặp lại mỗi 50 bước Lanczos; thời gian của nó không đổi theo số luồng (lượt 2, *k* = 800: 64,4 s với 1 luồng, 64,5 s với 4 và 8 luồng). Ở *k* = 100 nó nhỏ, nhưng ở *k* = 800 nó chiếm khoảng một phần tư thời gian S2, nên cận chỉ còn khoảng 2,2 lần. Mọi phần còn lại được coi là chia đều hoàn hảo, nên đây vẫn là mức lạc quan nhất. (Trường `can_amdahl` trong json chỉ tính phần nhân thưa nên lỏng hơn; bảng tính lại từ `phan_s`. S4 và S6 không đo tách bước nào ngoài nhân thưa.)

![Hệ số tăng tốc theo số luồng BLAS, lượt 2](../results/n4/n4_huong7_tang_toc.png)

- **Ở *k* = 100, 4 luồng không làm SVD nhanh hơn đáng kể ở lượt nào**: S2 1,00 và 1,00 lần; S4 0,99 và 1,10 lần; S6 chậm đi (0,83 và 0,91 lần).
- **Ở *k* = 800, S6 có vẻ được lợi ít**: 1,20 và 1,17 lần, cùng mức ở hai lượt, nhưng riêng số của lượt 1 không vượt độ dao động của lượt đó. S2 cho 1,45 rồi 1,01 lần nên không kết luận được.
- **Các phần một luồng không phải lý do duy nhất.** Theo Amdahl chúng vẫn cho phép 2,0–3,0 lần ở 4 luồng, cao hơn số đo ở mọi dòng. Phần dùng BLAS cũng không nhanh lên: ở S2 tập chính, tái trực giao và phần còn lại mất 3,52 → 3,40 s (lượt 1) và 3,06 → 2,99 s (lượt 2) khi đi từ 1 lên 4 luồng, cùng kiểu với phép `gemv` ở mục 3.3. Riêng S2 ở *k* = 800, bước ước lượng phần dư là giới hạn đáng kể.
- **8 luồng chậm hơn 4 luồng ở mọi thuật toán, cả hai lượt.** So với 1 luồng, nó cũng chậm hơn, trừ S2 ở *k* = 800 của lượt 1. Mức chậm khác nhau nhiều: S2 tập chính 2,9 và 1,2 lần, S6 tập chính 4,7 và 2,9 lần.
- **Giả thuyết cho S6: hai bản OpenBLAS tranh nhân CPU.** Thuật toán gọi xen kẽ BLAS của NumPy và của SciPy, và luồng của thư viện vừa xong vẫn quay chờ một lúc. Bằng chứng có ở cả hai lượt: khi đặt 4 luồng, S6 ở tập chính có tới 6,5 luồng bận, và chậm hơn khi chạy 1 luồng. Số đo ở 8 luồng **không** phân định được: lượt 2 có vẻ ủng hộ (bước trực giao khối của S6 chậm từ 0,54 lên 2,46 s trong khi QR đo riêng, chỉ dùng một thư viện, không chậm đi), nhưng ở lượt 1 QR đo riêng cũng chậm 5,6 và 3,6 lần, tức một thư viện cũng đủ gây chậm. Giả thuyết chưa được kiểm riêng.

### 3.5. Chấm điểm

Mọi truy vấn phát triển cùng một lô (ms, trung vị 15 lần). "Toàn bộ" gồm điểm T2, L1, H2 và danh sách top 100 của cả ba; các dòng trên là từng phần, đo riêng.

| Phần | Chính (500 truy vấn, *k* = 100): 1 | 2 | 4 | 8 luồng | Mở rộng (1.000 truy vấn, *k* = 800): 1 | 2 | 4 | 8 luồng |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 (nhân thưa) | 13,3 | 13,9 | 13,9 | 13,9 | 61,0 | 59,4 | 58,7 | 59,2 |
| LSA ($\hat Z\hat D^T$, `gemm`) | 15,5 | 12,4 | 11,5 | 15,0 | 475 | 323 | 284 | 371 |
| Kết hợp (chuẩn hoá, cộng điểm) | 62,1 | 59,2 | 61,7 | 60,9 | 315 | 297 | 292 | 297 |
| Lấy top 100 | 28,7 | 28,0 | 28,2 | 27,9 | 119 | 119 | 121 | 116 |
| **Toàn bộ** | 210 | 192 | 213 | 227 | 1.465 | 1.260 | 1.269 | 1.422 |

- **Chỉ phần nhân ma trận của LSA được lợi**, với 4 luồng: 1,13 và 1,35 lần (chính, lượt 1 và 2), 1,51 và 1,67 lần (mở rộng). BM25, kết hợp và top *k* chạy một luồng.
- Cả quy trình: ở tập chính nhiều nhất 1,01 và 1,09 lần, coi như không đổi; ở tập mở rộng nhiều nhất 1,26 và 1,16 lần, gần như đạt ngay ở 2 luồng. 8 luồng chậm hơn 4 ở cả hai tập và cả hai lượt.

### 3.6. Kết quả có đổi không

So với bản 4 luồng, trong cả hai lượt: $\sigma$ lệch tương đối nhiều nhất $3{,}4\cdot10^{-15}$ (tập chính) và $1{,}6\cdot10^{-15}$ (tập mở rộng); điểm BM25 và LSA không lệch khi dùng cùng $U_k$; danh sách top 10, top 100 và mọi chỉ số của L1, H2 không đổi ở truy vấn nào, với mọi thuật toán đã đo và mọi số luồng. Bản S2 4 luồng trùng số đã công bố ở chương 14. Số luồng vì vậy là lựa chọn về tốc độ, không phải tham số của phương pháp.

### 3.7. Nhận xét

- **Giữ 4 luồng như cấu hình khoá là chấp nhận được, nhưng lợi ích nhỏ.** Hệ số tăng tốc của 2 và 4 luồng chênh nhau không quá 0,12 ở mọi SVD và cả quy trình chấm, cả hai lượt.
- **Không nên đặt 8 luồng.** Ở cả hai lượt nó chậm hơn 4 luồng với mọi SVD và cả quy trình chấm. Chỉ vài phép nền nhanh hơn: `gemm` (rõ nhất ở lượt 2), và QR Householder ở tập chính của lượt 2 (153 so với 160 ms). Ở lượt 1, 8 luồng chậm hơn 1 luồng đến gần 6 lần. Cách hiểu hợp lý là 8 luồng chiếm hết CPU logic, không còn chỗ cho việc khác, và các luồng BLAS phải chờ luồng chậm nhất; điều này chưa được chứng minh.
- Muốn SVD nhanh hơn thì đổi thuật toán có lợi hơn nhiều so với thêm luồng: cùng lượt, cùng 4 luồng, S4 nhanh hơn S2 2,8 lần (lượt 1) và 3,2 lần (lượt 2) ở tập chính, với cùng chỉ số.

## 4. Đối chiếu với số thăm dò (🔢)

Số thăm dò ở đề cương mục 5.6d, đo trên dữ liệu cũ chỉ có tiêu đề, nên chỉ so được xu hướng và hệ số.

| 🔢 (thăm dò) | Đo được | Kết luận |
|---|---|---|
| Nhớ đệm stemming nhanh hơn 2,6 lần (0,37 → 0,14 s; 70.841 token, 17.627 từ khác nhau) | Riêng bước 5: 11,1 và 11,5 lần; cả bảy bước: 2,6 và 2,3 lần | Cùng chiều. Hệ số của riêng bước 5 cao hơn vì từ lặp lại nhiều hơn khi có tóm tắt (trúng đệm 93–94%, thăm dò khoảng 75%) |
| Băm, P@10 của T1: 0,150 ($2^{14}$), 0,163 ($2^{16}$), từ điển 0,168 | 0,151; 0,165; 0,171 (tập chính, không lọc) | Khớp xu hướng và độ lớn |
| Băm 0,08–0,09 s so với 0,10 s | scikit-learn: 0,144 so với 0,180 s (chỉ đếm tf); cả ma trận: không nhanh hơn đáng kể | Khớp với phép đếm; lợi ích mất đi khi tính cả tf×idf |
| Tăng luồng hầu như không giúp SVD ngẫu nhiên (1,81; 1,67; 1,59; 1,82 s với 1; 2; 4; 8 luồng) | S2, S4, S6 với 4 luồng: 0,83–1,45 lần (lượt 1), 0,91–1,17 lần (lượt 2); 8 luồng chậm hơn 4 ở cả hai lượt | Cùng hướng (thuật toán khác: thăm dò đo S3). Số cao nhất của lượt 1 là S2 ở *k* = 800, không lặp lại ở lượt 2 |
| BLAS 8 luồng cho truy vấn: 64 → 36 ms, 1,8 lần | Phần chấm LSA, 8 luồng: 0,55 và 1,33 lần (lượt 1), 1,03 và 1,28 lần (lượt 2); 4 luồng: 1,13 và 1,51, 1,35 và 1,67; cả quy trình tối đa 1,26 và 1,16 lần | **Không khớp ở 8 luồng.** Thăm dò dùng float32, *k* = 300 và chỉ đo phép nhân |
| $AX$ thưa không đổi theo số luồng (22,2–23,5 ms) | Lượt 2: 140–144 và 581–593 ms; lượt 1: 174–186 và 565–647 ms | Khớp; chênh lệch ở lượt 1 là dao động, vì phép này luôn chạy một luồng |

## 5. Hạn chế

- Một máy, một loại CPU 4 nhân. Trên máy nhiều nhân, nhiều kênh bộ nhớ, đường tăng tốc theo số luồng có thể khác hẳn.
- Container chạy trong máy ảo WSL2; hệ điều hành Windows và ứng dụng của người dùng dùng chung CPU. Các lần đo ở 8 luồng nhạy với việc này nhất.
- S2 ở *k* = 800 chỉ có 3 lần đo cho mỗi số luồng trong mỗi lượt, không đủ để cân bằng vị trí trong vòng.
- **Hai lượt của hướng 7 dùng cùng một thứ tự xáo** (mục 3.2), nên lượt 2 không kiểm được ảnh hưởng của thứ tự chạy.
- Các bảng chi tiết của hướng 7 lấy từ lượt 2, chọn sau khi thấy lượt 1 bất thường; vì vậy cả hai lượt đều được giữ và kết luận chỉ dựa trên phần giống nhau ở hai lượt. Các phép đo thời gian của hướng 5 chỉ có một lượt, cùng tối với lượt 1 của hướng 7.
- Phần chất lượng của bản băm ở tập mở rộng dùng S4 thay cho S2 của bản khoá, và L1, H2 chỉ đo ở bốn mức số ô.
- Feature hashing có dấu không được đo (lý do ở mục 2.1). Kho ở đây cố định và nhỏ; ưu điểm chính của feature hashing là xử lý luồng dữ liệu mà không cần lượt đọc để lập từ điển, tình huống này không được thử.
- **GPU chưa đo chính thức** (RTX 2060 chỉ có số thăm dò; T4 là phần không bắt buộc).
