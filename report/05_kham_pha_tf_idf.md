# Khám phá dữ liệu và ma trận tf×idf

## Khám phá dữ liệu

Mọi thống kê dưới đây tính trên **kho tài liệu** của hai tập chính thức (mục 3.6 của đề cương): tập chính có 5.496 tài liệu, tập mở rộng có 11.677 tài liệu. Kho là tập đã bỏ mọi truy vấn phát triển và kiểm thử, nên không thống kê nào dùng đến truy vấn kiểm thử. Văn bản được xử lý bằng quy trình chính thức ở chương trước (`src/preprocess.py`). Tên tạp chí chỉ được đếm để mô tả dữ liệu; nó không phải đặc trưng của mô hình. Hình và số liệu do `results/kham_pha/_kham_pha.py` tạo; số liệu nằm trong `results/kham_pha/kham_pha.json`.

### Độ dài tiêu đề và tóm tắt

![Hình 5.1](../results/kham_pha/do_dai.png)

**Hình 5.1.** Số từ của tiêu đề (hàng trên) và tóm tắt (hàng dưới), trước tiền xử lý (tách theo khoảng trắng trên văn bản gốc) và sau bước 1–5 (đếm cả từ lặp). Giá trị vượt 40 (tiêu đề) hoặc 600 (tóm tắt) được gộp vào cột cuối.

**Bảng 5.1.** Số từ mỗi tài liệu: trung bình / trung vị / lớn nhất

| Tập | Tiêu đề, gốc | Tiêu đề, sau bước 1–5 | Tóm tắt, gốc | Tóm tắt, sau bước 1–5 |
|---|---|---|---|---|
| Chính | 11,7 / 11 / 52 | 8,7 / 8 / 30 | 155,1 / 138 / 1.786 | 87,2 / 77 / 981 |
| Mở rộng | 12,0 / 11 / 57 | 8,8 / 8 / 41 | 169,8 / 150 / 4.779 | 95,5 / 84 / 2.008 |

*Nhận xét:* tóm tắt dài hơn tiêu đề khoảng 13–14 lần và tiền xử lý bỏ khoảng 44% số từ của tóm tắt so với khoảng 25% của tiêu đề, vì tóm tắt có nhiều từ chức năng hơn; sau khi thêm tóm tắt, mỗi tài liệu có khoảng 95–105 từ (đếm cả từ lặp) thay vì khoảng 9, đủ để tần số trong tài liệu bắt đầu có ý nghĩa.

Ở mỗi tập có một tóm tắt không còn từ nào sau bước 1–5, và tập mở rộng có 2 tiêu đề không còn từ nào. Các tài liệu này vẫn còn đủ từ ở phần còn lại nên không bị bỏ ở bước 7 trong chế độ tiêu đề kèm tóm tắt (chương trước, Bảng 4.5).

### Phân bố Zipf

![Hình 5.2](../results/kham_pha/zipf.png)

**Hình 5.2.** Tần số của từ trong kho (tổng số lần xuất hiện, sau bước 1–5) theo hạng, trục log–log. Đường đứt là đường thẳng khớp ở hạng 10–1.000.

Hệ số Zipf $s$ trong $f(r) \approx C\, r^{-s}$ được ước lượng bằng bình phương tối thiểu trên $\log f = \log C - s \log r$. Khoảng hạng 10–1.000 được chọn để bỏ đầu danh sách (bị tiền xử lý làm phẳng, vì từ phổ biến nhất là stop word đã bị bỏ) và đuôi tần số 1–2 (có dạng bậc thang).

**Bảng 5.2.** Phân bố tần số của từ trong kho

| Tập | Chế độ | Từ khác nhau | Tổng số từ | Từ có tổng tần số 1 | Từ có df = 1 | $s$ (hạng 10–1.000) | $R^2$ | $s$ (mọi hạng có $f \ge 2$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Chính | Tiêu đề kèm tóm tắt | 25.938 | 526.765 | 38,7% | 56,7% | 0,74 | 0,964 | 1,35 |
| Chính | Chỉ tiêu đề | 9.603 | 47.728 | 57,8% | 58,8% | 0,76 | 0,979 | 0,99 |
| Mở rộng | Tiêu đề kèm tóm tắt | 50.830 | 1.218.548 | 41,3% | 59,4% | 0,71 | 0,968 | 1,39 |
| Mở rộng | Chỉ tiêu đề | 17.425 | 103.143 | 58,9% | 59,8% | 0,72 | 0,979 | 1,07 |

*Nhận xét:* ở vùng giữa, tần số xấp xỉ thô luật lũy thừa ($s \approx 0{,}71$–$0{,}76$, $R^2 \ge 0{,}96$) và dốc hơn ở đuôi; khoảng 57–60% số từ khác nhau chỉ có trong một tài liệu (df = 1), nên bước 6 thu nhỏ từ vựng đi hơn một nửa (Bảng 4.5), và các từ này không làm hai tài liệu của kho giống nhau hơn.

Hai cột tỉ lệ đo hai đại lượng khác nhau: *tổng tần số* 1 nghĩa là từ chỉ xuất hiện đúng một lần trong cả kho (39–59%), còn *df* = 1 nghĩa là từ chỉ có trong một tài liệu nhưng có thể lặp lại trong tài liệu đó. Với chế độ kèm tóm tắt, hai tỉ lệ khác nhau rõ (38,7% so với 56,7% ở tập chính), vì khoảng một phần ba số từ có df = 1 được lặp lại trong chính tài liệu chứa nó; bước 6 lọc theo df.

Ước lượng $s$ khác nhiều giữa hai khoảng hạng (0,71–0,76 ở hạng 10–1.000 so với 0,99–1,39 trên mọi hạng có $f \ge 2$), nên hệ số chỉ dùng để so sánh giữa các tập và chế độ, không phải một hằng số của dữ liệu. Hệ số nhỏ hơn 1 ở vùng giữa có thể do stop word và stemming đã làm thay đổi đầu phân bố; giả thuyết này chưa được kiểm tra riêng.

### Số bài theo tạp chí

![Hình 5.3](../results/kham_pha/tap_chi.png)

**Hình 5.3.** 20 tạp chí nhiều bài nhất trong kho (trên) và phân bố số bài mỗi tạp chí (dưới).

**Bảng 5.3.** Số bài mỗi tạp chí trong kho

| Tập | Số tạp chí | Nhỏ nhất / trung vị / lớn nhất | 20 tạp chí lớn nhất chiếm | Hệ số Gini |
|---|---:|---|---:|---:|
| Chính | 71 | 40 / 59 / 246 | 48,8% | 0,27 |
| Mở rộng | 320 | 13 / 25 / 245 | 23,3% | 0,35 |

*Nhận xét:* phân bố lệch phải và nghiêng về vật lý (*Physical Review B* lớn nhất ở cả hai tập; phần lớn 10 tạp chí lớn nhất thuộc vật lý, vật liệu và âm học), nên với nhãn "cùng tạp chí", truy vấn thuộc tạp chí lớn có nhiều tài liệu liên quan hơn hẳn truy vấn thuộc tạp chí nhỏ, và điểm trung bình cần được đọc cùng với sự chênh lệch này.

### Số bài theo năm

![Hình 5.4](../results/kham_pha/nam.png)

**Hình 5.4.** Số bài trong kho theo năm xuất bản.

**Bảng 5.4.** Năm xuất bản

| Tập | Khoảng năm | Trung vị | Từ năm 2000 | Thập kỷ 2010 |
|---|---|---:|---:|---:|
| Chính | 1883–2019 | 2006 | 64,5% | 2.135 bài |
| Mở rộng | 1882–2019 | 2005 | 63,1% | 4.344 bài |

*Nhận xét:* số bài mỗi năm tăng mạnh từ thập kỷ 1950 đến khoảng 2012–2013, sau đó đi ngang hoặc giảm nhẹ (2012–2018: 192–271 bài/năm ở tập chính, 462–549 bài/năm ở tập mở rộng), nên gần hai phần ba số bài xuất bản từ năm 2000.

Năm 2019 chỉ có 33 bài (tập chính) và 95 bài (tập mở rộng), so với 245 và 549 bài năm 2018. Mức giảm đột ngột này nhiều khả năng do dữ liệu chỉ phủ một phần năm 2019, không phải do số bài thật sự giảm.

Bài xuất bản trước năm 1960 chiếm khoảng 2–3% kho (122 bài ở tập chính, 336 bài ở tập mở rộng). Văn phong và thuật ngữ của chúng có thể khác bài hiện đại, nhưng đây là một nhóm thiểu số.

Mọi bài trong kho đều có năm hợp lệ.

## Ma trận tf×idf

### Công thức và quy ước

Đề tài theo đúng mục 4.1 của đề cương. Ma trận $A$ có $m$ hàng là **từ** và $n$ cột là **tài liệu** của kho. Với logarit tự nhiên:

$$a_{ij}=(1+\ln tf_{ij})\cdot\ln\frac{n}{df_i}\quad(tf_{ij}>0),\qquad a_{ij}=0\text{ nếu }tf_{ij}=0.$$

Sau đó mỗi **cột** được chia cho độ dài Euclid của nó, nên mỗi tài liệu là một vector đơn vị và $\|A\|_F^2=n$. Truy vấn dùng cùng công thức, với $n$ và $df$ của kho. Ma trận tài liệu × từ, nếu cần, là $A^T$; ở dạng CSR, $A^T$ chính là $A$ ở dạng CSC, nên không phải sao chép dữ liệu.

Các đại lượng được tính trên kho **sau bước 7** của tiền xử lý: $n$ là số tài liệu còn lại và $df_i$ đếm trên các tài liệu đó, giống mã thăm dò. Từ vựng là từ vựng đã chọn ở bước 6. Vì vậy một từ thuộc từ vựng có thể có $df_i=0$ nếu mọi tài liệu chứa nó đều bị bỏ ở bước 7. Hàng của từ đó trong $A$ bằng 0, và $idf_i$ được đặt bằng 0 để truy vấn chứa từ này không nhận trọng số vô hạn. Trường hợp này chỉ xảy ra ở chế độ chỉ tiêu đề: 3 từ ở kho tập mở rộng, không có ở tập chính.

### Cách dựng ma trận

Cài đặt ở `src/weighting.py`, không có vòng lặp trên từng phần tử của ma trận:

1. **Đếm tf qua COO.** Mỗi lần từ $i$ xuất hiện trong tài liệu $j$ cho một bộ $(i, j, 1)$. Các bộ này tạo ma trận dạng COO (toạ độ). Khi chuyển sang CSR, các bộ trùng toạ độ được cộng dồn, cho đúng $tf_{ij}$. Từ ngoài từ vựng bị bỏ qua.
2. **df và idf.** Ở dạng CSR theo hàng là từ, $df_i$ là số phần tử khác 0 của hàng $i$, tức hiệu hai phần tử liên tiếp của mảng `indptr`. $idf_i=\ln(n/df_i)$.
3. **Phần tf.** Chỉ mảng `data` của CSR được thay bằng $1+\ln tf$; phần tử 0 không được lưu nên không bao giờ phải tính $\ln 0$.
4. **Nhân ma trận đường chéo.** $A' = \mathrm{diag}(idf)\,L$ nhân mỗi hàng với $idf_i$. Độ dài cột $\|a'_j\|$ được tính bằng cách cộng $a^2$ theo chỉ số cột; rồi $A = A'\,\mathrm{diag}(1/\|a'_j\|)$. Cột có độ dài 0 được giữ nguyên 0, không chia cho 0.
5. **Dạng chuẩn.** Phần tử bằng 0 sau khi nhân (từ có $idf=0$) bị xoá khỏi cấu trúc thưa; chỉ số cột trong mỗi hàng được sắp xếp. Ma trận kết quả không có phần tử 0 tường minh.

Ranh giới giữa kho và truy vấn được bảo đảm bằng cấu trúc của mã, giống chương trước: `TfIdf.hoc` là nơi duy nhất tính $n$, $df$, $idf$; `TfIdf.bien_doi_truy_van` chỉ dùng lại $idf$ đã có. Truy vấn không còn từ nào thuộc từ vựng cho vector 0.

### Ví dụ tính tay

Để có một ma trận đủ nhỏ để tính trên giấy, ví dụ dùng một **kho mini** gồm ba tiêu đề ngắn của kho tập chính (không phải truy vấn). Ở ví dụ này $n=3$, $df$ và $idf$ chỉ tính trên ba tài liệu, và từ vựng gồm mọi từ sau bước 1–5. Bước 6 không được áp dụng, vì với $n=3$ ngưỡng 10% sẽ loại hết mọi từ.

**Đề bài.** Tính ma trận tf×idf đã chuẩn hoá của ba tài liệu sau (đã qua bước 1–5):

| Tài liệu | Tiêu đề | Từ sau bước 1–5 |
|---|---|---|
| $d_1$ | Propagation of Waves in Helical Wave Guides | propag, wave, helic, wave, guid |
| $d_2$ | Sound propagation in a temporally varying waveguide | sound, propag, tempor, vari, waveguid |
| $d_3$ | Sound propagation through a bubbly wake | sound, propag, bubbl, wake |

Ba tài liệu được chọn để đủ các trường hợp: một từ lặp lại ($tf=2$), một từ có ở cả ba tài liệu ($df=n$), một từ có ở hai tài liệu, các từ còn lại có ở một tài liệu. Cách chọn được ghi trong `results/tf_idf/_tim_vi_du.py`.

**Đáp án.** Với $\ln 3 = 1{,}098612$ và $\ln 1{,}5 = 0{,}405465$:

- "propag": $df=3$, $idf=\ln(3/3)=0$. Từ có trong mọi tài liệu không giúp phân biệt tài liệu nào, nên trọng số bằng 0 ở cả ba cột.
- "sound": $df=2$, $idf=\ln 1{,}5=0{,}405465$.
- Tám từ còn lại: $df=1$, $idf=\ln 3=1{,}098612$.
- "wave" trong $d_1$: $tf=2$, nên $(1+\ln 2)\cdot\ln 3 = 1{,}693147\times1{,}098612=1{,}860112$.

Độ dài cột trước khi chuẩn hoá:

- $\|a'_1\|=\sqrt{1{,}860112^2+2\times1{,}098612^2}=2{,}423616$
- $\|a'_2\|=\sqrt{0{,}405465^2+3\times1{,}098612^2}=1{,}945572$
- $\|a'_3\|=\sqrt{0{,}405465^2+2\times1{,}098612^2}=1{,}605709$

**Bảng 5.5.** Ma trận tf×idf của kho mini (cột trọng số đã chuẩn hoá về độ dài 1)

| Từ | tf ($d_1$, $d_2$, $d_3$) | df | idf | $a_{i1}$ | $a_{i2}$ | $a_{i3}$ |
|---|---|---:|---:|---:|---:|---:|
| bubbl | 0, 0, 1 | 1 | 1,098612 | 0 | 0 | 0,684192 |
| guid | 1, 0, 0 | 1 | 1,098612 | 0,453295 | 0 | 0 |
| helic | 1, 0, 0 | 1 | 1,098612 | 0,453295 | 0 | 0 |
| propag | 1, 1, 1 | 3 | 0 | 0 | 0 | 0 |
| sound | 0, 1, 1 | 2 | 0,405465 | 0 | 0,208404 | 0,252515 |
| tempor | 0, 1, 0 | 1 | 1,098612 | 0 | 0,564673 | 0 |
| vari | 0, 1, 0 | 1 | 1,098612 | 0 | 0,564673 | 0 |
| wake | 0, 0, 1 | 1 | 1,098612 | 0 | 0 | 0,684192 |
| wave | 2, 0, 0 | 1 | 1,098612 | 0,767495 | 0 | 0 |
| waveguid | 0, 1, 0 | 1 | 1,098612 | 0 | 0,564673 | 0 |

Ma trận tần số có 13 phần tử khác 0; ma trận tf×idf còn 10, vì ba phần tử của "propag" bằng 0 và bị xoá khỏi cấu trúc thưa. Cosine giữa $d_2$ và $d_3$ là $0{,}208404\times0{,}252515=0{,}052625$; $d_1$ có cosine 0 với cả hai tài liệu kia. Ví dụ cho thấy hai hạn chế của túi từ. Thứ nhất, từ chung duy nhất "propag" có $idf=0$ trong kho mini nên không đóng góp gì. Thứ hai, "wave" và "waveguid" là hai từ khác nhau sau stemming, nên $d_1$ và $d_2$ không được coi là gần nhau dù cùng nói về sóng dẫn. LSA (chương sau) nhắm vào loại hạn chế thứ hai.

Đáp án do mã tính được ghi trong `results/tf_idf/tinh_tay.json` và được so với giá trị ghi sẵn trong kiểm tra tự động `test_khop_tinh_tay`.

### Kiểm tra tính đúng đắn

Các kiểm tra trong `tests/test_weighting.py` (16 kiểm tra, đều qua):

- **Khớp phép tính tay:** mọi tf, df, idf và trọng số của Bảng 5.5 khớp đến $10^{-6}$; bốn phần tử được so thêm với công thức đóng (ví dụ $(1+\ln2)\ln3/\|a'_1\|$) đến $10^{-14}$.
- **Dạng ma trận khớp công thức từng phần tử:** trên một kho ngẫu nhiên 200 tài liệu, ma trận do `weighting.py` dựng lệch dưới $10^{-14}$ so với vòng lặp tính từng $a_{ij}$ theo định nghĩa.
- **Mỗi cột có độ dài 1, nên $\|A\|_F^2=n$.**
- **df và idf chỉ tính trên kho:** biến đổi truy vấn có từ mới hoặc từ lặp không làm đổi $n$, $df$, $idf$ hay $A$; trọng số của truy vấn dùng $idf$ của kho; truy vấn có nội dung trùng một tài liệu cho đúng cột của tài liệu đó.
- **CSR dạng chuẩn:** chỉ số đã sắp xếp, không trùng, không có phần tử 0 tường minh, kể cả khi có từ mang $idf=0$; COO cộng dồn đúng từ lặp.
- **Vector 0 không sinh NaN:** cột độ dài 0 giữ nguyên 0; truy vấn rỗng, truy vấn chỉ gồm từ ngoài từ vựng, hoặc chỉ gồm từ có $idf=0$ cho vector 0; từ có $df=0$ có $idf=0$.

### Đối chiếu với số thăm dò

Để phát hiện lỗi lập trình, `weighting.py` được chạy trên kho của tập chính cũ của giai đoạn thăm dò (chỉ có tiêu đề; 8.299 bài trừ 2.000 truy vấn cũ, còn 6.299 bài trước bước 7). Đây là số thăm dò, chỉ dùng để kiểm tra mã, không phải kết quả chính thức. Số liệu do `results/tf_idf/_do_tf_idf.py` tạo, ghi trong `results/tf_idf/tf_idf.json`.

- **Biến thể như thăm dò** (tiêu đề thô, stop word tiếng Anh giữ 20 từ): ma trận **4.679 từ × 6.164 tài liệu**, 45.186 phần tử khác 0, đúng số thăm dò.
- **Quy trình chính thức** trên cùng kho cũ: 4.618 × 6.109, 44.540 phần tử khác 0, có 1 từ với $df=0$ sau bước 7. Chênh lệch với số thăm dò là do các quy tắc tiền xử lý đã chốt (chương trước).
- **So với ma trận thăm dò đã lưu.** Mã thăm dò `4_luu_ma_tran.py` lưu ma trận tf×idf của toàn bộ tập chính cũ (5.607 × 8.171, nguyên danh sách stop word). Với cùng tiền xử lý, `weighting.py` cho cùng kích thước, cùng 60.478 phần tử khác 0, cùng số phần tử trên mỗi hàng, và các giá trị của từng hàng lệch tối đa $2{,}2\times10^{-16}$, tức bằng nhau đến sai số làm tròn. Thứ tự cột của hai ma trận có thể khác nhau, nên các giá trị của mỗi hàng được sắp xếp trước khi so.

**Ví dụ xuyên suốt.** Bảng 5.6 tính lại bảng trọng số của tiêu đề "Scaling of the insulator-to-superconductor transition in ultrathin amorphous Bi films" ở mục 3.4 của đề cương, trên kho cũ với biến thể như thăm dò ($n = 6.164$).

**Bảng 5.6.** Ví dụ xuyên suốt: `weighting.py` so với bảng của đề cương

| Từ gốc | df | df (đề cương) | $\ln(n/df)$ | Đề cương | tf×idf chuẩn hoá | Đề cương |
|---|---:|---:|---:|---:|---:|---:|
| ultrathin | 5 | 5 | 7,1170 | 7,117 | 0,4920 | 0,492 |
| insul | 17 | 17 | 5,8933 | 5,893 | 0,4074 | 0,407 |
| superconductor | 18 | 18 | 5,8361 | 5,836 | 0,4035 | 0,403 |
| amorph | 24 | 24 | 5,5484 | 5,548 | 0,3836 | 0,384 |
| scale | 47 | 47 | 4,8763 | 4,876 | 0,3371 | 0,337 |
| transit | 83 | 83 | 4,3076 | 4,308 | 0,2978 | 0,298 |
| film | 104 | 104 | 4,0821 | 4,082 | 0,2822 | 0,282 |

df trùng hoàn toàn. idf và trọng số lệch tối đa 0,0004 và 0,0005, đúng bằng sai số làm tròn đến 3 chữ số thập phân của đề cương. Với quy trình chính thức trên cùng kho cũ ($n=6.109$), df của 7 từ không đổi; idf giảm khoảng 0,009 vì $n$ nhỏ hơn, nhưng trọng số chuẩn hoá chỉ lệch tối đa 0,0005. Lý do: cả 7 từ đều có tf = 1, nên mọi idf cùng giảm một lượng $\ln(6.164/6.109)$, và phép chuẩn hoá gần như triệt tiêu thay đổi này.

### Số đo trên hai tập chính thức

**Bảng 5.7.** Ma trận tf×idf của kho (từ × tài liệu)

| Tập | Chế độ | Kích thước | Phần tử khác 0 | Mật độ | Độ thưa | Tỉ lệ tf > 1 | Bộ nhớ CSR / ma trận đặc | Từ có df = 0 |
|---|---|---|---:|---:|---:|---:|---|---:|
| Chính | Tiêu đề kèm tóm tắt | 11.155 × 5.496 | 259.640 | 0,424% | 99,576% | 28,9% | 3,0 MB / 468 MB | 0 |
| Chính | Chỉ tiêu đề | 3.959 × 5.446 | 41.080 | 0,191% | 99,809% | 2,0% | 0,5 MB / 164 MB | 0 |
| Mở rộng | Tiêu đề kèm tóm tắt | 20.553 × 11.677 | 595.379 | 0,248% | 99,752% | 29,3% | 6,9 MB / 1.831 MB | 0 |
| Mở rộng | Chỉ tiêu đề | 7.008 × 11.517 | 90.483 | 0,112% | 99,888% | 2,0% | 1,1 MB / 616 MB | 3 |

Bộ nhớ tính theo MB = $2^{20}$ byte, số thực 8 byte; bộ nhớ CSR gồm ba mảng `data`, `indices`, `indptr`.

Ở cả bốn ma trận: mọi cột có độ dài 1 với sai lệch tối đa $1{,}2\times10^{-15}$, $\|A\|_F^2-n=0$ đến sai số làm tròn, không có cột 0, không có phần tử 0 tường minh, không có NaN hay vô cực. Thời gian dựng ma trận từ danh sách từ đã tiền xử lý là 0,03–0,27 giây (Docker, CPU, không có việc khác chạy cùng); thời gian tiền xử lý là 0,4–7,9 giây.

Biến đổi truy vấn được thử trên **phần phát triển**, không tính điểm truy hồi. $df$ không đổi sau khi biến đổi. Số truy vấn cho vector 0 là 3 / 4 ở tập chính (kèm tóm tắt / chỉ tiêu đề) và 2 / 3 ở tập mở rộng, đúng bằng số truy vấn rỗng sau khi lọc theo từ vựng ở Bảng 4.6. Các vector khác 0 có độ dài 1.

Thêm tóm tắt làm tỉ lệ phần tử có tf > 1 tăng từ khoảng 2% lên khoảng 29%. Khi chỉ có tiêu đề, gần như mọi phần tử có tf = 1, nên thừa số $1+\ln tf$ hầu như không có tác dụng (đề cương mục 3.3). Khi có tóm tắt, phần tf bắt đầu có vai trò thật, và khác biệt giữa tf×idf và BM25 (chương sau) không còn chỉ nằm ở chuẩn hoá độ dài. Mật độ tăng khoảng gấp đôi nhưng ma trận vẫn rất thưa (trên 99,5% là 0): dạng CSR của tập mở rộng chỉ cần 6,9 MB thay vì 1,8 GB nếu lưu đặc.
