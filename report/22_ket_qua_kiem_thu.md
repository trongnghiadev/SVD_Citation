# Kết quả trên tập kiểm thử

Chương này báo kết quả chính thức của đề tài: mọi phương pháp với cấu hình đã khoá, chấm trên truy vấn kiểm thử (đề cương mục 5.3, 5.7; checklist ngày 20). Tham số, cặp so sánh và quy tắc kết luận đã cố định ngày 19/12/2026 ở tag `khoa-cau-hinh` (chương 16), trước khi chấm. Mọi so sánh dùng bootstrap và hoán vị theo cụm tạp chí, 10.000 lần, seed 20261228. Mỗi tập là một họ Holm riêng: *m* = 4 cho bốn cặp chính, *m* = 2 cho hai cặp bổ trợ. Hai tập báo cạnh nhau, không gộp kết luận.

Số gốc nằm ở `results/kiem_thu/kiem_thu/`. Bảng và hình trong chương sinh từ số gốc bằng `results/kiem_thu/_tong_hop_kiem_thu.py` và `_ve_kiem_thu.py`; hai script này không chấm lại gì. Lệnh `python results/kiem_thu/_tong_hop_kiem_thu.py --kiem` so nguyên khối các bảng số của chương với số gốc. Lệnh này bỏ qua hai bảng mô tả (bảng tên trùng và bảng bằng chứng). Với lời văn, nó chỉ kiểm mỗi số từ ba chữ số thập phân có xuất hiện trong một bảng nào đó; nó không kiểm số có được dùng đúng ý hay không.

**Tóm tắt.**

- **Bốn cặp chính.** Ở tập mở rộng, ba cặp đạt: T2 − T1, T2 − L1, H2 − T2. Ở tập chính, hai cặp đạt: T2 − T1 và H2 − T2. Cặp T2 − L1 ở tập chính và cặp H2 − H1 ở cả hai tập là *chưa đủ bằng chứng*. "Đạt ở cả hai tập" không phải hai lần xác nhận độc lập, vì hai tập có nhiều bài chung (mục 7).
- **LSA gốc kém BM25 về nDCG@10 ở tập mở rộng** (0,1050 so với 0,1184). Kết luận này chỉ áp dụng cho *k* ≤ 800: *k* khoá của L1 nằm ở biên trên của lưới, nên phép so nghiêng về bất lợi cho LSA (mục 3). Ở tập chính, chưa đủ bằng chứng về phía nào.
- **Kết hợp LSA với BM25 (giả thuyết H3) đạt ở cả hai tập.** So với BM25, H2 tăng R@100 thêm 0,0373 (chính) và 0,0261 (mở rộng), và thoả điều kiện không làm giảm nDCG@10 quá 0,005. Ở tập mở rộng, điều kiện này chỉ thoả sát: cận dưới là −0,0031 so với ngưỡng −0,005. Khoảng tin cậy ở đó chứa 0, nên không nói H2 làm tăng nDCG@10.
- **H2 có đánh đổi.** Ở tập chính, R@100 trung bình của H2 (0,1601) thấp hơn LSA riêng (0,1800) và H1 (0,1658). Ở tập mở rộng, nó cũng thấp hơn H1 (0,1381 so với 0,1422). Chưa đủ bằng chứng rằng thay TF-IDF bằng BM25 trong cấu hình kết hợp làm tăng nDCG@10 (cặp H2 − H1).
- **Đổi ma trận trước SVD (cặp bổ trợ CA1 − L1) đạt ở cả hai tập**: nDCG@10 tăng 0,0580 và 0,0173 so với LSA gốc. Cặp bổ trợ CA2 − T2 cũng đạt ở cả hai tập. Phân tích tương ứng thay cho LSA là phương pháp đã công bố [54], không phải đề xuất mới của đề tài.
- **Ở tập mở rộng, nDCG@10 trên truy vấn kiểm thử thấp hơn so với trên truy vấn phát triển, ở cả mười phương pháp.** Cặp H2 − H1 ở tập này từng thoả quy tắc kết luận trên truy vấn phát triển, nhưng không lặp lại trên truy vấn kiểm thử.
- Nhãn "liên quan" trong mọi số dưới đây là *cùng tạp chí*, một nhãn thay thế.

**Tên trùng.** Đề cương dùng cùng ký hiệu cho giả thuyết và cho phương pháp. Trong chương này, tên giả thuyết luôn đi sau chữ "giả thuyết"; H1, H2 đứng một mình là phương pháp; phương pháp H3 luôn ghi "H3 (RRF)".

| Tên trùng | Giả thuyết | Phương pháp |
|---|---|---|
| H1 | Sai số luôn giảm theo *k*, chất lượng truy hồi thì không nhất thiết (RQ1) | TF-IDF + LSA, tuyến tính |
| H2 | H2a: BM25 tốt hơn TF-IDF. H2b: LSA thuần kém BM25. H2c: khoảng cách đó hẹp lại khi có tóm tắt (RQ2) | BM25 + LSA, tuyến tính |
| H3 | Kết hợp tăng R@100 mà không giảm nDCG@10 quá 0,005 (RQ3); **kiểm bằng phương pháp H2** | BM25 + LSA, cộng nghịch đảo hạng (RRF) |

## 1. Cách chạy

### 1.1. Một lượt chấm duy nhất

Lượt chấm chạy từ 00:48:21 đến 01:23:07 ngày 28/12/2026 bằng script vỏ lấy từ tag. Mã chạy trong một worktree ở đúng commit của tag, với image Docker đã ghim. Trước khi chấm, script kiểm SHA-256 của dữ liệu và danh sách truy vấn, mã băm của 25 file mã và cấu hình, phiên bản thư viện, số luồng và image; không mục nào lệch. Script chỉ đọc tham số từ `configs/khoa.json` và không có nhánh chọn tham số.

Ngay trước đó, cùng quy trình được chạy khô trên truy vấn **phát triển** (00:13–00:47). Cả 114 mục đối chiếu trùng với số đã công bố ở các chương 12–16, và chỉ số từng truy vấn trùng từng byte với lần chạy ngày 19/12. Vậy script chấm đúng cấu hình đã khoá.

| Bằng chứng | Nơi ghi |
|---|---|
| Một dòng bắt đầu, một dòng kết thúc, mã thoát 0, không có dòng chạy lại | `kiem_thu/_may.log` |
| File đánh dấu 00:48:21, trùng giờ bắt đầu trong log. Script vỏ từ chối chấm khi đã có file số | `kiem_thu/_da_bat_dau_cham` |
| Commit đang chạy trùng commit của tag (`1c95037`); image trùng bản khoá | `kiem_thu/_may.log`, `cham_khoa_kiem_thu.json` |
| 0 file mã lệch trong 25 file khoá, 0 lỗi kiểm tra trước | `cham_khoa_kiem_thu.json`, mục `kiem_tra_truoc` |
| 12/12 lần tính SVD hội tụ | `kiem_thu/_cham_khoa.log` |
| Truy vấn đã chấm đúng bằng phần `kiem_thu` của danh sách khoá: 500 và 1.000 | hai csv theo truy vấn; script tổng hợp so lại |
| Số gốc được commit ngay sau khi chấm (01:23:55), trước mọi phân tích | commit `4f62278` |

Các dấu vết này do chính quy trình của đề tài ghi ra. Chúng cho phép kiểm tra tính nhất quán, không phải xác nhận của một bên thứ ba.

Truy vấn kiểm thử của hai tập không trùng nhau, và không trùng truy vấn phát triển của tập nào. Tập chính có 500 truy vấn thuộc 71 tạp chí, tập mở rộng có 1.000 truy vấn thuộc 282 tạp chí.

### 1.2. Tính lại độc lập từ chỉ số từng truy vấn

Từ hai csv, script tổng hợp tính lại trung bình, chênh lệch, khoảng tin cậy, p hoán vị, Holm và kết luận bằng các hàm viết riêng, không dùng `src/evaluation.py`. Phép tính lại này kiểm bước thống kê. Nó **không** kiểm bước xếp hạng và bước tính chỉ số của từng truy vấn, vì csv đã là đầu ra của hai bước đó.

Chuỗi số ngẫu nhiên giữ nguyên (cùng seed) để so được từng số, nên p trùng nhau là điều phải có khi hai bản mã cùng đúng công thức. Với 10 seed khác (1 đến 10), kết luận của cả 12 cặp và điều kiện nDCG@10 không đổi (`tong_hop_kiem_thu.json`, mục `doi_seed`). Seed chính thức vẫn là 20261228.

Cột CI của từng phương pháp ở mục 2 không thuộc phần viết riêng: nó dùng `bootstrap_cum` của `src/evaluation.py`.

csv ghi 6 chữ số có nghĩa, nên mỗi chỉ số lệch tối đa 5 × 10⁻⁷ so với số đầy đủ. Trung bình bootstrap là trung bình có trọng số của các chỉ số đó nên không lệch hơn; với hiệu của hai phương pháp, mức lệch tối đa là 10⁻⁶. Với số json chỉ lưu 4 chữ số thập phân, dung sai cộng thêm 5 × 10⁻⁵.

| Nhóm số tính lại từ csv | Số ô (hai tập) | Dung sai | Lệch lớn nhất | Số ô khác khi làm tròn 4 chữ số | Kết quả |
|---|---:|---:|---:|---:|---|
| Trung bình | 144 | 5,1 × 10⁻⁵ | 5,0 × 10⁻⁵ | 0 | khớp |
| Chênh và CI của 6 cặp, json đầy đủ | 38 | 1,0 × 10⁻⁶ | 2,4 × 10⁻⁸ | – | khớp |
| Kết luận | 18 | phải trùng | 0 | – | khớp |
| Chênh, json 4 chữ số | 114 | 5,1 × 10⁻⁵ | 4,9 × 10⁻⁵ | 0 | khớp |
| CI cụm, json 4 chữ số | 228 | 5,1 × 10⁻⁵ | 5,0 × 10⁻⁵ | 0 | khớp |
| p hoán vị, json 4 chữ số | 114 | phải trùng | 0 | – | khớp |
| p hoán vị của 6 cặp, json đầy đủ | 12 | 1,0 × 10⁻¹⁵ | 0 | – | khớp |
| p sau Holm | 12 | 1,0 × 10⁻¹² | 0 | – | khớp |

Mọi nhóm đều khớp. Chỗ json lưu số đầy đủ, mức lệch lớn nhất là 2,4 × 10⁻⁸. Chỗ json chỉ lưu 4 chữ số, số tính lại làm tròn ra đúng số trong json ở mọi ô. Phần **không** tính lại được là L1 ở *k* = 100 của tập mở rộng (trung bình, và dòng L1 của P1), vì csv không lưu cột này; các số đó lấy thẳng từ json.

Trong các bảng dưới, mỗi ô làm tròn một lần từ số thô. Vì vậy hiệu của hai ô đã làm tròn có thể lệch một đơn vị ở chữ số cuối so với ô chênh lệch.

## 2. Kết quả chính

### 2.1. Tập chính

Kho 5.496 bài, 500 truy vấn kiểm thử.

| Phương pháp | Tham số đã khoá (tập chính) | nDCG@10 | P@10 | R@100 | CI 95% của nDCG@10 |
|---|---|---:|---:|---:|---:|
| T1 | không có | 0,1823 | 0,1704 | 0,1179 | [0,1550; 0,2100] |
| T2 | $k_1$ = 1,5; *b* = 0,5 | 0,2014 | 0,1860 | 0,1228 | [0,1685; 0,2335] |
| L1 | *k* = 100 | 0,1971 | 0,1914 | 0,1800 | [0,1634; 0,2305] |
| L2 | *k* = 200; $k_1$ = 1,5; *b* = 0,5 | 0,1741 | 0,1656 | 0,1478 | [0,1461; 0,2017] |
| H1 | *k* = 100; α = 0,5 | 0,2080 | 0,1968 | 0,1658 | [0,1750; 0,2412] |
| H2 | *k* = 100; α = 0,5; $k_1$ = 1,5; *b* = 0,5 | 0,2173 | 0,2048 | 0,1601 | [0,1806; 0,2534] |
| H3 (RRF) | *k* = 100; hằng số 60 | 0,2080 | 0,2000 | 0,1628 | [0,1721; 0,2437] |
| CA1 | *k* = 100 | 0,2550 | 0,2446 | 0,2294 | [0,2061; 0,3064] |
| CA2 | *k* = 100; α = 0,5; $k_1$ = 1,5; *b* = 0,5 | 0,2417 | 0,2320 | 0,2016 | [0,2004; 0,2838] |

| Cặp so sánh, tập chính | Chênh lệch | CI 95% theo cụm | p hoán vị | p sau Holm | Kết luận |
|---|---:|---:|---:|---:|---|
| T2 − T1 (nDCG@10) | +0,0191 | [+0,0073; +0,0312] | 0,0037 | 0,0111 | **đạt** |
| T2 − L1 (nDCG@10) | +0,0044 | [−0,0088; +0,0173] | 0,5320 | 0,5320 | **chưa đủ bằng chứng** |
| H2 − T2 (R@100) | +0,0373 | [+0,0281; +0,0468] | 0,0001 | 0,0004 | **đạt** |
| H2 − H1 (nDCG@10) | +0,0093 | [−0,0003; +0,0193] | 0,0810 | 0,1620 | **chưa đủ bằng chứng** |

| Cặp bổ trợ, tập chính | Chênh lệch | CI 95% theo cụm | p hoán vị | p sau Holm | Kết luận |
|---|---:|---:|---:|---:|---|
| CA1 − L1 (nDCG@10) | +0,0580 | [+0,0314; +0,0865] | 0,0001 | 0,0002 | **đạt** |
| CA2 − T2 (R@100) | +0,0787 | [+0,0608; +0,0983] | 0,0001 | 0,0002 | **đạt** |

### 2.2. Tập mở rộng

Kho 11.677 bài, 1.000 truy vấn kiểm thử.

| Phương pháp | Tham số đã khoá (tập mở rộng) | nDCG@10 | P@10 | R@100 | CI 95% của nDCG@10 |
|---|---|---:|---:|---:|---:|
| T1 | không có | 0,1092 | 0,1001 | 0,1095 | [0,0945; 0,1245] |
| T2 | $k_1$ = 0,9; *b* = 0,75 | 0,1184 | 0,1077 | 0,1121 | [0,1025; 0,1351] |
| L1 | *k* = 800 | 0,1050 | 0,0972 | 0,1294 | [0,0893; 0,1212] |
| L2 | *k* = 800; $k_1$ = 0,9; *b* = 0,75 | 0,0928 | 0,0865 | 0,1120 | [0,0792; 0,1071] |
| H1 | *k* = 100; α = 0,5 | 0,1207 | 0,1117 | 0,1422 | [0,1045; 0,1378] |
| H2 | *k* = 100; α = 0,5; $k_1$ = 0,9; *b* = 0,75 | 0,1203 | 0,1109 | 0,1381 | [0,1033; 0,1384] |
| H3 (RRF) | *k* = 300; hằng số 60 | 0,1130 | 0,1047 | 0,1370 | [0,0961; 0,1306] |
| CA1 | *k* = 300 | 0,1222 | 0,1164 | 0,1670 | [0,1026; 0,1431] |
| CA2 | *k* = 300; α = 0,5; $k_1$ = 0,9; *b* = 0,75 | 0,1345 | 0,1263 | 0,1607 | [0,1157; 0,1543] |

| Cặp so sánh, tập mở rộng | Chênh lệch | CI 95% theo cụm | p hoán vị | p sau Holm | Kết luận |
|---|---:|---:|---:|---:|---|
| T2 − T1 (nDCG@10) | +0,0092 | [+0,0028; +0,0156] | 0,0064 | 0,0128 | **đạt** |
| T2 − L1 (nDCG@10) | +0,0134 | [+0,0047; +0,0221] | 0,0028 | 0,0084 | **đạt** |
| H2 − T2 (R@100) | +0,0261 | [+0,0210; +0,0316] | 0,0001 | 0,0004 | **đạt** |
| H2 − H1 (nDCG@10) | −0,0005 | [−0,0058; +0,0048] | 0,8629 | 0,8629 | **chưa đủ bằng chứng** |

| Cặp bổ trợ, tập mở rộng | Chênh lệch | CI 95% theo cụm | p hoán vị | p sau Holm | Kết luận |
|---|---:|---:|---:|---:|---|
| CA1 − L1 (nDCG@10) | +0,0173 | [+0,0055; +0,0291] | 0,0038 | 0,0038 | **đạt** |
| CA2 − T2 (R@100) | +0,0486 | [+0,0414; +0,0562] | 0,0001 | 0,0002 | **đạt** |

![Chỉ số của từng phương pháp trên tập kiểm thử](../results/kiem_thu/kiem_thu_chi_so.png)

*Hình 1. Chỉ số trên tập kiểm thử; vạch ngang là CI 95% theo cụm tạp chí của từng phương pháp. Màu: xám là phương pháp không dùng SVD (T1, T2, T3), vàng cam là LSA (L1, L2), hồng là kết hợp với LSA (H1, H2, H3 (RRF)), xanh dương là phân tích tương ứng (CA1, CA2). T3, H3 (RRF) và L2 là mục báo riêng (mục 5). Mỗi khung có thang riêng và trục không bắt đầu từ 0. Không so hai phương pháp bằng cách nhìn hai CI có chồng nhau hay không.*

![Chênh lệch của các cặp chỉ định trước](../results/kiem_thu/kiem_thu_chenh_cap.png)

*Hình 2. Chênh lệch của các cặp chỉ định trước. Xanh lá là cặp chính, xanh dương là cặp bổ trợ. Chấm đặc hay rỗng theo p sau Holm; vạch ngang là CI 95% chưa hiệu chỉnh. Ô vuông xám là điều kiện nDCG@10 của giả thuyết H3, không phải một cặp kiểm định; vạch đen là ngưỡng −0,005. Các hàng dùng chỉ số khác nhau (ghi trong ngoặc), nên không so độ dài hay vị trí giữa các hàng khác chỉ số.*

**Cách đọc CI của từng phương pháp.** Cột này cho biết điểm trung bình dao động bao nhiêu khi đổi tạp chí. Không dùng nó để so hai phương pháp. Hai phương pháp chấm trên cùng truy vấn, nên phải nhìn CI của *chênh lệch*. Ví dụ ở tập chính, CI của T1 và T2 chồng lên nhau nhiều, nhưng CI của T2 − T1 nằm trên 0.

p hoán vị 0,0001 là giá trị nhỏ nhất mà 10.000 lần hoán vị cho ra được.

## 3. Kết luận từng giả thuyết

Quy tắc của mục 5.3: một cặp *đạt* khi chênh > 0 và p sau Holm ≤ 0,05. Khi p sau Holm > 0,05, kết luận là *chưa đủ bằng chứng*. Câu này **không** có nghĩa là hai phương pháp như nhau: dữ liệu còn phù hợp với mọi mức chênh trong khoảng tin cậy.

| Giả thuyết | Cặp | Tập chính | Tập mở rộng |
|---|---|---|---|
| Giả thuyết H2a: BM25 hơn TF-IDF | T2 − T1 (nDCG@10) | **đạt** | **đạt** |
| Giả thuyết H2b: LSA thuần kém BM25 | T2 − L1 (nDCG@10) | **chưa đủ bằng chứng** | **đạt**; chỉ áp dụng cho *k* ≤ 800 |
| Giả thuyết H3: kết hợp tăng R@100 mà không giảm nDCG@10 quá 0,005 | H2 − T2 (R@100) | **đạt**; điều kiện nDCG@10 thoả | **đạt**; điều kiện nDCG@10 thoả |
| Đóng góp của BM25 trong cấu hình kết hợp | H2 − H1 (nDCG@10) | **chưa đủ bằng chứng** | **chưa đủ bằng chứng** |
| Bổ trợ: CA1 hơn LSA gốc | CA1 − L1 (nDCG@10) | **đạt** | **đạt** |
| Bổ trợ: BM25 + CA hơn BM25 | CA2 − T2 (R@100) | **đạt** | **đạt** |

- **Giả thuyết H2a.** BM25 hơn TF-IDF 0,0191 (chính) và 0,0092 (mở rộng).
- **Giả thuyết H2b.** Ở tập mở rộng, BM25 hơn LSA 0,0134. Ở tập chính, chênh chỉ 0,0044 với khoảng tin cậy [−0,0088; +0,0173] và p sau Holm 0,5320. Dữ liệu còn phù hợp với việc BM25 kém LSA tới 0,0088 hoặc hơn LSA tới 0,0173.

  **Cảnh báo cho tập mở rộng** (chương 16, mục 4): L1 ở đây dùng *k* = 800, biên trên của lưới. Trên truy vấn phát triển, nDCG@10 của L1 vẫn tăng tại đó, nên L1 có thể chưa đạt mức tốt nhất. Điều này nghiêng về bất lợi cho LSA trong cặp T2 − L1. Vì vậy kết luận chỉ áp dụng cho LSA với *k* ≤ 800, không phải cho LSA nói chung.
- **Đóng góp của BM25.** Thay TF-IDF bằng BM25 trong cấu hình kết hợp cho chênh +0,0093 ở tập chính (p sau Holm 0,1620) và −0,0005 ở tập mở rộng (p sau Holm 0,8629). Chưa đủ bằng chứng rằng thay TF-IDF bằng BM25 trong cấu hình kết hợp làm tăng nDCG@10.
- **Giả thuyết H3.** R@100 tăng ở cả hai tập, p sau Holm 0,0004. Điều kiện nDCG@10 xét cận dưới của khoảng tin cậy, ở bảng sau.

| Điều kiện của giả thuyết H3 | H2 − T2 (nDCG@10) | CI 95% theo cụm | Ngưỡng của cận dưới | Cận dưới − ngưỡng | Điều kiện |
|---|---:|---:|---:|---:|---|
| Chính | +0,0158 | [+0,0070; +0,0247] | −0,0050 | +0,0120 | thoả |
| Mở rộng | +0,0019 | [−0,0031; +0,0070] | −0,0050 | +0,0019 | thoả |

Ở tập mở rộng, điều kiện được thoả với khoảng cách hẹp: cận dưới chỉ cao hơn ngưỡng 0,0019. Khoảng tin cậy ở đó chứa 0. Vì vậy kết quả chỉ nói H2 *không làm giảm nDCG@10 quá mức cho phép*, không nói H2 làm tăng nDCG@10.

**Giả thuyết H2c là phần bổ trợ.** Không cặp chỉ định trước nào kiểm nó. Chương chỉ báo số ở mục 5.2, không ghi đạt hay không đạt.

Lượt chấm này không trả lời RQ1 và RQ4. Mỗi phương pháp chỉ có một cấu hình khoá, nên không có đường cong theo *k*; phần đó đo trên truy vấn phát triển (chương 13). Các câu hỏi về thuật toán SVD, thời gian và bộ nhớ nằm ở chương 10, 11, 18 và 21.

## 4. Từ LSA gốc đến các cải tiến

Đề tài xoay quanh LSA. LSA gốc (L1) tính SVD của ma trận tf×idf rồi so cosine trong không gian *k* chiều. Có ba hướng cải tiến: đổi ma trận trước khi tính SVD (CA1, theo phương pháp phân tích tương ứng đã công bố [54]), kết hợp điểm với một phương pháp so khớp từ (H1, H2, H3 (RRF)), và làm cả hai (CA2). BM25 là mốc so sánh. Số [54] theo danh mục tài liệu tham khảo của đề cương: Qi, Hessen và van der Heijden (2024), *Journal of Intelligent Information Systems*.

Bảng dưới ghi số trung bình, trong ngoặc là chênh so với L1. **Bảng này chỉ để mô tả.** Trong các chênh lệch với L1, chỉ CA1 − L1 và T2 − L1 ở nDCG@10 là cặp chỉ định trước; các số còn lại không có kiểm định và không dùng để kết luận.

| Bước | Phương pháp | Chính: nDCG@10 | Chính: R@100 | Mở rộng: nDCG@10 | Mở rộng: R@100 |
|---|---|---:|---:|---:|---:|
| Mốc so sánh | T2 | 0,2014 (+0,0044) | 0,1228 (−0,0572) | 0,1184 (+0,0134) | 0,1121 (−0,0173) |
| LSA gốc | L1 | 0,1971 | 0,1800 | 0,1050 | 0,1294 |
| Đổi ma trận trước SVD | CA1 | 0,2550 (+0,0580) | 0,2294 (+0,0494) | 0,1222 (+0,0173) | 0,1670 (+0,0376) |
| Kết hợp với TF-IDF | H1 | 0,2080 (+0,0109) | 0,1658 (−0,0143) | 0,1207 (+0,0158) | 0,1422 (+0,0128) |
| Kết hợp với BM25, tuyến tính | H2 | 0,2173 (+0,0202) | 0,1601 (−0,0199) | 0,1203 (+0,0153) | 0,1381 (+0,0087) |
| Kết hợp với BM25, RRF | H3 (RRF) | 0,2080 (+0,0109) | 0,1628 (−0,0173) | 0,1130 (+0,0080) | 0,1370 (+0,0076) |
| Đổi ma trận và kết hợp với BM25 | CA2 | 0,2417 (+0,0446) | 0,2016 (+0,0215) | 0,1345 (+0,0295) | 0,1607 (+0,0313) |

- **LSA gốc có độ phủ cao hơn BM25, nhưng đầu danh sách thì không.** Ở cả hai tập, số trung bình R@100 của L1 cao hơn BM25, còn nDCG@10 thấp hơn. Riêng nDCG@10 ở tập chính, chênh lệch là chưa đủ bằng chứng (mục 3).
- **Đổi ma trận.** CA1 hơn L1 về số trung bình ở cả hai chỉ số và cả hai tập; riêng nDCG@10 là cặp bổ trợ đã đạt. CA1 khác L1 ở nhiều điểm cùng lúc: đầu vào là số đếm thô thay cho tf×idf, có bước trừ phần kỳ vọng theo tổng hàng và tổng cột, có chuẩn hoá theo hai tổng đó, và ở tập mở rộng *k* cũng khác (300 so với 800). Kết quả nói về cả gói thay đổi, không tách được phần nào mang lại lợi ích. Ở tập mở rộng, L1 nằm ở biên *k* = 800 nên có thể chưa đạt mức tốt nhất, và cảnh báo của giả thuyết H2b ở mục 3 cũng áp dụng cho cặp CA1 − L1.
- **Kết hợp với BM25 có đánh đổi.** H2 cao hơn cả BM25 và L1 về nDCG@10 trung bình ở hai tập. Nhưng ở tập chính, R@100 của H2 (0,1601) thấp hơn L1 (0,1800) và H1 (0,1658), và nằm giữa BM25 (0,1228) với L1. Ở tập mở rộng, R@100 của H2 (0,1381) cao hơn L1 (0,1294) nhưng vẫn thấp hơn H1 (0,1422).
- **Đổi ma trận rồi kết hợp.** CA2 cao hơn H2 về số trung bình ở cả hai chỉ số và cả hai tập. Ở tập chính, CA1 dùng một mình lại cao hơn CA2, cả nDCG@10 (0,2550 so với 0,2417) lẫn R@100 (0,2294 so với 0,2016). Ở tập mở rộng, CA2 cao hơn về nDCG@10 (0,1345 so với 0,1222), CA1 cao hơn về R@100 (0,1670 so với 0,1607). Hai cặp CA2 − H2 và CA1 − CA2 không được chỉ định trước, nên ở đây chỉ mô tả, không kiểm định thêm.

Vai trò trong giao thức giữ nguyên: bốn cặp ở mục 3 là kết quả chính; hai cặp CA là bổ trợ, dù cả hai đều đạt ở hai tập.

### 4.1. Các chỉ số kèm của sáu cặp

In đậm là chỉ số chỉ định trước. Các ô khác có p **chưa hiệu chỉnh**, chỉ để mô tả.

| Tập | Cặp | nDCG@10 | P@10 | R@100 |
|---|---|---:|---:|---:|
| Chính | T2 − T1 | **+0,0191 [+0,0073; +0,0312]; p = 0,0037** | +0,0156 [+0,0041; +0,0275]; p = 0,0161 | +0,0049 [−0,0002; +0,0105]; p = 0,0766 |
| Chính | T2 − L1 | **+0,0044 [−0,0088; +0,0173]; p = 0,5320** | −0,0054 [−0,0171; +0,0061]; p = 0,3816 | −0,0572 [−0,0744; −0,0415]; p = 0,0001 |
| Chính | H2 − T2 | +0,0158 [+0,0070; +0,0247]; p = 0,0011 | +0,0188 [+0,0100; +0,0272]; p = 0,0004 | **+0,0373 [+0,0281; +0,0468]; p = 0,0001** |
| Chính | H2 − H1 | **+0,0093 [−0,0003; +0,0193]; p = 0,0810** | +0,0080 [−0,0016; +0,0179]; p = 0,1421 | −0,0057 [−0,0096; −0,0017]; p = 0,0070 |
| Chính | CA1 − L1 | **+0,0580 [+0,0314; +0,0865]; p = 0,0001** | +0,0532 [+0,0286; +0,0797]; p = 0,0001 | +0,0494 [+0,0282; +0,0723]; p = 0,0001 |
| Chính | CA2 − T2 | +0,0402 [+0,0281; +0,0536]; p = 0,0001 | +0,0460 [+0,0320; +0,0612]; p = 0,0001 | **+0,0787 [+0,0608; +0,0983]; p = 0,0001** |
| Mở rộng | T2 − T1 | **+0,0092 [+0,0028; +0,0156]; p = 0,0064** | +0,0076 [+0,0019; +0,0133]; p = 0,0121 | +0,0026 [−0,0002; +0,0057]; p = 0,0812 |
| Mở rộng | T2 − L1 | **+0,0134 [+0,0047; +0,0221]; p = 0,0028** | +0,0105 [+0,0031; +0,0177]; p = 0,0053 | −0,0173 [−0,0259; −0,0102]; p = 0,0001 |
| Mở rộng | H2 − T2 | +0,0019 [−0,0031; +0,0070]; p = 0,4835 | +0,0032 [−0,0014; +0,0079]; p = 0,1966 | **+0,0261 [+0,0210; +0,0316]; p = 0,0001** |
| Mở rộng | H2 − H1 | **−0,0005 [−0,0058; +0,0048]; p = 0,8629** | −0,0008 [−0,0055; +0,0039]; p = 0,7780 | −0,0041 [−0,0065; −0,0016]; p = 0,0007 |
| Mở rộng | CA1 − L1 | **+0,0173 [+0,0055; +0,0291]; p = 0,0038** | +0,0192 [+0,0083; +0,0299]; p = 0,0007 | +0,0376 [+0,0246; +0,0504]; p = 0,0001 |
| Mở rộng | CA2 − T2 | +0,0161 [+0,0107; +0,0219]; p = 0,0001 | +0,0186 [+0,0127; +0,0250]; p = 0,0001 | **+0,0486 [+0,0414; +0,0562]; p = 0,0001** |

Ô đáng chú ý nhất ngoài các chỉ số chỉ định trước là R@100 của T2 − L1: số trung bình của BM25 thấp hơn LSA 0,0572 ở tập chính và 0,0173 ở tập mở rộng. Vì vậy, giả thuyết H2b đạt ở tập mở rộng chỉ nói về nDCG@10, không nói LSA kém BM25 về mọi mặt.

## 5. Các mục báo riêng

Các mục dưới đây không thuộc họ Holm nào. Theo mục 5.3 của đề cương, chúng không có kết luận đạt hay không đạt. Mọi câu trong mục này mô tả số đo của lượt chấm, với CI và p chưa hiệu chỉnh.

### 5.1. T3, H3 (RRF) và L2

| T3 | Tham số đã khoá | nDCG@10 | P@10 | R@100 | CI 95% của nDCG@10 |
|---|---|---:|---:|---:|---:|
| Chính | *a* = 0,7; 20 láng giềng | 0,2185 | 0,2064 | 0,1513 | [0,1799; 0,2574] |
| Mở rộng | *a* = 0,7; 20 láng giềng | 0,1294 | 0,1199 | 0,1368 | [0,1110; 0,1489] |

| Báo riêng | Tập | nDCG@10 | R@100 |
|---|---|---:|---:|
| T3 − T2 | Chính | +0,0171 [+0,0080; +0,0268]; p = 0,0006 | +0,0285 [+0,0205; +0,0373]; p = 0,0001 |
| T3 − T2 | Mở rộng | +0,0110 [+0,0059; +0,0163]; p = 0,0001 | +0,0247 [+0,0192; +0,0311]; p = 0,0001 |
| H3 (RRF) − T2 | Chính | +0,0065 [−0,0044; +0,0175]; p = 0,2604 | +0,0400 [+0,0300; +0,0505]; p = 0,0001 |
| H3 (RRF) − T2 | Mở rộng | −0,0054 [−0,0127; +0,0015]; p = 0,1347 | +0,0249 [+0,0182; +0,0332]; p = 0,0001 |
| L2 − L1 | Chính | −0,0230 [−0,0383; −0,0092]; p = 0,0015 | −0,0322 [−0,0459; −0,0203]; p = 0,0001 |
| L2 − L1 | Mở rộng | −0,0122 [−0,0189; −0,0058]; p = 0,0004 | −0,0174 [−0,0226; −0,0124]; p = 0,0001 |

- **T3** (làm trơn điểm BM25 trên đồ thị láng giềng, không cần SVD): cả hai chỉ số cao hơn BM25 ở cả hai tập, khoảng tin cậy nằm trên 0. So số trung bình với H2, T3 cao hơn một chút về nDCG@10 và thấp hơn về R@100 ở cả hai tập.
- **H3 (RRF)**: R@100 cao hơn BM25 với mức gần bằng H2. Khoảng tin cậy của chênh nDCG@10 chứa 0 ở cả hai tập, và ở tập mở rộng số trung bình thấp hơn BM25.
- **L2** (LSA trên ma trận BM25): trong lượt chấm này, số trung bình thấp hơn L1 ở cả hai chỉ số và cả hai tập, khoảng tin cậy nằm dưới 0. Đây là mô tả với p chưa hiệu chỉnh, không phải kết luận về việc dùng trọng số BM25 làm đầu vào cho SVD.

### 5.2. E1: có và không có tóm tắt

E1 chấm trên cùng tài liệu ở cả hai chế độ (5.446 bài ở tập chính, 11.517 bài ở tập mở rộng), nên số khác nhẹ so với mục 2. T2 và H2 giữ tham số đã khoá; L1 dùng *k* khoá riêng cho từng chế độ.

| Tập | E1 | Chỉ số | Chỉ tiêu đề | Tiêu đề kèm tóm tắt | Có tóm tắt − chỉ tiêu đề |
|---|---|---|---:|---:|---:|
| Chính | T2 | nDCG@10 | 0,1504 | 0,2001 | +0,0497 [+0,0337; +0,0659]; p = 0,0001 |
| Chính | T2 | R@100 | 0,0850 | 0,1228 | +0,0377 [+0,0279; +0,0482]; p = 0,0001 |
| Chính | L1, *k* chọn riêng (800 và 100) | nDCG@10 | 0,1359 | 0,1967 | +0,0608 [+0,0382; +0,0836]; p = 0,0001 |
| Chính | L1, *k* chọn riêng (800 và 100) | R@100 | 0,0870 | 0,1808 | +0,0938 [+0,0730; +0,1157]; p = 0,0001 |
| Chính | L1, *k* = 100 | nDCG@10 | 0,0923 | 0,1967 | +0,1043 [+0,0747; +0,1343]; p = 0,0001 |
| Chính | L1, *k* = 100 | R@100 | 0,0797 | 0,1808 | +0,1011 [+0,0789; +0,1254]; p = 0,0001 |
| Chính | H2 | nDCG@10 | 0,1289 | 0,2159 | +0,0870 [+0,0602; +0,1147]; p = 0,0001 |
| Chính | H2 | R@100 | 0,0876 | 0,1600 | +0,0725 [+0,0567; +0,0888]; p = 0,0001 |
| Mở rộng | T2 | nDCG@10 | 0,0927 | 0,1171 | +0,0244 [+0,0159; +0,0333]; p = 0,0001 |
| Mở rộng | T2 | R@100 | 0,0775 | 0,1129 | +0,0353 [+0,0298; +0,0413]; p = 0,0001 |
| Mở rộng | L1, *k* chọn riêng (800) | nDCG@10 | 0,0621 | 0,1052 | +0,0431 [+0,0323; +0,0543]; p = 0,0001 |
| Mở rộng | L1, *k* chọn riêng (800) | R@100 | 0,0710 | 0,1314 | +0,0604 [+0,0498; +0,0724]; p = 0,0001 |
| Mở rộng | L1, *k* = 100 | nDCG@10 | 0,0391 | 0,0930 | +0,0538 [+0,0414; +0,0668]; p = 0,0001 |
| Mở rộng | L1, *k* = 100 | R@100 | 0,0515 | 0,1355 | +0,0840 [+0,0722; +0,0964]; p = 0,0001 |
| Mở rộng | H2 | nDCG@10 | 0,0677 | 0,1201 | +0,0524 [+0,0406; +0,0652]; p = 0,0001 |
| Mở rộng | H2 | R@100 | 0,0670 | 0,1386 | +0,0716 [+0,0622; +0,0816]; p = 0,0001 |

Trong lượt chấm này, T2, L1 và H2 có số trung bình cao hơn khi thêm tóm tắt, ở cả hai chỉ số và hai tập. Khi chỉ có tiêu đề, nDCG@10 trung bình của H2 thấp hơn BM25; khi có tóm tắt thì cao hơn. Đây là mô tả với p chưa hiệu chỉnh, không phải kết luận. Có hai lưu ý: tham số của H2 được chọn ở chế độ có tóm tắt; và E1 đổi cùng lúc cả ngưỡng bỏ từ phổ biến lẫn từ vựng (chương 14, mục 6), nên không tách riêng được phần của tóm tắt.

Giả thuyết H2c hỏi khoảng cách giữa BM25 và LSA có hẹp lại khi có tóm tắt không. Bảng dưới ghi T2 − L1 **có dấu** ở từng chế độ: dương là BM25 cao hơn, âm là LSA cao hơn. Cột cuối là cột "chỉ tiêu đề" trừ cột "kèm tóm tắt". Số dương ở cột này nghĩa là LSA tăng nhiều hơn BM25; nó chỉ là "khoảng cách hẹp lại" khi BM25 vẫn đứng trên ở cả hai chế độ.

| L1 | Tập | Chỉ số | T2 − L1, chỉ tiêu đề | T2 − L1, kèm tóm tắt | Mức LSA cải thiện so với BM25 khi thêm tóm tắt |
|---|---|---|---:|---:|---:|
| *k* chọn riêng (phương án chính) | Chính | nDCG@10 | +0,0145 | +0,0034 | +0,0111 [−0,0067; +0,0285]; p = 0,2362 |
| *k* chọn riêng (phương án chính) | Chính | R@100 | −0,0019 | −0,0580 | +0,0561 [+0,0413; +0,0723]; p = 0,0001 |
| *k* chọn riêng (phương án chính) | Mở rộng | nDCG@10 | +0,0306 | +0,0119 | +0,0187 [+0,0095; +0,0281]; p = 0,0001 |
| *k* chọn riêng (phương án chính) | Mở rộng | R@100 | +0,0065 | −0,0185 | +0,0250 [+0,0176; +0,0338]; p = 0,0001 |
| *k* = 100 (độ nhạy) | Chính | nDCG@10 | +0,0581 | +0,0034 | +0,0546 [+0,0325; +0,0773]; p = 0,0001 |
| *k* = 100 (độ nhạy) | Chính | R@100 | +0,0054 | −0,0580 | +0,0634 [+0,0458; +0,0830]; p = 0,0001 |
| *k* = 100 (độ nhạy) | Mở rộng | nDCG@10 | +0,0536 | +0,0241 | +0,0295 [+0,0170; +0,0423]; p = 0,0001 |
| *k* = 100 (độ nhạy) | Mở rộng | R@100 | +0,0260 | −0,0226 | +0,0486 [+0,0390; +0,0588]; p = 0,0001 |

- **nDCG@10: khoảng cách hẹp lại về số trung bình.** BM25 đứng trên LSA ở cả hai chế độ, và T2 − L1 nhỏ đi khi có tóm tắt. Với phương án chính, khoảng tin cậy của mức cải thiện chứa 0 ở tập chính và nằm trên 0 ở tập mở rộng. Với *k* = 100 cố định, nó nằm trên 0 ở cả hai tập, nên ở tập chính nhận định phụ thuộc cách chọn *k*.
- **R@100: không phải "hẹp lại".** Khi có tóm tắt, LSA đứng trên BM25 ở mọi dòng. Ở tập chính với phương án chính, LSA vốn đã nhỉnh hơn khi chỉ có tiêu đề (T2 − L1 = −0,0019), và khoảng cách **rộng ra** về phía LSA (−0,0580). Ở ba trường hợp còn lại, BM25 đứng trên khi chỉ có tiêu đề, rồi thứ tự **đổi chiều** khi có tóm tắt: tập mở rộng từ +0,0065 sang −0,0185; với *k* = 100, từ +0,0054 sang −0,0580 (chính) và từ +0,0260 sang −0,0226 (mở rộng).
- **Biên lưới.** Ở phương án chính, L1 chỉ tiêu đề dùng *k* = 800, biên trên của lưới, ở cả hai tập; ở tập mở rộng, L1 kèm tóm tắt cũng vậy. L1 ở các ô đó có thể chưa đạt mức tốt nhất. Riêng ở tập chính, điều này làm mức cải thiện nDCG@10 có thể lớn hơn thực tế.

### 5.3. P1: bỏ stemming

| Tập | P1 | Chỉ số | Có stemming | Không stemming | Không − có |
|---|---|---|---:|---:|---:|
| Chính | T1 | nDCG@10 | 0,1823 | 0,1792 | −0,0031 [−0,0134; +0,0069]; p = 0,5775 |
| Chính | T1 | R@100 | 0,1179 | 0,1128 | −0,0051 [−0,0083; −0,0017]; p = 0,0064 |
| Chính | T2 | nDCG@10 | 0,2014 | 0,1908 | −0,0106 [−0,0211; −0,0001]; p = 0,0569 |
| Chính | T2 | R@100 | 0,1228 | 0,1151 | −0,0077 [−0,0117; −0,0035]; p = 0,0006 |
| Chính | L1, *k* = 100 | nDCG@10 | 0,1971 | 0,1871 | −0,0099 [−0,0220; +0,0014]; p = 0,1079 |
| Chính | L1, *k* = 100 | R@100 | 0,1800 | 0,1776 | −0,0025 [−0,0087; +0,0037]; p = 0,4600 |
| Chính | H2 | nDCG@10 | 0,2173 | 0,2073 | −0,0100 [−0,0215; +0,0018]; p = 0,1110 |
| Chính | H2 | R@100 | 0,1601 | 0,1564 | −0,0037 [−0,0089; +0,0015]; p = 0,1804 |
| Mở rộng | T1 | nDCG@10 | 0,1092 | 0,1085 | −0,0007 [−0,0056; +0,0040]; p = 0,7884 |
| Mở rộng | T1 | R@100 | 0,1095 | 0,1032 | −0,0063 [−0,0095; −0,0031]; p = 0,0001 |
| Mở rộng | T2 | nDCG@10 | 0,1184 | 0,1151 | −0,0033 [−0,0084; +0,0016]; p = 0,1981 |
| Mở rộng | T2 | R@100 | 0,1121 | 0,1056 | −0,0065 [−0,0097; −0,0033]; p = 0,0002 |
| Mở rộng | L1, *k* = 100 | nDCG@10 | 0,0929 | 0,0893 | −0,0036 [−0,0094; +0,0020]; p = 0,2036 |
| Mở rộng | L1, *k* = 100 | R@100 | 0,1350 | 0,1341 | −0,0008 [−0,0069; +0,0057]; p = 0,8074 |
| Mở rộng | H2 | nDCG@10 | 0,1203 | 0,1174 | −0,0028 [−0,0086; +0,0029]; p = 0,3430 |
| Mở rộng | H2 | R@100 | 0,1381 | 0,1354 | −0,0027 [−0,0083; +0,0035]; p = 0,3817 |

Không có dòng nào mà bỏ stemming cho số trung bình cao hơn. Khoảng tin cậy nằm dưới 0 ở R@100 của T1 và T2 (cả hai tập) và ở nDCG@10 của T2 (tập chính, sát 0). Với L1 và H2, mọi khoảng tin cậy chứa 0. Đây là mô tả với p chưa hiệu chỉnh.

### 5.4. Độ nhạy theo *k*: phần còn thiếu

Đề cương mục 5.3 và `configs/khoa.json` yêu cầu báo kèm T2 − L1 ở mọi *k* của lưới. **Trên tập kiểm thử, phân tích này không có.** Script đã khoá chỉ chấm L1 ở *k* khoá và ở *k* = 100. Bản đầy đủ chỉ có trên truy vấn phát triển (chương 13; chương 14, mục 5.2). Đề tài không chấm lại để bù, vì tập kiểm thử chỉ được dùng một lần.

## 6. So với truy vấn phát triển

Cùng cấu hình, cùng kho, chỉ khác truy vấn. Hai nhóm truy vấn khác nhau nên không so theo cặp được; các chênh lệch dưới đây chỉ để mô tả.

| Tập chính | nDCG@10, phát triển | nDCG@10, kiểm thử | nDCG@10: chênh | R@100, phát triển | R@100, kiểm thử | R@100: chênh |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 0,1830 | 0,1823 | −0,0007 | 0,1221 | 0,1179 | −0,0042 |
| T2 | 0,1959 | 0,2014 | +0,0056 | 0,1247 | 0,1228 | −0,0019 |
| L1 | 0,1931 | 0,1971 | +0,0040 | 0,1853 | 0,1800 | −0,0053 |
| L2 | 0,1734 | 0,1741 | +0,0007 | 0,1541 | 0,1478 | −0,0063 |
| H1 | 0,2096 | 0,2080 | −0,0016 | 0,1699 | 0,1658 | −0,0042 |
| H2 | 0,2141 | 0,2173 | +0,0032 | 0,1654 | 0,1601 | −0,0053 |
| H3 (RRF) | 0,2097 | 0,2080 | −0,0017 | 0,1689 | 0,1628 | −0,0061 |
| CA1 | 0,2218 | 0,2550 | +0,0333 | 0,2154 | 0,2294 | +0,0140 |
| CA2 | 0,2320 | 0,2417 | +0,0097 | 0,1937 | 0,2016 | +0,0078 |
| T3 | 0,2133 | 0,2185 | +0,0052 | 0,1518 | 0,1513 | −0,0005 |

| Tập mở rộng | nDCG@10, phát triển | nDCG@10, kiểm thử | nDCG@10: chênh | R@100, phát triển | R@100, kiểm thử | R@100: chênh |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 0,1117 | 0,1092 | −0,0025 | 0,1097 | 0,1095 | −0,0002 |
| T2 | 0,1296 | 0,1184 | −0,0112 | 0,1116 | 0,1121 | +0,0005 |
| L1 | 0,1176 | 0,1050 | −0,0126 | 0,1279 | 0,1294 | +0,0015 |
| L2 | 0,1021 | 0,0928 | −0,0093 | 0,1130 | 0,1120 | −0,0010 |
| H1 | 0,1307 | 0,1207 | −0,0099 | 0,1392 | 0,1422 | +0,0030 |
| H2 | 0,1372 | 0,1203 | −0,0170 | 0,1382 | 0,1381 | −0,0001 |
| H3 (RRF) | 0,1277 | 0,1130 | −0,0147 | 0,1335 | 0,1370 | +0,0034 |
| CA1 | 0,1303 | 0,1222 | −0,0081 | 0,1733 | 0,1670 | −0,0063 |
| CA2 | 0,1493 | 0,1345 | −0,0148 | 0,1662 | 0,1607 | −0,0056 |
| T3 | 0,1420 | 0,1294 | −0,0126 | 0,1383 | 0,1368 | −0,0015 |

![Phát triển so với kiểm thử](../results/kiem_thu/kiem_thu_so_phat_trien.png)

*Hình 3. Cùng cấu hình khoá trên truy vấn phát triển (rỗng) và kiểm thử (đặc); màu như hình 1. Hình chỉ có số trung bình, không có CI. Mỗi khung có thang riêng và trục không bắt đầu từ 0. Hai chấm của H2 ở R@100, tập mở rộng, gần trùng nhau (0,1382 và 0,1381).*

- **Tập chính, nDCG@10:** bảy phương pháp tăng (T2, L1, L2, H2, CA1, CA2, T3), ba phương pháp giảm (T1, H1, H3 (RRF)). CA1 đổi nhiều nhất, +0,0333; các phương pháp khác đổi không quá 0,01.
- **Tập chính, R@100:** chỉ CA1 và CA2 tăng, tám phương pháp còn lại giảm nhẹ.
- **Tập mở rộng, nDCG@10:** cả mười phương pháp giảm, từ 0,0025 (T1) đến 0,0170 (H2).
- **Tập mở rộng, R@100:** thay đổi nhỏ, không quá 0,0063, theo cả hai chiều.

Đề tài không kết luận nguyên nhân của mức giảm ở tập mở rộng. Có ít nhất ba khả năng, không khả năng nào được ưu tiên: dao động do chọn truy vấn và tạp chí; số trên truy vấn phát triển lạc quan vì tham số được chọn trên chính truy vấn đó; truy vấn kiểm thử khó hơn. Phép đo này không tách được ba khả năng. Ở tập chính, nhiều phương pháp có tham số được chọn như vậy lại **tăng** trên truy vấn kiểm thử, nên riêng việc chọn tham số không giải thích được cả hai tập.

Bảng dưới đặt cạnh nhau kết quả của cùng quy tắc trên hai phần. Cột phát triển chỉ có từ lần chạy kiểm tra mã; **kết luận chính thức là cột kiểm thử**.

| Tập | Cặp | Phát triển: chênh, CI 95% | p sau Holm | Quy tắc cho ra | Kiểm thử: chênh, CI 95% | p sau Holm | Kết luận |
|---|---|---:|---:|---|---:|---:|---|
| Chính | T2 − T1 (nDCG@10) | +0,0129 [−0,0015; +0,0267] | 0,2961 | chưa đủ bằng chứng | +0,0191 [+0,0073; +0,0312] | 0,0111 | đạt |
| Chính | T2 − L1 (nDCG@10) | +0,0027 [−0,0229; +0,0278] | 0,8370 | chưa đủ bằng chứng | +0,0044 [−0,0088; +0,0173] | 0,5320 | chưa đủ bằng chứng |
| Chính | H2 − T2 (R@100) | +0,0407 [+0,0316; +0,0509] | 0,0004 | đạt | +0,0373 [+0,0281; +0,0468] | 0,0004 | đạt |
| Chính | H2 − H1 (nDCG@10) | +0,0045 [−0,0054; +0,0146] | 0,8067 | chưa đủ bằng chứng | +0,0093 [−0,0003; +0,0193] | 0,1620 | chưa đủ bằng chứng |
| Chính | CA1 − L1 (nDCG@10) | +0,0287 [+0,0007; +0,0579] | 0,0586 | chưa đủ bằng chứng | +0,0580 [+0,0314; +0,0865] | 0,0002 | đạt |
| Chính | CA2 − T2 (R@100) | +0,0690 [+0,0545; +0,0849] | 0,0002 | đạt | +0,0787 [+0,0608; +0,0983] | 0,0002 | đạt |
| Mở rộng | T2 − T1 (nDCG@10) | +0,0179 [+0,0102; +0,0264] | 0,0004 | đạt | +0,0092 [+0,0028; +0,0156] | 0,0128 | đạt |
| Mở rộng | T2 − L1 (nDCG@10) | +0,0120 [+0,0043; +0,0193] | 0,0046 | đạt | +0,0134 [+0,0047; +0,0221] | 0,0084 | đạt |
| Mở rộng | H2 − T2 (R@100) | +0,0266 [+0,0205; +0,0329] | 0,0004 | đạt | +0,0261 [+0,0210; +0,0316] | 0,0004 | đạt |
| Mở rộng | H2 − H1 (nDCG@10) | +0,0066 [+0,0011; +0,0122] | 0,0212 | đạt | −0,0005 [−0,0058; +0,0048] | 0,8629 | chưa đủ bằng chứng |
| Mở rộng | CA1 − L1 (nDCG@10) | +0,0127 [+0,0011; +0,0237] | 0,0358 | đạt | +0,0173 [+0,0055; +0,0291] | 0,0038 | đạt |
| Mở rộng | CA2 − T2 (R@100) | +0,0546 [+0,0450; +0,0650] | 0,0002 | đạt | +0,0486 [+0,0414; +0,0562] | 0,0002 | đạt |

Ba dòng có nhãn khác nhau giữa hai phần:

- T2 − T1 ở tập chính: chưa đủ bằng chứng trên phát triển, đạt trên kiểm thử.
- CA1 − L1 ở tập chính: chưa đủ bằng chứng trên phát triển, đạt trên kiểm thử.
- H2 − H1 ở tập mở rộng: thoả quy tắc trên phát triển (+0,0066), không lặp lại trên kiểm thử (−0,0005).

Nhãn khác nhau không chứng minh hai phần khác nhau. Ở dòng cuối, hai khoảng tin cậy của H2 − H1 chồng nhau: [+0,0011; +0,0122] trên phát triển và [−0,0058; +0,0048] trên kiểm thử. Điều rút ra được chỉ là: kết quả đạt trên truy vấn phát triển chưa chắc lặp lại.

## 7. Hạn chế

- **Nhãn thay thế.** "Liên quan" nghĩa là cùng tạp chí. Hai bài cùng chủ đề ở hai tạp chí khác nhau bị tính là không liên quan, và ngược lại. Phương pháp nắm được đặc điểm chung của một tạp chí có thể được lợi. Phần chấm tay (chương 17) chỉ có 6 truy vấn, gồm T2, L1 và H2, không có CA1 và CA2. Vì vậy chưa có bằng chứng từ người chấm cho hai phương pháp này.
- **Truy vấn là tiêu đề bài báo**, dài và đúng thuật ngữ hơn câu người dùng thường gõ.
- **Độ chính xác của phép so.** Tập chính chỉ có 71 cụm tạp chí nên khoảng tin cậy rộng, khó kết luận khi chênh quan sát được nhỏ như ở T2 − L1.
- **Tham số ở biên lưới.** α = 0,5 của H1, H2, CA2 là biên trên của lưới; nhiều *k* nằm ở biên dưới (100) hoặc biên trên (800). Kết quả của H1, H2, CA2 vì vậy là của cấu hình tốt nhất trong lưới α ≤ 0,5, không phải của α tối ưu; kết quả của L1 ở tập mở rộng chỉ nói về *k* ≤ 800. Có thể có cấu hình tốt hơn ngoài lưới. Không thử thêm, vì tập kiểm thử đã dùng.
- **Hai tập không phải hai lần lặp độc lập.** Truy vấn kiểm thử của hai tập không trùng nhau, nhưng hai kho lấy từ cùng nguồn và có 4.631 bài chung, tức 84% kho của tập chính. Cả 71 tạp chí truy vấn của tập chính đều có trong tập mở rộng, cả trong kho lẫn trong truy vấn kiểm thử. Hậu quả: kết quả hai tập có thể tương quan với nhau. Một phương pháp hợp với nhóm tạp chí này có thể được lợi ở cả hai tập, nên "đạt ở cả hai tập" yếu hơn hai lần xác nhận độc lập, và không được gộp hai p. Cách đếm nằm ở `results/kiem_thu/_dem_kho_chung.py`.
- **Thiếu độ nhạy theo *k*.** Phân tích T2 − L1 ở mọi *k* không có trên tập kiểm thử (mục 5.4).
- **Holm chỉ áp trong từng họ.** Các chỉ số kèm và mục báo riêng có nhiều p chưa hiệu chỉnh; một vài p nhỏ có thể do ngẫu nhiên.
- **Khoảng tin cậy của từng phương pháp** được tính sau lượt chấm, từ csv đã ghi, để điền đủ bảng 5.7. Nó không tham gia kết luận nào.
- **Tập kiểm thử đã dùng.** Mọi ý tưởng nảy ra từ chương này (ví dụ so CA1 với CA2) cần một bộ truy vấn mới để kiểm chứng.
