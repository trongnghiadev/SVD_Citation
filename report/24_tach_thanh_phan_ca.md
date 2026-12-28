# Phần nào của phân tích tương ứng làm LSA tốt lên, và *k* lớn hơn 800

**Khảo sát thêm, làm sau khi đã chấm tập kiểm thử.** Mọi số ở chương này đo trên **truy vấn phát triển**. Cấu hình khoá và kết quả kiểm thử (chương 22) giữ nguyên. Thiết kế được viết và commit trước khi chạy: [`results/ca_tach/THIET_KE.md`](../results/ca_tach/THIET_KE.md).

**Tóm tắt.**

- **Cách cân theo từ là phần đi kèm mức tăng.** Thay idf bằng $1/\sqrt{\text{tổng cột}}$ làm nDCG@10 và R@100 tăng rõ ở cả hai tập.
- **Dùng số đếm thô làm kết quả kém đi** ở cả hai tập, so với $1+\ln tf$.
- **Trừ kỳ vọng hầu như không đổi gì.** Cân theo tài liệu thì chưa rõ, và phụ thuộc *k*.
- **Tăng *k* tới 4.000 không giúp LSA gốc.** nDCG@10 gần như đứng yên, R@100 giảm dần. Vì vậy trên truy vấn phát triển, *k* = 800 nằm ở biên lưới không phải lý do L1 thua BM25 ở tập mở rộng.

## 1. Bốn yếu tố

CA1 khác L1 ở bốn chỗ. Bật, tắt từng chỗ cho 16 biến thể.

| Yếu tố | L1 | CA1 |
|---|---|---|
| **D**: số đếm | $1+\ln tf$ | $tf$ |
| **C**: cân theo từ | idf, $\ln(n/df)$ | $1/\sqrt{\bar c}$, $\bar c$ là tỉ lệ của từ trong tổng số đếm |
| **H**: cân theo tài liệu | chia cho độ dài Euclid của hàng | chia cho căn của tổng hàng |
| **E**: trừ kỳ vọng | không | có |

Mỗi biến thể chọn *k* riêng trong {100, 200, 300, 500, 800} theo nDCG@10. Truy vấn đi qua cùng phép biến đổi với tài liệu. Hai góc của bảng cho lại đúng số L1 và CA1 của chương 15 ở mọi *k* (lệch 0 ở bốn chữ số).

## 2. Tác động chính

Chênh trung bình giữa mức CA1 và mức L1 của một yếu tố, lấy trên 8 cặp biến thể chỉ khác yếu tố đó. CI 95% theo cụm tạp chí.

| Thay đổi | Chính, nDCG@10 | Chính, R@100 | Mở rộng, nDCG@10 | Mở rộng, R@100 |
|---|---:|---:|---:|---:|
| **D**: số đếm thô thay 1 + ln tf | −0,0169 [−0,0267; −0,0081] | −0,0184 [−0,0237; −0,0137] | −0,0135 [−0,0181; −0,0091] | −0,0106 [−0,0140; −0,0071] |
| **C**: cân từ theo tổng cột thay idf | +0,0450 [+0,0240; +0,0676] | +0,0478 [+0,0343; +0,0630] | +0,0259 [+0,0143; +0,0378] | +0,0577 [+0,0448; +0,0709] |
| **H**: cân tài liệu theo tổng hàng thay độ dài | +0,0002 [−0,0110; +0,0109] | +0,0003 [−0,0083; +0,0081] | −0,0040 [−0,0098; +0,0017] | −0,0042 [−0,0107; +0,0013] |
| **E**: trừ kỳ vọng | +0,0005 [−0,0006; +0,0017] | +0,0010 [+0,0001; +0,0020] | −0,0001 [−0,0011; +0,0009] | +0,0010 [−0,0001; +0,0021] |

Theo quy tắc viết trước (CI không chứa 0 và cùng dấu ở cả hai tập), **C** và **D** rõ ở cả hai chỉ số; **H** và **E** chưa rõ.

**Vì sao C có thể giúp.** Cả hai cách đều giảm trọng số của từ phổ biến, nhưng $1/\sqrt{\bar c}$ giảm mạnh hơn nhiều. Ví dụ ở tập chính, từ có trong 10 bài so với từ có trong 1.000 bài: idf cho tỉ lệ trọng số khoảng 3,7 lần, còn $1/\sqrt{\bar c}$ khoảng 10 lần (coi tổng đếm tỉ lệ với số bài). Đây là cách giải thích hợp lý, chưa được kiểm riêng.

**Khi cố định *k*.** Dấu của C và D không đổi ở *k* = 100 và *k* = 300, nhưng có hai điểm khác ở tập mở rộng với *k* = 100: tác động của C lên nDCG@10 chưa rõ (+0,0100 [−0,0008; +0,0204]), còn H làm nDCG@10 giảm rõ (−0,0235 [−0,0327; −0,0151]). Hai yếu tố này tương tác: C kết hợp với H cần nhiều chiều hơn (300–500), C đi một mình chỉ cần 100.

## 3. Thêm vào L1, bớt khỏi CA1

Chỉ đổi một yếu tố của L1:

| Thay đổi | Chính, nDCG@10 | Chính, R@100 | Mở rộng, nDCG@10 | Mở rộng, R@100 |
|---|---:|---:|---:|---:|
| **D**: số đếm thô thay 1 + ln tf | −0,0192 [−0,0353; −0,0043] | −0,0310 [−0,0403; −0,0221] | −0,0196 [−0,0260; −0,0131] | −0,0129 [−0,0163; −0,0094] |
| **C**: cân từ theo tổng cột thay idf | +0,0537 [+0,0327; +0,0771] | +0,0500 [+0,0358; +0,0660] | +0,0293 [+0,0148; +0,0449] | +0,0608 [+0,0464; +0,0759] |
| **H**: cân tài liệu theo tổng hàng thay độ dài | +0,0096 [−0,0018; +0,0212] | +0,0051 [−0,0006; +0,0111] | +0,0057 [+0,0025; +0,0092] | +0,0021 [−0,0011; +0,0049] |
| **E**: trừ kỳ vọng | 0,0000 [−0,0030; +0,0029] | +0,0001 [−0,0011; +0,0013] | −0,0008 [−0,0017; +0,0002] | +0,0002 [−0,0007; +0,0011] |

CA1 trừ đi CA1 bỏ một yếu tố (dương: yếu tố đó có ích trong CA1):

| Thay đổi | Chính, nDCG@10 | Chính, R@100 | Mở rộng, nDCG@10 | Mở rộng, R@100 |
|---|---:|---:|---:|---:|
| **D**: số đếm thô thay 1 + ln tf | −0,0139 [−0,0273; −0,0014] | −0,0081 [−0,0154; −0,0005] | +0,0015 [−0,0053; +0,0080] | −0,0049 [−0,0102; +0,0003] |
| **C**: cân từ theo tổng cột thay idf | +0,0366 [+0,0100; +0,0632] | +0,0437 [+0,0251; +0,0631] | +0,0304 [+0,0163; +0,0444] | +0,0569 [+0,0411; +0,0728] |
| **H**: cân tài liệu theo tổng hàng thay độ dài | −0,0096 [−0,0296; +0,0091] | −0,0060 [−0,0225; +0,0084] | −0,0049 [−0,0168; +0,0063] | −0,0064 [−0,0187; +0,0049] |
| **E**: trừ kỳ vọng | −0,0005 [−0,0055; +0,0042] | +0,0040 [+0,0012; +0,0071] | +0,0014 [−0,0010; +0,0036] | +0,0012 [−0,0004; +0,0029] |

## 4. Đủ 16 biến thể

| Yếu tố đổi | Chính: *k* | nDCG@10 | R@100 | Mở rộng: *k* | nDCG@10 | R@100 |
|---|---:|---:|---:|---:|---:|---:|
| L1 (không đổi gì) | 100 | 0,1931 | 0,1853 | 800 | 0,1176 | 0,1279 |
| D | 200 | 0,1739 | 0,1544 | 800 | 0,0980 | 0,1151 |
| C | 100 | 0,2468 | 0,2353 | 100 | 0,1469 | 0,1887 |
| H | 100 | 0,2027 | 0,1904 | 800 | 0,1233 | 0,1301 |
| E | 100 | 0,1931 | 0,1854 | 800 | 0,1168 | 0,1281 |
| D, C | 100 | 0,2315 | 0,2216 | 200 | 0,1355 | 0,1789 |
| D, H | 100 | 0,1832 | 0,1700 | 800 | 0,1002 | 0,1156 |
| D, E | 200 | 0,1744 | 0,1546 | 800 | 0,0978 | 0,1152 |
| C, H | 100 | 0,2355 | 0,2220 | 500 | 0,1297 | 0,1766 |
| C, E | 100 | 0,2463 | 0,2350 | 100 | 0,1482 | 0,1920 |
| H, E | 100 | 0,2056 | 0,1912 | 800 | 0,1226 | 0,1296 |
| D, C, H | 100 | 0,2223 | 0,2114 | 300 | 0,1289 | 0,1721 |
| D, C, E | 100 | 0,2314 | 0,2214 | 200 | 0,1352 | 0,1797 |
| D, H, E | 100 | 0,1852 | 0,1717 | 800 | 0,0999 | 0,1164 |
| C, H, E | 100 | 0,2357 | 0,2235 | 300 | 0,1288 | 0,1782 |
| CA1 (D, C, H, E) | 100 | 0,2218 | 0,2154 | 300 | 0,1303 | 0,1733 |

L1 chỉ đổi cách cân theo từ (biến thể C) có số trung bình cao nhất ở nDCG@10 của tập chính, và cao hơn CA1 ở cả hai chỉ số, cả hai tập. Phép so C với CA1 **không** có trong thiết kế, và C là một trong nhiều biến thể cùng được xem trên chính các truy vấn này, nên đây là gợi ý cho lần nghiên cứu sau, không phải kết luận.

## 5. LSA gốc với *k* lớn hơn 800

| Tập | *k* | L1: nDCG@10 | L1: R@100 | BM25 − L1, nDCG@10 | BM25 − L1, R@100 |
|---|---:|---:|---:|---:|---:|
| Chính | 800 | 0,1875 | 0,1419 | +0,0084 [−0,0065; +0,0228] | −0,0172 [−0,0234; −0,0115] |
| Chính | 1.000 | 0,1868 | 0,1370 | +0,0091 [−0,0060; +0,0239] | −0,0123 [−0,0180; −0,0071] |
| Chính | 1.500 | 0,1884 | 0,1311 | +0,0075 [−0,0080; +0,0223] | −0,0064 [−0,0114; −0,0015] |
| Chính | 2.000 | 0,1913 | 0,1290 | +0,0046 [−0,0103; +0,0189] | −0,0043 [−0,0095; +0,0011] |
| Chính | 3.000 | 0,1872 | 0,1255 | +0,0086 [−0,0057; +0,0223] | −0,0008 [−0,0059; +0,0048] |
| Chính | 4.000 | 0,1850 | 0,1235 | +0,0108 [−0,0035; +0,0249] | +0,0012 [−0,0037; +0,0067] |
| Mở rộng | 800 | 0,1176 | 0,1279 | +0,0120 [+0,0043; +0,0193] | −0,0163 [−0,0256; −0,0089] |
| Mở rộng | 1.000 | 0,1171 | 0,1266 | +0,0125 [+0,0052; +0,0195] | −0,0150 [−0,0241; −0,0077] |
| Mở rộng | 1.500 | 0,1179 | 0,1256 | +0,0118 [+0,0044; +0,0191] | −0,0140 [−0,0228; −0,0072] |
| Mở rộng | 2.000 | 0,1181 | 0,1235 | +0,0116 [+0,0049; +0,0184] | −0,0118 [−0,0198; −0,0057] |
| Mở rộng | 3.000 | 0,1168 | 0,1181 | +0,0128 [+0,0061; +0,0196] | −0,0065 [−0,0113; −0,0023] |
| Mở rộng | 4.000 | 0,1159 | 0,1152 | +0,0137 [+0,0069; +0,0209] | −0,0036 [−0,0076; +0,0002] |

Mốc (nDCG@10 / R@100), chính: TF-IDF 0,1830 / 0,1221, BM25 0,1959 / 0,1247; mở rộng: TF-IDF 0,1117 / 0,1097, BM25 0,1296 / 0,1116.

- Ở tập mở rộng, nDCG@10 của L1 nằm giữa 0,1159 và 0,1181 với mọi *k* từ 800 tới 4.000. BM25 vẫn hơn ở mọi *k*, CI không chứa 0.
- R@100 giảm khi *k* tăng và tiến về TF-IDF. Điều này đúng lý thuyết: khi giữ đủ hạng, LSA cho đúng thứ hạng của TF-IDF.
- Kết luận trên tập kiểm thử vẫn chỉ nói về *k* ≤ 800, vì tập đó không được chấm lại.

## 6. Hạn chế

- Truy vấn phát triển đã dùng để chọn tham số, và *k* của mỗi biến thể cũng chọn trên chính chúng, nên số có thể lạc quan. Muốn khẳng định cần một bộ truy vấn mới.
- Nhãn là "cùng tạp chí"; không có người chấm tay cho các biến thể này.
- Không hiệu chỉnh đa so sánh. "Rõ" ở đây là mô tả, không phải "đạt" của sáu cặp chỉ định trước.
- Hai tập có chung một phần bài báo, nên không phải hai lần kiểm chứng độc lập.
- SVD của mục 2–4 dùng S5 ở tập chính (đổi từ S4 vì chậm, ghi trong thiết kế) và S4 ở tập mở rộng; mục 5 dùng S5.

## 7. Tái tạo

```
sh results/ca_tach/_chay.sh
docker compose run --rm lab pytest tests/test_tach_ca.py -q
```

Kết quả: `results/ca_tach/tach_ca.json`, chỉ số từng truy vấn ở `theo_truy_van_chinh.csv` và `theo_truy_van_mo_rong.csv`. Mã: `src/tach_ca.py`.
