# Chuẩn bị chấm tay lần 1; tối ưu tính toán số hướng 1 và hướng 2 (N4)

Chương này gồm hai phần (checklist ngày 16; đề cương mục 4.7, 5.1 dòng N4, 5.4). Phần 1 chuẩn bị lần chấm tay đầu tiên: gộp kết quả của ba phương pháp cho sáu câu truy vấn tự viết, xáo trộn, ẩn tên phương pháp. Việc chấm do người thực hiện đề tài làm; chương này chưa có nhãn hay chỉ số nào của chấm tay. Phần 2 và 3 là thí nghiệm N4 cho hai hướng tối ưu bắt buộc: biểu diễn và lưu trữ ma trận (hướng 1), thuật toán phân rã (hướng 2).

**Mọi số trong chương đo trên truy vấn phát triển, với cấu hình đã khoá ở `configs/khoa.json`.** Không có bước nào đọc truy vấn hay nhãn của tập kiểm thử. N4 là phân tích mô tả: không chọn hay đổi tham số nào, và cấu hình khoá vẫn dùng S2, float64, CSR.

Mã: `src/cham_tay.py`, `src/luu_tru.py` (hàm mới, không sửa hàm đã khoá), `results/cham_tay/_chuan_bi_cham_tay.py`, `results/cham_tay/_tinh_chi_so.py`, `results/n4/_n4_huong1.py`, `results/n4/_n4_huong2.py`, `results/n4/_n4_kiem_tra_nhan_khoi.py`, `results/n4/_ve_n4.py`, `results/n4/_chay_n4.sh`; kiểm tra `tests/test_cham_tay.py`, `tests/test_luu_tru.py`. Số liệu: `results/cham_tay/chuan_bi_lan1.json`, `results/n4/huong1_chinh.json`, `huong1_mo_rong.json`, `huong1_tom_tat.csv`, `huong2.json`, `huong2_tu_n1.csv`, `kiem_tra_nhan_khoi.json`; hình `results/n4/n4_huong1_bo_nho.png`, `n4_huong2_thoi_gian_sai_so.png`.

**Máy.** Laptop Intel Core i5-10300H (4 nhân, 8 luồng), Docker Desktop trên WSL2, giới hạn bộ nhớ container 6 GiB (`mem_limit 6g`), OpenBLAS cố định 4 luồng (script dừng nếu thư viện BLAS nào khác 4 luồng). Không có container nào khác chạy trong lúc đo. `docker ps` được ghi vào `results/n4/_may.log` trước và sau ba lượt `_n4_huong1.py chinh`, `_n4_huong1.py mo_rong`, `_n4_huong2.py` (kèm mã thoát); lượt kiểm lại `_n4_kiem_tra_nhan_khoi.py` chỉ có dòng trước khi chạy. Với chuẩn bị chấm tay, `results/cham_tay/_may.log` có dòng trước khi chạy (08:58) và một dòng `docker ps` ghi muộn lúc 09:42, sau khi script đã xong lúc 09:03; không có mã thoát (log `_chuan_bi_cham_tay.log` cho thấy script chạy hết). Thời gian là trung vị của nhiều lần chạy; thí nghiệm có yếu tố ngẫu nhiên chạy 5 seed (0–4).

**Tóm tắt.**

- Chấm tay: nhãn lần đầu là nhãn đề xuất được người chấm duyệt lại, và hai lần chấm lại 30 cặp đều diễn ra cùng ngày; đều là sai lệch so với đề cương 5.4, ghi ở mục 1.4–1.6. Kappa bậc hai so với lần đầu: 0,266 (lần 2) và 0,745 (lần 3).
- Chấm tay lần 1: 6 truy vấn × 3 phương pháp × 10 kết quả = 180 cặp trước khi gộp, **103 cặp sau khi bỏ trùng**. 26 DOI nằm trong top 10 của cả ba phương pháp. Không truy vấn nào rỗng với phương pháp nào. Cấu hình dùng để lấy top 10 cho lại đúng các trung bình phát triển đã commit của T2, L1, H2 trên tập mở rộng.
- Hướng 1, lưu trữ. CSR với chỉ số int32 cần 3,6 MiB (tập chính) và 8,3 MiB (tập mở rộng), đúng công thức $12\,\mathrm{nnz}+4(m+1)$, so với 470,5 MiB và 1.837 MiB (1,79 GiB) của ma trận đặc float64 (gấp 129 và 221 lần). Nhân một vector nhanh hơn ma trận đặc 75–123 lần. Ở cỡ dữ liệu này, chỉ số int64 chỉ tốn thêm bộ nhớ (+34%) mà không đổi thời gian, và lưu sẵn $A^T$ không làm S2 nhanh hơn. (Đơn vị bộ nhớ trong chương: MiB = $2^{20}$ byte, GiB = $2^{30}$ byte.) S2 trên CSR nhanh hơn trên ma trận đặc 8 lần (tập chính) và 16 lần (tập mở rộng).
- Hướng 1, float32. SVD S2 bằng float32 cho giá trị kỳ dị lệch tối đa $4{,}4\times10^{-8}$ (tương đối) so với float64. Điểm lệch dưới $5\times10^{-6}$, top 100 của mọi truy vấn không đổi, nên P@10, R@100, nDCG@10 của T2, L1, H2 trùng hoàn toàn ở cả hai tập. SVD nhanh hơn khoảng 1,35–1,5 lần (một lần chạy), chấm điểm nhanh hơn 2–3 lần, bộ nhớ giảm một nửa.
- Hướng 1, int8. Nén toạ độ tài liệu xuống int8 giảm bộ nhớ 7,7–8 lần. Điểm cosine lệch tối đa 0,006, dưới cận lý thuyết. Top 10 trùng 98,96–99,61%. nDCG@10 và R@100 đổi không quá $5{,}3\times10^{-4}$ theo cả hai chiều, trong ngưỡng chấp nhận 0,002 của mục 4.7.
- Hướng 2 (bảng tái dùng N1, ngày 9). Ở *k* = 100, S2 nhanh hơn S0 42 lần với sai số σ cỡ $10^{-15}$. S1 nhanh hơn 10–17 lần với sai số $10^{-5}$–$10^{-3}$. S3 nhanh hơn 120–740 lần nhưng sai số σ 4–41%. S6 nhanh hơn 130 lần với sai số 0,4%. Trên cấu hình khoá của tập chính, S2 cho đúng chỉ số truy hồi của S0. S1 và S6 lệch dưới 0,001 về trung bình. S3 với *q* = 0 làm L1 giảm 0,026 nDCG@10 và 0,065 R@100. S3 với *q* = 2 lại làm nDCG@10 của L1 **tăng** 0,006, nhưng R@100 giảm (L1 −0,002, H2 −0,003).

## 1. Chuẩn bị chấm tay lần 1

### 1.1. Cấu hình

Đề cương 5.4 và mục `cham_tay` của `khoa.json` cố định cấu hình như sau. Kho là kho mở rộng: bài của tập mở rộng trừ mọi truy vấn phát triển và kiểm thử của tập, tiêu đề kèm tóm tắt, ngưỡng df 0,5; cỡ kho 11.677 tài liệu × 20.623 từ. Các phương pháp dùng cấu hình khoá của tập mở rộng: T2 $(k_1,b)=(0{,}9;\,0{,}75)$, L1 *k* = 800, H2 $(k,\alpha)=(100;\,0{,}5)$. SVD là S2, seed 0, tính một lần ở *k* = 800 rồi cắt; S2 dừng sau 2.150 bước, phần dư tương đối lớn nhất $1{,}4\times10^{-10}$. Sáu câu truy vấn ở `configs/truy_van_cham_tay.csv` đã khoá trước khi xem kết quả (SHA-256 kiểm với `khoa.json`). Mỗi câu đi qua `bien_doi_truy_van` như một tiêu đề và còn 3–4 từ trong từ vựng. Hoà điểm được phá bằng cùng hoán vị cố định như khi chấm tự động.

**Kiểm tra cấu hình.** Trước khi lấy top 10 cho sáu câu, script dùng đúng mã đó chấm 1.000 truy vấn phát triển của tập mở rộng. Kết quả trùng số đã commit ở `results/ket_hop/quet_phat_trien.json`: T2 nDCG@10 = 0,1296, L1 = 0,1176, H2 = 0,1372; P@10 và R@100 cũng trùng. Vậy top 10 của chấm tay đến từ đúng cấu hình đã khoá.

### 1.2. Gộp, xáo trộn, ẩn tên

Mỗi truy vấn lấy hợp top 10 của T2, L1, H2 và bỏ cặp (truy vấn, DOI) trùng (`src.cham_tay.gop_top`). Danh sách cặp sắp theo (mã truy vấn, DOI), rồi xáo bằng `numpy.random.default_rng(20260105).permutation`. Số thứ tự `stt` theo thứ tự sau xáo.

| Truy vấn | Cặp trước gộp | Cặp sau gộp | Chung T2–L1 | Chung T2–H2 | Chung L1–H2 | Chung cả ba |
|---|---:|---:|---:|---:|---:|---:|
| Q1 | 30 | 19 | 2 | 5 | 6 | 2 |
| Q2 | 30 | 17 | 4 | 5 | 7 | 3 |
| Q3 | 30 | 17 | 4 | 9 | 4 | 4 |
| Q4 | 30 | 18 | 6 | 6 | 6 | 6 |
| Q5 | 30 | 15 | 8 | 6 | 7 | 6 |
| Q6 | 30 | 17 | 6 | 6 | 6 | 5 |
| **Tổng** | **180** | **103** | 30 | 37 | 36 | 26 |

103 cặp, dưới mức tối đa 180 của đề cương. Mọi cặp đều có tóm tắt. Ba phương pháp trùng nhau nhiều (26 DOI chung cả ba), nên một nhãn thường được dùng cho hai hoặc ba phương pháp. Đây là lợi ích của cách gộp: ít cặp phải chấm hơn, và ba phương pháp được so trên cùng một nhãn.

File cho người chấm chỉ có `stt`, mã truy vấn, câu truy vấn, tiêu đề, tóm tắt, cột nhãn trống và cột ghi chú (thực tế cột nhãn được điền sẵn nhãn đề xuất trước khi người chấm duyệt, xem mục 1.4). Phương pháp và hạng nằm trong một file ánh xạ riêng. Mọi file có văn bản đều nằm **ngoài repo**, trong `/data/tom_tat/cham_tay/`, vì tóm tắt có thể còn bản quyền. Repo chỉ giữ thống kê ở bảng trên và mã SHA-256 của các file đó (`results/cham_tay/chuan_bi_lan1.json`). Script không ghi đè file chấm đã có.

### 1.3. Thang chấm và cách tính chỉ số

Thang theo đề cương 5.4: 0 = không liên quan, 1 = liên quan một phần, 2 = rất liên quan. Người chấm chỉ dựa vào câu truy vấn, tiêu đề và tóm tắt.

Sau khi có nhãn, `results/cham_tay/_tinh_chi_so.py` tính cho từng phương pháp và từng truy vấn:

$$\mathrm{nDCG@10}=\frac{\sum_{i=1}^{10}g_i/\log_2(i+1)}{\mathrm{IDCG@10}},\qquad P@10=\frac{\#\{i\le10:\ g_i\ge1\}}{10},$$

với độ lợi $g_i$ là nhãn của kết quả thứ *i*. IDCG@10 là DCG của 10 nhãn cao nhất trong cả tập cặp đã chấm của truy vấn đó (pool của ba phương pháp), nên ba phương pháp chung một mẫu số. Pool chứa đủ top 10 của mọi phương pháp, nên không có kết quả nào thiếu nhãn. Script kiểm file nhãn khớp file ánh xạ, từ chối ô trống hoặc nhãn ngoài thang, và ghi `nhan_lan1.csv` (mã truy vấn, DOI, nhãn; không có văn bản) để đưa vào repo. Lần chấm lại 30 cặp (seed 20260111, theo thiết kế sau ít nhất 5 ngày; thực tế không đạt, mục 1.5) dùng `rut_cham_lai`, và kappa trọng số bậc hai tính bằng `kappa_bac_hai`. Hàm này được kiểm khớp với `sklearn.metrics.cohen_kappa_score(weights="quadratic")`. Mọi hàm được kiểm bằng nhãn giả trong `tests/test_cham_tay.py`; script đầu cuối cũng được chạy thử với nhãn ngẫu nhiên trên một bản sao tạm, không phải nhãn thật.

### 1.4. Kết quả chấm lần 1

**Sai lệch so với giao thức (lần 1).** Đề cương 5.4 quy định người chấm tự gán nhãn. Thực tế, nhãn lần đầu là nhãn đề xuất có sẵn được người chấm duyệt lại: nhãn đề xuất (kèm một dòng lý do ở cột ghi chú) được soạn trên chính file chấm, chỉ từ câu truy vấn, tiêu đề và tóm tắt, không mở thư mục `an/` nên không biết cặp nào thuộc phương pháp nào. Người chấm xem lại cả 103 nhãn và giữ nguyên, không đổi nhãn nào. Các số nDCG@10 và P@10 dưới đây vì vậy là chỉ số trên nhãn đề xuất đã được duyệt, không phải trên nhãn người chấm tự gán; lần chấm lại do người chấm tự chấm không có gợi ý (mục 1.5).

Đã chấm đủ 103 cặp: 9 cặp nhãn 2, 40 cặp nhãn 1, 54 cặp nhãn 0. `results/cham_tay/_tinh_chi_so.py` ghi `results/cham_tay/nhan_lan1.csv` (mã truy vấn, DOI, nhãn) và `results/cham_tay/chi_so_lan1.json`.

| Truy vấn | Nhãn 2 / 1 / 0 | T2 nDCG@10 / P@10 | L1 nDCG@10 / P@10 | H2 nDCG@10 / P@10 |
|---|---|---|---|---|
| Q1 | 1 / 8 / 10 | 0,340 / 0,300 | 0,686 / 0,700 | 0,633 / 0,700 |
| Q2 | 2 / 6 / 9 | 0,594 / 0,500 | 0,573 / 0,500 | 0,728 / 0,700 |
| Q3 | 3 / 9 / 5 | 0,541 / 0,700 | 0,470 / 0,700 | 0,535 / 0,700 |
| Q4 | 3 / 4 / 11 | 0,773 / 0,600 | 0,586 / 0,500 | 0,472 / 0,400 |
| Q5 | 0 / 10 / 5 | 0,775 / 0,700 | 0,861 / 0,900 | 0,757 / 0,700 |
| Q6 | 0 / 3 / 14 | 0,617 / 0,200 | 0,465 / 0,300 | 0,807 / 0,300 |
| **Trung bình** | **9 / 40 / 54** | **0,607 / 0,500** | **0,607 / 0,600** | **0,655 / 0,583** |

- Trung bình sáu truy vấn, H2 có nDCG@10 cao nhất (0,655); T2 và L1 gần như bằng nhau (0,607). L1 có P@10 cao nhất (0,60), T2 thấp nhất (0,50).
- Thứ tự đổi theo từng truy vấn: L1 hơn T2 rõ ở Q1 (cách viết phổ biến "heart attack" so với "myocardial infarction") và Q5; T2 hơn hai phương pháp còn lại ở Q4; H2 cao nhất ở Q2 và Q6.
- Q5 và Q6 không có cặp nhãn 2 nào trong pool, nên nDCG@10 của hai truy vấn này đo trên nhãn 1; Q6 có P@10 chỉ 0,2–0,3 ở cả ba phương pháp.
- Chỉ có 6 truy vấn và một người chấm, nên đây là kết quả bổ sung, không kiểm định thống kê; chênh lệch giữa các phương pháp nằm trong mức dao động giữa các truy vấn. Độ nhất quán của người chấm được đo ở hai lần chấm lại 30 cặp; cả hai thực tế không đạt điều kiện 5 ngày (mục 1.5–1.6).

### 1.5. Chấm lại 30 cặp và kappa

30 cặp được rút đúng như `khoa.json → cham_tay.cham_lai` (`default_rng(20260111).choice(103, 30, replace=False)` trên danh sách sắp theo (mã truy vấn, DOI); `results/cham_tay/_chuan_bi_cham_lai.py`). Trang chấm lại không có nhãn hay ghi chú của lần đầu. `results/cham_tay/_tinh_kappa.py` ghi `nhan_cham_lai.csv` và `kappa_cham_lai.json`.

**Sai lệch so với giao thức.** Lần chấm lại diễn ra cùng ngày 19/12/2026, khoảng một giờ sau khi duyệt nhãn lần đầu (nhãn lần đầu là nhãn đề xuất có sẵn được người chấm duyệt lại; lần chấm lại do người chấm tự chấm không có gợi ý), không đạt điều kiện "sau ít nhất 5 ngày" của đề cương 5.4 và `khoa.json`. Kết quả dưới đây vì vậy không đo đúng độ nhất quán theo thời gian như dự kiến.

Hai lần chấm cũng không dùng cùng tài liệu. Trang chấm lại có thêm, dưới bản gốc, câu truy vấn và tiêu đề dịch sang tiếng Việt kèm một "tóm tắt ngắn" tiếng Việt 1–2 câu (`ban_dich_vi.json`, ngoài repo; SHA-256 trong `chuan_bi_cham_lai.json`). Bản dịch được soạn kèm khi chuẩn bị trang, chỉ mô tả nội dung bài, không nói gì về mức liên quan, và chưa được kiểm lại độc lập. Trang lần đầu chỉ có bản gốc tiếng Anh.

Hai sai lệch này tác động ngược chiều nhau: khoảng cách một giờ thường làm kappa cao lên vì người chấm còn nhớ nhãn cũ, còn việc đổi tài liệu đọc có thể làm kappa thấp đi. Ngoài ra, vì nhãn lần đầu xuất phát từ nhãn đề xuất còn nhãn lần chấm lại do người chấm tự chấm, kappa dưới đây phản ánh một phần độ khác nhau giữa nhãn đề xuất và cách người chấm tự áp thang, không chỉ độ nhất quán của một người theo thời gian. Vì vậy con số kappa dưới đây khó diễn giải theo nghĩa độ nhất quán.

| | Lần 2 = 0 | Lần 2 = 1 | Lần 2 = 2 | Tổng lần 1 |
|---|---:|---:|---:|---:|
| Lần 1 = 0 | 5 | 11 | 3 | 19 |
| Lần 1 = 1 | 0 | 7 | 1 | 8 |
| Lần 1 = 2 | 0 | 1 | 2 | 3 |
| Tổng lần 2 | 5 | 19 | 6 | 30 |

- Kappa trọng số bậc hai = **0,266**; 14/30 cặp trùng nhãn (46,7%); 13 cặp lệch một mức, 3 cặp lệch hai mức (0 → 2).
- Lệch gần như một chiều: lần 2 cho nhãn cao hơn lần 1 ở 15 cặp, thấp hơn ở 1 cặp. Phần lớn là cặp lần 1 chấm 0 mà lần 2 chấm 1. Hai nguyên nhân có thể, chưa tách được: lần 2 hiểu "liên quan một phần" rộng hơn, hoặc phần tóm tắt ngắn tiếng Việt làm bài trông gần truy vấn hơn so với khi chỉ đọc bản gốc.
- Với kappa thấp như vậy, ranh giới giữa nhãn 0 và 1 không ổn định. P@10 (tính nhãn ≥ 1) nhạy với ranh giới này hơn nDCG@10; kết quả ở mục 1.4 dùng nhãn lần đầu như đề cương quy định và chỉ nên đọc như kết quả bổ sung, có độ không chắc chắn lớn.

### 1.6. Lần chấm thứ ba của 30 cặp

Người chấm chấm thêm một lần nữa cùng 30 cặp, cùng ngày 19/12/2026 (khoảng 14:40–14:47), từ một file JSON có văn bản gốc và phần tiếng Việt như lần 2, không có nhãn lần 1 hay lần 2. `results/cham_tay/_tinh_kappa_lan3.py` thêm cột `nhan_lan3` vào `nhan_cham_lai.csv` và ghi `kappa_cham_lai_lan3.json`.

**Sai lệch so với giao thức.** Lần này cũng không đạt điều kiện "sau ít nhất 5 ngày". Trước khi chấm, người chấm đã biết kết quả của mục 1.5, gồm cả hướng lệch (lần 2 cao hơn lần 1). Vì vậy không có lần chấm lại nào của đề tài đạt đúng giao thức, và đề tài không chấm thêm lần nào nữa.

| Lần 1 \ Lần 3 | 0 | 1 | 2 | Tổng |
|---|---:|---:|---:|---:|
| 0 | 12 | 7 | 0 | 19 |
| 1 | 0 | 8 | 0 | 8 |
| 2 | 0 | 0 | 3 | 3 |
| Tổng | 12 | 15 | 3 | 30 |

| So sánh | Kappa bậc hai | Trùng nhãn | Lệch 1 mức | Lệch 2 mức | Lần sau cao hơn / thấp hơn |
|---|---:|---:|---:|---:|---:|
| Lần 1 – lần 2 (mục 1.5) | 0,266 | 14/30 | 13 | 3 | 15 / 1 |
| Lần 1 – lần 3 | **0,745** | 23/30 | 7 | 0 | 7 / 0 |
| Lần 2 – lần 3 | 0,248 | 19/30 | 8 | 3 | 2 / 9 |

- Lần 3 gần lần 1 hơn hẳn lần 2. Mọi chỗ lệch giữa lần 1 và lần 3 vẫn theo một chiều (0 → 1, 7 cặp), cùng chiều với lần 2 nhưng ít hơn.
- Không tách được lần 3 gần lần 1 vì người chấm áp thang ổn định hơn, hay vì đã biết hướng lệch và nhãn lần 1 vừa được duyệt trong cùng ngày. Kappa 0,745 vì vậy có thể cao hơn độ nhất quán thật; vì nhãn lần 1 là nhãn đề xuất đã duyệt, nó cũng có thể phản ánh việc người chấm dần áp thang giống nhãn đề xuất. Lần 3 dùng cùng tài liệu với lần 2 (bản gốc kèm phần tiếng Việt) mà vẫn gần lần 1, nên riêng việc đổi tài liệu đọc không giải thích được kappa thấp của lần 2 (mục 1.5); nguyên nhân vẫn chưa tách được.
- 3 cặp lần 1 chấm 2 đều được lần 3 giữ là 2, và giữa lần 1 và lần 3 chỉ ranh giới 0/1 là không ổn định. Lần 2 thì khác: hạ 1 cặp từ 2 xuống 1 và gán 2 cho 4 cặp mà lần 1 và lần 3 gán 0 hoặc 1 (3 cặp lệch hai mức với lần 3), nên với lần 2 cả ranh giới 1/2 cũng không ổn định. Kết luận của mục 1.4 giữ nguyên: dùng nhãn lần 1, chỉ đọc như kết quả bổ sung.

## 2. Hướng 1: biểu diễn và lưu trữ ma trận

### 2.1. CSR, chỉ số int32 và lưu sẵn $A^T$

Ma trận tf×idf chỉ gồm kho: tập chính 11.220 × 5.496 với nnz 314.956 (mật độ 0,51%), tập mở rộng 20.623 × 11.677 với nnz 718.247 (0,30%). Một ma trận CSR gồm ba mảng: giá trị (nnz số), chỉ số cột (nnz số) và vị trí đầu hàng ($m+1$ số). Với giá trị float64 và chỉ số int32, cỡ là $8\,\mathrm{nnz}+4\,\mathrm{nnz}+4(m+1)$ byte. Số đo thật trùng công thức đến từng byte.

| Biểu diễn | Tập chính | Tập mở rộng |
|---|---:|---:|
| Đặc float64 | 470,5 MiB | 1.837,3 MiB |
| Đặc float32 | 235,2 MiB | 918,6 MiB |
| CSR float64, chỉ số int64 | 4,9 MiB | 11,1 MiB |
| CSR float64, chỉ số int32 | **3,6 MiB** | **8,3 MiB** |
| CSR float64 int32, cả $A$ và $A^T$ | 7,3 MiB | 16,6 MiB |
| CSR float32, chỉ số int32 | 2,4 MiB | 5,6 MiB |
| Đặc float64 / CSR int32 | 129 lần | 221 lần |

Thời gian nhân, tính bằng ms: trung vị 21 lần sau 2 lần khởi động; *x*, *y* ngẫu nhiên; khối gồm 100 cột. Có hai lượt đo: lượt chính (`_n4_huong1.py`, đo mỗi biến thể một lần, lần lượt) và lượt kiểm lại (`_n4_kiem_tra_nhan_khoi.py`, đo xen kẽ trong 5 vòng, báo trung vị của 5 vòng). Dòng nào có cả hai lượt thì ghi "lượt chính; kiểm lại". **Không so chéo các dòng thuộc hai lượt khác nhau**: giữa các lượt, cùng một phép đo dao động đến khoảng 30%.

| Phép nhân | Tập chính | Tập mở rộng |
|---|---:|---:|
| $Ax$, CSR int32 | 0,36; 0,34 | 0,86; 0,90 |
| $Ax$, CSR int64 | 0,54; 0,35 | 0,95; 0,99 |
| $Ax$, CSR float32 | 0,31 | 0,77 |
| $Ax$, đặc float64 | 26,8 | 106,0 |
| $Ax$, đặc float32 | 13,9 | 56,5 |
| $A^Ty$, $A^T$ lưu sẵn (CSR) | 0,30 | 0,80 |
| $A^Ty$ qua `A.T` (CSC, không chép) | 0,34 | 0,85 |
| $AX$ (100 cột), CSR int32 | 53,5; 14,0 | 46,8; 62,0 |
| $AX$ (100 cột), CSR int64 | 14,6; 13,9 | 46,5; 61,7 |
| $AX$ (100 cột), CSR float32 | 7,1 | 17,0 |
| $AX$ (100 cột), đặc float64 | 171,0 | 647,3 |
| $A^TY$ (100 cột), $A^T$ lưu sẵn | 15,9; 16,5 | 36,5; 40,8 |
| $A^TY$ (100 cột), `A.T` CSC | 11,9; 14,0 | 48,8; 68,9 |

Các dòng chỉ có một số thuộc lượt chính.

Nhân ma trận–vector đặc tốn $O(mn)$ phép tính và phải đọc toàn bộ $8mn$ byte, còn CSR chỉ tốn $O(\mathrm{nnz})$. Tỉ lệ thời gian (75 lần ở tập chính, 123 lần ở tập mở rộng) nhỏ hơn tỉ lệ bộ nhớ, vì phép nhân đặc dùng BLAS với bốn luồng và đọc bộ nhớ liên tục, còn phép nhân CSR chạy một luồng và truy cập rải rác theo chỉ số. Mọi phép nhân cho cùng kết quả (lệch giữa đặc và CSR $\le1{,}1\times10^{-14}$; int32 và int64, CSR và CSC trùng hoàn toàn).

**Chỉ số int64 so với int32.** Trong lượt đo chính, phép nhân khối với CSR int32 ở tập chính chậm hơn int64 khoảng 3,7 lần (53,5 so với 14,6 ms). Điều này trái với dự đoán. Lượt kiểm lại (`_n4_kiem_tra_nhan_khoi.py`) đo hai kiểu **xen kẽ** trong 5 vòng, và hai kiểu cho cùng thời gian: 14,0 và 13,9 ms ở tập chính, 62,0 và 61,7 ms ở tập mở rộng; với một vector là 0,34 và 0,35 ms. Con số 53,5 ms không tái hiện được trong lượt xen kẽ; nguyên nhân chưa xác định (có thể do tải máy hoặc WSL2). Lượt chính đã có 2 lần khởi động và lấy trung vị 21 lần, nên đây không phải lỗi đo lần đầu đơn thuần. Kết luận: ở cỡ dữ liệu này, int32 và int64 không khác nhau rõ về thời gian; int32 lợi về bộ nhớ (chỉ số chiếm 1/3 thay vì 1/2 cỡ CSR). int32 dùng được khi nnz và số cột nhỏ hơn $2^{31}$; hai ma trận ở đây có nnz 314.956 (tập chính) và 718.247 (tập mở rộng), còn rất xa giới hạn này.

**Lưu sẵn $A^T$.** Với một vector (chỉ có ở lượt chính), CSR của $A^T$ nhanh hơn `A.T` (CSC) 6–12% (0,30 so với 0,34 ms; 0,80 so với 0,85 ms). Với khối 100 cột, so trong cùng lượt, kết quả tuỳ tập: ở tập chính CSC nhanh hơn 1,2–1,3 lần (lượt chính 11,9 so với 15,9 ms; kiểm lại 14,0 so với 16,5 ms); ở tập mở rộng CSR nhanh hơn 1,3–1,7 lần (lượt chính 36,5 so với 48,8 ms; kiểm lại 40,8 so với 68,9 ms). Số thăm dò ở bảng 5.6d (1,7 lần) nằm trong khoảng của tập mở rộng. Cái giá là gấp đôi bộ nhớ của CSR, nhưng vẫn nhỏ (16,6 MiB).

### 2.2. Thời gian SVD S2 theo biểu diễn

S2 ở *k* = 100 (tol $10^{-8}$, trần 1.000 bước, như N1), seed 0–4. Thời gian là trung vị, không gồm thời gian dựng toán tử. Mỗi bước GKL nhân một lần với $A$ và một lần với $A^T$, nên số phép nhân bằng số bước: 370 ở tập chính; 370–380 ở tập mở rộng, giống nhau giữa các biểu diễn với cùng seed.

| Biểu diễn | Tập chính (s) | Tập mở rộng (s) | Lệch σ so với CSR float64 |
|---|---:|---:|---:|
| CSR, $A^T$ lưu sẵn (mặc định) | 2,90 | 5,57 | 0 |
| CSR, không lưu $A^T$ | 2,89 | 5,41 | 0 |
| CSR, chỉ số int64 | 2,86 | 5,56 | 0 |
| CSR float32 | 1,80 | 3,41 | $4{,}7\times10^{-8}$ / $4{,}0\times10^{-8}$ |
| Đặc float64 | 22,82 | 89,08 | $2{,}1\times10^{-15}$ / $1{,}9\times10^{-15}$ |
| Đặc float32 | 13,08 | 60,97 | $4{,}8\times10^{-8}$ / $2{,}8\times10^{-8}$ |

CSR nhanh hơn ma trận đặc 7,9 lần ở tập chính và 16 lần ở tập mở rộng. Khoảng cách tăng theo cỡ ma trận vì mật độ giảm. Hệ số này nhỏ hơn hệ số của riêng phép nhân, vì ngoài phép nhân, S2 còn tái trực giao toàn phần: $O((m+n)j)$ mỗi bước trên các mảng đặc $U_j$, $V_j$, không phụ thuộc biểu diễn của $A$. Với CSR, phần tái trực giao này chiếm phần lớn thời gian. Vì vậy lưu sẵn $A^T$ hay đổi kiểu chỉ số không làm S2 nhanh hơn: các lệch dưới 3% đều nằm trong dao động giữa các lần chạy (min–max). Còn float32 làm S2 nhanh hơn 1,6 lần, vì nó tăng tốc chính phần tái trực giao (BLAS-2 trên nửa số byte).

### 2.3. float32 so với float64 trên cấu hình khoá

Bốn biến thể được chấm trên cùng truy vấn phát triển (500 truy vấn ở tập chính, 1.000 ở tập mở rộng), đều ở cấu hình khoá:

- `f64`: tham chiếu, đúng mã chấm. Trung bình của T2, L1, H2 trùng số đã commit ở cả hai tập.
- `luu_f32`: SVD bằng float64, rồi lưu $U_k,\Sigma_k,V_k$ và ma trận BM25 ở float32; mọi phép chấm điểm dùng float32.
- `svd_f32`: S2 chạy trên $A$ float32 (mọi vector Lanczos là float32; ma trận hai đường chéo nhỏ vẫn giải bằng float64), rồi lưu và chấm bằng float32.
- `int8`: mục 2.4.

**SVD bằng float32.** S2 với cùng tol và seed vẫn hội tụ: 2.000 bước ở tập chính và 2.150 bước ở tập mở rộng, đúng bằng số bước của float64. Sai số tương đối lớn nhất của 800 giá trị kỳ dị là $4{,}4\times10^{-8}$ (tập chính) và $3{,}3\times10^{-8}$ (tập mở rộng); trung bình $3\times10^{-9}$–$8\times10^{-9}$. Mức này cỡ đơn vị làm tròn của float32 ($6\times10^{-8}$), tức float32 tính σ chính xác đến hết mức kiểu số cho phép. Thời gian của một lần chạy (seed 0): 85,8 s so với 116,1 s ở tập chính, 171,7 s so với 256,6 s ở tập mở rộng. Đây là số của một lần chạy nên chỉ để tham khảo.

| Tập | Biến thể | Phương pháp | Lệch điểm lớn nhất | Top 10 / top 100 trùng | nDCG@10 | R@100 | Chênh nDCG@10 / R@100 |
|---|---|---|---:|---:|---:|---:|---:|
| Chính | `luu_f32` | T2 / L1 / H2 | $4{,}9\times10^{-6}$ / $7{,}4\times10^{-7}$ / $4{,}3\times10^{-7}$ | 100% / 100% | 0,1959 / 0,1931 / 0,2141 | 0,1247 / 0,1853 / 0,1654 | 0 / 0 |
| Chính | `svd_f32` | T2 / L1 / H2 | $4{,}9\times10^{-6}$ / $6{,}9\times10^{-7}$ / $4{,}5\times10^{-7}$ | 100% / 100% | như trên | như trên | 0 / 0 |
| Mở rộng | `luu_f32` | T2 / L1 / H2 | $4{,}5\times10^{-6}$ / $4{,}8\times10^{-7}$ / $4{,}4\times10^{-7}$ | 100% / 100% | 0,1296 / 0,1176 / 0,1372 | 0,1116 / 0,1279 / 0,1382 | 0 / 0 |
| Mở rộng | `svd_f32` | T2 / L1 / H2 | $4{,}5\times10^{-6}$ / $5{,}7\times10^{-7}$ / $2{,}0\times10^{-6}$ | 100% / 100% | như trên | như trên | 0 / 0 |

Lệch điểm của float32 ($10^{-7}$–$10^{-6}$) nhỏ hơn nhiều khoảng cách giữa hai tài liệu kề nhau trong danh sách xếp hạng, nên **không truy vấn nào đổi top 100** và mọi chỉ số trùng hoàn toàn. Lệch của T2 lớn hơn ($5\times10^{-6}$) vì điểm BM25 không bị chặn (cỡ 10–20), còn cosine nằm trong $[-1,1]$; tính tương đối thì hai mức như nhau. Chấm điểm (nhân truy vấn đã chiếu với toạ độ tài liệu) nhanh hơn 2–3 lần ở float32: tập chính *k* = 100 mất 4,3 ms so với 9,0–13,5 ms; tập mở rộng *k* = 800 mất 158 ms so với 330 ms. Bộ nhớ của $U_k$ và toạ độ tài liệu giảm một nửa: ở tập mở rộng *k* = 800, $U_k$ giảm từ 125,9 MiB xuống 62,9 MiB.

### 2.4. Nén vector tài liệu xuống int8

Toạ độ tài liệu là các hàng $d_j$ đã chuẩn hoá của $V_k\Sigma_k$. Mỗi hàng được lượng tử hoá theo thang riêng: $z_j=\operatorname{round}(127\,d_j/\max_i|d_{ji}|)$, lưu kèm thang $c_j=\max_i|d_{ji}|/127$ ở float32 (`src.luu_tru.nen_int8`). Điểm nén được tính bằng $c_j(\hat q^Tz_j)$, trong đó truy vấn $\hat q$ giữ float32. Mỗi thành phần lệch tối đa $c_j/2$, nên điểm lệch tối đa $\sqrt k\,c_j/2$. Hàm `can_sai_so_int8` tính cận này, và `tests/test_luu_tru.py` kiểm nó trên dữ liệu ngẫu nhiên. BM25 trong H2 giữ float64 để tách riêng ảnh hưởng của nén.

| Tập | Phương pháp (*k*) | Bộ nhớ toạ độ: float64 → int8 (MiB) | Lệch điểm lớn nhất (cận) | Top 10 / top 100 trùng | Truy vấn đổi top 10 | Chênh nDCG@10 | Chênh R@100 |
|---|---|---|---:|---:|---:|---:|---:|
| Chính | L1 (100) | 4,19 → 0,55 | 0,0057 (0,027) | 98,96% / 99,54% | 195/500 | $-3{,}8\times10^{-5}$ | $+7{,}7\times10^{-7}$ |
| Chính | H2 (100) | 4,19 → 0,55 | 0,0042 | 99,46% / 99,75% | 85/500 | $+4{,}3\times10^{-4}$ | $+7{,}7\times10^{-5}$ |
| Mở rộng | L1 (800) | 71,3 → 8,95 | 0,0043 (0,048) | 99,38% / 99,54% | 278/1.000 | $+5{,}3\times10^{-4}$ | $+1{,}5\times10^{-4}$ |
| Mở rộng | H2 (100) | 8,91 → 1,16 | 0,0038 | 99,61% / 99,71% | 183/1.000 | $+1{,}3\times10^{-4}$ | $-1{,}5\times10^{-4}$ |

"Truy vấn đổi top 10" tính cả trường hợp chỉ đổi thứ tự trong top 10. Lệch điểm thực tế nhỏ hơn cận lý thuyết 5–11 lần, vì sai số làm tròn của các thành phần có dấu ngẫu nhiên và triệt tiêu một phần, thay vì cùng dấu như trong trường hợp xấu nhất. Bộ nhớ giảm 7,7 lần (thang float32 tốn thêm 4 byte mỗi tài liệu, nên không đạt đủ 8 lần). Mọi chênh chỉ số đều nằm trong khoảng ±0,002 của nguyên tắc chấp nhận (đề cương 4.7), và có cả hai chiều. Đó là nhiễu của việc đổi chỗ các tài liệu gần hoà điểm, không phải một xu hướng. Về thời gian chấm điểm, int8 trong bản cài này chỉ nhanh hơn float32 ở tập mở rộng với *k* = 800, khoảng 1,1 lần (140 so với 158 ms). Ở *k* = 100 nó chậm hơn float32: tập chính 8,8–9,1 ms so với 4,0–4,3 ms, tập mở rộng (H2) 52 ms so với 36 ms. NumPy không có phép nhân ma trận int8 tối ưu, nên mỗi khối phải đổi sang float32 trước khi nhân. Lợi ích chính của int8 ở đây là bộ nhớ.

## 3. Hướng 2: S1, S2, S3, S6 so với S0

### 3.1. Chi phí và sai số (tái dùng N1)

Bảng dưới **tái dùng** `results/n1/n1.json` (N1, ngày 9, chương 10) và không tính lại. N1 đã đo đủ các đại lượng mà hướng 2 cần: thời gian trung vị qua 5 lần (seed 0–4), sai số σ so với S0, số cột nhân với $A$ và $A^T$, bộ nhớ đỉnh (`tracemalloc`). Máy và số luồng BLAS giống chương này. N1 dùng ma trận của tập chính với ngưỡng df 10% (11.155 × 5.496), hơi khác ma trận khoá (ngưỡng 0,5; 11.220 × 5.496). Mục 3.2 đo lại trên đúng ma trận khoá.

| *k* | Thuật toán | Thời gian (s) | Nhanh hơn S0 | Sai số σ | Độ vượt tối ưu | Cột nhân $A$ / $A^T$ | Bộ nhớ đỉnh (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| 100 | S0 (toàn phổ) | 160,3 | 1 | $1{,}4\times10^{-15}$ | ≈ 0 | – | 1.166 |
| 100 | S1, ε = $10^{-4}$ | 9,35 | 17 | $6{,}8\times10^{-4}$ | $3{,}1\times10^{-6}$ | 4.128 / 4.128 | 43 |
| 100 | S1, ε = $10^{-6}$ | 16,0 | 10 | $6{,}9\times10^{-6}$ | $1{,}6\times10^{-8}$ | 8.808 / 8.808 | 44 |
| 100 | **S2** | **3,85** | **42** | $1{,}9\times10^{-15}$ | ≈ 0 | 380 / 380 | 143 |
| 100 | S3, *q* = 0 | 0,22 | 741 | 0,41 | 0,047 | 120 / 120 | 33 |
| 100 | S3, *q* = 2 | 0,64 | 249 | 0,11 | 0,0067 | 360 / 360 | 38 |
| 100 | S3, *q* = 5 | 1,31 | 123 | 0,038 | 0,0013 | 720 / 720 | 38 |
| 100 | S6, *b* = 20, *q* = 18 | 1,24 | 130 | 0,0041 | $3{,}6\times10^{-5}$ | 380 / 740 | 103 |
| 300 | S0 (toàn phổ) | 160,3 | 1 | $1{,}5\times10^{-15}$ | ≈ 0 | – | 1.166 |
| 300 | S1, ε = $10^{-4}$ | 27,1 | 5,9 | 0,0013 | $1{,}0\times10^{-5}$ | 14.272 / 14.272 | 122 |
| 300 | S1, ε = $10^{-6}$ | 78,1 | 2,1 | $1{,}7\times10^{-5}$ | $3{,}2\times10^{-8}$ | 41.216 / 41.216 | 122 |
| 300 | **S2** | **26,3** | **6,1** | $2{,}5\times10^{-15}$ | ≈ 0 | 928 / 928 | 312 |
| 300 | S3, *q* = 0 | 0,58 | 276 | 0,37 | 0,091 | 320 / 320 | 95 |
| 300 | S3, *q* = 2 | 1,95 | 82 | 0,11 | 0,014 | 960 / 960 | 108 |
| 300 | S3, *q* = 5 | 3,14 | 51 | 0,046 | 0,0029 | 1.920 / 1.920 | 108 |
| 300 | S6, *b* = 60, *q* = 18 | 5,58 | 29 | 0,0011 | $9{,}8\times10^{-6}$ | 1.140 / 2.220 | 327 |

Bảng đầy đủ (cả S3 *q* = 1, 4) ở `results/n4/huong2_tu_n1.csv`; hình `results/n4/n4_huong2_thoi_gian_sai_so.png` vẽ thời gian theo sai số. S0 tính toàn bộ phổ, nên thời gian của nó không đổi theo *k*. Hệ số "nhanh hơn S0" vì thế giảm khi *k* tăng: S2 nhanh hơn 42 lần ở *k* = 100 nhưng chỉ 6 lần ở *k* = 300, vì số bước GKL tăng gần tỉ lệ với *k* và chi phí tái trực giao tăng theo bình phương số bước. S2 là thuật toán duy nhất trong nhóm tự cài vừa nhanh hơn S0 hàng chục lần vừa đạt sai số cỡ độ chính xác máy. Đây là lý do cấu hình khoá dùng S2. Các thuật toán ngẫu nhiên (S3, S6) có số phép nhân cố định, tuỳ *q*, và sai số không tự kiểm soát. S1 có tiêu chí dừng, nhưng tốn số phép nhân gấp 11–44 lần S2, vì phổ của ma trận văn bản giảm chậm (đề cương 4.4). Bộ nhớ đỉnh của mọi thuật toán lặp nhỏ hơn S0 3,6–36 lần. S2 và S6 tốn nhiều nhất trong nhóm vì giữ toàn bộ cơ sở Krylov.

### 3.2. Ảnh hưởng lên truy hồi trên cấu hình khoá (tập chính)

Đây là phép đo mới (`results/n4/_n4_huong2.py`, phần `truy_hoi`), trên ma trận khoá của tập chính (11.220 × 5.496), *k* = 100. Ở tập chính, *k* = 100 là *k* của cả L1 lẫn H2. S0 chạy một lần (tất định), lấy 100 bộ ba đầu. Các thuật toán khác chạy 5 seed. Tập mở rộng không có S0, vì ma trận đặc 1,79 GiB làm `gesdd` vượt giới hạn 6 GiB (`mem_limit 6g`) của container.

| Thuật toán | Thời gian (s) | Sai số σ so với S0 | L1 nDCG@10 (min–max) | L1 R@100 | H2 nDCG@10 | H2 R@100 | Trong ±0,002 ở mọi seed |
|---|---:|---:|---:|---:|---:|---:|---|
| S0 | 152,8 (1 lần) | – | 0,1931 | 0,1853 | 0,2141 | 0,1654 | – |
| S2, tol $10^{-8}$ | 4,27 | $2{,}9\times10^{-15}$ | 0,1931 (0,1931–0,1931) | 0,1853 | 0,2141 | 0,1654 | L1, H2 |
| S1, ε = $10^{-4}$ | 8,23 | $5{,}1\times10^{-4}$ | 0,1935 (0,1926–0,1944) | 0,1854 | 0,2143 | 0,1656 | L1, H2 |
| S6, *b* = 20, *q* = 18 | 1,32 | $3{,}4\times10^{-3}$ | 0,1926 (0,1906–0,1952) | 0,1855 | 0,2147 | 0,1653 | H2 (L1 có một seed −0,0025) |
| S3, *q* = 2 | 0,93 | 0,109 | 0,1992 (0,1978–0,2005) | 0,1832 | 0,2142 | 0,1624 | không (R@100 −0,002 đến −0,003) |
| S3, *q* = 0 | 0,19 | 0,416 | 0,1668 (0,1645–0,1698) | 0,1205 | 0,2015 | 0,1367 | không |

S2 cho đúng chỉ số của S0 và của mã chấm (S2 ở *k* = 800 rồi cắt về 100). Thời gian S2 ở đây (4,27 s) khác mục 2.2 (2,90 s, cùng ma trận và cùng tham số), vì mục này bọc ma trận trong toán tử đếm phép nhân (`dem_phep_nhan`) và chạy ngay sau S0 trong cùng tiến trình; hai số không so trực tiếp được. Điều này khớp với sai số σ cỡ $10^{-15}$. S1 và S6 lệch dưới 0,001 về trung bình, nhưng dao động giữa các seed (đến ±0,002 với S6) lớn hơn lệch trung bình, nên không thể nói chúng tốt hơn hay kém hơn S0. S3 với *q* = 0 làm mất nhiều chất lượng: L1 giảm 0,026 nDCG@10 và 0,065 R@100. H2 bị ảnh hưởng ít hơn (giảm 0,013 nDCG@10) nhờ phần BM25.

Trường hợp đáng chú ý là S3 với *q* = 2: sai số σ đến 11%, nhưng nDCG@10 của L1 **cao hơn** nghiệm chính xác 0,006 ở cả 5 seed, trong khi R@100 thấp hơn 0,002. Thăm dò (đề cương 5.6c) cũng thấy hiện tượng này với chỉ tiêu đề. Giả thuyết của đề cương: không gian con chưa hội tụ còn giữ một phần thông tin so khớp từ. Điều này cho thấy xấp xỉ $A_k$ tốt hơn không đồng nghĩa tìm kiếm tốt hơn. Tuy vậy, đây là quan sát trên truy vấn phát triển, sau khi cấu hình đã khoá, và chỉ ở một *k*. Nó không phải căn cứ để đổi thuật toán. Hướng 3 (ngày 17) sẽ xét SVD ngẫu nhiên như một tối ưu riêng.

## 4. Hạn chế

- Thời gian đo trên một laptop chạy Docker Desktop (WSL2). Thời gian của một lần chạy (SVD float32 ở *k* = 800, S0 ở mục 3.2) chỉ để tham khảo. Cùng một phép nhân có thể lệch đến khoảng 30% giữa hai lượt đo, và một số đo của lượt chính (53,5 ms, mục 2.1) không tái hiện được; nguyên nhân chưa xác định (có thể do tải máy hoặc WSL2). Vì vậy kết luận về int32/int64 và $A^T$ chỉ dựa vào so sánh trong cùng một lượt, và ghi cả hai lượt.
- Phép nhân CSR của SciPy chạy một luồng, phép nhân đặc chạy bốn luồng. Tỉ lệ CSR/đặc vì thế phụ thuộc số luồng.
- Hướng 2 trên truy hồi chỉ đo ở tập chính, *k* = 100. Bảng chi phí tái dùng N1, đo trên ma trận ngưỡng df 10%, không phải ma trận khoá.
- Chấm tay mới ở bước chuẩn bị. Chỉ số chấm tay sẽ được báo sau khi có nhãn, và chỉ mang tính bổ sung: 6 truy vấn, một người chấm.
