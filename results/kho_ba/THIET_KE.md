# Thiết kế: lặp lại trên kho thứ ba, không trùng bài, không trùng tạp chí

Viết ngày 02/01/2027, **trước khi chấm**. Không đổi cấu hình khoá, không chấm lại tập kiểm thử hay bộ 892 truy vấn mới.

## Vì sao làm

Tập chính và tập mở rộng chung 4.631 bài trong kho, nên "đạt ở cả hai tập" yếu hơn hai lần xác nhận độc lập. Bộ 892 truy vấn mới vẫn tìm trong kho cũ. Kho thứ ba lấy các tạp chí **không thuộc** hai tập đó, nên không chung bài nào và không chung tạp chí nào.

## Dữ liệu

- `_lap_kho.py`: cùng phễu lọc với hai tập cũ, tạp chí có từ 10 bài có tóm tắt, tên tạp chí so sau khi chuẩn hoá. Được 7.993 bài, 590 tạp chí (10 đến 34 bài mỗi tạp chí).
- Truy vấn: 2 tiêu đề mỗi tạp chí, bốc ngẫu nhiên, seed cố định: 1.180 truy vấn. Kho còn 6.813 bài.
- Nhãn: cùng tạp chí, như cũ. Mỗi truy vấn có từ 8 bài liên quan, trước bước 7 của tiền xử lý.
- Tiền xử lý 7 bước và ngưỡng như cấu hình khoá; từ vựng và idf tính lại từ kho thứ ba.

**Đã biết gì trước khi viết:** số bài và tên tạp chí. Trong một lần thăm dò, văn bản của các bài ngoài hai tập được dùng làm nền để tính SVD; chúng chưa từng là truy vấn hay tài liệu được chấm. Chưa phương pháp nào được chấm trên kho này.

## Phương pháp, không chọn lại tham số nào

| Tên | Là gì |
|---|---|
| T2 | BM25, k1 = 0,9, b = 0,75 (giá trị đã khoá của tập mở rộng, vì kho này cũng gồm nhiều tạp chí nhỏ) |
| L1 | LSA trên tf×idf, *k* = 100 |
| H2 | BM25 + L1, α = 0,5 |
| L3 | LSA trên tf×idf², *k* = 100 |
| H4 | BM25 + L3, α = 0,5 |
| L5 | như L3, nhưng chia cột cho căn bậc hai của độ dài trước khi SVD (β = 0,5) |
| H6 | BM25 + L5, α = 0,5 |

## Giả thuyết

**Họ chính** (Holm, m = 3, mức 5%):
1. H2 > T2 về R@100;
2. H4 > H2 về R@100;
3. H4 > H2 về nDCG@10.

**Họ bổ trợ** (Holm riêng, m = 2): H6 > H4 về R@100 và về nDCG@10. β = 0,5 được phép đo không nhãn chọn ở cả hai tập cũ, nhưng chưa được xác nhận ở đâu.

**Kiểm định:** p hoán vị hai phía theo cụm tạp chí; CI 95% bootstrap theo cụm; 10.000 lần, seed như trước. "Đạt" khi p sau Holm ≤ 0,05 và chênh > 0; "ngược giả thuyết" khi p ≤ 0,05 và chênh < 0; còn lại "chưa đủ bằng chứng". Báo kết quả dù đạt hay không.

**Mô tả, không kết luận:** mọi cặp khác; nDCG@10 của H2 − T2; tương quan hạng của phép đo không nhãn.

## Dự đoán của phép đo không nhãn

Trước khi chấm, chạy phép đo "tiêu đề tìm lại tóm tắt" trên kho thứ ba với đúng 18 ma trận của `results/xac_nhan/_chon_khong_nhan.py` và ghi `khong_nhan.json`. Phép đo này không đọc tên tạp chí. Lúc chấm, cả 18 ma trận được chấm một lần để xem MRR có xếp đúng thứ tự không. Chỉ số báo: tương quan Spearman, và ma trận có MRR cao nhất đứng thứ mấy về nDCG@10 và R@100 của LSA.

## Kiểm mã trước khi chấm

Chạy đúng đường mã này trên truy vấn phát triển của hai tập cũ: T2, H2, L3, H4 phải trùng `pt_*.npz` của lần xác nhận trước ở từng truy vấn (trung bình lệch không quá 0,0001); L5, H6 trùng `chon_khong_nhan_*.json`. `_kho_ba.py khoa` ghi SHA-256 của thiết kế, danh sách, mã và `khong_nhan.json`; `cham` từ chối chạy nếu khác, hoặc nếu đã chấm.
