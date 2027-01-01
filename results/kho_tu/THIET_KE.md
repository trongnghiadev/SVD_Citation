# Thiết kế: trọng số α của BM25 + L3, trên kho thứ tư

Viết ngày 02/01/2027, **trước khi chấm**. Không đổi cấu hình khoá, không chấm lại dữ liệu kiểm thử nào đã dùng.

## Vì sao làm

Cấu hình khoá có α = 0,5, giá trị lớn nhất của lưới cũ. Trên truy vấn phát triển (`results/xac_nhan/truy_van_ngan_*.json`), BM25 + L3 tốt nhất về nDCG@10 ở α = 0,8 (tập chính) và 0,7 (tập mở rộng). Chọn **α = 0,7**, giá trị gần lưới cũ hơn trong hai giá trị đó; nó cũng là giá trị đã ghi cho H5 ở lần xác nhận trước (khi đó chỉ mô tả).

## Dữ liệu

- Cách lập như kho thứ ba (`results/kho_ba/_lap_kho.py`), nhưng lấy các tạp chí có từ 5 đến 9 bài: 8.604 bài, 1.343 tạp chí. Không chung bài, không chung tạp chí với tập chính, tập mở rộng và kho thứ ba.
- Truy vấn: 1 tiêu đề mỗi tạp chí, bốc ngẫu nhiên, seed cố định: 1.343 truy vấn. Kho còn 7.261 bài.
- Nhãn cùng tạp chí. Mỗi truy vấn chỉ có 4 đến 8 bài liên quan, nên nDCG@10 sẽ thấp.
- Kho thứ ba đã được chấm trước khi viết file này (H4 > H2 đạt). Kho thứ tư chưa được chấm với phương pháp nào.

## Phương pháp

*k* = 100 cho mọi LSA; BM25 với k1 = 0,9, b = 0,75; không chọn lại gì.

T2 (BM25); L1 (LSA trên tf×idf); L3 (LSA trên tf×idf²); H2 (BM25 + L1, α = 0,5); H4 (BM25 + L3, α = 0,5); **H7 (BM25 + L3, α = 0,7)**.

## Giả thuyết

- **Họ chính** (Holm, m = 2, 5%): H7 > H4 về R@100; H7 > H4 về nDCG@10.
- **Họ lặp lại** (Holm riêng, m = 2, 5%): H4 > H2 về R@100; H4 > H2 về nDCG@10.
- Kiểm định như các lần trước: hoán vị hai phía và bootstrap theo cụm tạp chí, 10.000 lần. Ở đây mỗi tạp chí có một truy vấn nên cụm trùng truy vấn.
- "Đạt" khi p sau Holm ≤ 0,05 và chênh > 0; "ngược giả thuyết" khi p ≤ 0,05 và chênh < 0; còn lại "chưa đủ bằng chứng". Báo kết quả dù đạt hay không. Mọi cặp khác chỉ mô tả.

## Kiểm mã trước khi chấm

`_kho_tu.py kiem` trên truy vấn phát triển của hai tập cũ: sáu phương pháp trùng `truy_van_ngan_*.json`, lệch 0,0. `khoa` ghi SHA-256; `cham` từ chối chạy nếu file đã đổi hoặc đã chấm.
