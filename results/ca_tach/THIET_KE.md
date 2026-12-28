# Thiết kế khảo sát: phần nào của phân tích tương ứng làm LSA tốt lên?

Viết ngày 28/12/2026, **trước khi chạy**. Khảo sát thêm, làm sau khi đã chấm tập kiểm thử; chỉ dùng truy vấn phát triển. Không đổi cấu hình khoá, không chấm lại tập kiểm thử, không thay kết luận nào của sáu cặp chỉ định trước.

## Câu hỏi

1. CA1 khác L1 ở bốn chỗ cùng lúc. Chỗ nào đi kèm với mức tăng?
2. L1 ở tập mở rộng dùng *k* = 800, biên trên của lưới. Với *k* lớn hơn, L1 có tăng tiếp và đuổi kịp BM25 không?

## Khảo sát A: bốn yếu tố, 16 biến thể

Gọi $W$ là ma trận tài liệu × từ sau khi biến đổi số đếm, $R_i$ là tổng hàng, $\bar c_j$ là tổng cột chia cho tổng cả ma trận. Ma trận đưa vào SVD:

$$M=\mathrm{diag}(h)\,(W-R\,\bar c^{\,T}\cdot[\text{E}])\,\mathrm{diag}(g)$$

| Yếu tố | Mức của L1 | Mức của CA1 |
|---|---|---|
| **D**: số đếm | $1+\ln tf$ | $tf$ |
| **C**: cân theo từ $g_j$ | $\ln(n/df_j)$ | $\bar c_j^{-1/2}$ |
| **H**: cân theo tài liệu $h_i$ | 1 / độ dài Euclid của hàng $W_i\,\mathrm{diag}(g)$ | $R_i^{-1/2}$ (sai khác một hằng số) |
| **E**: trừ kỳ vọng | không | có |

Truy vấn đi qua đúng phép biến đổi của một tài liệu (kể cả bước trừ kỳ vọng), chiếu lên $V_k$, rồi so cosine. Hai góc của bảng phải cho lại đúng L1 và CA1 đã có; nếu lệch quá 0,0001 ở chỉ số nào thì dừng và sửa mã.

- *k* ∈ {100, 200, 300, 500, 800}. Mỗi biến thể dùng *k* có nDCG@10 cao nhất của riêng nó, như quy tắc đã dùng cho L1 và CA1.
- SVD bằng ARPACK (S4), vì cần 32 lần SVD ở *k* = 800; S4 cho cùng giá trị kỳ dị với S2 tới sai số làm tròn.
- **Tác động chính** của một yếu tố: chênh trung bình giữa mức CA1 và mức L1 trên 8 cặp biến thể chỉ khác yếu tố đó, tính theo từng truy vấn.
- Báo thêm: đổi một yếu tố từ L1; bỏ một yếu tố từ CA1; tác động chính khi cố định *k* = 100 và *k* = 300 cho mọi biến thể.

## Khảo sát B: *k* lớn hơn 800

L1 với *k* ∈ {800, 1.000, 1.500, 2.000, 3.000, 4.000} ở cả hai tập, SVD qua trị riêng của ma trận Gram đặc (S5). Khi giữ đủ hạng, L1 cho đúng thứ hạng của TF-IDF, nên T1 là điểm cuối của đường cong. So với T2 ở từng *k*.

## Cách đọc

- Chỉ số: nDCG@10 và R@100. CI 95% bootstrap theo cụm tạp chí, 10.000 lần, seed như các chương trước.
- Một tác động được gọi là **rõ** khi CI không chứa 0 và cùng dấu ở **cả hai** tập. Ngược lại ghi "chưa rõ".
- Không dùng chữ "đạt", không hiệu chỉnh đa so sánh. Đây là mô tả trên truy vấn đã dùng để chọn tham số, nên số có thể lạc quan.
- Mọi kết quả đều được báo, kể cả khi không yếu tố nào nổi trội.

## Thay đổi so với bản viết trước

- 28/12/2026, sau khi mới có góc L1 của tập chính (trùng số cũ), chưa có biến thể nào khác: SVD của khảo sát A ở tập chính đổi từ S4 sang S5 (trị riêng của Gram đặc) vì S4 mất 190 giây mỗi biến thể. Tập mở rộng vẫn dùng S4. Hai cách cho cùng kết quả tới sai số làm tròn; phép kiểm hai góc L1, CA1 áp dụng như cũ.
