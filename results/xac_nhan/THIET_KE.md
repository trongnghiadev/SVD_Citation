# Thiết kế: cân từ mạnh hơn trong ma trận tf×idf, và kiểm bằng nhãn trích dẫn

Viết ngày 01/01/2027, **trước khi chấm bộ truy vấn mới**. Không đổi cấu hình khoá, không chấm lại tập kiểm thử đã dùng, không thay kết luận nào của các cặp đã chỉ định trước.

## Vì sao làm

LSA tìm ma trận hạng *k* gần ma trận tf×idf nhất theo chuẩn Frobenius. Một từ có $df$ tài liệu góp vào $\|A\|_F^2$ khoảng $df\cdot idf^{2p}$ khi trọng số là $idf^p$ (bỏ qua tf và chuẩn hoá độ dài). Với $idf=\ln(n/df)$, đại lượng này lớn nhất tại $df=n\,e^{-2p}$:

- $p=1$ (tf×idf thường): từ có mặt trong khoảng 13,5% số tài liệu có năng lượng lớn nhất (tính trên mỗi từ), tức là từ chung;
- $p=2$: khoảng 1,8%, tức là từ mang chủ đề.

Vậy $p$ quyết định "ma trận tối ưu" hạng *k* dành chỗ cho loại từ nào. Trên truy vấn phát triển, $p=2$ cho kết quả cao hơn $p=1$. Điều đó cần kiểm trên truy vấn chưa dùng.

## Phần A: xác nhận trên bộ truy vấn mới

**Đã biết gì trước khi viết:** mọi số trên truy vấn phát triển và một lần đo lặp trên truy vấn rút từ kho. Đã xem hơn 100 cấu hình ở đó. Bộ truy vấn mới chưa được chấm với bất kỳ phương pháp nào.

- **Kho:** đúng kho đã khoá của từng tập (11.677 và 5.496 bài), cùng tiền xử lý, cùng từ vựng.
- **Truy vấn:** `truy_van.csv`, 892 tiêu đề của 208 tạp chí, lập bằng `_truy_van.py`. Là bài không có tóm tắt nên chưa từng nằm trong kho và chưa từng làm truy vấn. Cũ hơn truy vấn phát triển (năm trung vị 1992 so với 2006).
- **Phương pháp, cố định, không chọn lại tham số:**
  - T2, L1, H2, CA1, CA2: cấu hình khoá ở `configs/khoa.json`.
  - **LB**: LSA trên ma trận tf×idf² ($a_{ij}=(1+\ln tf_{ij})\,idf_i^2$, chuẩn hoá cột), *k* = 100. **HB**: BM25 + LB, α = 0,5, đúng *k* và α của H2.
  - **LC**: như L1 nhưng idf thay bằng một chia căn tổng cột, *k* = 100. **HC**: BM25 + LC, α = 0,5. **HC7**: như HC, α = 0,7.
- **Họ chính** (tập mở rộng, nhãn cùng tạp chí, Holm với m = 2, mức 5%):
  1. HB > H2 về R@100;
  2. HB > H2 về nDCG@10.
- **Họ bổ trợ** (Holm riêng, m = 2): HC > H2 về R@100 và nDCG@10.
- **Mô tả, không kết luận:** mọi cặp khác; mọi số ở tập chính (chỉ 255 truy vấn có tạp chí thuộc tập này); mọi số với nhãn trích dẫn (chỉ 99 truy vấn mới có nhãn).
- **Kiểm định:** p hoán vị hai phía theo cụm tạp chí; CI 95% bootstrap theo cụm; 10.000 lần, seed như trước.
- **Kết luận:** "đạt" khi p sau Holm ≤ 0,05 và chênh > 0; "ngược giả thuyết" khi p ≤ 0,05 và chênh < 0; còn lại "chưa đủ bằng chứng".
- Mã chấm theo hai nhóm phương pháp: nhóm chính (T2, H2, LB, HB, LC, HC, HC7) và nhóm phụ (L1, CA1, CA2; cần SVD lớn hơn, chỉ mô tả). Mỗi nhóm chấm đúng một lần. Báo kết quả dù đạt hay không.

Vì sao bản tf×idf² là chính: đề bài yêu cầu ma trận từ khoá–tài liệu tf×idf, và LB vẫn là ma trận đó, chỉ đổi số mũ của idf. Trên truy vấn phát triển LC cao hơn LB một chút, nên chọn LB không phải vì nó có số đẹp nhất.

## Phần B: nhãn trích dẫn trên truy vấn phát triển

Nhãn "cùng tạp chí" là nhãn thay thế. Nhãn thứ hai: hai bài liên quan khi **trích nhau hoặc có ít nhất một tài liệu tham khảo chung** (OpenAlex). Nhãn này không dùng tên tạp chí, tiêu đề hay tóm tắt.

- Báo bốn loại nhãn: cùng tạp chí; trích dẫn (≥ 1 tài liệu chung); trích dẫn (≥ 2); trích dẫn (≥ 1), chỉ tính cặp khác tạp chí.
- Trung bình lấy trên truy vấn có ít nhất một bài liên quan; CI như trên.
- Chỉ mô tả. Phần này **không phải kiểm định độc lập**: các số đã được xem trong lúc thăm dò, trước khi viết file này.
- Hạn chế biết trước: khoảng 20% số bài không có danh sách tham khảo; trung vị 3 bài liên quan mỗi truy vấn; cặp không có nhãn chưa chắc là không liên quan.

## Kiểm mã trước khi chấm

Trên truy vấn phát triển, T2, L1, H2, CA1, CA2 phải trùng số chính thức và LC trùng biến thể C của `results/ca_tach`, lệch không quá 0,0001. Mỗi nhóm phải đạt phép kiểm này trên tập của nó trước khi nhóm đó được chấm. `_xac_nhan.py khoa` ghi SHA-256 của thiết kế, danh sách truy vấn và mã; `cham` từ chối chạy nếu khác, hoặc nếu đã chấm.
