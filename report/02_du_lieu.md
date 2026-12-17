# Thu thập dữ liệu: đọc toàn bộ 103 GB và bổ sung tóm tắt

## Đọc toàn bộ 55 tệp CSV

Dữ liệu GIANT gồm 55 tệp CSV, mỗi tệp khoảng 2,0 GB, tổng cộng 108,6 × 10⁹ byte (khoảng 103 GiB). Mỗi dòng là một chuỗi trích dẫn của một bài báo theo một kiểu trích dẫn, gồm bốn cột: DOI, mã loại tài liệu, mã kiểu trích dẫn và chuỗi trích dẫn có gắn thẻ. Vì mỗi bài lặp lại ở khoảng 1.500 kiểu trích dẫn với cùng một tiêu đề, đề tài không lưu từng dòng mà gộp các dòng có cùng bộ (DOI, loại tài liệu, tiêu đề đã chuẩn hoá) thành một bản ghi, kèm số dòng gốc $c_i$. Cách lưu này đủ để dựng cả hai phiên bản ma trận ở mục 3.7: bản gộp dùng trực tiếp $c_i$ làm trọng số, còn bản không gộp nhận được bằng cách lặp mỗi bản ghi $c_i$ lần.

Mỗi tệp được đọc nhị phân theo khối 32 MB. Phần nằm sau ký tự xuống dòng cuối cùng của một khối là dòng bị cắt dở; phần này được giữ lại và nối vào đầu khối kế tiếp, nên không dòng nào bị mất hay bị tách đôi. Số dòng được đếm theo mẫu đầu bản ghi (`"doi","loại","kiểu","`), còn tiêu đề được lấy từ thẻ `<title>` đầu tiên của bản ghi. Tiêu đề được chuẩn hoá bằng cách bỏ thẻ định dạng bên trong, giải mã ký tự HTML, chuyển về chữ thường và chỉ giữ các từ. Mỗi tệp CSV cho một tệp Parquet; tệp được ghi dưới tên tạm rồi mới đổi tên, nên một tệp Parquet đã tồn tại luôn là tệp hoàn chỉnh và lần chạy sau có thể bỏ qua nó. Hai tệp tra cứu (`Lookup IDs and Summary Stats`) nằm cùng thư mục được loại khỏi danh sách đọc.

Bảng 2.1 tóm tắt kết quả. Toàn bộ 249.063.179 dòng được đọc; 235.692.439 dòng (94,6%) có tiêu đề, thuộc 156.338 DOI khác nhau. Sau khi gộp chỉ còn 160.015 bản ghi, tức trung bình khoảng 1.473 dòng cho mỗi bản ghi, và 55 tệp Parquet chỉ chiếm 7,6 MB. Cả ba con số trùng khớp với lần quét thăm dò độc lập trước đó, và từng tệp Parquet trùng khớp hoàn toàn (cùng các bản ghi và cùng số đếm) với tệp tương ứng của lần thăm dò.

**Bảng 2.1.** Kết quả đọc 55 tệp CSV

| Chỉ tiêu | Giá trị |
|---|---:|
| Số tệp CSV | 55 |
| Dung lượng đã đọc | 108,6 × 10⁹ byte |
| Số dòng | 249.063.179 |
| Số dòng có tiêu đề | 235.692.439 |
| Số DOI có tiêu đề | 156.338 |
| Số bản ghi sau khi gộp (DOI, loại, tiêu đề) | 160.015 |
| Số dòng mỗi tệp (nhỏ nhất – lớn nhất) | 4.495.707 – 4.558.369 |
| Dung lượng 55 tệp Parquet | 7,6 MB |
| Thời gian, 4 tiến trình | 1.074 s (khoảng 18 phút) cho 54 tệp; tệp đầu tiên chạy thử riêng, 1 tiến trình: 46 s |
| Bộ nhớ đỉnh mỗi tiến trình / cả container | 315 MB / 849 MiB (lấy mẫu) |

Thời gian được đo khi máy đồng thời chạy một tiến trình tải tóm tắt qua mạng (gần như không dùng CPU); không có container của dự án khác. Bộ nhớ của cả container được lấy mẫu bằng `docker stats` 30 giây một lần (35 mẫu, lưu trong `results/du_lieu/extract_docker_stats.txt`), nên giá trị đỉnh thực có thể cao hơn đôi chút, nhưng vẫn rất xa giới hạn 6 GB.

## Bổ sung tóm tắt từ OpenAlex

GIANT không chứa tóm tắt, nên tóm tắt được lấy theo DOI từ OpenAlex. Danh sách bài cần hỏi được lập theo đúng phễu lọc ở mục 3.2: chỉ giữ bài tạp chí có tên tạp chí, tiêu đề từ bốn từ trở lên, và khử trùng theo tiêu đề; kết quả là 106.469 bài, khớp với số trong đề cương. Có 624 DOI trong GIANT bị lưu dưới dạng mã hoá ký tự HTML (`&lt;`, `&rt;` thay cho `<`, `>`, chủ yếu là DOI kiểu SICI); các DOI này được giải mã trước khi hỏi. OpenAlex được hỏi theo lô 100 DOI một lần bằng bộ lọc `doi:a|b|...`, nghỉ một giây giữa hai lần hỏi, tự thử lại khi gặp lỗi mạng hoặc lỗi 429. Mỗi lô được lưu ngay thành một tệp riêng, nên quá trình tải có thể dừng và chạy tiếp mà không hỏi lại lô đã có. Yêu cầu không mang thông tin cá nhân nào; tóm tắt chỉ được lưu ngoài kho mã.

Khi không có khoá API, OpenAlex cho phép khoảng 1.000 lần hỏi mỗi ngày trên một địa chỉ IP. Chương trình đọc số lần còn lại trong header của mỗi phản hồi và tự dừng khi còn dưới 50 lần. Trong ngày đầu, 941 trên 1.065 lô (94.100 bài, 88,4% danh sách) đã được tải trong 33 phút mà không gặp lỗi nào; 124 lô còn lại sẽ được tải ở lần chạy sau. Vì vậy các tỉ lệ dưới đây tính trên 94.100 bài đã hỏi, chưa phải trên toàn bộ danh sách.

OpenAlex không trả về văn bản tóm tắt mà trả về chỉ mục ngược, ánh xạ mỗi từ tới các vị trí của nó; văn bản được dựng lại bằng cách đặt các từ vào đúng vị trí. Vì nhãn liên quan của đề tài là "cùng tạp chí", mọi dấu hiệu nhận dạng tạp chí trong tóm tắt đều là rò rỉ nhãn và phải bỏ. Quy trình làm sạch gồm: bỏ thẻ JATS và HTML; coi là không có tóm tắt những văn bản thực chất chỉ là trích dẫn hoặc trang đích của nhà xuất bản; bỏ các đoạn trích dẫn lẫn trong tóm tắt (URL, tên miền, DOI kể cả DOI không có tiền tố, trích dẫn viết tắt kiểu "J. Morphol. 278:574-591, 2017."); bỏ dòng bản quyền ở cuối hoặc đầu tóm tắt (dòng ở đầu được bỏ theo từng câu, để phần nội dung phía sau không bị cắt theo); xoá tên tạp chí của chính bài đó và tên các nhà xuất bản thường gặp.

Để không xoá nhầm nội dung, một câu chỉ bị coi là dòng bản quyền khi có dấu hiệu mạnh (©, "(c)" kèm năm, "All rights reserved", "Creative Commons"), hoặc khi các từ "copyright", "published by", "licensee" hay tên nhà xuất bản đi kèm năm, tên nhà xuất bản hoặc đuôi tên công ty (Inc., Ltd, GmbH...). Nhờ vậy những câu như "We analyse copyright infringement in music sampling" hay "Our data were published by the WHO in 2001" được giữ nguyên. Tên nhà xuất bản đứng riêng lẻ trong câu nội dung chỉ bị xoá đúng cụm tên; "IEEE" không nằm trong danh sách vì trùng tên chuẩn kỹ thuật (IEEE 754).

Tên tạp chí được so khớp với các biến thể có hoặc không có chữ "The" ở đầu và với "&" thay cho "and" (1.294 trong 23.132 tên tạp chí có "&"). Khi tên trong dữ liệu viết hoa kiểu tên riêng, việc so khớp phân biệt chữ hoa, chữ thường, để chỉ xoá khi nó xuất hiện như một tên riêng ("published in Health Communication") mà giữ lại khi cùng cụm từ là nội dung ("health communication research"). Khi tên trong dữ liệu viết hoa toàn bộ hoặc viết thường toàn bộ (lần lượt 316 và 80 trong số 23.132 tên tạp chí của danh sách, tính trên tên từ hai từ trở lên), không biết cách viết chuẩn nên so khớp không phân biệt chữ hoa, chữ thường. Còn hai giới hạn. Thứ nhất, tên tạp chí chỉ gồm một từ (Science, Blood, Cell) không bị xoá riêng, vì trùng với từ thông thường. Thứ hai, tên viết tắt (ví dụ "Phys. Rev. B") chỉ bị bỏ khi nằm trong một trích dẫn có số trang; tên viết tắt đứng một mình vẫn có thể còn sót. Ngoài ra, một phần thông tin chủ đề trùng với tên tạp chí vẫn còn trong văn bản, nhưng đó là nội dung thật chứ không phải dấu hiệu xuất bản.

**Bảng 2.2.** Độ phủ tóm tắt trên 94.100 bài đã hỏi (941/1.065 lô)

| Chỉ tiêu | Số bài | Tỉ lệ |
|---|---:|---:|
| OpenAlex có bản ghi | 91.702 | 97,5% |
| OpenAlex có tóm tắt (chưa làm sạch) | 49.704 | 52,8% |
| Tóm tắt OpenAlex từ 20 từ trở lên sau khi làm sạch | 47.502 | **50,5%** |
| Thêm từ Crossref (173 lô đã hỏi) | 139 | |
| Có tóm tắt từ 20 từ trở lên, gộp hai nguồn | 47.641 | **50,6%** |
| Độ dài trung vị của tóm tắt từ 20 từ | 154 từ | |

*Ghi chú:* Bảng 2.2 là số trên 941/1.065 lô OpenAlex và 173 lô Crossref tại thời điểm kết thúc ngày 2, trước khi bổ sung quy tắc làm sạch ở ngày 3. `results/du_lieu/do_phu_tom_tat.json` đã được ghi lại bằng số trên dữ liệu đủ (1.065 lô OpenAlex, 1.065 lô Crossref) sau các lần sửa bộ lọc ở ngày 3: 53.959 bài (50,68%) có tóm tắt từ 20 từ trở lên. Số chính thức dùng cho hai tập nằm ở báo cáo phần 3 (`report/03_tap_du_lieu.md`).

Tỉ lệ 50,5% nằm trong khoảng 45–53% ước lượng từ mẫu 400 bài khi thăm dò (48,1% cho OpenAlex), và độ dài trung vị 154 từ gần với 153 từ của mẫu thăm dò. Trên 49.955 văn bản đã làm sạch (gồm cả bản OpenAlex và bản Crossref của cùng một bài), 838 bài có dòng bản quyền bị bỏ (902 câu, trong đó 731 câu có ký hiệu ©), 565 bài có tên tạp chí bị xoá, 1.093 bài có đoạn trích dẫn bị bỏ và 417 bài bị coi là không có tóm tắt vì văn bản chỉ là trích dẫn hoặc trang đích. Các số "bài" được đếm theo DOI, mỗi bài một lần.

Các bài mà OpenAlex không có tóm tắt sạch từ 20 từ được hỏi thêm ở Crossref, tuần tự, mỗi lần 40 DOI. Đến cuối ngày, 173 lô đầu đã được hỏi Crossref và chỉ thêm được 139 bài, tức 0,8% số bài của các lô đó. Kết quả này phù hợp với nhận định khi thăm dò rằng Crossref gần như chỉ lặp lại những gì OpenAlex đã có (gộp hai nguồn chỉ tăng khoảng 1 điểm phần trăm). Sau đó, 124 lô OpenAlex còn lại và Crossref cho đủ 1.065 lô đã được tải xong; tập tài liệu chính thức chỉ được tạo lại theo quy tắc mục 3.6 sau bước này. Số trên dữ liệu đủ và hai tập chính thức được trình bày ở báo cáo phần 3 (`report/03_tap_du_lieu.md`).
