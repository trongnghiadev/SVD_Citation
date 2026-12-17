# Tạo lại tập dữ liệu có tóm tắt và tách truy vấn

## Kiểm tra chất lượng tóm tắt bằng cách xem tay

Trước khi tạo tập, 100 tóm tắt sạch (từ 20 từ trở lên) được chọn ngẫu nhiên với seed cố định và đọc từng bản. Mẫu được chọn trên 47.641 tóm tắt có tại thời điểm xem (941/1.065 lô OpenAlex). Kết quả được trình bày ở Bảng 3.1; danh sách mã DOI và loại lỗi được lưu trong kho mã, còn nội dung tóm tắt thì không. **Bảng 3.1 là kết quả sơ bộ, đang chờ sinh viên tự đọc lại 100 bản và xác nhận**; các số trong bảng có thể thay đổi sau bước này. Hai lần làm sạch lại ở mục "Sửa sau rà soát" không làm thay đổi văn bản của bài nào trong mẫu (đã so từng bài trong 100 bài), nên mẫu được giữ nguyên (cùng seed 2026).

**Bảng 3.1.** Kết quả xem tay 100 tóm tắt ngẫu nhiên (sơ bộ, chờ sinh viên xác nhận)

| Loại | Số bài | Khoảng tin cậy 95% |
|---|---:|---|
| Tóm tắt tiếng Anh, sạch | 79 | |
| Tiếng Anh, có nhiễu nhỏ (ký hiệu LaTeX, lịch sử biên tập) | 5 | |
| Không phải tiếng Anh (Nhật, Hàn, Bồ Đào Nha, Tây Ban Nha, Thổ Nhĩ Kỳ, Đan Mạch) | 9 | 4,8–16,2% |
| Lẫn hai ngôn ngữ | 1 | |
| Không phải tóm tắt (đoạn toàn văn, quảng cáo, trang đích của nhà xuất bản, văn bản mẫu) | 6 | 2,8–12,5% |
| Còn sót dòng bản quyền hoặc DOI, URL | 0 | 0–3,7% |
| Còn sót tên tạp chí | 2 | 0,6–7,0% |

Khoảng tin cậy tính theo phương pháp Wilson. Không còn dòng bản quyền nào sót lại, cho thấy bước làm sạch ở chương trước hoạt động đúng với loại rò rỉ phổ biến nhất. Tuy nhiên, khi rà tự động toàn bộ 47.641 tóm tắt theo các loại lỗi gặp trong mẫu, hai loại lỗi có tính hệ thống đã được phát hiện. Thứ nhất, khoảng 90 "tóm tắt" thực chất là trang đích của nhà xuất bản (chứa các cụm như "Download citation file", "Export Citation"), cùng 329 văn bản mẫu của ChemInform. Thứ hai, 193 tóm tắt chứa trích dẫn viết tắt dạng "Phys. Rev. B 66, 045305 (2002)", tập trung ở các tạp chí vật lý và âm học như *The Journal of the Acoustical Society of America*, *Physical Review A* và *Physical Review B*. Trích dẫn này thường dùng đúng tên viết tắt của tạp chí chứa bài, nên làm rò rỉ nhãn "cùng tạp chí" giống như dòng bản quyền.

Vì vậy, mã làm sạch được bổ sung ba quy tắc: coi trang đích và văn bản mẫu là không có tóm tắt; bỏ trích dẫn viết tắt gồm tên tạp chí viết tắt, số tập và số trang; bỏ dòng số tập ở cuối văn bản, dấu trang của bản quét và dòng lịch sử biên tập. Để tránh xoá nhầm, quy tắc trích dẫn viết tắt yêu cầu ít nhất một chữ viết tắt dài từ hai chữ cái, vì khi thử trên toàn bộ dữ liệu, mẫu không có điều kiện này bắt nhầm tên tác giả viết tắt kèm năm. Các quy tắc được đặt ra trước khi đo bất kỳ kết quả truy hồi nào trên dữ liệu có tóm tắt. Sau khi làm sạch lại trên đủ 106.469 bài, với OpenAlex và Crossref đã được hỏi cho toàn bộ 1.065 lô, và sau các sửa đổi ở mục "Sửa sau rà soát", có 53.959 bài (50,7%) có tóm tắt từ 20 từ trở lên: 53.245 bài (50,0%) từ OpenAlex và 714 bài bổ sung từ Crossref. Tỉ lệ này nằm trong khoảng 45–53% ước tính khi thăm dò; độ dài trung vị là 154 từ. Có 1.104 bài có văn bản bị coi là không phải tóm tắt (trích dẫn, trang đích, trang tìm kiếm, văn bản mẫu), 11 bài mất tóm tắt vì văn bản lặp nguyên văn ở từ ba bài, 1.403 bài được bỏ ít nhất một đoạn trích dẫn và 160 bài được bỏ ít nhất một câu khuôn mẫu.

Tóm tắt không phải tiếng Anh được giữ lại: năm quy tắc tạo tập ở mục 3.6 không có bước lọc ngôn ngữ, và đề tài quyết định không bổ sung bước này sau khi đã thấy dữ liệu. Đây là một hạn chế. Trong hai tập chính thức (xem dưới), tỉ lệ này thấp hơn nhiều so với toàn bộ dữ liệu: bộ lọc tự động (tỉ lệ từ chức năng tiếng Anh như "the", "of", "and" dưới 8% số từ) đánh dấu 69/6.496 bài (1,1%) ở tập chính, trong đó 67 bài của *Angewandte Chemie* bản tiếng Đức, và 265/13.677 bài (1,9%) ở tập mở rộng, chủ yếu thuộc các tạp chí tiếng Đức (*Angewandte Chemie*, *Deutsche Medizinische Wochenschrift*, *RöFo*, *Chemische Berichte*). Bộ lọc này bỏ sót tóm tắt lẫn hai ngôn ngữ, nên tỉ lệ thật có thể cao hơn đôi chút. Vì truy vấn là tiêu đề tiếng Anh, các tài liệu này chủ yếu chỉ được tìm thấy qua tiêu đề.

## Phễu lọc và năm quy tắc tạo tập

Tập dữ liệu được tạo bằng một chương trình duy nhất, đọc bản ghi bài báo và tệp tóm tắt đã làm sạch, sau đó áp dụng lần lượt phễu lọc ở mục 3.2 và năm quy tắc ở mục 3.6. Điểm quan trọng là chỉ giữ bài có tóm tắt từ 20 từ trở lên **rồi mới** đếm số bài của mỗi tạp chí, để mọi tạp chí trong tập đều có đủ bài liên quan thật sự nằm trong kho tài liệu. Bảng 3.2 cho số bài và số tạp chí sau mỗi bước; năm bước đầu trùng khớp với số liệu thăm dò.

**Bảng 3.2.** Phễu lọc tài liệu

| Bước | Số bài | Số tạp chí |
|---|---:|---:|
| DOI khác nhau | 159.141 | |
| Bài tạp chí | 120.810 | 24.267 |
| Có tiêu đề và tên tạp chí | 119.137 | 24.113 |
| Tiêu đề từ 4 từ | 106.738 | 23.139 |
| Khử trùng theo tiêu đề | 106.469 | 23.132 |
| Bỏ 14 nguồn đa ngành | 101.674 | 23.118 |
| Có tóm tắt từ 20 từ | 52.292 | 16.163 |

Ở ngưỡng 80 bài mỗi tạp chí, tập chính chỉ còn 3.598 bài thuộc 25 tạp chí, thấp hơn cả hai mức tối thiểu là 4.000 bài và 30 tạp chí. Theo quy tắc 3, ngưỡng được hạ xuống 50. Quy tắc này đã được ghi trong đề cương trước khi tải tóm tắt, nên việc hạ ngưỡng không phải là lựa chọn sau khi xem kết quả. Bảng 3.3 mô tả hai tập thu được.

**Bảng 3.3.** Hai tập dữ liệu có tóm tắt

| | Tập chính | Tập mở rộng |
|---|---:|---:|
| Ngưỡng số bài mỗi tạp chí | 50 (hạ từ 80) | 20 |
| Số bài | 6.496 | 13.677 |
| Số tạp chí | 71 | 320 |
| Số bài mỗi tạp chí: nhỏ nhất / trung vị / lớn nhất | 50 / 70 / 288 | 20 / 30 / 288 |
| Độ dài tóm tắt trung vị | 138 từ | 151 từ |
| Truy vấn phát triển / kiểm thử | 500 / 500 | 1.000 / 1.000 |
| Kho tài liệu (tập trừ truy vấn) | 5.496 | 11.677 |
| Bài trong tập từng làm truy vấn thăm dò (không được làm truy vấn kiểm thử) | 1.043 | 1.625 |

## Tách truy vấn

Truy vấn là tiêu đề của một bài trong tập; tài liệu trong kho là tiêu đề kèm tóm tắt. Vì tập chính có dưới 8.000 bài, mỗi phần chỉ lấy 500 truy vấn (quy tắc 4); nếu lấy 1.000 + 1.000, kho của tập chính sẽ mất 31% số bài. Truy vấn phát triển được chọn ngẫu nhiên với seed cố định trên danh sách DOI đã sắp xếp, nên kết quả không phụ thuộc thứ tự đọc dữ liệu.

Truy vấn kiểm thử được chọn sau khi loại mọi DOI đã từng làm truy vấn. Danh sách truy vấn của giai đoạn thăm dò không được lưu riêng, nên được tái tạo bằng cách lặp lại đúng bốn lần chọn ngẫu nhiên của mã thăm dò. Kết quả là 3.660 DOI, trùng với số ghi trong nhật ký thăm dò và chứa đủ 2 × 1.000 truy vấn phát triển cũ. Ngoài các DOI này, truy vấn phát triển của **cả hai** tập cũng bị loại khỏi phần kiểm thử, vì tập chính nằm trong tập mở rộng: một bài dùng để chỉnh tham số ở tập này không được dùng để đánh giá ở tập kia. Như giao thức thăm dò, truy vấn kiểm thử của hai tập không trùng nhau. Chương trình kiểm tra mỗi lần chạy rằng kho không chứa truy vấn, truy vấn phát triển và kiểm thử không giao nhau, và truy vấn kiểm thử không trùng truy vấn thăm dò hay truy vấn phát triển nào. Một chương trình kiểm tra riêng đọc lại hai tệp truy vấn đã ghi và xác nhận: mọi giao nhau đều bằng 0 (kho và truy vấn, phát triển và kiểm thử, kiểm thử và 3.660 DOI thăm dò, kiểm thử của tập chính và kiểm thử của tập mở rộng); mỗi truy vấn còn bài cùng tạp chí trong kho (ít nhất 40 bài ở tập chính và 13 bài ở tập mở rộng). Chương trình chỉ ghi danh sách truy vấn khi mọi bài đã được hỏi OpenAlex, và mọi bài không có tóm tắt từ 20 từ đã được hỏi Crossref; điều kiện sau được kiểm tra theo từng DOI chứ không chỉ theo lô.

Danh sách truy vấn được ghi ngày 17/12/2026 trong hai tệp `configs/truy_van_chinh_v2.csv` và `configs/truy_van_mo_rong_v2.csv` (UTF-8, xuống dòng LF), với mã SHA-256:

- `truy_van_chinh_v2.csv`: `2ff40cb65f8dd4a0b72992cf1e79ce4d2f076c240532249ce9f7cfa5a99356a1`
- `truy_van_mo_rong_v2.csv`: `6c04d4470bc5847cf38138cc90df55cda0345f0ae0c660f0b519f0ed30b4635b`

Chạy lại chương trình lần thứ hai từ cùng dữ liệu đầu vào, ghi ra thư mục khác, cho ra hai tệp giống hệt từng byte. Trước khi đánh giá trên tập kiểm thử, mã SHA-256 được tính lại và so sánh để chứng minh danh sách không bị sửa sau khi đã xem kết quả trên truy vấn phát triển.

Giai đoạn thăm dò còn một thí nghiệm khác dùng 1.000 tài liệu làm "truy vấn": thí nghiệm N9 so sánh top 10 giữa hai cách tính SVD (gộp và không gộp) trên tiêu đề của toàn bộ 103 GB. Các tài liệu này **không** bị loại khỏi phần kiểm thử, vì N9 chỉ đo mức trùng nhau giữa hai danh sách kết quả của cùng một ma trận, không dùng nhãn tạp chí và không tính điểm truy hồi nào, nên không có thông tin nào về chất lượng truy hồi của các truy vấn đó được nhìn thấy trước.

## Truy vấn rỗng

Truy vấn là tiêu đề, nên có thể sau tiền xử lý không còn từ nào thuộc từ vựng của kho. Danh sách truy vấn **không** được lọc lại vì lý do này: năm quy tắc ở mục 3.6 không có bước lọc truy vấn, và lọc truy vấn khó sẽ làm điểm trung bình đẹp hơn thực tế. Bảng 3.5 đếm số truy vấn có 0 từ và dưới 2 từ theo tiền xử lý dự kiến ở mục 3.4: (a) chữ thường, chuỗi chữ cái từ 3 ký tự, bỏ stop word (giữ lại 20 từ chuyên ngành như khi thăm dò), stemming Snowball; (b) thêm bước giữ các từ có trong từ vựng của kho, tức xuất hiện trong ít nhất 2 tài liệu và không quá 10% số tài liệu của kho (tiêu đề kèm tóm tắt). Số ở cột (b) là dự kiến; mã tiền xử lý chính thức sẽ được viết ở bước sau.

**Bảng 3.5.** Số truy vấn có ít từ sau tiền xử lý dự kiến

| Tập, phần | Số truy vấn | (a) 0 từ | (a) dưới 2 từ | (b) 0 từ | (b) dưới 2 từ |
|---|---:|---:|---:|---:|---:|
| Tập chính, phát triển | 500 | 0 | 1 | 2 | 6 |
| Tập chính, kiểm thử | 500 | 0 | 0 | 0 | 7 |
| Tập mở rộng, phát triển | 1.000 | 0 | 0 | 1 | 10 |
| Tập mở rộng, kiểm thử | 1.000 | 0 | 0 | 1 | 8 |

Các số trên là dự kiến, tính trước khi chốt bước 1 và danh sách stop word tiếng Đức ở chương tiếp theo. Số của quy trình chính thức (`src/preprocess.py`) nằm ở Bảng 4.6; ở chế độ tiêu đề kèm tóm tắt, cột (a) 0 từ / dưới 2 từ và (b) 0 từ / dưới 2 từ lần lượt là 1/2 và 3/7 (tập chính, phát triển), 0/0 và 2/10 (tập chính, kiểm thử), 0/0 và 2/12 (tập mở rộng, phát triển), 0/0 và 1/10 (tập mở rộng, kiểm thử). Số tăng chủ yếu do bỏ stop word tiếng Đức và tiền tố cố định khiến vài tiêu đề ngắn không còn từ nội dung. Ví dụ, tiêu đề tiếng Anh "To die or not to die" trở thành rỗng vì "die" nằm trong danh sách stop word tiếng Đức (mục 4.1, bước 4). Tỉ lệ truy vấn dưới 2 từ vẫn không quá 2%.

Quy tắc đánh giá, cố định trước khi có điểm truy hồi: **mọi truy vấn đều được tính** vào trung bình. Truy vấn không còn từ nào trong từ vựng cho vector 0; cosine với vector 0 được định nghĩa bằng 0 (không chia cho 0, không sinh NaN), nên mọi tài liệu có điểm 0, không tài liệu liên quan nào được xếp lên, và truy vấn đó có nDCG@10 = R@100 = 0. Truy vấn không bị bỏ khỏi mẫu số. Quy tắc này áp dụng như nhau cho mọi phương pháp (tf×idf, BM25, LSA, kết hợp) và sẽ có kiểm tra tự động khi viết mã đánh giá. Với tối đa 3/500 truy vấn rỗng ở tập chính (Bảng 4.6), điểm trung bình bị kéo xuống nhiều nhất 3/500 = 0,006 so với khi bỏ các truy vấn này.

## Sửa sau rà soát

Sau khi danh sách truy vấn được ghi lần đầu ngày 16/12/2026, dữ liệu được rà soát thêm hai lần (gọi là lần thứ hai và lần thứ ba; lần thứ nhất là bước xem tay ở đầu chương), đều **trước khi tính bất kỳ điểm truy hồi nào** trên dữ liệu có tóm tắt. Mỗi lần rà soát tìm thêm văn bản không phải tóm tắt hoặc đoạn văn làm lộ nhãn tạp chí; bộ lọc được sửa, tóm tắt được làm sạch lại và danh sách truy vấn được tạo lại bằng đúng chương trình, năm quy tắc và seed cũ.

### Lần rà soát thứ hai

Hai lỗi của bộ lọc tóm tắt được phát hiện:

1. **Trang tìm kiếm của NASA ADS.** 15 "tóm tắt" (12 của *The Astronomical Journal*, 3 của *Publications of the Astronomical Society of the Pacific*) thực chất là cùng một trang tìm kiếm ("Search Bar to Enter New Query...") có chứa chữ "ApJ". Văn bản giống hệt nhau và chỉ gặp ở hai tạp chí thiên văn nên làm lộ nhãn. Ở lần xem trước, 12 bài của *The Astronomical Journal* bị bộ lọc ngôn ngữ xếp nhầm vào nhóm "không phải tiếng Anh"; thực ra đó là trang tìm kiếm.
2. **Tên tạp chí viết tắt liền chữ.** Quy tắc trích dẫn viết tắt cũ chỉ bắt dạng có dấu chấm ("Phys. Rev. B 66, 045305"), bỏ sót dạng liền chữ như "(2005, A&A, 444, 337)", "JASA 132, 3018-3029", "published in MNRAS, 2014, 441", dạng "A. J. 62, 4" và "Phys. Rev. Lett." đứng một mình.

Bộ lọc được sửa như sau:

- Thêm các mẫu trang không phải tóm tắt: trang tìm kiếm ADS; trang đăng nhập của Wolters Kluwer ("Subscribe to journal"), lời giới thiệu kho HAL, dòng bản quyền tiếng Pháp và tiếng Đan Mạch của Érudit, Numdam và tidsskrift.dk, trang danh sách ban biên tập của IEEE. Các mẫu sau được tìm thấy khi rà các văn bản lặp nguyên văn.
- Thêm quy tắc tổng quát: văn bản sạch giống hệt nhau ở từ 3 DOI trở lên bị coi là không phải tóm tắt. Một tóm tắt thật không lặp nguyên văn ở ba bài khác nhau; các văn bản lặp thường là trang web của một nhà xuất bản, chỉ gặp trong một vài tạp chí, nên giữ lại sẽ làm lộ nhãn. Quy tắc này loại 11 bài: 5 bài của các tạp chí luật và Do Thái học có chung một đoạn quảng cáo sách tiếng Đức của nhà xuất bản (trích lời điểm sách), và 6 bài của *Annual Review of Phytopathology* và *Annual Review of Biochemistry*. Sáu bài Annual Review được xuất bản trong các năm 1936–1992, nhưng OpenAlex gán cho chúng một tóm tắt hiện đại của bài khác (về con đường tín hiệu Hippo, về vi sinh vật có lợi ở rễ cây), không liên quan đến tiêu đề; vì vậy loại các bài này là đúng chứ không phải xoá nhầm tóm tắt thật.
- Bỏ tên tạp chí viết tắt liền chữ (ApJ, ApJL, ApJS, A&A, MNRAS, JASA, PASP, AJ, PRL...) khi đi kèm số tập và số trang hoặc đứng sau "published in"; ApJ, ApJL, ApJS, MNRAS, JASA bị bỏ cả khi đứng một mình. Các chữ PRL, PASP, AJ, A&A đứng một mình không bị bỏ, vì trong dữ liệu chúng còn là viết tắt thông thường (PRL là prolactin, PASP là áp lực tâm thu động mạch phổi, "AJ" là chữ cái đầu tên tác giả hoặc mã chủng vi sinh). Bỏ thêm tên tạp chí viết tắt có dấu chấm đứng một mình ("Phys. Rev. Lett.", "Astrophys. J.", "J. Acoust. Soc. Am."...) và dạng "A. J. 62, 4".
- Bài mất tóm tắt OpenAlex vì các quy tắc mới được hỏi thêm Crossref, để giữ đúng quy tắc 1 ở mục 3.6 (60 bài, 7 bài có văn bản trả về nhưng không bài nào đạt 20 từ sau khi làm sạch).

Kết quả lần thứ hai: tập chính mất tạp chí *The Astronomical Journal* (từ 56 xuống 44 bài, dưới ngưỡng 50), từ 6.555 bài, 72 tạp chí còn 6.499 bài, 71 tạp chí; tập mở rộng mất *Publications of the Astronomical Society of the Pacific* (từ 21 xuống 18 bài) và giảm 12 bài của *The Astronomical Journal* cùng 4 bài của bốn tạp chí khác, từ 13.765 bài, 322 tạp chí còn 13.728 bài, 321 tạp chí.

### Lần rà soát thứ ba

Lần rà soát này tìm thấy ba loại lỗi còn lại:

1. **Trang đích có chữ dính liền.** Mẫu trang đích cũ dùng ranh giới từ (`\bDownload citations?\b`), nên bỏ sót trang đích của nền tảng Atypon. Khi OpenAlex dựng lại văn bản từ chỉ mục ngược, các nút bấm trên trang dính liền nhau, ví dụ "...ToolsAdd to favoritesDownload CitationsTrack CitationsPermissions ShareFacebook...". Có 57 bài như vậy, trong đó 43 bài thuộc tập mở rộng (25 bài *Annals of Internal Medicine*, 15 bài *Psychiatric News*, 2 bài *Journal of Urology*, 1 bài *Journal of the American Chemical Society*). Đây là trang web gồm tên tác giả, danh sách tài liệu tham khảo và các nút bấm, không phải tóm tắt, và lặp lại theo từng tạp chí.
2. **Khối trích dẫn "Citation Information:".** Mẫu cũ chỉ bỏ khối "Citation Format:" của AACR, bỏ sót dạng "Citation Information: Cancer Res 2010;70(24 Suppl):Abstract nr ..." ở cuối 8 tóm tắt (5 bài *Cancer Research*, 3 bài *Molecular Cancer Therapeutics*), chứa tên tạp chí viết tắt.
3. **Câu khuôn mẫu gắn với một tạp chí.** Một số câu không phải nội dung khoa học lặp lại trong gần như mọi bài của một tạp chí: "Meeting abstract presented at VSS 2016" (*Journal of Vision*), lời cảm ơn tài trợ trong ngoặc vuông "[Work supported by ONR.]" (*The Journal of the Acoustical Society of America*), "No significant financial relationships to disclose." (*Journal of Clinical Oncology*), "The authors have not supplied their declaration of competing interest." (*European Psychiatry*), khối đầu bài gồm tác giả, nơi làm việc, "These authors have contributed equally to this work", "Correspondence to: ..." và dòng ngày nhận, ngày đăng (*Oncotarget*).

Bộ lọc được sửa như sau:

- Mẫu trang đích bỏ ranh giới từ và cho phép khoảng trắng tuỳ ý giữa các chữ (`Download\s*Citations`); thêm các nút "Track Citations", "Add to favorites", "Search for more papers by this author", "More articles by this author", "Back to table of contents", "Other access options". Các mẫu nút bấm phân biệt chữ hoa, chữ thường, để không bắt nhầm câu thường như "we download citations from Scopus".
- Bỏ khối "Citation Information:" đến hết văn bản, như khối "Citation Format:". Thêm mẫu trích dẫn viết tắt có số tập dính vào chữ ("Ann Intern Med72:419-422, 1970"); mẫu này bắt buộc đủ số tập, dải trang và năm, vì dạng ngắn hơn khớp nhầm nội dung như "LC50: 11 715 mg" hay "FiO2: 0.145". Trên dữ liệu, trường hợp duy nhất của dạng này nằm trong một trang đích Atypon đã bị loại cả văn bản, nên mẫu không làm đổi tóm tắt nào.
- Bỏ các câu và khối khuôn mẫu nêu trên bằng mẫu riêng cho từng loại; phần còn lại của tóm tắt được giữ nguyên.
- Thêm một bước rà soát tự động: tìm các cụm 6 từ liên tiếp xuất hiện ở từ 6 bài trở lên của một tập mà ít nhất 90% số bài đó thuộc cùng một tạp chí, trên cả hai tập. Một câu khuôn mẫu dài sinh ra nhiều cụm chồng nhau, nên các cụm đứng liền nhau trong cùng một bài được gộp thành một nhóm. Chạy bước này sau ba sửa đổi trên tìm thấy 4 nhóm ở tập chính và 5 nhóm ở tập mở rộng: ba nhóm là các đoạn của cùng một bảng khai báo quyền lợi ở cuối tóm tắt *Journal of Clinical Oncology* ("Author Disclosure Employment or Leadership Consultant or Advisory Role Stock Ownership...", 7–8 bài mỗi nhóm), một nhóm là câu "The authors have declared no conflicts of interest" (6 bài *Rheumatology*, chỉ ở tập mở rộng), và một nhóm là công thức hoá học (xem dưới). Hai loại khuôn mẫu đầu được thêm mẫu bỏ. Khi đọc các bài *Rheumatology* này, còn thấy câu "Supplementary figures are available at Rheumatology Online", cùng dạng với "Supplementary data are available at Bioinformatics online" (4 bài) và "... at IJE online" (1 bài). Các câu này chứa tên tạp chí một từ hoặc tên viết tắt, mà bước xoá tên tạp chí cố ý không xoá tên một từ, nên cũng được thêm mẫu bỏ. Chạy lại bước rà sau khi sửa, chỉ còn một nhóm ở mỗi tập: công thức hoá học viết bằng LaTeX (YBa2Cu3O7-δ, CuCl3) trong 8 bài *Physical Review B* về chất siêu dẫn và vật liệu từ. Phần hoá học là nội dung chủ đề, nhưng phần lệnh LaTeX (`\mathrm`, `\ensuremath`, `\ifmmode`...) thì không: các lệnh này có ở khoảng một nửa số bài của các tạp chí APS trong tập chính (`ensuremath` ở 329 tài liệu của kho chính, đều là bài APS) và dưới ngưỡng 10% số tài liệu, nên sẽ vào từ vựng và trở thành dấu hiệu nhận ra nhà xuất bản. Dấu hiệu này chung cho bảy tạp chí APS chứ không riêng một tạp chí, và không có ở tiêu đề truy vấn, nên chỉ tác động gián tiếp qua LSA. Cách xử lý (bỏ lệnh, giữ phần nội dung) được chốt ở bước tiền xử lý, trước mọi điểm truy hồi; việc này không làm đổi hai tập hay hai danh sách truy vấn.

Bước rà này chạy ngay sau khi tạo tập và đọc lại hai file truy vấn đã ghi; danh sách truy vấn chỉ được commit khi bước rà đạt. Ngưỡng 6 bài và 90% vẫn bỏ sót một số khuôn mẫu ngắn hoặc ít bài, ghi nhận là hạn chế: câu "All articles of this category" của Thieme (*Synlett* 10 bài), "This abstract was not presented at the meeting" (*Cancer Research* 4 bài), tiêu đề mục riêng của *Human Reproduction* (5 bài), "Disclosure of Interest None Declared" (*Gut* 4 bài) và khoảng 20 bài còn địa chỉ email liên hệ. Các mẫu này sẽ được xem xét ở bước tiền xử lý.
- Kiểm tra quy tắc 1 của mục 3.6 được làm chặt hơn: chương trình tạo tập kiểm tra theo từng DOI rằng mọi bài sau phễu chưa có tóm tắt từ 20 từ đều đã được hỏi Crossref, và từ chối ghi danh sách truy vấn nếu còn bài chưa hỏi. 58 bài mất tóm tắt ở lần này đã được hỏi thêm Crossref; không bài nào có tóm tắt ở Crossref.

Bảng 3.6 cho số bài bị ảnh hưởng ở hai lần rà soát. Cột "trong tập mở rộng" đếm theo tập mở rộng của lần tạo tập ngay trước đó.

**Bảng 3.6.** Số bài bị ảnh hưởng bởi các quy tắc thêm khi rà soát

| Lần | Quy tắc | Số bài mất tóm tắt từ 20 từ | Trong đó thuộc tập mở rộng |
|---|---|---:|---:|
| 2 | Trang tìm kiếm ADS | 15 | 15 |
| 2 | Trang đăng nhập Wolters Kluwer | 16 | 1 |
| 2 | Danh sách ban biên tập IEEE | 5 | 3 |
| 2 | Lời giới thiệu HAL | 5 | 0 |
| 2 | Dòng bản quyền tiếng Pháp, tiếng Đan Mạch | 8 | 0 |
| 2 | Văn bản lặp ở từ 3 DOI (sau các mẫu trên) | 11 | 0 |
| 2 | **Tổng lần 2** | **60** | **19** |
| 3 | Trang đích Atypon có chữ dính liền | 57 | 43 |
| 3 | Thư liên hệ "Correspondence: ..., email: ..." (phần còn lại dưới 20 từ) | 1 | 1 |
| 3 | **Tổng lần 3** | **58** | **44** |

**Bảng 3.6 (tiếp).** Số bài được bỏ một phần văn bản (bài vẫn giữ tóm tắt)

| Lần | Quy tắc | Số bài | Tạp chí chính |
|---|---|---:|---|
| 2 | Tên tạp chí viết tắt liền chữ | 15 bài, 18 đoạn (14 bài còn tóm tắt từ 20 từ) | 11 tạp chí, nhiều nhất *Astronomy & Astrophysics* (3), *The Journal of the Acoustical Society of America* (2), *The Astronomical Journal* (2) |
| 3 | Khối "Citation Information:" | 8 | *Cancer Research*, *Molecular Cancer Therapeutics* |
| 3 | Khối đầu bài (tác giả, thư liên hệ, ngày đăng) | 38 | *Oncotarget* |
| 3 | Lời cảm ơn tài trợ trong ngoặc vuông | 43 | *The Journal of the Acoustical Society of America* |
| 3 | "No significant financial relationships to disclose." | 25 | *Journal of Clinical Oncology* |
| 3 | Bảng khai báo quyền lợi "Author Disclosure..." | 10 | *Journal of Clinical Oncology* |
| 3 | "Meeting abstract presented at VSS ..." | 14 | *Journal of Vision* |
| 3 | "The authors have not supplied their declaration of competing interest." | 14 | *European Psychiatry* |
| 3 | "The authors have declared no conflicts of interest." | 10 | *Rheumatology* (6), *Annals of Oncology* (2), *Diseases of the Esophagus* (2) |
| 3 | "Supplementary data are available at ... online" | 6 | *Bioinformatics* (4), *Rheumatology*, *International Journal of Epidemiology* |

Ở lần thứ ba, tổng cộng 160 bài (đếm mỗi bài một lần) có văn bản bị bỏ ít nhất một câu khuôn mẫu; 159 bài trong số đó vẫn còn tóm tắt từ 20 từ. Số liệu của quy tắc tên viết tắt liền chữ được đếm bằng mã hiện tại trên mọi văn bản đã tải (cả bản OpenAlex và bản Crossref): 18 đoạn ở 15 bài, trong đó 14 bài vẫn còn tóm tắt từ 20 từ.

Kết quả lần thứ ba: tập chính từ 6.499 bài còn 6.496 bài, vẫn 71 tạp chí (*Journal of Urology* giảm 2 bài, *Journal of the American Chemical Society* giảm 1 bài); ở ngưỡng 80 tập chính còn 3.598 bài, 25 tạp chí, nên ngưỡng vẫn phải hạ xuống 50. Tập mở rộng từ 13.728 bài, 321 tạp chí còn 13.677 bài, 320 tạp chí: *Psychiatric News* bị loại (còn 7 bài có tóm tắt, dưới ngưỡng 20), *Annals of Internal Medicine* từ 48 còn 23 bài, *Oncotarget* từ 41 còn 40 bài, cùng hai tạp chí của tập chính nêu trên. Sau khi sửa, không còn văn bản nào chứa các cụm "Download Citations", "favoritesDownload", "Track Citations", "Citation Information:" hay các câu khuôn mẫu trên trong toàn bộ tóm tắt sạch. Văn bản của 100 bài trong mẫu xem tay không đổi.

Vì các lỗi được phát hiện trước mọi điểm truy hồi, danh sách truy vấn được tạo lại bằng đúng chương trình, năm quy tắc và seed cũ; không có quy tắc tạo tập hay tham số nào thay đổi. Bảng 3.7 liệt kê các phiên bản; chỉ phiên bản cuối được dùng, hai phiên bản trước không được dùng để tính điểm nào.

**Bảng 3.7.** Các phiên bản danh sách truy vấn (16 ký tự đầu của mã SHA-256)

| Phiên bản | Ngày | Lý do tạo lại | `truy_van_chinh_v2.csv` | `truy_van_mo_rong_v2.csv` |
|---|---|---|---|---|
| 1 | 16/12/2026 | Tạo lần đầu | `030c4cbce84fcfa7` | `d8d4b8e9c037590c` |
| 2 | 17/12/2026 | Rà soát lần 2 (trang tìm kiếm ADS, văn bản lặp, tên viết tắt liền chữ) | `62fb189f02f33f32` | `1f24eb09d7e78730` |
| 3 | 17/12/2026 | Rà soát lần 3 (trang đích chữ dính liền, "Citation Information:", câu khuôn mẫu) | `2ff40cb65f8dd4a0` | `6c04d4470bc5847c` |

Mã đầy đủ của phiên bản 3 nằm ở mục Tách truy vấn.

## Thiên lệch chọn mẫu

Bài có tóm tắt không phải là mẫu ngẫu nhiên của GIANT. Tính trên 101.674 bài sau khi bỏ nguồn đa ngành, tỉ lệ có tóm tắt từ 20 từ là 51,4% (52.292 bài), nhưng thay đổi mạnh theo thời gian (Bảng 3.4).

**Bảng 3.4.** Tỉ lệ có tóm tắt theo thập kỷ (các thập kỷ có từ 500 bài)

| Thập kỷ | Tỉ lệ có tóm tắt |
|---|---:|
| 1920–1929 | 11,5% |
| 1930–1939 | 18,4% |
| 1940–1949 | 18,8% |
| 1950–1959 | 24,5% |
| 1960–1969 | 32,0% |
| 1970–1979 | 37,6% |
| 1980–1989 | 40,2% |
| 1990–1999 | 44,7% |
| 2000–2009 | 53,5% |
| 2010–2019 | 64,0% |

Theo tạp chí, khác biệt còn lớn hơn và gắn với nhà xuất bản. Trong 65 tạp chí có từ 80 bài ở tập chính cũ (chỉ có tiêu đề), tỉ lệ trung vị là 73,3%, nhưng 8 tạp chí không có tóm tắt nào, đều do Elsevier xuất bản (ví dụ *Chest*, *Journal of Chromatography A*, *Tetrahedron Letters*). *Journal of the American Chemical Society* chỉ có 26,2% (68/260 bài), trong khi *Physical Review B* có 97,0% (288/297 bài). Chỉ 25 trong 65 tạp chí này còn đủ 80 bài có tóm tắt. Vì vậy, kết luận của đề tài trên dữ liệu có tóm tắt chỉ áp dụng cho các tạp chí còn lại, với tỉ trọng bài gần đây và bài của các nhà xuất bản chia sẻ tóm tắt cao hơn dữ liệu gốc. Bảng tỉ lệ đầy đủ theo tạp chí và theo năm được lưu cùng mã nguồn.
