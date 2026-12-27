# Demo tìm kiếm, phần 2: thời gian mở, giải thích kết quả, truy vấn trình diễn, chạy không mạng

Chương này ứng với checklist ngày 19 và nối tiếp `report/19_demo_phan1.md`. Tham số của bốn phương pháp vẫn là cấu hình đã khoá trong `configs/khoa.json`. Danh sách DOI của tập kiểm thử chỉ dùng để loại các bài đó khỏi kho; không bước nào chấm trên tập kiểm thử hay xem nhãn của nó.

Mã: `src/nap_san.py` (đọc mảng, nạp một lần), `src/demo.py` (định dạng dữ liệu mới, chuyển đổi, từ trùng, ba truy vấn), `app/app.py` (giao diện), `.streamlit/config.toml`; kiểm tra `tests/test_demo.py`. Script đo và kiểm trong `results/demo/`: `_do_mo_demo.sh`, `_do_trang.mjs` (thời gian mở), `_chon_truy_van.py` (chọn truy vấn), `_kiem_tat_mang.sh` (không mạng). Số liệu: `do_demo_ngay19.json` (gộp `mo_demo.jsonl`, `mo_demo_trinh_duyet.jsonl`; số của ngày 18 vẫn ở `do_demo.json`), `chuyen_doi.json`, `chon_truy_van.json`, `tat_mang.json`. Hướng dẫn chạy demo ở `README.md`.

## 1. Thời gian mở demo

### 1.1. Lần mở gần nguội

Một lần đo với bản ngày 18, trước mọi lần đọc dữ liệu khác trong ngày: máy khởi động ngày 23/12, dữ liệu demo đọc lần cuối ngày 19/12, Docker Desktop vừa bật khoảng 4 phút. Tổng thời gian là **15,4 s**: server trả lời sau 3,7 s, trang có dữ liệu sau 11,7 s nữa, trong đó nạp dữ liệu 5,6 s. Gọi là "gần nguội" vì điều kiện này không bảo đảm mọi bộ đệm của Windows và của máy ảo Docker đều trống. Phép đo chỉ có một lần và chỉ có với bản cũ. Bản mới chưa có số đo gần nguội, vì muốn lặp lại điều kiện này phải khởi động lại Docker hoặc máy.

### 1.2. Nguyên nhân chậm và các thay đổi

Ở bản ngày 18, ba việc nối đuôi nhau: khởi động server, import thư viện, đọc 282 MiB dữ liệu. Hai việc sau chỉ bắt đầu khi có người mở trang. Import chủ yếu là NLTK, kéo theo scikit-learn, pandas và `scipy.stats` (khoảng 2,6 s cho `src.demo`). Không bỏ được phần này, vì `src/preprocess.py` đã khoá và lấy danh sách stop word từ scikit-learn.

Bốn thay đổi, không thay đổi nào đổi kết quả tìm:

1. **Nạp sẵn khi server khởi động.** `app/app.py` khai báo `app = st.App(__file__, lifespan=...)`, cơ chế khởi động chính thức của Streamlit 1.68. Lệnh `streamlit run app/app.py` tự nhận ra đối tượng này, nên `compose.yaml` không đổi và lệnh mở vẫn là `docker compose --profile demo up demo`. Hàm `lifespan` khởi chạy việc nạp trong một luồng nền rồi cho server nhận kết nối ngay. Lớp `NapMotLan` bảo đảm dữ liệu chỉ nạp một lần: trang mở trước khi nạp xong thì hiện vòng chờ và đợi đúng lần nạp đang chạy. Nếu lần nạp bị lỗi (ví dụ thiếu dữ liệu), lần tải lại trang sau sẽ nạp lại.
2. **Đọc file song song với import.** Đọc file nhả khoá GIL của Python, nên chạy được cùng lúc với phần import. Các file được đọc bằng 4 luồng.
3. **Không đọc phần không dùng.** Mỗi mảng được lưu thành một file `.npy` riêng thay cho một file `.npz`. Với truy vấn $q$, LSA chỉ cần $U_k^Tq=\sum_{i\in q}q_i u_i$, tức vài hàng của $U_k$ ứng với các từ trong $q$. Vì vậy $U_k$ (20.623 × 800, 132 MB) và bản cắt ở *k* = 100 được ánh xạ bộ nhớ: hệ điều hành chỉ đọc các trang chứa hàng cần dùng, vào lúc tìm. Lượng phải đọc khi mở giảm từ 282 MiB xuống 156 MiB, chưa kể 5,5 MiB thông tin bài báo.
4. **Tắt theo dõi file mã** (`fileWatcherType = "none"`). Streamlit mặc định quét mọi module đã import để tự chạy lại khi mã đổi. Demo không cần việc này.

Dữ liệu dạng mới được chuyển từ dữ liệu ngày 18 bằng `python -m src.demo --chuyen-doi`, không tính lại SVD. Các mảng mới trùng mảng cũ từng bit. Demo vẫn dùng float64; không cần tới float32.

### 1.3. Kết quả

**Chỉ số chính là tổng thời gian** từ lúc gõ lệnh `docker compose --profile demo up -d demo` tới lúc trang có dữ liệu và nút Tìm bấm được. Nếu chỉ đo phần mở trang thì việc nạp sẵn có thể trông nhanh hơn thực tế, vì một phần thời gian chờ được dời sang lúc server khởi động. Trang được mở tự động bằng trình duyệt headless ngay khi server trả lời; thời gian trang đọc từ `performance.now()` trong trình duyệt. Bản cũ (commit 28aa428) và bản mới được đo xen kẽ trên cùng máy, bộ đệm ấm, không có container nào khác. Bảng ghi trung vị (nhỏ nhất–lớn nhất) của 5 lần, đơn vị giây.

Ngoài bảng còn 5 lần chạy thử bản mới: 8,6 và 7,7 s trước đợt 1; 7,5; 7,7 và 8,3 s giữa hai đợt. Chúng không được đưa vào bảng vì chạy trong lúc đang sửa mã, chỉ để xem một thay đổi có tác dụng không, và không xen kẽ với bản cũ nên không có số để so sánh. Cả 5 lần đều dưới 10 s, nên việc bỏ chúng không làm kết quả đẹp hơn. Các số này chỉ ghi trong nhật ký làm việc, không nằm trong file số liệu nào.

Mọi số đo ở mục này và phép thử không mạng ở mục 4 làm trước lần sửa cuối của mã (phần báo lỗi, cách hiện tiêu đề và DOI, ẩn nút Deploy). Sau lần sửa đó, thời gian mở chưa đo lại; một lần mở kiểm tra cho thời gian nạp 3,1 s, nằm trong khoảng của các lần đo trước.

| Đợt, bản | Tới khi server trả lời | Mở trang tới khi dùng được | **Tổng** | Từ Enter tới kết quả đầu tiên |
|---|---|---|---|---|
| Đợt 1, cũ | 3,6 (3,5–4,8) | 7,2 (7,0–9,7) | **10,9 (10,5–14,5)** | 0,69 |
| Đợt 1, mới (chưa có thay đổi 4) | 3,9 (3,1–4,2) | 5,0 (4,9–5,2) | **9,1 (8,0–9,3)** | 0,60 |
| Đợt 2, cũ | 3,6 (3,2–4,0) | 7,5 (6,8–9,7) | **11,2 (9,9–13,1)** | 0,56 |
| Đợt 2, mới (bản cuối) | 3,9 (3,6–4,1) | 4,7 (4,2–5,2) | **8,7 (8,1–8,9)** | 0,77 |

**Mục tiêu dưới 10 giây đạt khi bộ đệm ấm**: cả 5 lần đo bản cuối đều dưới 9 s, và bản mới nhanh hơn bản cũ ở cả 10 cặp đo. Các điểm cần đọc kèm:

- Mức giảm không phải do dời thời gian chờ sang chỗ khác. Ở đợt 2, phần mở trang giảm 2,8 s, phần chờ server tăng 0,3 s, và tổng giảm 2,5 s (trung vị).
- Ở đợt 2, lần tìm đầu tiên của bản mới chậm hơn bản cũ khoảng 0,2 s (0,77 so với 0,56 s). Một cách giải thích là một phần $U_k$ được đọc lúc này, nhưng ở đợt 1 bản mới lại nhanh hơn (0,60 so với 0,69 s), nên chênh lệch cỡ này chưa tách được khỏi dao động giữa các lần đo. Cộng cả phần này, từ lúc gõ lệnh tới kết quả đầu tiên (không tính thời gian gõ câu) là 9,4 s (9,3–9,5) so với 11,9 s (10,5–13,6) của bản cũ ở đợt 2.
- Đóng góp riêng của thay đổi 4 chưa tách được: hai đợt đo ở hai thời điểm, và bản mới chỉ nhanh hơn 0,4 s giữa hai đợt.
- Biên so với 10 s chỉ hơn 1 s. Lần mở đầu tiên sau khi bật máy có thể vượt 10 s: bản cũ chậm thêm khoảng 4 s ở điều kiện gần nguội, còn bản mới chưa đo ở điều kiện đó. Con số 4 s này chỉ dựa trên một lần đo (15,4 s so với trung vị 10,9 và 11,2 s khi ấm), và ngày 18 cũng có một lần ấm mất 15,4 s, nên không thể quy hết cho bộ đệm.

Số của bản cũ ngày 19 thấp hơn ngày 18 (11,7–15,4 s) vì trạng thái máy khác nhau, nên chỉ so các số trong cùng một đợt.

## 2. Giải thích kết quả trên giao diện

**Từ của truy vấn.** Trên phần kết quả, demo hiện các từ còn lại sau tiền xử lý và thuộc từ vựng của kho, ở dạng gốc (sau stemming). Từ không có trong từ vựng được liệt kê riêng và ghi là bị bỏ qua. Ví dụ "whale song chess" cho *whale, song*; *chess* không có trong từ vựng. Giao diện nói rõ dạng gốc có thể không phải một từ tiếng Anh đầy đủ (*entanglement* thành *entangl*).

**Từ trùng.** Với bài $j$ và truy vấn $q$, demo hiện các từ $i\in q$ có $X_{ij}>0$, trong đó $X$ là ma trận tần số mà cả BM25 và tf×idf dùng để tính trọng số. Trọng số BM25 dương đúng ở các vị trí $X_{ij}>0$, nên một bài không có từ trùng khi và chỉ khi điểm BM25 của nó bằng 0. Tính chất này được kiểm trên mọi bài của kho thử trong `tests/test_demo.py`. Bài không có từ trùng được ghi "Không có từ trùng, bài được tìm qua chủ đề ẩn"; trường hợp này gặp ở các cột LSA, BM25 + LSA và BM25 + CA. Ví dụ "whale song": 5 trong 10 bài của LSA không chứa từ nào của truy vấn.

**DOI và tiêu đề.** Dữ liệu gốc ghi dấu `>` thành `&rt;` và để lẫn thẻ HTML, JATS, MathML trong tiêu đề. Nếu hiện nguyên văn thì 108 bài có DOI kiểu cũ của Wiley (dạng `...80:6<711::aid-...>3.0.co;2-6`) nhận đường dẫn hỏng, và 85 tiêu đề hiện cả thẻ (`CO<sub&rt;2</sub&rt;`). Hai hàm `url_doi` và `tieu_de_hien` sửa việc này **chỉ ở lúc hiển thị**: giải mã `&lt;`, `&gt;`, `&rt;`, `&amp;`, mã hoá DOI theo quy tắc URL, và bỏ thẻ khỏi tiêu đề. Chỉ chuỗi có dạng thẻ thật (tên thẻ viết liền sau `<`, phần còn lại nếu có phải là thuộc tính) mới bị bỏ, nên "z < 0.1" hay "<Special Issue>" vẫn còn. Dữ liệu đã lưu, từ vựng và điểm không đổi; tiêu đề vẫn được thoát ký tự Markdown và trang không cho phép HTML. Nội dung của thẻ được giữ nhưng định dạng thì mất: `CO<sub>2</sub>` hiện thành "CO2". Riêng số mũ được đánh dấu bằng `^` (`10<sup>12</sup>` hiện thành "10^12") để không đọc nhầm thành 1012. Vài tiêu đề có thẻ đã hỏng sẵn trong dữ liệu gốc (ví dụ "W/emph>") vẫn hiện nguyên như vậy.

## 3. Ba truy vấn trình diễn

**Đây là ví dụ minh hoạ được chọn có chủ ý, sau khi xem kết quả, không phải bằng chứng thống kê.** Kết luận về phương pháp dựa trên 1.000 truy vấn và kiểm định ở các chương trước. Để thấy mỗi tình huống phổ biến tới đâu: trên 1.000 truy vấn phát triển của tập mở rộng (nDCG@10, nhãn tạp chí), LSA hơn BM25 ở 260 câu, BM25 hơn LSA ở 327 câu, bằng nhau ở 413 câu.

### 3.1. Quy trình chọn

Các ứng viên đến từ hai nguồn, đều nằm ngoài tập kiểm thử:

- **Sáu câu chấm tay**, căn cứ là nhãn 0/1/2 của lần chấm 1 (`report/17_cham_tay_n4_huong1_2.md`, mục 1.4). Nhãn này là nhãn đề xuất đã được duyệt, và ranh giới giữa nhãn 0 và 1 không ổn định khi chấm lại, nên các chênh lệch nhỏ không có ý nghĩa.
- **Mười hai câu tự viết**, mỗi câu kèm một biểu thức nhận chủ đề và tình huống dự kiến, viết trước khi chạy. Một bài tính là đúng chủ đề khi tiêu đề hoặc tóm tắt khớp biểu thức. Quy tắc này kiểm lại được, nhưng thiên về bài có đúng từ, nên tiêu đề các bài bị loại đã được đọc lại với câu được chọn.

### 3.2. Ba câu được chọn

| Tình huống | Truy vấn | Căn cứ | BM25 | LSA | BM25 + LSA | BM25 + CA |
|---|---|---|---|---|---|---|
| LSA giúp ích | heart attack treatment | Bài liên quan trong top 10 (nDCG@10), nhãn chấm tay | 3 (0,340) | **7 (0,686)** | 7 (0,633) | 7, một bài chưa có nhãn |
| BM25 tốt hơn | superconductivity in copper oxides | Như trên | **6 (0,773)** | 5 (0,586) | 4 (0,472) | 6, một bài chưa có nhãn |
| LSA sai | malaria vaccine | Bài về sốt rét trong top 10, biểu thức `malaria` hoặc `plasmodium` | 7 | **1** | 2 | 10 |

Để giải thích, bảng dưới ghi độ dài hàng $\|u_i\|$ của mỗi từ trong $U_k$. Vector đơn vị của từ $i$ sau khi chiếu lên không gian LSA có độ dài đúng bằng $\|u_i\|\le1$: càng nhỏ thì từ càng bị mất khi giảm chiều.

| Truy vấn | Từ | df | idf | $\|u_i\|$, *k* = 800 (LSA) | $\|u_i\|$, *k* = 100 (BM25 + LSA) |
|---|---|---:|---:|---:|---:|
| heart attack treatment | heart | 211 | 4,01 | 0,600 | 0,273 |
| | attack | 67 | 5,16 | 0,329 | 0,053 |
| | treatment | 1.180 | 2,29 | 0,776 | 0,348 |
| superconductivity in copper oxides | superconduct | 70 | 5,12 | 0,704 | 0,205 |
| | copper | 108 | 4,68 | 0,746 | 0,131 |
| | oxid | 608 | 2,96 | 0,907 | 0,690 |
| malaria vaccine | malaria | 12 | 6,88 | 0,144 | 0,023 |
| | vaccin | 48 | 5,49 | 0,475 | 0,131 |

- **heart attack treatment.** BM25 cho *attack* trọng số cao nhất vì từ này ít gặp nhất, nên kéo lên cả bài về đột quỵ, đau đầu và bại liệt. Trong không gian LSA, *attack* chỉ giữ một phần ba độ dài, nên truy vấn nghiêng về *heart* và kết quả là các bài về bệnh tim. Hai điểm cần nói rõ: mọi bài của LSA vẫn chứa ít nhất một từ của truy vấn, nên đây không phải ví dụ tìm được bài không trùng từ nào; và cả 7 bài đều chỉ liên quan một phần (nhãn 1), còn bài duy nhất rất liên quan nằm ở hạng 3 của BM25.
- **superconductivity in copper oxides.** Truy vấn gồm thuật ngữ chính xác. BM25 đưa cả ba bài rất liên quan (nhãn 2) trong top 10 của nó vào bảy hạng đầu; LSA chỉ có một bài nhãn 2 và kéo thêm bài chỉ nói về đồng (xúc tác hữu cơ, ngành công nghiệp đồng). Khoảng cách về số bài liên quan chỉ là một bài; khác biệt chủ yếu ở mức liên quan và thứ hạng.
- **malaria vaccine.** Chỉ 12 trong 11.677 bài chứa *malaria*, nên *k* = 800 chiều dành rất ít chỗ cho từ này (0,144), trong khi *vaccin* giữ 0,475. Dù idf của *malaria* cao hơn, truy vấn sau khi chiếu gần như chỉ còn *vaccin*. Chín bài còn lại của LSA đều nói về vắc-xin nhưng không nói về sốt rét (BCG, HPV, uốn ván, cúm...). BM25 + LSA dùng *k* = 100 nên cũng chỉ có 2 bài về sốt rét. **Tiêu chí ở đây chỉ xét vế sốt rét, nên không được đọc là chất lượng tìm chung.** Đếm lại sau khi đã chọn câu (mục E của `chon_truy_van.json`): cả kho chỉ có 2 bài nói về cả sốt rét lẫn vắc-xin. BM25 và BM25 + LSA đặt hai bài này ở hạng 1 và 2, BM25 + CA ở hạng 1 và 3, còn LSA chỉ tìm được một bài, ở hạng 3. Tám bài còn lại của BM25 + CA nói về sốt rét nhưng không nói về vắc-xin. Vì vậy ví dụ này cho thấy LSA làm mất từ hiếm, chứ không cho thấy BM25 + LSA kém hay BM25 + CA tốt hơn.

### 3.3. Các câu đã thử nhưng bỏ

| Câu | Bài đúng chủ đề trong top 10: BM25 / LSA / BM25 + LSA / BM25 + CA | Lý do bỏ |
|---|---|---|
| high blood pressure drugs (chấm tay) | 5 / 5 / 7 / 6 | BM25 và LSA bằng nhau; phù hợp để minh hoạ kết hợp, không phải tình huống cần chọn |
| light-emitting plastic films (chấm tay) | 7 / 7 / 7 / 6 | Không khác biệt |
| catalytic asymmetric hydrogenation (chấm tay) | 7 / 9 / 7 / 7 | LSA hơn, nhưng chênh ít hơn câu được chọn |
| slavery in colonial America (chấm tay) | 2 / 3 / 3 / 3 | Kho có quá ít bài liên quan |
| coffee consumption | 3 / 0 / 3 / 3 | LSA cũng sai, nhưng cả ba phương pháp kia chỉ được 3 |
| kidney failure | 10 / 5 / 10 / 10 | Dự kiến LSA giúp ích, thực tế LSA kém hơn |
| cancer drugs | 10 / 8 / 10 / 10 | Dự kiến LSA giúp ích, thực tế không |
| mercury poisoning | 6 / 10 / 10 / 7 | Dự kiến LSA sai, thực tế LSA tốt hơn BM25 |
| volcano eruption | 10 / 10 / 10 / 10 | Không khác biệt |
| wine tasting | 8 / 8 / 8 / 10 | Không khác biệt |
| honey bee navigation | 3 / 1 / 2 / 2 | Cả bốn đều kém; biểu thức quá rộng |
| whale song | 2 / 2 / 2 / 2 | Kho chỉ có 3 bài đúng chủ đề |
| computer virus | 0 / 0 / 0 / 0 | Kho không có bài phù hợp; 12 bài khớp biểu thức đều do từ *worm* (giun), tức biểu thức viết sai |
| chess players, polar bear habitat | 0 / 0 / 0 / 0 | Kho không có bài đúng chủ đề |

Với câu chấm tay, CA2 không có trong lần chấm nên số của BM25 + CA là cận dưới: bài chưa có nhãn không được tính (từ 1 đến 7 bài mỗi câu).

Trong 12 câu tự viết, 9 câu có bài phù hợp trong kho và có biểu thức nhận đúng chủ đề (trừ *chess players*, *polar bear habitat*, *computer virus*). So số bài đúng chủ đề của LSA với BM25, dự kiến viết trước khi chạy **sai ở 6 trong 9 câu**: *kidney failure* và *cancer drugs* (dự kiến LSA giúp ích, thực tế LSA kém hơn), *mercury poisoning* (dự kiến LSA sai, thực tế LSA tốt hơn), *volcano eruption*, *wine tasting* và *whale song* (dự kiến LSA sai, thực tế hai phương pháp bằng nhau). Dự kiến chỉ đúng ở *malaria vaccine*, *coffee consumption* và *honey bee navigation*, mà câu cuối có biểu thức quá rộng nên là căn cứ yếu. Như vậy khó đoán trước LSA giúp hay hại chỉ từ câu truy vấn, và câu "LSA sai" được chọn không đại diện cho mọi câu có từ hiếm.

Ba câu có nút bấm sẵn dưới ô tìm; bấm vào là tìm ngay, kèm lời giải thích ngắn.

## 4. Chạy khi không có mạng

Phép thử không ngắt mạng của máy mà chặn đường ra Internet của từng phần (`_kiem_tat_mang.sh`, kết quả `tat_mang.json`):

- **Phía server.** Service `demo` chạy với cùng image, cùng lệnh và cùng thư mục gắn, nhưng nằm trong một mạng Docker nội bộ (`internal: true`). Trong container này, phân giải tên miền và kết nối ra ngoài đều thất bại; cùng phép thử ở container bình thường thì thành công. Server vẫn lên. Chạy ứng dụng ngay trong container bằng công cụ kiểm thử của Streamlit, cả ba truy vấn cho đủ 4 cột, 40 kết quả, không lỗi và không có kết nối nào ra ngoài container. Log không có lỗi hay lần tải nào, nên NLTK và Streamlit không cần tải thêm dữ liệu.
- **Phía trình duyệt.** Một container trung gian chỉ chuyển tiếp cổng 8501, và trình duyệt headless bị chặn mọi tên miền trừ `localhost`. Trang mở được, bấm cả ba nút đều cho đủ 40 kết quả. Trong 88 yêu cầu mạng của trang, không yêu cầu nào đi ra ngoài `localhost:8501`: phông chữ và mã JavaScript đều do server cung cấp, không lấy từ CDN.
- **Thời gian mở** trong điều kiện này, 3 lần: tổng 8,0; 8,6 và 9,3 s, tương tự khi có mạng.

**Giới hạn của phép thử.** Mạng của máy và của Docker Desktop vẫn bật, nên chưa kiểm được Docker Desktop hoạt động ra sao khi máy mất mạng hoàn toàn (ví dụ lúc khởi động Docker). Image phải có sẵn trên máy; nếu chưa có thì cần mạng để tải. Các đường dẫn DOI mở trang của nhà xuất bản nên không dùng được khi mất mạng.

## 5. Kiểm tra trùng cấu hình khoá

Mọi thay đổi ở mục 1 phải giữ nguyên thứ hạng của cấu hình khoá. Các kiểm tra:

- **Chuyển dạng dữ liệu** (`chuyen_doi.json`): 15 mảng của dạng mới trùng dữ liệu ngày 18 từng bit. Trên 1.000 truy vấn phát triển của tập mở rộng, top 10 của mô hình nạp theo cách mới lệch ở 0 truy vấn với cả T2, L1, H2 và CA2, và trung bình P@10, R@100, nDCG@10 trùng số đã commit ở chương 14–15 (4 chữ số thập phân).
- **Sáu câu chấm tay** (`do_demo_ngay19.json`): top 10 của T2, L1, H2 trùng cả thứ tự với danh sách đã dùng khi chấm (18/18).
- **Tính sẵn lại từ đầu** (`_tinh_san_lan2.log`): chạy lại hai SVD bằng mã mới và lệnh trong README mất 751 s. Kết quả trùng dữ liệu đang dùng từng bit ở cả 15 mảng, và đối chiếu 1.000 truy vấn phát triển cũng đạt.
- **Dữ liệu chưa đối chiếu không được dùng.** Bước tính sẵn và bước chuyển dạng ghi thông tin dữ liệu vào một file chờ; file này chỉ được đổi tên thành `meta.json` sau khi đối chiếu 1.000 truy vấn đạt. Nếu không đạt hoặc bị ngắt giữa chừng thì không có `meta.json`, script báo lỗi với mã thoát khác 0, và demo báo chưa có dữ liệu. Chạy lại `--chuyen-doi` với cách ghi này vẫn cho 0 truy vấn lệch và SHA-256 của mọi file không đổi.
- **File hỏng.** File JSON hỏng, file `.npy` rỗng hoặc cụt đều hiện thành một câu báo lỗi trên trang kèm lệnh tạo lại, và in một dòng `DEMO_NAP_LOI` vào log ngay khi server khởi động. Trang chờ lần nạp tối đa 120 giây rồi báo.
- `tests/test_demo.py` kiểm thêm: nhiều luồng cùng chờ chỉ gây một lần nạp; nạp lỗi rồi nạp lại; $U$ vẫn nằm trên file ánh xạ sau khi dựng LSA; `streamlit run` nhận ra ứng dụng và `lifespan` bắt đầu nạp mà không chặn server; từ trùng khớp với điểm BM25; giao diện hiện từ ngoài từ vựng, từ trùng và ba nút bấm.

Thời gian trả lời một truy vấn sau khi đã nạp là 27–65 ms (`do_demo_ngay19.json`, trung vị 5 lần, tám câu có kết quả), tương đương bản ngày 18 (21–70 ms).

## 6. Hạn chế

- Mục tiêu 10 giây chỉ được kiểm khi bộ đệm ấm, trên một máy. Trước khi trình diễn nên mở demo một lần cho bộ đệm ấm.
- Nếu Streamlit đổi giao diện của `st.App` ở phiên bản sau thì phần nạp sẵn phải sửa theo. Phiên bản hiện dùng đã cố định trong `requirements.txt`.
- Căn cứ của ba truy vấn trình diễn yếu: hai câu dựa trên nhãn của một người chấm (nhãn đề xuất đã duyệt), một câu dựa trên biểu thức chỉ nhận một vế của chủ đề. Chúng chỉ dùng để minh hoạ.
- "Từ trùng" chỉ nói bài và truy vấn chung từ nào, không giải thích phần đóng góp của không gian ẩn vào điểm LSA hay CA.
- Service `demo` vẫn nhận biến `OPENALEX_KEY` và có quyền ghi như đã nêu ở `report/19_demo_phan1.md`, mục 4, vì `compose.yaml` thuộc danh sách file khoá.
