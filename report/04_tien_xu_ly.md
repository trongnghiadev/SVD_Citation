# Tiền xử lý văn bản

## Bảy bước tiền xử lý

Văn bản của mỗi tài liệu (tiêu đề, hoặc tiêu đề kèm tóm tắt) được biến thành một danh sách từ gốc qua bảy bước ở Bảng 4.1, cài đặt trong `src/preprocess.py`. Bước 1–5 xử lý từng văn bản độc lập; bước 6–7 cần thống kê trên cả kho tài liệu. Truy vấn chỉ là tiêu đề và đi qua cùng bước 1–5, sau đó chỉ giữ những từ có trong từ vựng của kho.

**Bảng 4.1.** Các bước tiền xử lý

| Bước | Thao tác | Cài đặt |
|---|---|---|
| 1 | Bỏ thẻ HTML/XML, giải mã ký tự HTML; bỏ tiền tố cố định đầu tiêu đề và câu khuôn mẫu của một số tạp chí; bỏ email, URL, chuỗi mã có từ 2 dấu `_`; bỏ lệnh LaTeX dạng `\chữ` nhưng giữ nội dung, bỏ các ký tự `$ { } ^ _` | `lam_sach` |
| 2 | Chuyển về chữ thường, tách từ | `tach_tu` |
| 3 | Chỉ giữ chuỗi chữ cái Unicode dài từ 3 ký tự (bỏ số và từ một, hai chữ cái) | biểu thức `[^\W\d_]{3,}` |
| 4 | Bỏ 513 stop word: 298 từ tiếng Anh (318 từ của scikit-learn trừ 20 từ chuyên ngành) và 222 từ tiếng Đức (232 từ của NLTK trừ 10 từ trùng từ tiếng Anh có nghĩa); 7 từ có ở cả hai danh sách | `TU_DUNG`, `GIU_LAI`, `KHONG_BO_DUC` |
| 5 | Stemming Snowball tiếng Anh, có nhớ đệm | `goc_tu` (`functools.lru_cache`) |
| 6 | Bỏ từ chỉ có trong 1 tài liệu hoặc trong hơn 10% tài liệu của kho | `chon_tu_vung`, chỉ đếm trên kho |
| 7 | Bỏ tài liệu của kho còn dưới 2 từ khác nhau thuộc từ vựng | `TienXuLy.hoc`; truy vấn không bị bỏ |

**Bước 1.** Tên tạp chí không bao giờ là đầu vào của bước này: nó chỉ là nhãn liên quan. Thẻ được thay bằng một dấu cách để hai từ hai bên thẻ không dính vào nhau. Trong tiêu đề của GIANT, dấu `>` đóng thẻ bị ghi thành `&rt;`, một chuỗi không phải thực thể HTML hợp lệ nên bộ giải mã chuẩn bỏ qua (ví dụ `TiO<sub&rt;2</sub&rt;`); chuỗi này được sửa thành `>` trước khi bỏ thẻ. Tương tự, `&dquo;` (dấu ngoặc kép của nhà xuất bản SAGE) được đổi thành `"`. Một thẻ chỉ được nhận ra khi ngay sau `<` hoặc `</` là một chữ cái, nên các biểu thức như `p < 0,05` được giữ nguyên.

Các quy tắc còn lại của bước 1 và danh sách stop word tiếng Đức ở bước 4 được chốt ngày 17/12/2026, **trước khi tính bất kỳ điểm truy hồi nào** trên dữ liệu có tóm tắt. Chúng nhắm vào những chuỗi chỉ gặp ở một vài tạp chí hoặc nhà xuất bản: nếu để lại, chuỗi đó thành một "từ" giúp đoán đúng tạp chí mà không cần hiểu nội dung, tức làm lộ nhãn "cùng tạp chí". Thứ tự thực hiện như sau.

- **Tiền tố cố định ở đầu văn bản** bị bỏ, phần sau được giữ: "ChemInform Abstract:" (mục tóm tắt của *Chemischer Informationsdienst*), các trang bìa và trang mở đầu của Wiley ("Cover Picture:", "Inside Cover:", "Back Cover:", "Frontispiz:", "Frontispiece:", "Titelbild:", "Rücktitelbild:"), "Cutting Edge:" (*The Journal of Immunology*), "Note:", "Research Note:", và mã tóm tắt hội nghị "Abstract 3068:", "Abstract LB-111:" (*Cancer Research*, *Stroke*, *AAPG Bulletin*). Tiền tố chỉ bị bỏ khi đứng đầu văn bản, nên "note" hay "cover" ở giữa câu không bị ảnh hưởng.
- **Khuôn mẫu khác**: trích dẫn số tạp chí trong tiêu đề trang bìa ("(Angew. Chem. Int. Ed. 18/2010)", "Eur. J. Org. Chem. 15/2002"); dấu in nghiêng `[ITAL]...[/ITAL]` của *The Astronomical Journal* (bỏ dấu, giữ nội dung); "3. MITT." và "118. Mitteilung" (phần thứ N của một loạt bài, trong tiêu đề tiếng Đức của ChemInform và *Helvetica Chimica Acta*); câu khuôn mẫu của *Angewandte Chemie* bản tiếng Đức "(siehe Schema)", "(siehe Bild)", "in ihrer Zuschrift auf S. 16062 ff.".
- **Email và URL** (`http://`, `https://`, `ftp://`, `www.`, `doi.org/`) được thay bằng dấu cách, vì chúng mang tên miền của nhà xuất bản hoặc cơ quan ("com", "org", "edu").
- **Chuỗi mã có từ 2 dấu `_` trở lên** (dạng `A_B_C`, hai bên mỗi dấu `_` là chữ hoặc số liền nhau) được thay bằng dấu cách. Quy tắc này nhắm vào mã phân loại mà tạp chí *Endoscopy* đặt ở cuối tóm tắt (`Endoscopy_UCTN_Code_...`), có chứa tên tạp chí. Nó phải chạy trước bước LaTeX: bước LaTeX xoá dấu `_`, khi đó các phần của mã ghép thành một từ như `endoscopyuctncodeccl` chỉ có ở một tạp chí. Chỉ số dưới LaTeX như `\mathrm{YBa}_{2}` (có ngoặc) hay `x_1` (một dấu `_`) không bị đụng.
- **Lệnh LaTeX.** Công thức hoá học trong tóm tắt của các tạp chí APS được viết bằng lệnh LaTeX (`\mathrm`, `\ensuremath`...), có ở khoảng một nửa số bài APS của tập chính, nên tên lệnh là dấu hiệu nhận ra nhà xuất bản. Lệnh có đối số như `\mathrm{Cu}`, `\text{...}` bị bỏ, phần nội dung trong ngoặc được giữ và viết liền với ký tự hai bên như khi in ra: `\mathrm{YBa}_{2}\mathrm{Cu}_{3}\mathrm{O}_{7}` trở thành `YBa2Cu3O7`, giống công thức viết bằng chữ thường của nhà xuất bản khác. Lệnh không có đối số như `\times`, `\alpha`, `\ifmmode`, `\else`, `\fi` được thay bằng dấu cách, vì khi in ra chúng là một ký hiệu riêng; chuỗi `\ifmmode\times\else\texttimes\fi` không để lại chữ nào. Chữ cái Hy Lạp viết bằng lệnh (`\alpha`) bị bỏ, cũng như chữ `α` Unicode bị bỏ ở bước 3 vì ngắn hơn 3 ký tự. Các lệnh có đối số không phải nội dung (`\begin{equation}`, `\documentclass{article}`, `\rule{0.2em}{0ex}`, `\cite{...}`) bị bỏ cả đối số; dấu thanh bị bỏ để từ không bị tách đôi (`Schr\"{o}dinger` thành `Schrodinger`). Cuối cùng bỏ các ký tự `$ { } ^ _`.

**Bước 4.** Danh sách stop word của scikit-learn chứa một số từ có nghĩa chuyên ngành. Đề tài giữ lại đúng 20 từ: *amount, back, bill, bottom, cry, detail, empty, fill, fire, front, full, interest, mill, mine, move, side, system, thick, thin, top*. Mã thăm dò liệt kê thêm "computer", nhưng từ này không có trong danh sách của scikit-learn nên không có tác dụng; số từ thật sự được giữ lại là 20. Với danh sách này, truy vấn "Superconductivity in thin films" cho `superconduct, thin, film` thay vì chỉ `superconduct, film`.

Khoảng 2% bài của tập mở rộng viết bằng tiếng Đức (chủ yếu *Angewandte Chemie*, *DMW – Deutsche Medizinische Wochenschrift*, *RöFo*, *Chemische Berichte*, *Zeitschrift für anorganische und allgemeine Chemie*, mục ChemInform). Nếu chỉ bỏ stop word tiếng Anh, các từ chức năng tiếng Đức như "und", "mit", "für" trở thành từ có df cao nhưng chỉ có ở vài tạp chí. Đề tài thêm danh sách stop word tiếng Đức của NLTK (232 từ). Danh sách được chép vào kho mã (`src/stop_word_duc.txt`) để chạy lại không cần tải dữ liệu qua mạng. Một số từ trong danh sách này cũng là từ tiếng Anh có nghĩa. Với từng từ như vậy, đề tài đếm số bài chứa từ đó trong nhóm bài tiếng Đức và trong các bài còn lại của tập mở rộng. Mười từ gặp ở bài tiếng Anh nhiều hơn hoặc bằng ở bài tiếng Đức được **giữ lại**: *man* (102 bài tiếng Anh, ví dụ "in man"), *bis* (118, tiền tố hoá học bis-), *war* (24, các tạp chí lịch sử), *mir* (20, miR là microRNA), *bin* (8), *ins* (8), *allen* (8, tên riêng), *dir*, *mich*, *mein*. Các từ "die", "dies", "der", "den", "des", "von", "oder" vẫn bị bỏ. Ở bài tiếng Anh, "der", "den", "von" chủ yếu là một phần tên riêng ("van der Waals", "von Willebrand"), và phần còn lại của tên ("waal", "willebrand") vẫn được giữ. "die" cũng bị bỏ (206 bài tiếng Đức so với 41 bài còn lại). Ở bài tiếng Anh, "die" là động từ "chết", nên quyết định này có hệ quả: động từ ở đúng dạng "die" bị mất ở 13 bài không phải tiếng Đức của kho tập chính và 30 bài của kho tập mở rộng, và tiêu đề truy vấn "To die or not to die" trở thành rỗng (Bảng 4.6). Các dạng "died", "dying" không bị ảnh hưởng, vì bước 4 so sánh nguyên dạng trước khi stemming, nên chúng vẫn cho từ gốc `die`. Số bài dùng để chọn 10 từ được giữ lại được ghi trong `tien_xu_ly.json` (mục `chon_tu_duc_giu_lai`).

**Bước 5.** Một từ lặp lại rất nhiều lần trong kho, nên kết quả stemming của mỗi từ được nhớ lại sau lần tính đầu tiên (`lru_cache`); số lần gọi bộ stemming bằng số từ khác nhau chứ không bằng tổng số từ.

**Bước 6–7.** df của một từ là số tài liệu chứa từ đó, và **chỉ được đếm trên kho tài liệu**. Từ vựng gồm các từ có $2 \le df \le 0{,}1\,n$, với $n$ là số tài liệu của kho; biên 10% được giữ lại, giống `CountVectorizer(min_df=2, max_df=0.1)` của scikit-learn. Từ vựng được sắp theo thứ tự chữ cái để chỉ số cột của ma trận không phụ thuộc thứ tự đọc dữ liệu. Sau đó tài liệu còn dưới 2 từ khác nhau thuộc từ vựng bị bỏ khỏi kho; từ vựng và df không tính lại sau bước này, giống quy trình thăm dò. Truy vấn không tham gia tính df và **không bao giờ bị bỏ**: truy vấn không còn từ nào trong từ vựng cho vector 0 và được tính điểm 0 theo quy tắc truy vấn rỗng ở mục 3.6 của đề cương.

Trong mã, ranh giới này được bảo đảm bằng cấu trúc: lớp `TienXuLy` có hàm `hoc` chỉ nhận văn bản của kho và là nơi duy nhất tính df, còn hàm `bien_doi_truy_van` chỉ lọc truy vấn theo từ vựng đã có. Một kiểm tra tự động xác nhận df và từ vựng không đổi sau khi biến đổi truy vấn.

**Hai chế độ.** Chế độ *chỉ tiêu đề* dùng tiêu đề làm văn bản của tài liệu; chế độ *tiêu đề kèm tóm tắt* dùng cả hai và là chế độ chính của đề tài. Bước 1 chạy riêng trên tiêu đề và tóm tắt rồi mới nối danh sách từ, để một thẻ hay URL bị cắt dở ở cuối tiêu đề không "nuốt" phần đầu của tóm tắt. Chế độ chỉ tiêu đề dùng để đối chiếu với số thăm dò và cho thí nghiệm E1.

## Ví dụ xuyên suốt

Tiêu đề "Scaling of the insulator-to-superconductor transition in ultrathin amorphous Bi films" (*Physical Review Letters*) đi qua các bước như Bảng 4.2. Tiêu đề không có thẻ, khuôn mẫu, LaTeX hay URL nên bước 1 không đổi gì; "Bi" bị bỏ ở bước 3, là hạn chế đã ghi nhận ở mục 3.4 của đề cương.

**Bảng 4.2.** Ví dụ xuyên suốt qua bước 1–5

| Bước | Kết quả |
|---|---|
| Gốc | Scaling of the insulator-to-superconductor transition in ultrathin amorphous Bi films |
| 2–3 | `scaling, the, insulator, superconductor, transition, ultrathin, amorphous, films` |
| 4 | bỏ `the` |
| 5 | `scale, insul, superconductor, transit, ultrathin, amorph, film` (7 từ) |

Bảng 4.3 cho df của 7 từ gốc trong kho của tập chính chính thức (5.496 tài liệu). Cả 7 từ đều qua bước 6 ở hai chế độ. Khi thêm tóm tắt, df tăng mạnh, nhất là với từ thông dụng: "transit" có mặt ở 393 tài liệu, tức 7,2% kho, gần ngưỡng 10%. Điều này cho thấy vì sao ngưỡng 10% cần được so với 50% trên truy vấn phát triển khi đã có tóm tắt (đề cương mục 3.6).

**Bảng 4.3.** df của các từ trong ví dụ, kho tập chính (n = 5.496; ngưỡng bước 6: 2 ≤ df ≤ 549)

| Từ gốc | Chỉ tiêu đề | Tiêu đề kèm tóm tắt |
|---|---:|---:|
| ultrathin | 7 | 12 |
| superconductor | 16 | 35 |
| insul | 21 | 70 |
| amorph | 34 | 77 |
| scale | 42 | 314 |
| transit | 93 | 393 |
| film | 135 | 295 |

Trên kho của tập chính cũ chỉ có tiêu đề (6.299 tài liệu trước bước 7), cùng mã cho df của ultrathin, insul, superconductor, amorph, scale, transit, film lần lượt là 5, 17, 18, 24, 47, 84, 104. Các số này khớp cột df trong ví dụ ở mục 3.4 của đề cương; chỉ "transit" lệch 1 (84 so với 83). Lý do: ở đây df được đếm trên 6.299 tài liệu trước bước 7, còn bảng của đề cương đếm trên kho sau bước 7, đúng như cách tính trọng số ở chương sau; đếm sau bước 7 thì "transit" cũng có df 83 (mục tf×idf, Bảng 5.6).

Ví dụ tự viết cho bước 1 với LaTeX và URL: câu `Films of $\mathrm{YBa}_{2}\mathrm{Cu}_{3}\mathrm{O}_{7}$ on a 3\ifmmode\times\else\texttimes\fi{}3 grid, see https://www.example.org` sau bước 1 thành `Films of YBa2Cu3O7 on a 3 3 grid, see` (bỏ bớt dấu cách thừa), và sau bước 5 còn `film, yba, grid`. Không còn từ nào như "mathrm", "ifmmode", "texttimes", "http", "www" hay "org".

## Kiểm tra với số thăm dò

Để phát hiện lỗi lập trình, mã được chạy lại trên dữ liệu thăm dò chỉ có tiêu đề: tập chính cũ gồm 8.299 bài của 65 tạp chí có từ 80 bài (phễu mục 3.2, không lọc theo tóm tắt), tính df trên cả 8.299 bài như mã thăm dò. Thăm dò ghi nhận 8.171 bài còn lại, 5.607 từ và 60.478 phần tử khác 0. Bảng 4.4 so sánh năm biến thể để tách ảnh hưởng của từng thay đổi. Các biến thể A–C không dùng quy tắc nào chốt ngày 17/12/2026. Đây là số thăm dò, chỉ dùng để kiểm tra mã, không phải kết quả chính thức.

**Bảng 4.4.** Tập chính cũ, chế độ chỉ tiêu đề (8.299 bài)

| Biến thể | Bước 1 | Stop word | Bài còn sau bước 7 | Từ vựng | Phần tử khác 0 | Bài có danh sách từ khác A |
|---|---|---|---:|---:|---:|---:|
| A. Như thăm dò | không | 318 từ tiếng Anh | **8.171** | **5.607** | **60.478** | 0 |
| B | không | tiếng Anh, giữ 20 từ | 8.173 | 5.614 | 60.804 | 327 |
| C | chỉ thẻ, HTML | tiếng Anh, giữ 20 từ | 8.173 | 5.585 | 60.578 | 439 |
| D. Chính thức | đủ | Anh (giữ 20 từ) và Đức | 8.104 | 5.552 | 59.994 | 740 |
| E | đủ | 318 từ tiếng Anh | 8.167 | 5.575 | 60.103 | 255 |

Biến thể A cho đúng ba con số của thăm dò. `CountVectorizer(min_df=2, max_df=0.1)` của scikit-learn chạy với cùng bộ tách từ cũng cho 8.171 bài, 5.607 từ, 60.478 phần tử khác 0 và cùng từ vựng, xác nhận bước 6–7 tự viết đúng. Như vậy số đối chiếu 8.171 của thăm dò được tái lập chính xác.

Quy trình chính thức (D) cho 8.104 bài, khác 8.171 vì ba thay đổi đã chốt:

- Giữ lại 20 từ chuyên ngành thêm 2 bài (B so với A).
- Bước 1 đầy đủ bỏ thêm 4 bài (E so với A): các tiêu đề chỉ còn dưới 2 từ sau khi bỏ thẻ, tiền tố hoặc khuôn mẫu.
- Stop word tiếng Đức bỏ khoảng 65 bài tiếng Đức (D so với C): tiêu đề tiếng Đức ngắn của ChemInform và *Chemische Berichte* chỉ còn dưới 2 từ khi các từ "und", "der", "von" bị bỏ.

Phần bỏ thẻ của bước 1 đổi danh sách từ của 112 tiêu đề (C so với B); các quy tắc chốt ngày 17/12/2026 đổi thêm 315 tiêu đề (D so với C). Ở dữ liệu thăm dò, bước 1 loại các từ rác sau:

- **"ital"** (df 87), sinh ra từ thẻ `<italic&rt;`. 86 trong 87 tiêu đề này thuộc cùng một tạp chí (*The American Historical Review*, các bài điểm sách có tên sách in nghiêng), nên ở dữ liệu thăm dò, từ này gần như là tên nhãn. Đây là một rò rỉ nhãn nhỏ trong số liệu thăm dò chỉ có tiêu đề, đã được loại bỏ trong quy trình chính thức.
- Khoảng 25 từ (df 2–5) sinh ra từ thẻ MathML của Elsevier còn sót trong 4–5 tiêu đề: `mml`, `xmlns`, `altimg`, `gif`, `elsevi`, `http`, `www`, `com`, `org`...

Với kho của tập chính cũ (8.299 bài trừ 2.000 truy vấn cũ, còn 6.299 bài), biến thể B cho đúng 6.164 tài liệu × 4.679 từ của thăm dò (số đối chiếu của thăm dò cho ma trận tf×idf); quy trình chính thức cho 6.109 × 4.618.

## Số liệu trên hai tập chính thức

Bảng 4.5 cho kết quả tiền xử lý trên kho của hai tập chính thức (mục 3.6 của đề cương). Ở chế độ tiêu đề kèm tóm tắt, không tài liệu nào bị bỏ ở bước 7, vì mọi bài trong hai tập đều có tóm tắt từ 20 từ trở lên. Thêm tóm tắt làm mỗi tài liệu có trung bình khoảng 47–51 từ khác nhau thay vì 7,5–7,9, và từ vựng lớn gấp gần 3 lần.

**Bảng 4.5.** Kho tài liệu sau tiền xử lý

| Tập | Chế độ | Tài liệu trong kho | Từ khác nhau sau bước 5 | Từ vựng sau bước 6 | Bỏ ở bước 7 | Phần tử khác 0 | Từ mỗi tài liệu: trung bình / trung vị |
|---|---|---:|---:|---:|---:|---:|---|
| Chính | Tiêu đề kèm tóm tắt | 5.496 | 25.938 | 11.155 | 0 | 259.640 | 47,2 / 43 |
| Chính | Chỉ tiêu đề | 5.496 | 9.603 | 3.959 | 50 | 41.080 | 7,5 / 7 |
| Mở rộng | Tiêu đề kèm tóm tắt | 11.677 | 50.830 | 20.553 | 0 | 595.379 | 51,0 / 48 |
| Mở rộng | Chỉ tiêu đề | 11.677 | 17.425 | 7.008 | 160 | 90.483 | 7,9 / 8 |

Bảng 4.6 đếm số truy vấn (tiêu đề) có 0 từ và dưới 2 từ khác nhau: (a) sau bước 1–5, (b) sau khi chỉ giữ từ thuộc từ vựng của kho. Đây chỉ là số đếm từ, không dùng nhãn và không tính điểm truy hồi. Không truy vấn nào bị bỏ. Ở chế độ chính, tỉ lệ truy vấn dưới 2 từ là 1,0–2,0%, và tối đa 3 truy vấn mỗi phần không còn từ nào. Một truy vấn ở phần phát triển của tập chính đã rỗng ngay sau bước 1–5: đó là tiêu đề tiếng Anh "To die or not to die". Nó rỗng vì "die" nằm trong danh sách stop word tiếng Đức; nếu chỉ bỏ stop word tiếng Anh thì truy vấn này cho `die, die`.

**Bảng 4.6.** Số truy vấn có ít từ sau tiền xử lý

| Tập, phần | Số truy vấn | (a) 0 từ | (a) dưới 2 từ | (b) 0 từ, kèm tóm tắt | (b) dưới 2 từ, kèm tóm tắt | (b) 0 từ, chỉ tiêu đề | (b) dưới 2 từ, chỉ tiêu đề |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chính, phát triển | 500 | 1 | 2 | 3 | 7 | 4 | 9 |
| Chính, kiểm thử | 500 | 0 | 0 | 2 | 10 | 5 | 12 |
| Mở rộng, phát triển | 1.000 | 0 | 0 | 2 | 12 | 3 | 18 |
| Mở rộng, kiểm thử | 1.000 | 0 | 0 | 1 | 10 | 5 | 17 |

Các số này thay thế số dự kiến ở Bảng 3.5. Với quy trình chính thức, đếm theo từ khác nhau hay đếm cả từ lặp cho cùng kết quả.

**Ảnh hưởng của các quy tắc chốt ngày 17/12/2026.** Bảng 4.7 so sánh quy trình chính thức với cách làm trước đó: bước 1 chỉ bỏ thẻ và giải mã HTML, bước 4 chỉ bỏ stop word tiếng Anh. Các quy tắc mới đổi danh sách từ của 12,4% tài liệu trong kho tập chính và 8,9% ở tập mở rộng. Các từ bị bỏ khỏi từ vựng có df cao nhất là tên lệnh LaTeX ("ensuremath" df 329 và "mathrm" df 262 ở tập chính) và từ chức năng tiếng Đức ("der" df 207, "und" 185, "von" 176 ở tập mở rộng). Các từ được thêm là công thức và tên riêng trước đây bị lệnh LaTeX cắt rời, như `hgba`, `neel`, `schroding`, `gruneisen`, `mossbauer`.

**Bảng 4.7.** Thay đổi do các quy tắc chốt ngày 17/12/2026 (chế độ tiêu đề kèm tóm tắt)

| Chỉ tiêu | Tập chính | Tập mở rộng |
|---|---:|---:|
| Tài liệu của kho có danh sách từ thay đổi (sau bước 5) | 679 / 5.496 | 1.042 / 11.677 |
| Truy vấn có danh sách từ thay đổi: phát triển / kiểm thử | 15 / 17 | 30 / 29 |
| Từ vựng: trước → sau | 11.241 → 11.155 | 20.701 → 20.553 |
| Từ bị bỏ khỏi từ vựng / từ mới | 112 / 26 | 171 / 23 |
| df trước → sau của "mathrm" | 262 → 0 | 260 → 0 |
| df trước → sau của "ensuremath" | 329 → 0 | 326 → 0 |
| df trước → sau của "ifmmode" | 108 → 0 | 101 → 0 |
| df trước → sau của "texttimes" | 47 → 0 | 49 → 0 |
| df trước → sau của "http" / "www" | 2 / 3 → 0 / 0 | 5 / 5 → 1 / 0 |
| df trước → sau của "com" / "org" | 1 / 2 → 1 / 0 | 5 / 6 → 4 / 0 |

Sau các quy tắc mới, từ vựng của cả hai tập ở cả hai chế độ không còn các từ "mathrm", "ensuremath", "ifmmode", "texttimes", "http", "www", "org", "cheminform", "und", "mit", "für", "sieh", "zuschrift", "ital", "mitt" (kể cả dạng gốc sau stemming), và không còn từ nào chứa "uctn". Từ duy nhất còn lại trong danh sách cần kiểm tra là "com" (df 4, tập mở rộng, chế độ kèm tóm tắt). Từ này đã được xem từng trường hợp: đó là các chữ viết tắt "CoM" (center of mass), "COMS" (tên một nghiên cứu lâm sàng về u hắc tố mắt) và "COMs" (complex organic molecules), không phải email hay URL. Quy tắc chuỗi mã khớp 9 mã `Endoscopy_UCTN_Code_...` trong tóm tắt của tập mở rộng (6 tài liệu của kho; tập chính không có bài *Endoscopy*). Nó cũng khớp công thức `N_2O_5` trong một tiêu đề của *Applied Optics*, nhưng công thức này vốn không sinh từ nào dài từ 3 chữ cái nên không ảnh hưởng.

**Rà soát từ tập trung ở một tạp chí.** Sau tiền xử lý, các từ của từ vựng có df ≥ 3 mà ≥ 90% số tài liệu chứa chúng thuộc cùng một tạp chí được liệt kê và xem từng từ. Phép rà này chỉ dùng tên tạp chí để kiểm tra, không đưa vào mô hình. Số từ như vậy ở chế độ kèm tóm tắt là 241 (tập chính) và 171 (tập mở rộng); ở chế độ chỉ tiêu đề là 69 và 52. Đại đa số là thuật ngữ chủ đề của tạp chí chuyên ngành (ví dụ "cultivar", "rootstock" ở *Acta Horticulturae*; "vowel", "formant" ở *The Journal of the Acoustical Society of America*; "supersymmetr" ở *Physical Review D*), tức chính là thông tin mà truy hồi cần dùng. Các trường hợp không phải thuật ngữ chủ đề được ghi ở phần hạn chế dưới đây.

## Hạn chế còn lại

- **Văn bản tiếng Đức và tiếng Pháp.** Bỏ stop word không loại được từ nội dung: khoảng 50 từ tiếng Đức ở mỗi chế độ có tóm tắt vẫn tập trung ở các tạp chí tiếng Đức (ví dụ "komplex", "erhalten", "wurd" ở *Angewandte Chemie*; "lernziel", "zielsetzung" là tiêu đề mục của tóm tắt có cấu trúc trong *RöFo*). Vài tóm tắt tiếng Pháp của *Endoscopy* còn "était", "moin". Đề tài không lọc ngôn ngữ (quyết định ở mục 3.6 của đề cương), nên đây được ghi nhận là hạn chế.
- **Tiêu đề viết tắt kiểu cũ của ChemInform**: "SYNTH.", "FUER", "BLDG", "ÄTHANOL" (df 3 mỗi từ).
- **Trích dẫn tên tạp chí trong tóm tắt** mà bộ làm sạch ở chương trước chưa bắt: "Dtsch Med Wochenschr 1916" (*DMW*, các từ "dtsch", "wochenschr" df 5), "(Hepatology 1993;17:...)" ("hepatolog" df 4), "AGU" trong *Eos* (df 7), "RCN" (Royal College of Nursing) trong *Nursing Standard* (df 7–8).
- **Định dạng riêng của nhà xuất bản**: kiểu ký hiệu của Ovid ("sup -1", "[center dot]"); "atz" trong tiêu đề *Monthly Notices of the Royal Astronomical Society* do mất dấu cách giữa "at" và "z" khi chuyển công thức ("galaxies atz = 1"); tên tác giả hay tên phân loại học như "zhang", "hübner" (df 3–4).
- **Từ tiếng Anh trùng stop word tiếng Đức.** Ngoài "die" (xem bước 4), danh sách tiếng Đức còn xoá một số chữ viết tắt và từ tiếng Anh viết hoa như ALS, DEM, DES, DEN, MIT, DASS, SICH, IST, "hat". Tính trên văn bản sau bước 1, có 56 trong 5.443 bài không phải tiếng Đức của kho tập chính và 168 trong 11.474 bài của kho tập mở rộng mất ít nhất một từ vì danh sách tiếng Đức. Phần lớn các từ bị mất là "der", "die", "von", "des" trong tên riêng, không phải từ nội dung. Một bài được coi là tiếng Đức khi có ít nhất 4 từ chức năng tiếng Đức khác nhau. Số bài theo từng từ được ghi trong `tien_xu_ly.json` (mục `stop_word_duc_o_bai_khong_duc`).
- **Truy vấn "To die or not to die"** rỗng ngay sau bước 4. Theo quy tắc truy vấn rỗng, nó được tính điểm 0 cho mọi phương pháp.
- **Biểu thức email** nuốt luôn từ dính liền sau tên miền khi văn bản gốc thiếu dấu cách (2 trường hợp), làm mất một từ nội dung.
- **Tên tạp chí trong tiêu đề gốc** dạng khác với các mẫu đã bỏ không được xử lý, vì kế hoạch không làm sạch tên tạp chí trong tiêu đề.

Mỗi hạn chế trên chỉ ảnh hưởng vài tài liệu (df 3–8 trên 5.496 hoặc 11.677 tài liệu) và được báo cáo thay vì sửa thêm.

Số liệu ở chương này được ghi trong `results/tien_xu_ly/doi_chieu_tham_do.json` (Bảng 4.4, df của ví dụ trên kho cũ, số liệu về từ "ital") và `results/tien_xu_ly/tien_xu_ly.json` (Bảng 4.3, 4.5–4.7, số chuỗi mã, danh sách từ tập trung ở một tạp chí). Hai tệp được tạo bởi hai chương trình cùng thư mục; chạy lại cho cùng kết quả. Tệp thứ hai cũng chứa số bài dùng để chọn 10 từ tiếng Đức được giữ lại và số bài không phải tiếng Đức bị mất từ do danh sách tiếng Đức.
