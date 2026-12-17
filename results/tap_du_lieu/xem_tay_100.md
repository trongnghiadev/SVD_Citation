# Xem tay 100 tóm tắt ngẫu nhiên (ngày 3, 16/12/2026)

> **TRẠNG THÁI: CHỜ SINH VIÊN TỰ XEM LẠI.** Bảng đếm dưới đây là bản sơ bộ. Sinh viên đọc lại đủ 100 bản, sửa các dòng nếu cần, ghi tên mình ở dòng "Người xem" và ngày xác nhận. Hai lần làm sạch lại ngày 17/12/2026 (sửa sau rà soát lần 2 và lần 3) không làm đổi văn bản của bài nào trong mẫu (đã so văn bản từng bài trong 100 bài trước và sau mỗi lần), nên mẫu và bảng đếm giữ nguyên (seed 2026).

Chỉ ghi mã DOI và loại lỗi; **không chép nội dung tóm tắt** (bản quyền của nhà xuất bản).

- Lệnh chọn mẫu: `docker compose run --rm lab python src/abstracts.py xem-tay` (seed 2026, 100 bài).
- Khung mẫu: 47.641 tóm tắt sạch có từ 20 từ, trên 941/1.065 lô OpenAlex đã tải lúc 10:10 (94.100/106.469 DOI) và 173 lô Crossref, **trước** khi sửa mã làm sạch ngày 3. Sắp theo DOI rồi `random.Random(2026).sample`. Danh sách 100 DOI: `xem_tay_tu_dong.json` (khoá `doi_trong_mau`).
- Bản có nội dung để xem lại nằm ngoài repo: `/data/tom_tat/xem_tay/mau_100_seed2026.jsonl`.
- Người xem: ……………… (sinh viên ghi tên sau khi tự đọc lại 100 bản trong `/data/tom_tat/xem_tay/mau_100_seed2026.jsonl`). Cột "tự động" là bộ lọc gợi ý `dau_hieu_con_sot`.

## Bảng đếm

| Loại | Số | Khoảng tin cậy 95% (Wilson) | DOI (số thứ tự trong mẫu) |
|---|---:|---|---|
| Tóm tắt tiếng Anh, sạch | 79 | | |
| Tiếng Anh, nhiễu nhỏ (ký hiệu LaTeX, ký tự thừa, lịch sử biên tập) | 5 | | #4 `10.1504/ejie.2007.014691` (lịch sử biên tập), #44 `10.1103/physrevb.92.041106`, #45 `10.1103/physreva.74.062517`, #89 `10.1214/aoms/1177704147` (LaTeX), #52 `10.1109/68.82122` (dấu `>` thừa) |
| **Không phải tiếng Anh** | **9** | 4,8–16,2% | #5 `10.3769/radioisotopes.24.11_769` (Nhật), #42 `10.18555/kicpd.2016.45.5` (Hàn), #43 `10.1590/s0100-69912004000200009` (Bồ Đào Nha), #48 `10.3406/rfp.1984.1558` (Tây Ban Nha), #58 `10.11606/issn.2359-5361.v0i37p35-49` (Bồ Đào Nha), #61 `10.22456/1982-5269.71107` (Bồ Đào Nha), #62 `10.18205/kpa.2012.17.2.008` (Hàn), #70 `10.15317/scitech.2016218521` (Thổ Nhĩ Kỳ), #99 `10.7146/gn.v0i4.3692` (Đan Mạch) |
| Lẫn hai ngôn ngữ (Hàn + Anh) | 1 | | #39 `10.7846/jkosmee.2015.18.1.1` |
| **Không phải tóm tắt (lỗi)** | **6** | 2,8–12,5% | #14 `10.1306/5ceada8b-16bb-11d7-8645000102c1865d` (toàn văn quét, có dấu trang AAPG), #18 `10.1001/jama.1901.52470190017001c` (đoạn đầu toàn văn, cắt giữa câu), #20 `10.1016/j.repce.2015.09.001` (thân bài ca lâm sàng, cắt giữa câu), #41 `10.1017/s002221510005948x` (quảng cáo trong "Cover and Front matter"), #77 `10.1002/chin.199150262` (văn bản mẫu ChemInform), #78 `10.2166/wst.1990.0261` (trang đích của nhà xuất bản) |
| Tổng | 100 | | |

Còn sót dấu hiệu lộ nhãn (đếm chồng lên các dòng trên):

| Dấu hiệu | Số | DOI |
|---|---:|---|
| Dòng bản quyền | 0 | |
| DOI, URL | 0 | (#83 `10.1527/tjsai.25.442` bị bộ lọc tự động đánh dấu vì chữ "WWW" trong nội dung: báo nhầm) |
| Tên tạp chí đầy đủ | 1 | #99: tên tạp chí một từ (mã làm sạch cố ý không xoá tên một từ, vì trùng từ thường như "Science", "Blood") |
| Tên tạp chí viết tắt kèm số tập, trang | 1 | #78 (trang đích) |
| Tên tạp chí đã bị xoá đúng (để lại chỗ trống trong câu) | 2 | #29 `10.1109/mm.2007.4378778`, #30 `10.1080/1359866x.2017.1377916` |

Bài điểm sách hoặc tổng thuật (#10 `10.18438/b8t31m`, #56 `10.1111/zoj.12218`) có nội dung thật nên tính là tóm tắt sạch.

## Rà tự động trên toàn bộ 47.641 tóm tắt (cùng thời điểm, trước khi sửa)

| Dấu hiệu tự động | Số tóm tắt | Nhận xét khi xem các ca |
|---|---:|---|
| `nghi_khong_tieng_anh` (từ chức năng tiếng Anh < 8%) | 3.248 (6,8%) | Hơi thấp hơn tỉ lệ xem tay (9–10%) vì ngưỡng 8% bỏ sót bài lẫn ngôn ngữ |
| `trich_dan_viet_tat` ("Phys. Rev. B 66, 045305 (2002)") | 193 | **Có hệ thống**: tập trung ở JASA (18), Phys. Rev. A (14), J. Chem. Phys. (11), Phys. Rev. B (10); thường là tên viết tắt của chính tạp chí |
| `ten_tap_chi` | 143 | Phần lớn là cụm từ chủ đề viết thường ("health communication", "operations research"), được giữ theo quyết định ngày 2 |
| `ban_quyen` | 26 | Phần lớn là nội dung về bản quyền ("copyright protection"); 1 dòng giấy phép cairn.info |
| `url_doi` | 4 | Tên miền viết tách ("www. ga.gov.au"), DOI có khoảng trắng |
| Trang đích ("Download citation", "Export Citation", "Save to Binder", "Article Tools") | khoảng 90 | **Có hệ thống** theo nhà xuất bản (Silverchair, ACM, OSA, Wolters Kluwer, AHA) |
| Văn bản mẫu ChemInform | 329 | ChemInform đã nằm trong 14 nguồn đa ngành nên không vào tập nào |
| Dấu trang AAPG `End_Page` | 14 | |

## Sửa mã làm sạch (`src/abstracts.py`, có test trong `tests/test_abstracts_xem_tay.py`)

Quy tắc thêm trước khi có bất kỳ điểm truy hồi nào trên dữ liệu có tóm tắt:

1. Trang đích và văn bản mẫu ChemInform: coi là không có tóm tắt.
2. Bỏ trích dẫn viết tắt lẫn trong câu (cần ít nhất một chữ viết tắt dài từ 2 chữ cái, để không bắt tên tác giả "M. F. 1967").
3. Bỏ dòng "Vol. x, No. y ..." ở cuối, dấu trang AAPG, "[Received ...]".

Kết quả với 100 bài trong mẫu sau khi sửa: #77, #78 không còn tóm tắt; #4, #14 được làm sạch phần nhiễu; 96 bài còn lại không đổi. Bài không phải tiếng Anh **không** bị loại: 5 quy tắc ở mục 3.6 không có bước lọc ngôn ngữ (xem đề xuất trong nhật ký).

Sau khi sửa, chạy lại `lam-sach` trên đủ 1.065 lô OpenAlex và 173 lô Crossref: 53.489/106.469 bài có tóm tắt từ 20 từ (50,24%), 940 bài có "tóm tắt" giả, 1.435 bài bị bỏ đoạn trích dẫn (`chay_thu/do_phu_tom_tat.json`).

Số ngày 16/12/2026, sau khi hỏi lại Crossref cho đủ 1.065 lô bằng quy tắc mới: 54.077/106.469 bài có tóm tắt từ 20 từ (50,79%; OpenAlex 53.363, Crossref thêm 714), 997 bài có "tóm tắt" giả, 1.446 bài bị bỏ đoạn trích dẫn.

Số sau rà soát lần 2 (17/12/2026: thêm trang tìm kiếm ADS, trang đăng nhập, văn bản lặp ở từ 3 DOI, tên tạp chí viết tắt liền chữ): 54.017/106.469 bài (50,73%), 1.047 bài có "tóm tắt" giả, 1.454 bài bị bỏ đoạn trích dẫn.

Số chính thức sau rà soát lần 3 (17/12/2026: trang đích Atypon có chữ dính liền, khối "Citation Information:", câu khuôn mẫu gắn với một tạp chí; xem `report/03_tap_du_lieu.md`): 53.959/106.469 bài (50,68%; OpenAlex 53.245, Crossref thêm 714), 1.104 bài có "tóm tắt" giả, 11 bài mất tóm tắt vì văn bản lặp, 1.403 bài bị bỏ đoạn trích dẫn, 160 bài bị bỏ câu khuôn mẫu (`results/du_lieu/do_phu_tom_tat.json`).

Bài không phải tiếng Anh trong tập chính thức (cùng bộ lọc tự động, `phan_tich_phu.json`), sau khi sửa: tập chính 69/6.496 (1,06%; 67 bài *Angewandte Chemie*), tập mở rộng 265/13.677 (1,94%). Số cũ 81/6.555 có 12 bài *The Astronomical Journal* thực ra là trang tìm kiếm ADS, không phải văn bản tiếng nước ngoài. Quyết định: không lọc ngôn ngữ, ghi là hạn chế.
