# Kết quả: α = 0,7 trên kho thứ tư

Thiết kế viết và push trước khi chấm: [THIET_KE.md](THIET_KE.md), khoá ở `khoa.json`. Báo cáo tổng hợp: mục “Kho thứ tư” ở chương 6.

| Cặp | Chỉ số | Vai trò | Chênh [CI 95%] | Kết luận |
|---|---|---|---|---|
| H7 − H4 | R@100 | chính | +0,0201 [+0,0140; +0,0263] | đạt |
| H7 − H4 | nDCG@10 | chính | +0,0012 [−0,0014; +0,0039] | chưa đủ bằng chứng |
| H4 − H2 | R@100 | lặp lại | +0,0469 [+0,0386; +0,0553] | đạt |
| H4 − H2 | nDCG@10 | lặp lại | +0,0083 [+0,0047; +0,0119] | đạt |

H7 = BM25 + LSA trên tf×idf², α = 0,7; H4 như vậy với α = 0,5; H2 dùng tf×idf thường.

`kho_tu.json`: trung bình, chênh lệch, kiểm định. `theo_truy_van.csv`: chỉ số theo truy vấn. `_kho_tu.py cham` từ chối chạy lần thứ hai; `diem.npz` không commit.
