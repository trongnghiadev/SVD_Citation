# Kết quả: lặp lại trên kho thứ ba

Thiết kế viết và push trước khi chấm: [THIET_KE.md](THIET_KE.md), khoá ở `khoa.json`. Báo cáo tổng hợp: mục “Lặp lại trên kho thứ ba, không trùng tạp chí” ở chương 6.

| Cặp | Chỉ số | Vai trò | Chênh [CI 95%] | Kết luận |
|---|---|---|---|---|
| H2 − T2 | R@100 | chính | +0,0511 [+0,0428; +0,0595] | đạt |
| H4 − H2 | R@100 | chính | +0,0433 [+0,0363; +0,0502] | đạt |
| H4 − H2 | nDCG@10 | chính | +0,0112 [+0,0076; +0,0148] | đạt |
| H6 − H4 | R@100 | bổ trợ | +0,0081 [+0,0036; +0,0125] | đạt |
| H6 − H4 | nDCG@10 | bổ trợ | −0,0008 [−0,0032; +0,0016] | chưa đủ bằng chứng |

Phép đo không nhãn (`khong_nhan.json`, ghi trước khi chấm) chọn $1+\ln tf$, *p* = 2, β = 1. Ma trận này có nDCG@10 của LSA cao nhất và R@100 cao thứ hai trong 18 ma trận.

| File | Nội dung |
|---|---|
| `truy_van.csv`, `tap_chi.csv`, `kho.json` | dữ liệu của kho thứ ba, lập bằng `_lap_kho.py` |
| `khong_nhan.json` | MRR của 18 ma trận, không dùng nhãn |
| `kho_ba.json` | trung bình, chênh lệch, kiểm định, 18 ma trận |
| `theo_truy_van.csv` | chỉ số theo từng truy vấn |

`_kho_ba.py cham` từ chối chạy lần thứ hai. `diem.npz` không commit.
