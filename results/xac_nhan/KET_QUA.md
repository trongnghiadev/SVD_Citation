# Kết quả: LSA trên tf×idf² và nhãn trích dẫn

Thiết kế viết trước khi chấm: [THIET_KE.md](THIET_KE.md), khoá ở `khoa.json`. Báo cáo tổng hợp: chương 6, từ mục “Cải tiến ma trận tf×idf”.

Tên trong mã và trong báo cáo: LB = L3 (LSA trên tf×idf², *k* = 100), HB = H4 (BM25 + L3, α = 0,5), LC = L4 (idf thay bằng một chia căn tổng cột), HC = H5 (BM25 + L4).

| Việc | Lệnh | File ghi |
|---|---|---|
| Lập truy vấn mới | `_truy_van.py` | `truy_van.csv`, `loai_tieu_de.csv`, `pheu.csv` |
| Lấy quan hệ trích dẫn (cần mạng) | `_xac_nhan.py tham-khao` | `cap_*.csv`, `phu_trich_dan.json` |
| Đối chiếu mã trên truy vấn phát triển | `_xac_nhan.py phat-trien --tap … --nhom …` | dừng nếu lệch số chính thức quá 0,0001 |
| Khoá, chấm một lần, gộp | `_xac_nhan.py khoa`, `cham`, `gop` | `khoa.json`, `xac_nhan.json`, `nhan_trich_dan.json`, `theo_truy_van_*.csv` |
| Chất lượng theo số mũ *p* | `_mu_idf.py --tap …` | `mu_idf_*.json` |
| idf² giúp qua không gian con hay qua cosine | `_tach_mu.py --tap …` | `tach_mu_*.json` |
| Chọn *p* không dùng nhãn | `_tim_lai.py --tap …` | `tim_lai_*.json` |
| Phép đo không nhãn có xếp đúng 18 ma trận không | `_chon_khong_nhan.py --tap …` | `chon_khong_nhan_*.json` |
| Truy vấn 2, 3, 5 từ; α của BM25 + L3 | `_truy_van_ngan.py --tap …` | `truy_van_ngan_*.json` |
| Phổ và số bước Lanczos theo *p* | `_chi_phi_idf.py --tap …` | `chi_phi_idf_*.json` |
| Năng lượng theo từ ở kho thứ ba, thứ tư (không nhãn) | `_nang_luong_kho_moi.py --kho …` | `nang_luong_kho_*.json` |
| Thêm bài mới: gập thêm, cập nhật SVD, tính lại | `_them_bai.py --tap …` | `them_bai_*.json` |
| Tìm bài không chung từ với truy vấn | `_khac_tu.py --tap …`, `_khong_chung_tu.py --tap …` | `khac_tu_*.json`, `khong_chung_tu_*.json` |
| Xếp hạng hai tầng (không cần dùng) | `_hai_tang.py --tap …` | `hai_tang_*.json` |
| Ví dụ minh hoạ | `_vi_du.py` | `vi_du.json` |
| Bỏ từng bước xử lý văn bản | `_bo_buoc.py --tap …` | `bo_buoc_*.json` |

`cham` từ chối chạy lần thứ hai. Các file `*.npz` (SVD, điểm theo truy vấn) không commit vì nặng; điểm theo truy vấn có trong các file csv.
