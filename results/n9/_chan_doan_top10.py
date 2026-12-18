"""Tính lại phần so sánh top 10 của N9 bằng hàm xếp hạng đã sửa, và chẩn đoán các truy vấn có top 10 khác nhau.

Vì sao tính lại: bản đầu của ``top10_loc_trung_doi`` lọc 300 ứng viên bằng ``argpartition``. Khi một nhóm hoà điểm
lớn hơn 300 hàng chạm vùng top 10, ``argpartition`` chọn tuỳ ý trong nhóm, phá quy tắc hoà điểm theo chỉ số hàng.
Hàm đã sửa (``xep_hang_loc_trung_doi``) giữ mọi hàng hoà với ngưỡng. Số ``top10`` cũ trong ``n9.json`` được giữ
lại dưới tên ``top10_ban_dau_argpartition``; số mới ghi ở ``top10`` kèm ``top10_tinh_lai``.

V dùng lại, không chạy lại D-đủ k = 100 (khoảng 8 phút):
- ``k100``: ``results/n9/_V_gop_k100.npy`` và ``_V_khong_gop_k100.npy`` (lưu ở lần chẩn đoán đầu, cùng cấu hình,
  thuật toán tất định). Kiểm tra lại: :math:`\\|Wv_i\\|` khớp σ trong ``n9.json``.
- ``k10`` và ``thu3``: tính lại cả hai bản (D-đủ k = 10 khoảng 110 s, 3 file khoảng 24 s), lưu V ra ``.npy``.

Với mỗi phần: số truy vấn cùng tập top 10, sin góc chính lớn nhất :math:`\\|V_2-V_1(V_1^TV_2)\\|_2`, số truy vấn có
khoảng cách điểm giữa vị trí 10 và 11 bằng 0 (hoà ở ranh giới). Với mỗi truy vấn khác nhau: điểm (``repr``, đủ chữ
số) ở vị trí 8–14 của hai bản, tính đúng như hàm xếp hạng (cùng lô), thứ hạng khoảng cách 10/11 (so sánh chặt), và
tập từ gốc (stem) của các hàng hoà điểm. Chỉ lưu từ gốc của tiêu đề, không lưu tóm tắt.
Không dùng nhãn hay file truy vấn.

Chạy: ``docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 lab python
results/n9/_chan_doan_top10.py``. Ghi ``results/n9/chan_doan_top10.json``, ``results/n9/_chan_doan_top10.log`` và
cập nhật ``results/n9/n9.json``.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from src.ma_tran_103gb import (chon_truy_van, cos_goc_nho_nhat, diem_theo_lo, doc_parquet, dung_ma_tran,  # noqa: E402
                               gram_gop, gram_khong_gop, ma_tran_khoi_tao, sin_goc_lon_nhat, so_top10,
                               svd_ngau_nhien_gram, xep_hang_loc_trung_doi)

THU_MUC = "results/n9"
LOG = f"{THU_MUC}/_chan_doan_top10.log"
P, Q_VONG, SEED = 10, 2, 1
PHAN = {"thu3": (3, 100, 1_000_000), "k10": (None, 10, 2_000_000), "k100": (None, 100, 1_000_000)}
HAM = ("src.ma_tran_103gb.xep_hang_loc_trung_doi (sửa 18/12/2026: giữ mọi hàng hoà với điểm ngưỡng, thứ tự = "
       "sắp toàn bộ theo (điểm giảm, chỉ số hàng tăng))")


def ghi_log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


def lay_V(ten, M, k, khoi):
    """V của hai bản: đọc .npy nếu có, nếu không thì tính và lưu."""
    f1, f2 = f"{THU_MUC}/_V_gop_{ten}.npy", f"{THU_MUC}/_V_khong_gop_{ten}.npy"
    if os.path.exists(f1) and os.path.exists(f2):
        ghi_log(f"  {ten}: doc V da luu {f1}, {f2}")
        return np.load(f1), np.load(f2), "doc_npy"
    n = M.A.shape[1]
    Q0 = ma_tran_khoi_tao(n, k + P, SEED)
    r1 = svd_ngau_nhien_gram(gram_gop(M.W), n, k, p=P, q=Q_VONG, Q0=Q0)
    t = time.perf_counter()
    r2 = svd_ngau_nhien_gram(lambda Q: gram_khong_gop(M.A, M.c, Q, khoi), n, k, p=P, q=Q_VONG, Q0=Q0)
    ghi_log(f"  {ten}: tinh lai hai ban (D-du {time.perf_counter() - t:.1f} s, khong tinh vao bang thoi gian)")
    np.save(f1, r1.V)
    np.save(f2, r2.V)
    return r1.V, r2.V, "tinh_lai"


def tu_goc_cua_hang(M, j):
    return [str(w) for w in M.tu[M.A.indices[M.A.indptr[j]:M.A.indptr[j + 1]]]]


def mot_phan(ten, ra_n9):
    so_file, k, khoi = PHAN[ten]
    M = dung_ma_tran(doc_parquet("/data/day_du", so_file))
    V1, V2, nguon = lay_V(ten, M, k, khoi)
    # V khớp σ đã ghi trong n9.json: σ_i = ‖W v_i‖
    W = M.W
    s1 = np.linalg.norm(W @ V1, axis=0)
    s2 = np.linalg.norm(W @ V2, axis=0)
    khop = {"lech_tuong_doi_norm_Wv_so_sigma_gop": float(np.max(np.abs(s1 / np.array(ra_n9[ten]["sigma_gop"]) - 1))),
            "lech_tuong_doi_norm_Wv_so_sigma_khong_gop":
                float(np.max(np.abs(s2 / np.array(ra_n9[ten]["sigma_khong_gop"]) - 1)))}
    q = chon_truy_van(M.A.shape[0], min(1000, M.A.shape[0]), 6)
    doi = np.asarray(M.doi, dtype=object)
    L1, nhom = [], []
    for qi, r in diem_theo_lo(M.A, V1, q):
        L1.append(xep_hang_loc_trung_doi(r, doi, qi, 11))
        nhom.append(int((r == L1[-1][9][1]).sum()))     # số hàng cùng điểm với bài thứ 10 (bản gộp)
    nhom = np.array(nhom)
    L2 = [xep_hang_loc_trung_doi(r, doi, qi, 11) for qi, r in diem_theo_lo(M.A, V2, q)]
    a = [[x[0] for x in L[:10]] for L in L1]
    b = [[x[0] for x in L[:10]] for L in L2]
    gap1 = np.array([L[9][1] - L[10][1] for L in L1])
    gap2 = np.array([L[9][1] - L[10][1] for L in L2])
    khac = [i for i in range(len(q)) if set(a[i]) != set(b[i])]
    chi_tiet = []
    for i in khac:
        qi = int(q[i])
        r1 = next(r for qq, r in diem_theo_lo(M.A, V1, q[i - i % 100:i - i % 100 + 100]) if qq == qi)
        r2 = next(r for qq, r in diem_theo_lo(M.A, V2, q[i - i % 100:i - i % 100 + 100]) if qq == qi)
        D1 = xep_hang_loc_trung_doi(r1, doi, qi, 14)
        D2 = xep_hang_loc_trung_doi(r2, doi, qi, 14)
        assert [x[0] for x in D1[:10]] == a[i] and [x[0] for x in D2[:10]] == b[i]
        hang_hoa = sorted({x[2] for x in D1[7:] + D2[7:]})
        chi_tiet.append({
            "vi_tri_truy_van": i, "hang_truy_van": qi,
            "khoang_cach_10_11_gop": float(gap1[i]), "khoang_cach_10_11_khong_gop": float(gap2[i]),
            "so_truy_van_co_khoang_cach_nho_hon_han_ban_gop": int((gap1 < gap1[i]).sum()),
            "chi_o_gop": sorted(set(a[i]) - set(b[i])), "chi_o_khong_gop": sorted(set(b[i]) - set(a[i])),
            "gop_vi_tri_8_14": [[d, repr(s), j] for d, s, j in D1[7:]],
            "khong_gop_vi_tri_8_14": [[d, repr(s), j] for d, s, j in D2[7:]],
            "tu_goc_cua_hang_vi_tri_8_14": {str(j): tu_goc_cua_hang(M, j) for j in hang_hoa},
            "tu_goc_cua_hang_truy_van": tu_goc_cua_hang(M, qi)})
    kq = {"nguon_V": nguon, "kiem_tra_V": khop, "top10": so_top10(a, b),
          "sin_goc_lon_nhat_khong_gian_tu": sin_goc_lon_nhat(V1, V2),
          "cos_goc_nho_nhat_khong_gian_tu": cos_goc_nho_nhat(V1, V2),
          "so_truy_van_hoa_o_ranh_gioi_10_11_gop": int((gap1 == 0).sum()),
          "so_truy_van_hoa_o_ranh_gioi_10_11_khong_gop": int((gap2 == 0).sum()),
          "so_hang_hoa_voi_bai_thu_10_gop": {"lon_nhat": int(nhom.max()), "so_truy_van_tren_300": int((nhom > 300).sum()),
                                              "hang_truy_van_nhom_lon_nhat": int(q[int(nhom.argmax())])},
          "so_truy_van_khac": len(khac), "chi_tiet": chi_tiet}
    ghi_log(f"  {ten}: top10 {kq['top10']}, sin {kq['sin_goc_lon_nhat_khong_gian_tu']:.2e}, "
            f"hoa 10/11 gop/khong gop {kq['so_truy_van_hoa_o_ranh_gioi_10_11_gop']}/"
            f"{kq['so_truy_van_hoa_o_ranh_gioi_10_11_khong_gop']}, khop V {khop}")
    return kq


def main():
    with open(f"{THU_MUC}/n9.json", encoding="utf8") as f:
        ra_n9 = json.load(f)
    ghi_log("== tinh lai top 10 bang ham da sua")
    ra = {"ham_xep_hang": HAM}
    for ten in PHAN:
        ra[ten] = mot_phan(ten, ra_n9)
        ss = ra_n9[ten]["so_sanh"]
        if "top10_ban_dau_argpartition" not in ss:
            ss["top10_ban_dau_argpartition"] = ss["top10"]
        ss["top10"] = ra[ten]["top10"]
        ss["top10_tinh_lai"] = {"ham": HAM, "ngay": "2026-12-18", "nguon_V": ra[ten]["nguon_V"],
                                "script": "results/n9/_chan_doan_top10.py"}
        ss["sin_goc_lon_nhat_khong_gian_tu"] = ra[ten]["sin_goc_lon_nhat_khong_gian_tu"]
        ss["so_truy_van_hoa_o_ranh_gioi_10_11_gop"] = ra[ten]["so_truy_van_hoa_o_ranh_gioi_10_11_gop"]
    with open(f"{THU_MUC}/chan_doan_top10.json", "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")
    with open(f"{THU_MUC}/n9.json", "w", encoding="utf8", newline="\n") as f:
        json.dump(ra_n9, f, ensure_ascii=False, indent=1)
        f.write("\n")
    ghi_log("XONG")


if __name__ == "__main__":
    main()
