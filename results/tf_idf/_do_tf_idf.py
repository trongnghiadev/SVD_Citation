"""Đo ma trận tf×idf (checklist ngày 5). Không tính điểm truy hồi; truy vấn kiểm thử không được đụng tới.

1. Đối chiếu 🔢 trên kho của tập chính cũ (giai đoạn thăm dò, chỉ tiêu đề; kho = 8.299 bài trừ 2.000 DOI
   trong ``/data/tham_do/ma/truy_van_chinh.csv``):
   - biến thể thăm dò (tiêu đề thô, giữ 20 từ, như ``9_vi_du_minh_hoa.py``): 🔢 6.164 × 4.679;
   - quy trình chính thức của ``src/preprocess.py`` (ngày 4: 6.109 × 4.618).
2. Ví dụ xuyên suốt "Bi films" (đề cương mục 3.4): df, log(n/df), tf×idf chuẩn hoá trên kho cũ, biến thể
   thăm dò, so với bảng của đề cương.
3. So ``weighting.py`` với ma trận thăm dò ``/data/tham_do/ma/ma_tran_chinh.npz`` (``4_luu_ma_tran.py``:
   tập chính cũ đầy đủ 8.171 bài, nguyên danh sách stop word): cùng từ vựng (thứ tự chữ cái) nên so được
   từng hàng; thứ tự cột (tài liệu) có thể khác nên so các giá trị của mỗi hàng sau khi sắp xếp.
4. Ma trận chính thức: hai tập × hai chế độ (kho). Kích thước, nnz, mật độ, ||A||_F^2 = n, số cột 0,
   số từ df = 0. Truy vấn: chỉ biến đổi phần **phát triển** (đếm vector 0, kiểm tra df không đổi).

Chạy: ``docker compose run --rm lab python results/tf_idf/_do_tf_idf.py``.
Ghi ``results/tf_idf/tf_idf.json`` (chỉ số đếm và trọng số của các từ trong ví dụ, không có văn bản).
"""
import csv
import json
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, ".")
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SW  # noqa: E402

from src import data as dt  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402
from src.weighting import TfIdf, do_dai_cot  # noqa: E402

RA = "results/tf_idf/tf_idf.json"
DOI_VI_DU = "10.1103/physrevlett.67.2068"
# Bảng ví dụ xuyên suốt ở đề cương mục 3.4 (kho cũ khoảng 6.160 tài liệu): df, log(n/df), tf×idf chuẩn hoá.
BANG_DE_CUONG = {"ultrathin": (5, 7.117, 0.492), "insul": (17, 5.893, 0.407), "superconductor": (18, 5.836, 0.403),
                 "amorph": (24, 5.548, 0.384), "scale": (47, 4.876, 0.337), "transit": (83, 4.308, 0.298),
                 "film": (104, 4.082, 0.282)}


def tu_tho(s, tu_dung):
    """Như mã thăm dò: tách từ trực tiếp trên tiêu đề của docs.json (không có bước 1)."""
    return [pp.goc_tu(w) for w in pp.tach_tu(s) if w not in tu_dung]


def buoc_6_7(tu):
    """Bước 6–7 (như ``TienXuLy.hoc``) trên danh sách từ đã qua bước 1–5; trả (từ vựng, tài liệu giữ, mặt nạ)."""
    tv = pp.chon_tu_vung(pp.dem_df(tu), len(tu))
    s = set(tv)
    loc = [[w for w in x if w in s] for x in tu]
    giu = [len(set(x)) >= pp.SO_TU_TOI_THIEU for x in loc]
    return tv, [x for x, g in zip(loc, giu) if g], giu


def kiem_tra_A(m):
    """Các bất biến: cột độ dài 1 (hoặc 0), ||A||_F^2 = số cột khác 0, không phần tử 0 tường minh, CSR chuẩn."""
    d = do_dai_cot(m.A)
    return {"lech_do_dai_cot_max": float(np.abs(d[d > 0] - 1).max()) if (d > 0).any() else 0.0,
            "frobenius_binh_phuong_tru_n": float((m.A.data ** 2).sum() - (d > 0).sum()),
            "phan_tu_0_tuong_minh": int((m.A.data == 0).sum()), "csr_chuan": bool(m.A.has_canonical_format),
            "co_nan_inf": bool(~np.isfinite(m.A.data).all())}


def kho_cu(docs):
    """Phần 1–3: tập chính cũ và kho cũ."""
    bai, _, _ = dt.pheu_loc(docs, {})
    cu = dt.loc_theo_nguong(bai, dt.NGUONG_CHINH)
    with open("/data/tham_do/ma/truy_van_chinh.csv", encoding="utf8", newline="") as f:
        q = {r["doi"] for r in csv.DictReader(f)}
    kho = [b for b in cu if b.doi not in q]
    ra = {"so_bai_tap_chinh_cu": len(cu), "so_kho_truoc_buoc_7": len(kho)}
    bien_the = {"tham_do_giu_20": lambda s: tu_tho(s, pp.TU_DUNG_ANH), "chinh_thuc": pp.tien_xu_ly}
    for ten, f in bien_the.items():
        t0 = time.perf_counter()
        tv, tu, giu = buoc_6_7([f(b.tieu_de) for b in kho])
        m = TfIdf().hoc(tu, tv)
        ra[ten] = {**m.thong_ke(), **kiem_tra_A(m), "thoi_gian_s": round(time.perf_counter() - t0, 2)}
        doi_giu = [b.doi for b, g in zip(kho, giu) if g]
        if DOI_VI_DU in doi_giu:
            j = doi_giu.index(DOI_VI_DU)
            bang = {}
            for w in f("Scaling of the insulator-to-superconductor transition in ultrathin amorphous Bi films"):
                i = m.chi_so[w]
                df_dc, idf_dc, ts_dc = BANG_DE_CUONG[w]
                bang[w] = {"df": int(m.df[i]), "idf": round(float(m.idf[i]), 4), "tf_idf_chuan_hoa": round(float(m.A[i, j]), 4),
                           "de_cuong": {"df": df_dc, "idf": idf_dc, "tf_idf_chuan_hoa": ts_dc},
                           "lech_idf": round(float(m.idf[i]) - idf_dc, 4),
                           "lech_trong_so": round(float(m.A[i, j]) - ts_dc, 4)}
            ra[ten]["vi_du_bi_films"] = {"n": m.n, "tu": bang,
                                         "lech_idf_max": max(abs(v["lech_idf"]) for v in bang.values()),
                                         "lech_trong_so_max": max(abs(v["lech_trong_so"]) for v in bang.values()),
                                         "df_trung_het": all(v["df"] == v["de_cuong"]["df"] for v in bang.values())}
    # Phần 3: so với ma trận thăm dò ma_tran_chinh.npz (biến thể thăm dò nguyên stop word, tập cũ đầy đủ).
    z = np.load("/data/tham_do/ma/ma_tran_chinh.npz")
    B = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    tv, tu, _ = buoc_6_7([tu_tho(b.tieu_de, frozenset(SW)) for b in cu])
    m = TfIdf().hoc(tu, tv)
    # Mã thăm dò bỏ cột df = 0 sau bước 7; ở đây giữ (hàng 0). Bỏ các hàng đó trước khi so.
    A = m.A[m.df > 0]
    cung = A.shape == B.shape and np.array_equal(np.diff(A.indptr), np.diff(B.indptr))
    lech = max(float(np.abs(np.sort(A.data[A.indptr[i]:A.indptr[i + 1]]) - np.sort(B.data[B.indptr[i]:B.indptr[i + 1]])).max(initial=0))
               for i in range(A.shape[0])) if cung else None
    ra["so_voi_ma_tran_tham_do"] = {"kich_thuoc_weighting": list(m.A.shape), "so_tu_df_0": int((m.df == 0).sum()),
                                    "kich_thuoc_tham_do": [int(x) for x in z["shape"]], "nnz": [int(m.A.nnz), int(B.nnz)],
                                    "cung_so_phan_tu_moi_hang": bool(cung), "lech_max_tung_hang": lech,
                                    "frobenius_binh_phuong": [float((m.A.data ** 2).sum()), float((B.data ** 2).sum())]}
    return ra


def chinh_thuc(docs):
    """Phần 4: hai tập chính thức × hai chế độ; chỉ kho và truy vấn phát triển."""
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, {b["doi"]: b["so_tu"] for b in bg})
    hai = dt.tao_hai_tap(co)
    ra = {}
    for t in ("chinh", "mo_rong"):
        q = dt.doc_truy_van_csv(f"configs/truy_van_{t}_v2.csv")
        bai = {b.doi: b for b in hai[t]["bai"]}
        kho = sorted(set(bai) - q["phat_trien"] - q["kiem_thu"])
        pt = [bai[d].tieu_de for d in sorted(q["phat_trien"])]
        ra[t] = {}
        for che_do in pp.CHE_DO:
            t0 = time.perf_counter()
            p = pp.TienXuLy(che_do).hoc([bai[d].tieu_de for d in kho], [tt[d] for d in kho])
            t1 = time.perf_counter()
            m = TfIdf.tu_tien_xu_ly(p)
            t2 = time.perf_counter()
            df_truoc = m.df.copy()
            Q = m.bien_doi_truy_van(p.bien_doi_truy_van(pt))
            dq = do_dai_cot(Q)
            ra[t][che_do] = {
                "so_kho_truoc_buoc_7": len(kho), **m.thong_ke(), **kiem_tra_A(m),
                "thoi_gian_tien_xu_ly_s": round(t1 - t0, 2), "thoi_gian_tf_idf_s": round(t2 - t1, 3),
                "truy_van_phat_trien": {"so": Q.shape[1], "vector_0": int((dq == 0).sum()),
                                        "lech_do_dai_max": float(np.abs(dq[dq > 0] - 1).max()),
                                        "co_nan": bool(~np.isfinite(Q.data).all()),
                                        "df_khong_doi": bool(np.array_equal(df_truoc, m.df)),
                                        "phan_tu_khac_0_tb": round(Q.nnz / Q.shape[1], 2)}}
    return ra


def main():
    t0 = time.time()
    docs = dt.doc_ban_ghi(dt.DOCS)
    ra = {"so_tham_do": {"kho_cu": [6164, 4679]}, "kho_cu": kho_cu(docs), "chinh_thuc": chinh_thuc(docs)}
    ra["thoi_gian_tong_s"] = round(time.time() - t0, 1)
    ra["ghi_chu_may"] = "Docker CPU; không có container dự án khác chạy cùng; thời gian chỉ để tham khảo"
    with open(RA, "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print(json.dumps(ra, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
