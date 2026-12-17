"""Đo ma trận BM25 (checklist ngày 19/12). Không tính điểm truy hồi; truy vấn kiểm thử không được đụng tới.

1. Kho tập chính cũ (giai đoạn thăm dò, chỉ tiêu đề; kho = 8.299 bài trừ 2.000 DOI trong
   ``/data/tham_do/ma/truy_van_chinh.csv``), biến thể thăm dò (tiêu đề thô, giữ 20 từ) và quy trình chính
   thức: tỉ lệ phần tử tf > 1 (🔢 2,5%), avgdl, idf BM25.
   Thêm tập chính cũ đầy đủ 8.171 bài, nguyên danh sách stop word (ma trận thăm dò 5.607 × 8.171 của
   đề cương mục 3.3, dòng "Tỉ lệ phần tử có tf > 1: 2,5%").
2. Ví dụ xuyên suốt "Bi films" (đề cương mục 3.4, cột "Trọng số BM25") tính lại với k1 = 1,2, b = 0,75.
3. So ``weighting.BM25`` với công thức của mã thăm dò ``7_do_bm25.py`` (viết lại nguyên dạng, tài liệu ×
   từ) trên kho cũ.
4. Bốn ma trận chính thức (2 tập × 2 chế độ): thống kê W; dạng ma trận so với công thức từng từ trên
   100 cặp (truy vấn **phát triển** × tài liệu ngẫu nhiên) và 100 cặp có điểm dương; thời gian tính lại
   W cho lưới 20 cấu hình (k1, b) và chấm mọi truy vấn phát triển. Không có chỉ số truy hồi nào.

Chạy: ``docker compose run --rm lab python results/bm25/_do_bm25.py``.
Ghi ``results/bm25/bm25.json`` (chỉ số đếm, trọng số của các từ trong ví dụ; không có văn bản).
"""
import csv
import importlib.util
import json
import math
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, ".")
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SW  # noqa: E402

from src import data as dt  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402
from src.weighting import BM25  # noqa: E402

_spec = importlib.util.spec_from_file_location("_do_tf_idf", "results/tf_idf/_do_tf_idf.py")
_tf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tf)
tu_tho, buoc_6_7 = _tf.tu_tho, _tf.buoc_6_7

RA = "results/bm25/bm25.json"
DOI_VI_DU = "10.1103/physrevlett.67.2068"
TIEU_DE_VI_DU = "Scaling of the insulator-to-superconductor transition in ultrathin amorphous Bi films"
# Đề cương mục 3.4, cột "Trọng số BM25" (kho cũ khoảng 6.160 tài liệu).
BANG_DE_CUONG = {"ultrathin": 7.250, "insul": 6.055, "superconductor": 5.997, "amorph": 5.707, "scale": 5.024,
                 "transit": 4.441, "film": 4.210}
LUOI = [(k1, b) for k1 in (0.6, 0.9, 1.2, 1.5, 2.0) for b in (0.25, 0.5, 0.75, 1.0)]
SEED = 20261219


def bm25_tham_do(N, k1=1.2, b=0.75):
    """Nguyên dạng của ``7_do_bm25.py``: N là tài liệu × từ (CSR); trả W tài liệu × từ."""
    n = N.shape[0]
    df = N.getnnz(0)
    dl = np.asarray(N.sum(1)).ravel()
    idf = np.log(1 + (n - df + .5) / (df + .5))
    rows = np.repeat(np.arange(n), np.diff(N.indptr))
    X = N.copy()
    X.data = idf[N.indices] * N.data * (k1 + 1) / (N.data + k1 * (1 - b + b * dl[rows] / dl.mean()))
    return X


def kho_cu(docs):
    bai, _, _ = dt.pheu_loc(docs, {})
    cu = dt.loc_theo_nguong(bai, dt.NGUONG_CHINH)
    with open("/data/tham_do/ma/truy_van_chinh.csv", encoding="utf8", newline="") as f:
        q = {r["doi"] for r in csv.DictReader(f)}
    kho = [b for b in cu if b.doi not in q]
    ra = {"so_bai_tap_chinh_cu": len(cu), "so_kho_truoc_buoc_7": len(kho)}
    bien_the = {"tham_do_giu_20": lambda s: tu_tho(s, pp.TU_DUNG_ANH), "chinh_thuc": pp.tien_xu_ly}
    for ten, f in bien_the.items():
        tv, tu, giu = buoc_6_7([f(b.tieu_de) for b in kho])
        m = BM25().hoc(tu, tv)
        r = m.thong_ke()
        # So với công thức nguyên dạng của mã thăm dò (bỏ hàng df = 0 như mã thăm dò; ở đây không có).
        Wt = bm25_tham_do(m.X.T.tocsr()[:, m.df > 0])
        r["lech_max_so_voi_ma_tham_do"] = float(abs(Wt.T.tocsr() - m.W[m.df > 0]).max())
        doi_giu = [b.doi for b, g in zip(kho, giu) if g]
        if DOI_VI_DU in doi_giu:
            j = doi_giu.index(DOI_VI_DU)
            bang = {}
            for w in f(TIEU_DE_VI_DU):
                i = m.chi_so[w]
                bang[w] = {"df": int(m.df[i]), "tf": int(m.X[i, j]), "idf_bm25": round(float(m.idf[i]), 4),
                           "bm25": round(float(m.W[i, j]), 4), "de_cuong": BANG_DE_CUONG.get(w),
                           "lech": round(float(m.W[i, j]) - BANG_DE_CUONG[w], 4) if w in BANG_DE_CUONG else None}
            he_so = (m.k1 + 1) / (1 + m.k1 * (1 - m.b + m.b * m.dl[j] / m.avgdl))
            # Tham số khác của lưới, để thấy bảng chỉ khớp với (1,2; 0,75).
            lech_luoi = {f"{k1}_{b}": round(max(abs(float(m.tinh_W(k1, b)[m.chi_so[w], j]) - v)
                                                for w, v in BANG_DE_CUONG.items()), 4) for k1, b in LUOI}
            r["vi_du_bi_films"] = {"n": m.n, "dl": float(m.dl[j]), "avgdl": m.avgdl, "he_so_tf_do_dai": he_so,
                                   "tu": bang, "lech_max": max(abs(v["lech"]) for v in bang.values()),
                                   "lech_max_theo_luoi": lech_luoi}
        ra[ten] = r
    # Tập chính cũ đầy đủ 8.171 bài, nguyên stop word: ma trận thăm dò của đề cương mục 3.3.
    tv, tu, _ = buoc_6_7([tu_tho(b.tieu_de, frozenset(SW)) for b in cu])
    m = BM25().hoc(tu, tv)
    ra["tap_cu_day_du_nguyen_stop_word"] = {k: v for k, v in m.thong_ke().items()
                                            if k in ("so_tu", "so_tai_lieu", "phan_tu_khac_0", "ti_le_tf_lon_hon_1",
                                                     "avgdl", "dl_trung_vi", "dl_max")}
    return ra


def doi_chieu_tung_tu(m, tu_kho, truy_van, cap):
    """|S[q, j] - công thức từng từ| trên các cặp (q, j); công thức viết bằng Counter, không dùng ma trận."""
    tv = m.chi_so
    df = Counter(w for x in tu_kho for w in set(x))
    n = len(tu_kho)
    dl = [len(x) for x in tu_kho]       # tu_kho đã lọc theo từ vựng (bước 6)
    avgdl = sum(dl) / n
    Q = m.bien_doi_truy_van([truy_van[q] for q, _ in cap])
    S = m.diem(Q)
    lech, duong = [], 0
    for t, (q, j) in enumerate(cap):
        tf = Counter(tu_kho[j])
        s = 0.0
        for w in set(truy_van[q]):
            if w in tv and tf[w]:
                idf = math.log(1 + (n - df[w] + .5) / (df[w] + .5))
                s += idf * tf[w] * (m.k1 + 1) / (tf[w] + m.k1 * (1 - m.b + m.b * dl[j] / avgdl))
        lech.append(abs(S[t, j] - s))
        duong += s > 0
    return {"so_cap": len(cap), "so_cap_diem_duong": int(duong), "lech_max": float(max(lech))}


def chinh_thuc(docs):
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, {b["doi"]: b["so_tu"] for b in bg})
    hai = dt.tao_hai_tap(co)
    ra = {}
    rng = np.random.default_rng(SEED)
    for t in ("chinh", "mo_rong"):
        q = dt.doc_truy_van_csv(f"configs/truy_van_{t}_v2.csv")
        bai = {b.doi: b for b in hai[t]["bai"]}
        kho = sorted(set(bai) - q["phat_trien"] - q["kiem_thu"])
        pt = [bai[d].tieu_de for d in sorted(q["phat_trien"])]
        ra[t] = {}
        for che_do in pp.CHE_DO:
            p = pp.TienXuLy(che_do).hoc([bai[d].tieu_de for d in kho], [tt[d] for d in kho])
            t0 = time.perf_counter()
            m = BM25.tu_tien_xu_ly(p)
            t1 = time.perf_counter()
            tq = p.bien_doi_truy_van(pt)
            df_truoc = m.df.copy()
            Q = m.bien_doi_truy_van(tq)
            # 100 cặp ngẫu nhiên và 100 cặp có điểm dương.
            qi = rng.choice(len(tq), size=100, replace=False)
            cap_nn = [(int(a), int(rng.integers(m.n))) for a in qi]
            S = m.diem(Q[:, qi])
            cap_duong = []
            for t_, a in enumerate(qi):
                c = np.flatnonzero(S[t_] > 0)
                if len(c):
                    cap_duong.append((int(a), int(rng.choice(c))))
            dc = {"ngau_nhien": doi_chieu_tung_tu(m, p.tu_kho, tq, cap_nn),
                  "diem_duong": doi_chieu_tung_tu(m, p.tu_kho, tq, cap_duong)}
            # Thời gian: tính lại W cho lưới 20 cấu hình; chấm mọi truy vấn phát triển (không lưu điểm).
            tg_W, tg_diem = [], []
            for _ in range(3):
                a = time.perf_counter()
                for k1, b in LUOI:
                    m.tinh_W(k1, b)
                tg_W.append(time.perf_counter() - a)
                a = time.perf_counter()
                m.diem(Q)
                tg_diem.append(time.perf_counter() - a)
            ra[t][che_do] = {**m.thong_ke(), "thoi_gian_dung_s": round(t1 - t0, 3),
                             "doi_chieu_cong_thuc_tung_tu": dc,
                             "thoi_gian_tinh_lai_luoi_20_s_trung_vi": round(float(np.median(tg_W)), 3),
                             "thoi_gian_cham_truy_van_phat_trien_s_trung_vi": round(float(np.median(tg_diem)), 3),
                             "truy_van_phat_trien": {"so": Q.shape[1], "rong": int((np.diff(Q.tocsc().indptr) == 0).sum()),
                                                     "df_khong_doi": bool(np.array_equal(df_truoc, m.df))}}
            print(t, che_do, json.dumps(ra[t][che_do], ensure_ascii=False), flush=True)
    return ra


def main():
    t0 = time.time()
    docs = dt.doc_ban_ghi(dt.DOCS)
    ra = {"so_tham_do": {"ti_le_tf_lon_hon_1_chi_tieu_de": 0.025}, "kho_cu": kho_cu(docs)}
    print(json.dumps(ra, ensure_ascii=False, indent=1), flush=True)
    ra["chinh_thuc"] = chinh_thuc(docs)
    ra["thoi_gian_tong_s"] = round(time.time() - t0, 1)
    ra["ghi_chu_may"] = "Docker CPU; không có container dự án khác chạy cùng; thời gian chỉ để tham khảo"
    with open(RA, "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")


if __name__ == "__main__":
    main()
