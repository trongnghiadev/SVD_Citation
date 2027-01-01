"""Truy vấn ngắn: kết quả có phụ thuộc việc truy vấn là một tiêu đề đầy đủ không? Và α có chọn được không cần nhãn không?

    python results/xac_nhan/_truy_van_ngan.py --tap chinh      # ghi truy_van_ngan_chinh.json

Giữ ngẫu nhiên *m* từ gốc khác nhau của mỗi tiêu đề (*m* = 2, 3, 5), chỉ tính từ có trong từ vựng. Truy vấn **phát triển**,
kho, tham số và mã chấm như ``results/kho_ba/_kho_ba.py``. Phần α: MRR của bài kiểm "tiêu đề tìm lại tóm tắt"
(``_tim_lai.py``) cho bản kết hợp BM25 + L3, cạnh chất lượng thật. Chỉ mô tả.
"""
import argparse
import importlib.util
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, ".")
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.weighting import BM25, TfIdf, dem_tf, trong_so_tf_idf  # noqa: E402

SEED, CAC_M, CAC_ALPHA = 20270103, (2, 3, 5), [round(a / 10, 1) for a in range(11)]
CAP = (("H2", "T2"), ("H4", "H2"), ("L3", "L1"))


def cat_ngan(tu_q, tu_vung, m, seed=SEED):
    """Mỗi truy vấn giữ tối đa ``m`` từ khác nhau, có trong từ vựng, chọn ngẫu nhiên."""
    r, co = np.random.default_rng(seed), set(tu_vung)
    ra = []
    for t in tu_q:
        x = sorted(set(t) & co)
        ra.append([x[i] for i in sorted(r.permutation(len(x))[:m])])
    return ra


class CatNgan:
    """Bọc tiền xử lý: truy vấn bị cắt còn ``m`` từ, mọi thứ khác giữ nguyên."""

    def __init__(self, p, m):
        self.tu_kho, self.tu_vung, self.p, self.m = p.tu_kho, p.tu_vung, p, m

    def bien_doi_truy_van(self, x):
        return cat_ngan(self.p.bien_doi_truy_van(x), self.tu_vung, self.m)


def nap_kho_ba():
    spec = importlib.util.spec_from_file_location("kho_ba", "results/kho_ba/_kho_ba.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def theo_alpha(kb, ck, docs, d):
    p, tl = d["p"], kb.tl
    tu_q = p.bien_doi_truy_van(d["tieu_de"])
    kh, lq, m1, m2 = ck.chuan_bi(p.tu_kho, p.tu_vung, tu_q, d["nhan_kho"], d["nhan_q"], d["k1b"])
    Xq = dem_tf(tu_q, m1.chi_so, len(m1.tu_vung))
    lsa, Aq = LSA.hoc(trong_so_tf_idf(m1.X, m1.idf ** 2), kb.K, thuat_toan="S4"), trong_so_tf_idf(Xq, m1.idf ** 2)
    L, B, rong = chuan_hoa_min_max(lsa.diem(Aq)), chuan_hoa_min_max(m2.diem(m2.bien_doi_truy_van(tu_q))), lsa.truy_van_rong(Aq) & truy_van_rong(m2, tu_q)
    # kho chỉ gồm tóm tắt; truy vấn là tiêu đề của chính các bài trong kho
    tu_td = [[w for w in pp.tien_xu_ly(docs[x][1], **p.tham_so) if w in m1.chi_so] for x in d["kho"]]
    T = dem_tf(tu_td, m1.chi_so, len(m1.tu_vung)).tocsr()
    Y = (m1.X - T).tocsr()
    Y.eliminate_zeros()
    so_tu = [np.asarray(M.sum(axis=0)).ravel() for M in (T, Y)]
    q = np.sort(np.random.default_rng(tl.SEED).choice(np.flatnonzero((so_tu[0] >= tl.IT_NHAT[0]) & (so_tu[1] >= tl.IT_NHAT[1])), tl.SO_TRUY_VAN, replace=False))
    gy = tl.idf_tu(Y) ** 2
    ly = LSA.hoc(trong_so_tf_idf(Y, gy), kb.K, thuat_toan="S4")
    Yc, ten = Y.tocsc(), m1.tu_vung
    tu_tt = [[ten[i] for i, c in zip(Yc.indices[a:b], Yc.data[a:b]) for _ in range(int(c))] for a, b in zip(Yc.indptr, Yc.indptr[1:])]
    by = BM25.tu_tf_idf(TfIdf().hoc(tu_tt, sorted({w for t in tu_tt for w in t})))
    by.dat_tham_so(*d["k1b"])
    Ly, By = chuan_hoa_min_max(ly.diem(trong_so_tf_idf(sp.csr_matrix(T[:, q]), gy))), chuan_hoa_min_max(by.diem(by.bien_doi_truy_van([tu_td[i] for i in q])))
    ra = []
    for a in CAC_ALPHA:
        x = ev.chi_so(top_k(ket_hop_tuyen_tinh(L, B, a, da_chuan_hoa=True), 100, kh), lq, rong)
        h = tl.hang_dap_an(ket_hop_tuyen_tinh(Ly, By, a, da_chuan_hoa=True), q)
        ra.append({"alpha": a, "MRR": round(float((1 / h).mean()), 4), **{s: round(float(x[s].mean()), 4) for s in kb.CHI_SO}})
    return ra


def main(t):
    kb = nap_kho_ba()
    ck, docs, d = kb.nap(t)
    ra = {"mo_ta": "Truy vấn phát triển, mô tả; CI 95% bootstrap theo cụm tạp chí", "theo_so_tu": {}}
    for m in (*CAC_M, None):
        x, _ = kb.cham_mot(ck, {**d, "p": CatNgan(d["p"], m)} if m else d, [kb.MT["L1"], kb.MT["L3"]])
        lay = {n: x[kb.khoa_pp(n)] for n in ("T2", "L1", "H2", "L3", "H4")}
        o = {"trung_binh": {n: {s: round(float(v[s].mean()), 4) for s in kb.CHI_SO} for n, v in lay.items()}, "chenh": {}}
        for a, b in CAP:
            for s in kb.CHI_SO:
                c = ev.bootstrap_cum(lay[a][s] - lay[b][s], d["nhan_q"])
                o["chenh"][f"{a} − {b} {s}"] = {"chenh": round(float((lay[a][s] - lay[b][s]).mean()), 4), "ci": [round(c["duoi"], 4), round(c["tren"], 4)]}
        ra["theo_so_tu"][str(m or "đủ")] = o
        print(t, m, o["trung_binh"], flush=True)
    ra["theo_alpha"] = theo_alpha(kb, ck, docs, d)
    moc = ra["theo_so_tu"]["đủ"]["trung_binh"]["H4"]
    if any(abs(next(r for r in ra["theo_alpha"] if r["alpha"] == kb.ALPHA)[s] - moc[s]) > 1.0001e-4 for s in kb.CHI_SO):
        raise SystemExit("α = 0,5 phải trùng H4")
    print(t, ra["theo_alpha"])
    kb.xn.ghi_json(f"results/xac_nhan/truy_van_ngan_{t}.json", ra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", choices=("chinh", "mo_rong"), required=True)
    main(ap.parse_args().tap)
