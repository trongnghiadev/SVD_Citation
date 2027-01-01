"""Kho có bài mới: gập thêm (folding-in), cập nhật SVD, hay tính lại từ đầu?

    python results/xac_nhan/_them_bai.py --tap chinh      # ghi them_bai_chinh.json

Coi một phần kho là "cũ": idf và SVD hạng *k* = 100 chỉ học từ phần đó. Bài còn lại là "mới":

- **gập thêm**: giữ nguyên :math:`U_k`, toạ độ bài mới là :math:`U_k^Ta_j` (Deerwester 1990; Berry và cộng sự 1995);
- **cập nhật**: SVD của :math:`[U_k\\Sigma_kV_k^T,\\ D]` cho từng lô ``CO_LO`` bài mới (Zha và Simon 1999), idf vẫn là idf cũ;
- **tính lại**: idf và SVD trên toàn kho, tức L1 hoặc L3 của đề tài.

Ba cách chọn bài mới: ngẫu nhiên (trung bình ba lần bốc), các bài có năm lớn nhất, và trọn các tạp chí chưa từng có.
Chỉ truy vấn **phát triển**, mô tả. BM25 trong bản kết hợp luôn dùng toàn kho.
"""
import argparse
import importlib.util
import sys

import numpy as np

sys.path.insert(0, ".")
from src import evaluation as ev  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.weighting import dem_tf, trong_so_tf_idf  # noqa: E402

SEED, PHAN_CU, CAC_P, CO_LO, SO_LAN = 20270105, (0.5, 0.7, 0.9), (1, 2), 500, 3


def nap_kho_ba():
    spec = importlib.util.spec_from_file_location("kho_ba", "results/kho_ba/_kho_ba.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cap_nhat(U, s, D, k):
    """:math:`U_k,\\Sigma_k` của :math:`[U\\Sigma V^T, D]`, không cần :math:`V`.

    Phần dư :math:`R=D-UW` với :math:`W=U^TD` có :math:`R^TR=D^TD-W^TW=Z\\Lambda Z^T`, nên :math:`R=QT` với
    :math:`Q=RZ\\Lambda^{-1/2}`, :math:`T=\\Lambda^{1/2}Z^T`. Không lúc nào phải tạo ma trận đặc :math:`m\\times n_{moi}`.
    """
    W = np.asarray((D.T @ U).T)
    lam, Z = np.linalg.eigh((D.T @ D).toarray() - W.T @ W)
    giu = lam > 1e-10 * max(1.0, lam[-1])                  # bỏ hướng đã nằm trong không gian cũ
    lam, Z = np.sqrt(lam[giu]), Z[:, giu]
    N = np.block([[np.diag(s), W], [np.zeros((lam.size, s.size)), lam[:, None] * Z.T]])
    a, b, _ = np.linalg.svd(N, full_matrices=False)
    a, b = a[:, :k], b[:k]
    C = Z @ (a[s.size:] / lam[:, None])
    U = U @ (a[:s.size] - W @ C) + D @ C
    if np.abs(U.T @ U - np.eye(U.shape[1])).max() > 1e-6:
        raise SystemExit("U mất trực giao")
    return U, b


def thu_tu(cach, seed, nam, nhan):
    """Hoán vị tài liệu: phần đầu là bài cũ."""
    r = np.random.default_rng(seed)
    n = len(nhan)
    if cach == "ngẫu nhiên":
        return r.permutation(n)
    if cach == "theo năm":
        return np.lexsort((r.random(n), nam))
    ten = sorted(set(nhan))
    hang = dict(zip(ten, r.permutation(len(ten))))
    return np.lexsort((r.random(n), [hang[x] for x in nhan]))


def main(t):
    kb = nap_kho_ba()
    ck, docs, d = kb.nap(t)
    p, K = d["p"], kb.K
    tu_q = p.bien_doi_truy_van(d["tieu_de"])
    kh, lq, m1, m2 = ck.chuan_bi(p.tu_kho, p.tu_vung, tu_q, d["nhan_kho"], d["nhan_q"], d["k1b"])
    X, n, Xq = m1.X.tocsc(), m1.n, dem_tf(tu_q, m1.chi_so, len(m1.tu_vung))
    B, r_bm = chuan_hoa_min_max(m2.diem(m2.bien_doi_truy_van(tu_q))), truy_van_rong(m2, tu_q)
    nhan = [str(x) for x in d["nhan_kho"]]
    nam = np.array([int(docs[x][3]) if str(docs[x][3]).isdigit() else 0 for x in d["kho"]])

    def cham(U, s, A, Aq):
        L = LSA(U, s, np.asarray(A.T @ U) / s)             # cột cũ: đúng v_j; cột mới: folding-in
        D, rong = L.diem(Aq), L.truy_van_rong(Aq)
        h = ket_hop_tuyen_tinh(chuan_hoa_min_max(D), B, kb.ALPHA, da_chuan_hoa=True)
        x, y = ev.chi_so(top_k(D, 100, kh), lq, rong), ev.chi_so(top_k(h, 100, kh), lq, rong & r_bm)
        return {(m, c): v[c] for m, v in (("LSA", x), ("BM25 + LSA", y)) for c in kb.CHI_SO}

    moc = {}
    for mu in CAC_P:
        A = trong_so_tf_idf(m1.X, m1.idf ** mu)
        y = LSA.hoc(A, K, thuat_toan="S4")
        moc[mu] = cham(y.U, y.s, A, trong_so_tf_idf(Xq, m1.idf ** mu))
    ra = {"mo_ta": "Truy vấn phát triển, mô tả; chênh so với tính lại từ đầu, CI 95% bootstrap theo cụm tạp chí", "so_tai_lieu": int(n),
          "tinh_lai": {str(mu): {f"{m} {c}": round(float(v.mean()), 4) for (m, c), v in moc[mu].items()} for mu in CAC_P}, "theo_cach": {}}
    for cach, so_lan in (("ngẫu nhiên", SO_LAN), ("theo năm", 1), ("tạp chí mới", SO_LAN)):
        ra["theo_cach"][cach] = {}
        for f in PHAN_CU:
            gom = {}
            for lan in range(so_lan):
                o = thu_tu(cach, SEED + lan, nam, nhan)
                cu, moi = np.sort(o[:int(round(f * n))]), o[int(round(f * n)):]
                df = np.asarray((X[:, cu] > 0).sum(axis=1)).ravel()
                idf = np.where(df > 0, np.log(len(cu) / np.maximum(df, 1)), 0.0)
                for mu in CAC_P:
                    A, Aq = trong_so_tf_idf(m1.X, idf ** mu).tocsc(), trong_so_tf_idf(Xq, idf ** mu)
                    y = LSA.hoc(A[:, cu].tocsr(), K, thuat_toan="S4")
                    U, s = y.U, y.s
                    for lo in np.array_split(moi, int(np.ceil(len(moi) / CO_LO))):
                        U, s = cap_nhat(U, s, A[:, lo], K)
                    for ten, x in (("gập thêm", cham(y.U, y.s, A, Aq)), ("cập nhật", cham(U, s, A, Aq))):
                        for khoa, v in x.items():
                            gom.setdefault((mu, ten, *khoa), []).append(v)
            o = {}
            for (mu, ten, m, c), v in gom.items():
                v, g = np.mean(v, axis=0), moc[mu][m, c]
                q = ev.bootstrap_cum(v - g, d["nhan_q"])
                o[f"p={mu} {ten} {m} {c}"] = {"tb": round(float(v.mean()), 4), "chenh": round(float((v - g).mean()), 4), "ci": [round(q["duoi"], 4), round(q["tren"], 4)]}
            ra["theo_cach"][cach][str(f)] = o
            print(t, cach, f, {k: (v["tb"], v["chenh"]) for k, v in o.items() if "LSA nDCG" in k or "LSA R@" in k}, flush=True)
    kb.xn.ghi_json(f"results/xac_nhan/them_bai_{t}.json", ra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", choices=("chinh", "mo_rong"), required=True)
    main(ap.parse_args().tap)
