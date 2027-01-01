"""Chọn cách lập ma trận trước SVD mà không dùng nhãn: phép đo "tiêu đề tìm lại tóm tắt" có xếp đúng thứ tự các ma trận không?

    python results/xac_nhan/_chon_khong_nhan.py --tap chinh      # ghi chon_khong_nhan_chinh.json

Lưới 18 ma trận: dạng tần số (thô, 1 + ln tf, có/không) × số mũ *p* của idf (1, 2, 3) × mức chuẩn hoá độ dài β (chia cột cho
:math:`\\|a_j\\|^\\beta`, β = 1 là quy trình của đề tài, β = 0,5 để bài dài nặng hơn trong :math:`\\|A\\|_F^2`), *k* = 100.
Với mỗi ma trận: (a) MRR không nhãn như ``_tim_lai.py``; (b) chất lượng thật trên truy vấn **phát triển**, nhãn cùng tạp chí. Rồi
tính tương quan hạng Spearman giữa (a) và (b). Chỉ mô tả.
"""
import argparse
import importlib.util
import sys

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.weighting import dem_tf, trong_so_tf_idf  # noqa: E402

DANG_TF = {"thô": lambda v: v, "1 + ln tf": lambda v: 1 + np.log(v), "có/không": np.ones_like}
CAC_P, CAC_BETA = (1, 2, 3), (0.5, 1.0)


def nap(ten):
    spec = importlib.util.spec_from_file_location(ten, f"results/xac_nhan/_{ten}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def trong_so(X, idf_p, dang, beta):
    """:math:`\\mathrm{diag}(idf^p)\\,f(X)` (từ × tài liệu), mỗi cột chia cho độ dài mũ ``beta``; cột 0 giữ 0."""
    A = X.copy().astype(np.float64)
    A.data = DANG_TF[dang](A.data)
    A = (sp.diags(idf_p) @ A).tocsr()
    n = np.sqrt(np.asarray(A.multiply(A).sum(axis=0)).ravel())
    return (A @ sp.diags(np.where(n > 0, np.where(n > 0, n, 1.0) ** -beta, 0.0))).tocsr()


def main(t):
    xn, tl = nap("xac_nhan"), nap("tim_lai")
    docs, ck = dt.doc_ban_ghi(dt.DOCS), xn.nap_ma_khoa()
    d = xn.nap(ck, docs, t, "phat_trien")
    p = d["p"]
    tu_q = p.bien_doi_truy_van(d["tieu_de"])
    kh, lq, m1, m2 = ck.chuan_bi(p.tu_kho, p.tu_vung, tu_q, d["nhan_kho"], d["nhan_q"], (d["c"]["T2"]["k1"], d["c"]["T2"]["b"]))
    Bn, r_bm, Xq = chuan_hoa_min_max(m2.diem(m2.bien_doi_truy_van(tu_q))), truy_van_rong(m2, tu_q), dem_tf(tu_q, m1.chi_so, len(m1.tu_vung))
    T = dem_tf([[w for w in pp.tien_xu_ly(docs[x][1], **p.tham_so) if w in m1.chi_so] for x in d["kho"]], m1.chi_so, len(m1.tu_vung)).tocsr()
    Y = (m1.X - T).tocsr()
    Y.eliminate_zeros()
    so_tu = [np.asarray(M.sum(axis=0)).ravel() for M in (T, Y)]
    q = np.sort(np.random.default_rng(tl.SEED).choice(np.flatnonzero((so_tu[0] >= tl.IT_NHAT[0]) & (so_tu[1] >= tl.IT_NHAT[1])), tl.SO_TRUY_VAN, replace=False))
    Tq, idf_y = sp.csr_matrix(T[:, q]), tl.idf_tu(Y)
    if abs(trong_so(m1.X, m1.idf, "1 + ln tf", 1.0) - m1.A).max() > 1e-12 or abs(trong_so(m1.X, m1.idf ** 2, "1 + ln tf", 1.0) - trong_so_tf_idf(m1.X, m1.idf ** 2)).max() > 1e-12:
        raise SystemExit("β = 1 với 1 + ln tf phải trùng ma trận của đề tài")
    dong = []
    for dang in DANG_TF:
        for mu in CAC_P:
            for beta in CAC_BETA:
                g, gy = m1.idf ** mu, idf_y ** mu
                lsa, Aq = LSA.hoc(trong_so(m1.X, g, dang, beta), xn.K_COT, thuat_toan="S4"), trong_so(Xq, g, dang, 1.0)
                L, rong = lsa.diem(Aq), lsa.truy_van_rong(Aq)
                x = ev.chi_so(top_k(L, 100, kh), lq, rong)
                h = ev.chi_so(top_k(ket_hop_tuyen_tinh(chuan_hoa_min_max(L), Bn, xn.ALPHA, da_chuan_hoa=True), 100, kh), lq, rong & r_bm)
                ly = LSA.hoc(trong_so(Y, gy, dang, beta), xn.K_COT, thuat_toan="S4")
                hang = tl.hang_dap_an(ly.diem(trong_so(Tq, gy, dang, 1.0)), q)
                dong.append({"tf": dang, "p": mu, "beta": beta, "MRR": round(float((1 / hang).mean()), 4),
                             "LSA": [round(float(x[s].mean()), 4) for s in xn.CHI_SO], "H": [round(float(h[s].mean()), 4) for s in xn.CHI_SO]})
                print(t, dong[-1], flush=True)
    mrr = [r["MRR"] for r in dong]
    ra = {"mo_ta": "MRR không dùng nhãn; LSA và BM25 + LSA trên truy vấn phát triển, mô tả", "k": xn.K_COT, "luoi": dong,
          "spearman": {f"{m} {s}": round(float(spearmanr(mrr, [r[m][j] for r in dong])[0]), 2) for m in ("LSA", "H") for j, s in enumerate(xn.CHI_SO)}}
    goc = next(r for r in dong if (r["tf"], r["p"], r["beta"]) == ("1 + ln tf", 2, 1.0))
    z = np.load(f"results/xac_nhan/pt_{t}_chinh.npz")
    if max(abs(goc["LSA"][j] - round(float(z[f"LB|tap_chi|{s}"].mean()), 4)) for j, s in enumerate(xn.CHI_SO)) > 1.0001e-4:
        raise SystemExit("lệch số đã có của LB")
    print(t, ra["spearman"])
    xn.ghi_json(f"results/xac_nhan/chon_khong_nhan_{t}.json", ra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", choices=("chinh", "mo_rong"), required=True)
    main(ap.parse_args().tap)
