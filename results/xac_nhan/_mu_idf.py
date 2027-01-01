"""Số mũ p của idf trong ma trận tf×idf^p: ma trận hạng k dành năng lượng cho loại từ nào, và chất lượng tìm kiếm.

    python results/xac_nhan/_mu_idf.py --tap chinh      # ghi mu_idf_chinh.json

Chỉ truy vấn **phát triển**, mô tả. p = 1 là L1 của đề tài, p = 2 là LB. Với :math:`A_{ij}=(1+\\ln tf_{ij})\\,idf_i^p`
(chuẩn hoá cột) và :math:`A_k=U_k\\Sigma_kV_k^T`, năng lượng của từ :math:`i` là :math:`\\|A_{i,:}\\|^2` trong :math:`A` và
:math:`\\sum_{l\\le k}\\sigma_l^2U_{il}^2` trong :math:`A_k`.
"""
import argparse
import importlib.util
import sys

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.weighting import dem_tf, trong_so_tf_idf  # noqa: E402

CAC_P = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
CAC_K = (50, 100, 150, 200, 300)
NGUONG_CHUNG = 0.05                         # từ "chung": có trong hơn 5% số tài liệu


def nap_xn():
    spec = importlib.util.spec_from_file_location("xn", "results/xac_nhan/_xac_nhan.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def nang_luong_tu(A, lsa=None):
    """Năng lượng theo từng từ của ``A`` (từ × tài liệu), hoặc của :math:`A_k` nếu có ``lsa``."""
    if lsa is None:
        return np.asarray(A.multiply(A).sum(axis=1)).ravel()
    return (lsa.U ** 2) @ (lsa.s ** 2)


def main(t):
    xn = nap_xn()
    ck = xn.nap_ma_khoa()
    d = xn.nap(ck, dt.doc_ban_ghi(dt.DOCS), t, "phat_trien")
    tu_q = d["p"].bien_doi_truy_van(d["tieu_de"])
    kh, lq, m1, m2 = ck.chuan_bi(d["p"].tu_kho, d["p"].tu_vung, tu_q, d["nhan_kho"], d["nhan_q"], (d["c"]["T2"]["k1"], d["c"]["T2"]["b"]))
    Bn, r_bm = chuan_hoa_min_max(m2.diem(m2.bien_doi_truy_van(tu_q))), truy_van_rong(m2, tu_q)
    Xq = dem_tf(tu_q, m1.chi_so, len(m1.tu_vung))
    n = m1.n
    ra = {"mo_ta": "Truy vấn phát triển, mô tả", "n": n, "theo_p": {}, "theo_k": {}}

    def cham(lsa, Aq):
        S, rong = lsa.diem(Aq), lsa.truy_van_rong(Aq)
        x = ev.chi_so(top_k(S, 100, kh), lq, rong)
        h = ev.chi_so(top_k(ket_hop_tuyen_tinh(chuan_hoa_min_max(S), Bn, xn.ALPHA, da_chuan_hoa=True), 100, kh), lq, rong & r_bm)
        return {m: [round(float(v[s].mean()), 4) for s in xn.CHI_SO] for m, v in (("LSA", x), ("H", h))}

    for p in CAC_P:
        g = np.where(m1.df > 0, m1.idf ** p, 0.0)
        A, Aq = trong_so_tf_idf(m1.X, g), trong_so_tf_idf(Xq, g)
        lsa = LSA.hoc(A, max(CAC_K) if p in (1.0, 2.0) else xn.K_COT)
        if not lsa.thong_tin["hoi_tu"]:
            raise SystemExit("S2 chưa hội tụ")
        if p in (1.0, 2.0):
            ra["theo_k"][f"{p:g}"] = {str(k): cham(lsa.cat(k), Aq) for k in CAC_K}
            lsa = lsa.cat(xn.K_COT)
        r = {"giu_lai": round(float((lsa.s ** 2).sum() / nang_luong_tu(A).sum()), 4), **cham(lsa, Aq)}
        for ten, e in (("A", nang_luong_tu(A)), ("A_k", nang_luong_tu(A, lsa))):
            r[f"ti_le_tu_chung_{ten}"] = round(float(e[m1.df > NGUONG_CHUNG * n].sum() / e.sum()), 4)
        ra["theo_p"][f"{p:g}"] = r
        print(t, p, r, flush=True)
    ra["so_tu_chung"] = int((m1.df > NGUONG_CHUNG * n).sum())
    ra["so_tu"] = len(m1.tu_vung)
    cu = xn.doc_json("results/kiem_thu/tong_hop_kiem_thu.json")["phat_trien"][t]["phuong_phap"]["H2"]
    lech = max(abs(ra["theo_p"]["1"]["H"][j] - round(cu[s]["tb"], 4)) for j, s in enumerate(xn.CHI_SO))
    if lech > 1.0001e-4:
        raise SystemExit(f"p = 1 lệch H2 chính thức {lech}")
    xn.ghi_json(f"results/xac_nhan/mu_idf_{t}.json", ra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", choices=("chinh", "mo_rong"), required=True)
    main(ap.parse_args().tap)
