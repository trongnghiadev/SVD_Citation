"""idf² giúp qua đâu: không gian con mà SVD chọn, hay cách cân từ khi tính cosine?

    python results/xac_nhan/_tach_mu.py --tap chinh      # ghi tach_mu_chinh.json

Chỉ truy vấn **phát triển**, mô tả. Gọi :math:`A^{(p)}` là ma trận tf×idf^p đã chuẩn hoá cột và :math:`U^{(a)}_k` là *k* vector
kỳ dị trái đầu của :math:`A^{(a)}`. Điểm là cosine giữa :math:`U_k^{(a)T}q^{(b)}` và các cột của :math:`U_k^{(a)T}A^{(b)}`:
*a* quyết định không gian con, *b* quyết định trọng số của từ khi chiếu. *a* = *b* = 1 là LSA gốc, *a* = *b* = 2 là LSA trên
tf×idf². Đối chứng: cosine của chính :math:`A^{(b)}`, không có SVD (*b* = 1 là T1).
"""
import argparse
import importlib.util
import sys

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src.retrieval import LSA, top_k  # noqa: E402
from src.weighting import dem_tf, trong_so_tf_idf  # noqa: E402


def cosine_cot(D, Q):
    """Cosine giữa mọi cột của ``Q`` và mọi cột của ``D`` (truy vấn × tài liệu); cột 0 cho 0."""
    def chuan(M):
        n = np.linalg.norm(M, axis=0)
        return M / np.where(n > 0, n, 1.0)
    return chuan(np.asarray(Q)).T @ chuan(np.asarray(D))


def main(t):
    spec = importlib.util.spec_from_file_location("xn", "results/xac_nhan/_xac_nhan.py")
    xn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xn)
    ck = xn.nap_ma_khoa()
    d = xn.nap(ck, dt.doc_ban_ghi(dt.DOCS), t, "phat_trien")
    tu_q = d["p"].bien_doi_truy_van(d["tieu_de"])
    kh, lq, m1, _ = ck.chuan_bi(d["p"].tu_kho, d["p"].tu_vung, tu_q, d["nhan_kho"], d["nhan_q"], (d["c"]["T2"]["k1"], d["c"]["T2"]["b"]))
    Xq = dem_tf(tu_q, m1.chi_so, len(m1.tu_vung))
    rong = np.asarray(Xq.sum(axis=0)).ravel() == 0
    A = {p: (trong_so_tf_idf(m1.X, m1.idf ** p), trong_so_tf_idf(Xq, m1.idf ** p)) for p in (1, 2)}
    U = {a: xn.khong_gian(t, ten, xn.K_COT, lambda a=a: LSA.hoc(A[a][0], xn.K_COT))[0] for a, ten in ((1, "idf_h2"), (2, "idf2"))}
    x = {f"không SVD, {b}": ev.chi_so(top_k(np.asarray((A[b][1].T @ A[b][0]).todense()), 100, kh), lq, rong) for b in (1, 2)}
    for a in (1, 2):
        for b in (1, 2):
            x[f"{a}, {b}"] = ev.chi_so(top_k(cosine_cot((A[b][0].T @ U[a]).T, (A[b][1].T @ U[a]).T), 100, kh), lq, rong)
    ra = {"mo_ta": "Truy vấn phát triển, mô tả; khoá 'a, b': không gian con từ idf^a, trọng số khi chiếu idf^b", "k": xn.K_COT,
          "trung_binh": {k: [round(float(v[s].mean()), 4) for s in xn.CHI_SO] for k, v in x.items()}, "chenh": {}}
    for ten, c, g in (("không SVD: idf² − idf", "không SVD, 2", "không SVD, 1"), ("LSA: idf² − idf", "2, 2", "1, 1"), ("chỉ đổi không gian con", "2, 1", "1, 1"),
                      ("chỉ đổi trọng số khi chiếu", "1, 2", "1, 1")):
        ra["chenh"][ten] = {}
        for s in xn.CHI_SO:
            q = ev.bootstrap_cum(x[c][s] - x[g][s], d["nhan_q"])
            ra["chenh"][ten][s] = {"chenh": round(float((x[c][s] - x[g][s]).mean()), 4), "ci": [round(q["duoi"], 4), round(q["tren"], 4)]}
    ra["tu_nang_nhat"] = {}
    for p in (1, 2):                            # năng lượng của từ i trong A^(p) là tổng bình phương hàng i
        e = np.asarray(A[p][0].multiply(A[p][0]).sum(axis=1)).ravel()
        o = np.argsort(-e, kind="stable")[:50]
        ra["tu_nang_nhat"][str(p)] = {"muoi_tu": [m1.tu_vung[i] for i in o[:10]], "ti_le_tai_lieu_trung_vi_50_tu": round(float(np.median(m1.df[o]) / m1.n), 4)}
    cu = xn.doc_json("results/kiem_thu/tong_hop_kiem_thu.json")["phat_trien"][t]["phuong_phap"]["T1"]
    z = np.load(f"results/xac_nhan/pt_{t}_chinh.npz")
    moc = {"không SVD, 1": [cu[s]["tb"] for s in xn.CHI_SO], "2, 2": [float(z[f"LB|tap_chi|{s}"].mean()) for s in xn.CHI_SO]}
    lech = max(abs(ra["trung_binh"][k][j] - round(v[j], 4)) for k, v in moc.items() for j in (0, 1))
    if lech > 1.0001e-4:
        raise SystemExit(f"lệch T1 chính thức hoặc LB {lech}: {ra['trung_binh']} {moc}")
    print(t, "đối chiếu đạt", ra["trung_binh"], ra["chenh"])
    xn.ghi_json(f"results/xac_nhan/tach_mu_{t}.json", ra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", choices=("chinh", "mo_rong"), required=True)
    main(ap.parse_args().tap)
