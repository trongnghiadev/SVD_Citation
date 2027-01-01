"""Chọn số mũ p của idf mà không dùng nhãn: tiêu đề của một bài có tìm lại được tóm tắt của chính bài đó không?

    python results/xac_nhan/_tim_lai.py --tap chinh      # ghi tim_lai_chinh.json

Ma trận tf×idf^p lập **chỉ từ tóm tắt** của kho (bỏ các từ đến từ tiêu đề); truy vấn là tiêu đề của 1.000 bài rút ngẫu nhiên từ
kho. Mỗi truy vấn có đúng một đáp án nên không cần tên tạp chí hay người chấm, và không đụng tới truy vấn phát triển hay kiểm
thử. Hạng của đáp án tính cả các bài bằng điểm (trường hợp xấu nhất). Phép đo này thiên về khớp từ nên nó luôn thích *k* lớn: dùng
để so các *p* ở cùng *k*, không dùng để chọn *k*.
"""
import argparse
import importlib.util
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.retrieval import LSA  # noqa: E402
from src.weighting import dem_tf, trong_so_tf_idf  # noqa: E402

CAC_P = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
CAC_K = (50, 100)
SO_TRUY_VAN, SEED = 1000, 20270101
IT_NHAT = (3, 10)                          # tiêu đề còn ít nhất 3 từ, tóm tắt còn ít nhất 10 từ


def hang_dap_an(S, dap_an):
    """Hạng (từ 1) của cột ``dap_an[i]`` trong hàng *i* của ``S``; các cột bằng điểm đều tính là đứng trước."""
    S = np.asarray(S)
    d = S[np.arange(len(dap_an)), dap_an]
    return (S >= d[:, None]).sum(axis=1)


def idf_tu(Y):
    """:math:`\\ln(n/df)` của từng hàng; ``Y`` là từ × tài liệu dạng CSR, từ không có trong tài liệu nào cho 0."""
    df = np.diff(Y.indptr)
    return np.where(df > 0, np.log(Y.shape[1] / np.maximum(df, 1)), 0.0)


def main(t):
    spec = importlib.util.spec_from_file_location("xn", "results/xac_nhan/_xac_nhan.py")
    xn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xn)
    docs = dt.doc_ban_ghi(dt.DOCS)
    d = xn.nap(xn.nap_ma_khoa(), docs, t, "phat_trien")
    p, tieu_de = d["p"], [docs[x][1] for x in d["kho"]]
    if len(tieu_de) != len(p.tu_kho):
        raise SystemExit("danh sách kho lệch ma trận")
    chi_so = {w: i for i, w in enumerate(p.tu_vung)}
    T = dem_tf([[w for w in pp.tien_xu_ly(x, **p.tham_so) if w in chi_so] for x in tieu_de], chi_so, len(chi_so)).tocsr()
    X = dem_tf(p.tu_kho, chi_so, len(chi_so)).tocsr()
    Y = (X - T).tocsr()
    if Y.data.min() < 0:
        raise SystemExit("tiêu đề không phải phần đầu của tài liệu")
    Y.eliminate_zeros()
    n = Y.shape[1]
    so_tu = [np.asarray(M.sum(axis=0)).ravel() for M in (T, Y)]
    duoc = np.flatnonzero((so_tu[0] >= IT_NHAT[0]) & (so_tu[1] >= IT_NHAT[1]))
    q = np.sort(np.random.default_rng(SEED).choice(duoc, SO_TRUY_VAN, replace=False))
    df = np.diff(Y.indptr)                  # Y là từ × tài liệu, dạng CSR: mỗi hàng một từ
    idf = idf_tu(Y)
    ra = {"mo_ta": "Tiêu đề tìm lại tóm tắt của chính nó; không dùng nhãn tạp chí", "n": n, "so_truy_van": len(q), "seed": SEED, "theo_p": {}}
    nguoc, nhan = {}, [d["nhan_kho"][i] for i in q]
    for mu in CAC_P:
        g = np.where(df > 0, idf ** mu, 0.0)
        lsa = LSA.hoc(trong_so_tf_idf(Y, g), max(CAC_K), thuat_toan="S4")
        for k in CAC_K:
            h = hang_dap_an(lsa.cat(k).diem(trong_so_tf_idf(sp.csr_matrix(T[:, q]), g)), q)
            nguoc[mu, k] = 1.0 / h
            ra["theo_p"].setdefault(f"{mu:g}", {})[str(k)] = {"MRR": round(float((1 / h).mean()), 4), "R@10": round(float((h <= 10).mean()), 4)}
        print(t, mu, ra["theo_p"][f"{mu:g}"], flush=True)
    ra["MRR p = 2 trừ p = 1"] = {}
    for k in CAC_K:
        x = nguoc[2.0, k] - nguoc[1.0, k]
        c = ev.bootstrap_cum(x, nhan)
        ra["MRR p = 2 trừ p = 1"][str(k)] = {"chenh": round(float(x.mean()), 4), "ci": [round(c["duoi"], 4), round(c["tren"], 4)]}
    print(ra["MRR p = 2 trừ p = 1"])
    xn.ghi_json(f"results/xac_nhan/tim_lai_{t}.json", ra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", choices=("chinh", "mo_rong"), required=True)
    main(ap.parse_args().tap)
