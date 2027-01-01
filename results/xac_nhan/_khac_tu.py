"""LSA có tìm được bài không chung từ nào với truy vấn không? Và phép đo đó có chỉ ra *p* và *k* không?

    python results/xac_nhan/_khac_tu.py --tap chinh      # ghi khac_tu_chinh.json

Với mỗi bài được bốc, chia ngẫu nhiên các từ gốc khác nhau của phần tóm tắt: ``PHAN_HOI`` làm truy vấn, phần còn lại ở trong kho.
Hai phần không chung từ gốc nào, nên TF-IDF và BM25 cho bài đúng điểm 0 theo định nghĩa. SVD học trên kho **đã bỏ** phần truy vấn,
nên không biết hai phần thuộc cùng một bài. Đo tỉ lệ bài đúng nằm trong 100 kết quả đầu (H@100). Không dùng nhãn hay truy vấn của đề tài.
Cạnh đó là nDCG@10 và R@100 thật trên truy vấn **phát triển**, để xem hai thước đo có xếp (p, k) giống nhau không. Chỉ mô tả.
"""
import argparse
import importlib.util
import sys

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

sys.path.insert(0, ".")
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.retrieval import LSA, top_k  # noqa: E402
from src.weighting import dem_tf, trong_so_tf_idf  # noqa: E402

SEED, PHAN_HOI, SO_BAI, IT_NHAT_TU, SO_LAN = 20270106, 0.3, 1000, 20, 2
CAC_P, CAC_K = (1, 2, 3), (25, 50, 75, 100, 150, 200, 300, 400)


def nap_kho_ba():
    spec = importlib.util.spec_from_file_location("kho_ba", "results/kho_ba/_kho_ba.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def tach(Y, seed, so_bai=SO_BAI):
    """(chỉ số bài, truy vấn từ × bài bốc, kho còn lại từ × tài liệu). Từ × tài liệu, CSC; mỗi từ của bài được bốc chỉ ở một phía."""
    r, Y = np.random.default_rng(seed), Y.tocsc()
    q = np.sort(r.choice(np.flatnonzero(np.diff(Y.indptr) >= IT_NHAT_TU), so_bai, replace=False))
    hoi = np.zeros(Y.nnz, dtype=bool)
    for j in q:
        a, b = Y.indptr[j], Y.indptr[j + 1]
        hoi[a + r.permutation(b - a)[:int(round(PHAN_HOI * (b - a)))]] = True
    H, C = Y.copy().astype(float), Y.copy().astype(float)
    H.data[~hoi] = 0
    C.data[hoi] = 0
    H.eliminate_zeros()
    C.eliminate_zeros()
    return q, H[:, q].tocsr(), C.tocsr()


def ti_le_tim_thay(S, q, k=100):
    """Tỉ lệ bài đúng có hạng ≤ k; bằng điểm thì tính hạng xấu nhất."""
    return float(((S >= S[np.arange(len(q)), q][:, None]).sum(axis=1) <= k).mean())


def main(t):
    kb = nap_kho_ba()
    ck, docs, d = kb.nap(t)
    p = d["p"]
    tu_q = p.bien_doi_truy_van(d["tieu_de"])
    kh, lq, m1, _ = ck.chuan_bi(p.tu_kho, p.tu_vung, tu_q, d["nhan_kho"], d["nhan_q"], d["k1b"])
    Xq = dem_tf(tu_q, m1.chi_so, len(m1.tu_vung))
    T = dem_tf([[w for w in pp.tien_xu_ly(docs[x][1], **p.tham_so) if w in m1.chi_so] for x in d["kho"]], m1.chi_so, len(m1.tu_vung)).tocsr()
    Y = (m1.X - T).tocsr()
    Y.eliminate_zeros()
    lan = [tach(Y, SEED + i) for i in range(SO_LAN)]
    for q, H, C in lan:
        if H.multiply(C[:, q]).nnz:
            raise SystemExit("hai phần còn chung từ")
    ra = {"mo_ta": __doc__.splitlines()[0], "so_tai_lieu": int(m1.n), "ngau_nhien": round(100 / m1.n, 4), "so_tu_hoi_trung_vi": float(np.median(np.diff(lan[0][1].tocsc().indptr))), "luoi": []}
    for mu in CAC_P:
        g = m1.idf ** mu
        y, Aq, gom = LSA.hoc(trong_so_tf_idf(m1.X, g), max(CAC_K), thuat_toan="S4"), trong_so_tf_idf(Xq, g), {k: [] for k in CAC_K}
        for q, H, C in lan:
            gc = kb.tl.idf_tu(C) ** mu
            z, Hq = LSA.hoc(trong_so_tf_idf(C, gc), max(CAC_K), thuat_toan="S4"), trong_so_tf_idf(H, gc)
            for k in CAC_K:
                gom[k].append(ti_le_tim_thay(z.cat(k).diem(Hq), q))
        for k in CAC_K:
            l = y.cat(k)
            x = ev.chi_so(top_k(l.diem(Aq), 100, kh), lq, l.truy_van_rong(Aq))
            ra["luoi"].append({"p": mu, "k": k, "H@100": round(float(np.mean(gom[k])), 4), "tung_lan": [round(v, 4) for v in gom[k]], **{s: round(float(x[s].mean()), 4) for s in kb.CHI_SO}})
            print(t, ra["luoi"][-1], flush=True)
    ra["spearman"] = {s: round(float(spearmanr([r["H@100"] for r in ra["luoi"]], [r[s] for r in ra["luoi"]])[0]), 2) for s in kb.CHI_SO}
    ra["spearman_theo_k"] = {str(mu): {s: round(float(spearmanr(*zip(*[(r["H@100"], r[s]) for r in ra["luoi"] if r["p"] == mu]))[0]), 2) for s in kb.CHI_SO} for mu in CAC_P}
    print(t, ra["spearman"], ra["spearman_theo_k"])
    kb.xn.ghi_json(f"results/xac_nhan/khac_tu_{t}.json", ra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", choices=("chinh", "mo_rong"), required=True)
    main(ap.parse_args().tap)
