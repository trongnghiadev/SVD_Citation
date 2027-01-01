"""Lời giải thích bằng năng lượng (mục idf² của báo cáo) có đúng ở kho thứ ba và kho thứ tư không?

    python results/xac_nhan/_nang_luong_kho_moi.py --kho ba      # ghi nang_luong_kho_ba.json

Chỉ dùng ma trận từ × tài liệu của kho. Không dùng truy vấn, không dùng nhãn, không chấm gì.
"""
import argparse
import importlib.util
import sys

import numpy as np

sys.path.insert(0, ".")
from src.retrieval import LSA  # noqa: E402
from src.weighting import trong_so_tf_idf  # noqa: E402

CAC_P, NGUONG_CHUNG, SO_TU = (1, 2, 3), 0.05, 50


def nap_mo_dun(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def do(X, idf, df, tu_vung, k):
    """Với mỗi *p*: phần năng lượng của từ chung trong A và A_k, và những từ nặng nhất của A_k."""
    n, ra = X.shape[1], {}
    for p in CAC_P:
        A = trong_so_tf_idf(X, idf ** p)
        y = LSA.hoc(A, k)
        if not y.thong_tin["hoi_tu"]:
            raise SystemExit("S2 chưa hội tụ")
        r = {"so_buoc": int(y.thong_tin["so_buoc"])}
        ek = (y.U ** 2) @ (y.s ** 2)
        for ten, e in (("A", np.asarray(A.multiply(A).sum(axis=1)).ravel()), ("A_k", ek)):
            r[f"ti_le_tu_chung_{ten}"] = round(float(e[df > NGUONG_CHUNG * n].sum() / e.sum()), 4)
        dau = np.argsort(-ek, kind="stable")[:SO_TU]
        r["df_trung_vi_tu_nang"] = round(float(np.median(df[dau]) / n), 4)
        r["tu_nang_nhat"] = [tu_vung[i] for i in dau[:12]]
        ra[str(p)] = r
    return ra


def main(kho):
    m = nap_mo_dun("kho_moi", f"results/kho_{kho}/_kho_{kho}.py")
    ck, _, d = m.nap(kho)
    p = d["p"]
    m1 = ck.chuan_bi(p.tu_kho, p.tu_vung, [["a"]], d["nhan_kho"], d["nhan_kho"][:1], d["k1b"])[2]
    ra = {"mo_ta": "Chỉ dùng kho, không truy vấn, không nhãn", "n": int(m1.n), "so_tu": len(m1.tu_vung), "theo_p": do(m1.X, m1.idf, m1.df, m1.tu_vung, 100)}
    print(kho, ra)
    m.xn.ghi_json(f"results/xac_nhan/nang_luong_kho_{kho}.json", ra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kho", choices=("ba", "tu"), required=True)
    main(ap.parse_args().kho)
