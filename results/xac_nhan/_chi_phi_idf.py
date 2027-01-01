"""idf² làm SVD dễ hay khó tính hơn? Phổ của ma trận và số bước Golub–Kahan–Lanczos (S2) theo số mũ *p* của idf.

    python results/xac_nhan/_chi_phi_idf.py --tap chinh      # ghi chi_phi_idf_chinh.json

Chỉ dùng kho, không dùng truy vấn. Đếm số bước thay vì đo giây, nên không phụ thuộc máy đang bận hay rảnh.
"""
import argparse
import importlib.util
import sys

sys.path.insert(0, ".")
from src.retrieval import LSA  # noqa: E402
from src.weighting import trong_so_tf_idf  # noqa: E402

CAC_P, CAC_K = (1, 2, 3), (50, 100)


def main(t):
    spec = importlib.util.spec_from_file_location("kho_ba", "results/kho_ba/_kho_ba.py")
    kb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kb)
    ck, _, d = kb.nap(t)
    p = d["p"]
    m1 = ck.chuan_bi(p.tu_kho, p.tu_vung, [["a"]], d["nhan_kho"], d["nhan_kho"][:1], d["k1b"])[2]
    ra = {}
    for mu in CAC_P:
        A, o = trong_so_tf_idf(m1.X, m1.idf ** mu), {}
        for k in CAC_K:
            y = LSA.hoc(A, k)
            if not y.thong_tin["hoi_tu"]:
                raise SystemExit("S2 chưa hội tụ")
            o[str(k)] = {"so_buoc": int(y.thong_tin["so_buoc"]), "sigma_1": round(float(y.s[0]), 3), "sigma_k": round(float(y.s[-1]), 3),
                         "nang_luong_giu": round(float((y.s ** 2).sum() / A.multiply(A).sum()), 4)}
        ra[str(mu)] = o
        print(t, mu, o, flush=True)
    kb.xn.ghi_json(f"results/xac_nhan/chi_phi_idf_{t}.json", {"mo_ta": "Số bước S2 và phổ theo số mũ p của idf", "theo_p": ra})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", choices=("chinh", "mo_rong"), required=True)
    main(ap.parse_args().tap)
