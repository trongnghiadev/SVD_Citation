"""Đối chiếu S6 (b = 20, q = 18) với số 🔢 0,0005% của bản thăm dò (đề cương 5.6j), trên ma trận thăm dò đã cố định
thứ tự (``_do_s3_s6.ma_tran_tham_do_co_dinh``).

Tách hai nguồn khác biệt có thể có giữa phép đo ngày 8 và bản thăm dò:

1. **Tham chiếu**: bản thăm dò dùng ARPACK (``svds``, tol 1e-12, v0 = seed 0) – ở đây chạy lại đúng lệnh đó và so
   σ với tham chiếu S2 của ``s3_s6.json``.
2. **Cài đặt**: chạy **nguyên văn** hàm ``krylov`` và ``rr`` của ``20_do_huong_toi_uu.py`` (dòng 33–41, 12–13) với
   seed 0, 1, 2 (bản thăm dò lấy trung vị 3 lần chạy với ``default_rng(i)``, i = 0, 1, 2), so với
   ``src.svd.block_krylov`` cùng seed; độ vượt tối ưu tính theo công thức thăm dò
   ``sqrt(fro − Σσ̃²)/sqrt(fro − Σσ²) − 1`` với cả hai tham chiếu.

3. ``--phan-bo``: chỉ chạy ``src.svd.block_krylov`` (b = 20, q = 18) với seed 0–19 và ghi thêm phân bố độ vượt tối ưu
   vào JSON đã có. Bản thăm dò có thứ tự hàng thay đổi giữa các tiến trình, nên "seed i" của nó ứng với một
   Ω Gauss khác của ta; vì các hàng của Ω Gauss độc lập cùng phân bố, ba lần chạy thăm dò tương đương ba lần rút
   Ω khác – phân bố qua nhiều seed cho biết số 🔢 có nằm trong biến thiên ngẫu nhiên không.

Không phải phép đo chính thức. Chạy: ``docker compose run --rm lab python results/svd/_doi_chieu_s6_tham_do.py
[--phan-bo | --thoi-gian]``; ``--thoi-gian`` tách chi phí Rayleigh–Ritz của S6. Ghi ``results/svd/doi_chieu_s6_tham_do.json``.
"""
import json
import sys
import time

import numpy as np
from scipy.sparse.linalg import svds

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
from _do_s3_s6 import ma_tran_tham_do_co_dinh  # noqa: E402
from src.svd import block_krylov  # noqa: E402

TEP = "results/svd/doi_chieu_s6_tham_do.json"


def phan_bo():
    A, _ = ma_tran_tham_do_co_dinh()
    fro = float(A.multiply(A).sum())
    with open("results/svd/s3_s6.json", encoding="utf8") as f:
        s_s2 = np.array(json.load(f)["tham_do_103gb"]["tham_chieu"]["sigma"])
    with open(TEP, encoding="utf8") as f:
        ra = json.load(f)
    v = []
    for sd in range(20):
        r = block_krylov(A, 100, b=20, q=18, seed=sd)
        v.append(float(np.sqrt(fro - (r.s ** 2).sum()) / np.sqrt(fro - (s_s2 ** 2).sum()) - 1))
        print(sd, v[-1], flush=True)
    v = np.array(v)
    trung_vi_3 = np.array([np.median(v[i:i + 3]) for i in range(0, 18, 3)])
    ra["phan_bo_20_seed"] = {"vuot": v.tolist(), "min": float(v.min()), "max": float(v.max()),
                             "trung_binh": float(v.mean()), "do_lech_chuan": float(v.std(ddof=1)),
                             "so_seed_duoi_0_00055_phan_tram": int((v < 5.5e-6).sum()),
                             "trung_vi_tung_nhom_3_seed": trung_vi_3.tolist()}
    with open(TEP, "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")


def thoi_gian():
    """Tách chi phí Rayleigh–Ritz của S6 (b = 20, q = 18, cơ sở 380 cột) trên ma trận thăm dò: QR Householder
    của AᵀK (157.173 × 380, cách của ``src``) so với Gram + eigh (cách của bản thăm dò); mỗi phép 3 lần, trung
    vị. K là cơ sở trực chuẩn ngẫu nhiên cùng cỡ (thời gian QR không phụ thuộc nội dung). Kèm thời gian cả lần
    gọi ``block_krylov`` seed 0 (3 lần)."""
    import scipy.linalg as sl
    A, _ = ma_tran_tham_do_co_dinh()
    K = np.linalg.qr(np.random.default_rng(0).standard_normal((A.shape[0], 380)))[0]
    Y = A.T @ K

    def do(f, lan=3):
        t = []
        for _ in range(lan):
            t0 = time.perf_counter()
            f()
            t.append(time.perf_counter() - t0)
        return {"trung_vi_s": round(float(np.median(t)), 3), "cac_lan_s": [round(x, 3) for x in t]}

    ra_t = {"AtK_kich_thuoc": list(Y.shape),
            "nhan_AtK": do(lambda: A.T @ K),
            "qr_householder_AtK": do(lambda: sl.qr(Y, mode="economic", check_finite=False)),
            "gram_va_eigh": do(lambda: np.linalg.eigh(Y.T @ Y)),
            "block_krylov_ca_lan_goi": do(lambda: block_krylov(A, 100, b=20, q=18, seed=0))}
    print(json.dumps(ra_t, ensure_ascii=False), flush=True)
    with open(TEP, encoding="utf8") as f:
        ra = json.load(f)
    ra["thoi_gian_s6"] = ra_t
    with open(TEP, "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")


def main():
    if "--thoi-gian" in sys.argv:
        thoi_gian()
        return
    if "--phan-bo" in sys.argv:
        phan_bo()
        return
    A, info = ma_tran_tham_do_co_dinh()
    W, Wt = A.T.tocsr(), A                       # W: tài liệu × từ như bản thăm dò
    n, m = W.shape
    k = 100
    fro = float(W.multiply(W).sum())
    with open("results/svd/s3_s6.json", encoding="utf8") as f:
        s_s2 = np.array(json.load(f)["tham_do_103gb"]["tham_chieu"]["sigma"])
    t = time.perf_counter()
    s_ar = np.sort(svds(W, k=k, return_singular_vectors=False, tol=1e-12,
                        v0=np.random.default_rng(0).standard_normal(m)))[::-1]
    t_ar = time.perf_counter() - t

    orth = lambda X: np.linalg.qr(X)[0]  # noqa: E731

    def rr(V):                                   # nguyên văn bản thăm dò
        Y = W @ V
        w = np.linalg.eigvalsh(Y.T @ Y)[::-1][:k]
        return np.sqrt(np.maximum(w, 0))

    def krylov(b, q, r):                         # nguyên văn bản thăm dò
        X = orth(Wt @ r.standard_normal((n, b)))
        B = X
        for _ in range(q):
            X = Wt @ (W @ X)
            for _ in range(2):
                X = X - B @ (B.T @ X)
            X = orth(X)
            B = np.hstack([B, X])
        return rr(B)

    def vuot(s, ref):
        return float(np.sqrt(fro - (s ** 2).sum()) / np.sqrt(fro - (ref ** 2).sum()) - 1)

    ra = {"mo_ta": __doc__.split("\n\n")[0], "sha256_csr_W": info["sha256_csr_W"],
          "arpack": {"thoi_gian_s": round(t_ar, 1),
                     "lech_sigma_so_S2_lon_nhat": float(np.max(np.abs(s_ar - s_s2) / s_s2)),
                     "lech_tong_binh_phuong_tuong_doi": float((s_ar ** 2).sum() / (s_s2 ** 2).sum() - 1)},
          "theo_seed": []}
    for sd in (0, 1, 2):
        s_td = krylov(20, 18, np.random.default_rng(sd))
        r = block_krylov(A, k, b=20, q=18, seed=sd)
        ra["theo_seed"].append({
            "seed": sd,
            "ma_tham_do": {"vuot_S2": vuot(s_td, s_s2), "vuot_ARPACK": vuot(s_td, s_ar),
                           "sigma_lech_S2": float(np.max(1 - s_td / s_s2))},
            "src_block_krylov": {"vuot_S2": vuot(r.s, s_s2), "vuot_ARPACK": vuot(r.s, s_ar),
                                 "sigma_lech_S2": float(np.max(1 - r.s / s_s2))},
            "lech_sigma_hai_ma": float(np.max(np.abs(s_td - r.s) / r.s))})
        print(json.dumps(ra["theo_seed"][-1]), flush=True)
    for nguon in ("ma_tham_do", "src_block_krylov"):
        ra[f"trung_vi_3_seed_{nguon}"] = {x: float(np.median([d[nguon][x] for d in ra["theo_seed"]]))
                                          for x in ("vuot_S2", "vuot_ARPACK", "sigma_lech_S2")}
    print(json.dumps(ra, ensure_ascii=False, indent=1))
    with open(TEP, "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
