"""Đối chiếu số 🔢 90/100 trên ma trận thăm dò (tiêu đề 103 GB đã gộp), mỗi lần chạy là một tiến trình mới.

Mỗi lần chạy: dựng lại W bằng mã thăm dò (``_do_s2.ma_tran_tham_do``), chạy **nguyên văn** hàm ``gkl`` của bản
thăm dò (``20_do_huong_toi_uu.py``, dòng 43–54, 71; nhánh không tái trực giao) và
``src.svd.golub_kahan_lanczos`` với cùng v₁ (seed 0), 400 bước không tái trực giao. Ghi thêm một bản ghi vào
``results/svd/doi_chieu_tham_do_ma.json`` gồm: số cặp trùng (định nghĩa thăm dò) của cả hai mã, α, β của hai mã
có giống từng bit không, SHA-256 của CSR của W (indptr, indices, data), ‖W‖_F², α₄₀₀. Mục đích: kiểm tra xem
số đếm có đổi giữa các tiến trình không và vì sao; không phải phép đo chính thức.

Chạy (mỗi lệnh một tiến trình): ``docker compose run --rm lab python results/svd/_doi_chieu_tham_do_ma.py``;
``--xoa`` để bắt đầu lại danh sách.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
from _do_s2 import ma_tran_tham_do  # noqa: E402
from src.svd import golub_kahan_lanczos, phan_tich_sigma_ma  # noqa: E402

TEP = "results/svd/doi_chieu_tham_do_ma.json"
J = 400


def gkl_tham_do(W, Wt, r):
    """Chép từ 20_do_huong_toi_uu.py (nhánh tai=False), chỉ bỏ bộ đếm."""
    n, m = W.shape
    U = np.zeros((n, J)); V = np.zeros((m, J + 1)); v = r.standard_normal(m); V[:, 0] = v / np.linalg.norm(v)
    a = np.zeros(J); b = np.zeros(J)
    for i in range(J):
        u = W @ V[:, i] - (b[i - 1] * U[:, i - 1] if i else 0)
        a[i] = np.linalg.norm(u); U[:, i] = u / a[i]; v = Wt @ U[:, i] - a[i] * V[:, i]
        b[i] = np.linalg.norm(v); V[:, i + 1] = v / b[i]
    return a, b, np.linalg.svd(np.diag(a) + np.diag(b[:-1], 1), compute_uv=False)


def main():
    ra = {"mo_ta": __doc__.split("\n\n")[0], "cac_lan_chay": []}
    if os.path.exists(TEP) and "--xoa" not in sys.argv:
        with open(TEP, encoding="utf8") as f:
            cu = json.load(f)
        ra["cac_lan_chay"] = cu.get("cac_lan_chay", [])
    W = ma_tran_tham_do()
    Wt = W.T.tocsr()
    sha = hashlib.sha256(W.indptr.tobytes() + W.indices.tobytes() + W.data.tobytes()).hexdigest()
    a1, b1, s1 = gkl_tham_do(W, Wt, np.random.default_rng(0))
    r = golub_kahan_lanczos(W, 100, so_buoc_toi_da=J, tol=0, tai_truc_giao=False, seed=0)
    ra["cac_lan_chay"].append({
        "thoi_diem": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sha256_csr_W": sha, "frobenius_binh_phuong_W": float(np.dot(W.data, W.data)),
        "kich_thuoc": list(W.shape), "nnz": int(W.nnz),
        "cap_trung_tham_do": int((np.abs(np.diff(s1[:100])) < 1e-8 * s1[0]).sum()),
        "cap_trung_src": phan_tich_sigma_ma(r.theta, 100)["cap_trung_ke_nhau"],
        "alpha_beta_giong_tung_bit": bool(np.array_equal(a1, r.alpha) and np.array_equal(b1[:J - 1], r.beta[:J - 1])),
        "alpha_400": float(r.alpha[-1]), "theta_1": float(r.theta[0])})
    print(json.dumps(ra["cac_lan_chay"][-1], ensure_ascii=False))
    with open(TEP, "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
