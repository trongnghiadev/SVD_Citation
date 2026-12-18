"""Số σ "ma" ở 400 bước (GKL không tái trực giao, tập chính, seed 0) theo số luồng BLAS và trần số bước.

Để giải thích vì sao N2 (4 luồng) đếm 92 trong khi chương S2 (ngày 7, không cố định luồng, 8 luồng) đếm 90 (🔢
90/100). Với mỗi số luồng 1, 4, 8 (``threadpoolctl.threadpool_limits``) và trần 400, 1.000 bước: chạy GKL
``tol = 0``, lấy phổ của :math:`B_{400}` và đếm ``cap_trung_ke_nhau`` (định nghĩa 🔢) cùng các đại lượng khác của
``phan_tich_sigma_ma`` so với S0. Kèm SHA-256 của :math:`\\alpha_{1..400}, \\beta_{1..400}` để thấy hai lần chạy
giống hay khác nhau từng bit. Không dùng truy vấn hay nhãn.

Chạy: ``docker compose run --rm lab python results/n2/_do_so_luong.py``. Ghi ``results/n2/so_luong.json``.
"""
import hashlib
import json
import sys

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
from _do_s2 import ma_tran_chinh_thuc  # noqa: E402
from src.svd import golub_kahan_lanczos, hai_duong_cheo, phan_tich_sigma_ma  # noqa: E402


def main():
    A = ma_tran_chinh_thuc("chinh")
    s0 = np.load("results/svd/s0_sigma.npy")
    ra = {"ma_tran": list(A.shape), "seed": 0, "buoc": 400, "k": 100, "ket_qua": []}
    for so_luong in (1, 4, 8):
        with threadpool_limits(so_luong):
            luong = sorted({x["num_threads"] for x in threadpool_info() if x["internal_api"] == "openblas"})
            for tran in (400, 1000):
                r = golub_kahan_lanczos(A, 100, so_buoc_toi_da=tran, tol=0, tai_truc_giao=False, seed=0)
                th = np.linalg.svd(hai_duong_cheo(r.alpha[:400], r.beta[:400]), compute_uv=False)
                sha = hashlib.sha256(r.alpha[:400].tobytes() + r.beta[:400].tobytes()).hexdigest()[:16]
                d = {"so_luong_blas": so_luong, "luong_openblas_thuc_te": luong, "tran_so_buoc": tran,
                     "sha256_alpha_beta_400": sha, **phan_tich_sigma_ma(th, 100, s0)}
                ra["ket_qua"].append(d)
                print(so_luong, tran, d["cap_trung_ke_nhau"], sha, flush=True)
    with open("results/n2/so_luong.json", "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
