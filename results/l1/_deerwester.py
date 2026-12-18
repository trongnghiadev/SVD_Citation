"""Ví dụ folding-in trên 9 tiêu đề của Deerwester và cộng sự [1] (đề cương mục 2.4, 4.5; checklist ngày 12).

Ma trận đếm 12 × 9 (như ``tests/test_retrieval_lsa.py``), *k* = 2, truy vấn "human computer interaction"
(chỉ "human" và "computer" có trong từ vựng). Tính bằng ``src.retrieval.LSA`` với S0 (LAPACK) và S2 (GKL);
ghi ``results/l1/deerwester_folding_in.json``: σ, U_2, toạ độ tài liệu Σ_2 v_j, folding-in q̂ = Σ⁻¹U_2ᵀq,
U_2ᵀq, cosine LSA, cosine tần số thô, và kiểm tra folding-in của chính c3, c5 cho lại hàng V_2.

Chạy: ``docker compose run --rm lab python results/l1/_deerwester.py``.
"""
import json
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, ".")
from src.retrieval import LSA  # noqa: E402

TU = ["human", "interface", "computer", "user", "system", "response", "time", "EPS", "survey", "trees", "graph",
      "minors"]
TAI_LIEU = ["c1", "c2", "c3", "c4", "c5", "m1", "m2", "m3", "m4"]
X = np.array([
    [1, 0, 0, 1, 0, 0, 0, 0, 0],
    [1, 0, 1, 0, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 1, 0, 0, 0, 0],
    [0, 1, 1, 2, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 1, 0, 0, 0, 0],
    [0, 1, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 1, 1],
], dtype=float)


def r(x, n=4):
    return np.round(np.asarray(x, dtype=float), n).tolist()


def main():
    q = np.zeros((12, 1))
    q[[TU.index("human"), TU.index("computer")], 0] = 1
    cos = {}
    ra = {"ma_tran": "đếm thô 12 × 9 của [1], không tf×idf (như bảng mục 2.4)", "k": 2,
          "truy_van": "human computer interaction", "tu_cua_truy_van_trong_tu_vung": ["human", "computer"]}
    for tt in ("S0", "S2"):
        lsa = LSA.hoc(sp.csr_matrix(X), 2, thuat_toan=tt, seed=0, tol=1e-12)
        # Chuẩn dấu để số in ra không phụ thuộc thuật toán: phần tử lớn nhất theo trị tuyệt đối của mỗi cột U dương.
        d = np.sign(lsa.U[np.argmax(np.abs(lsa.U), axis=0), np.arange(2)])
        U, V = lsa.U * d, lsa.V * d
        q_mu = (U.T @ q).ravel() / lsa.s
        cos[tt] = lsa.diem(q).ravel()
        fold = {ten: {"q_mu": r((U.T @ X[:, j]) / lsa.s, 6), "hang_V": r(V[j], 6),
                      "lech": float(np.abs((U.T @ X[:, j]) / lsa.s - V[j]).max())}
                for j, ten in enumerate(TAI_LIEU) if ten in ("c3", "c5")}
        ra[tt] = {
            "sigma": r(lsa.s),
            "U_2": {w: r(U[i]) for i, w in enumerate(TU)},
            "toa_do_tai_lieu_Sigma_v": {ten: r(V[j] * lsa.s) for j, ten in enumerate(TAI_LIEU)},
            "U_T_q": r(U.T @ q.ravel()),
            "q_mu_folding_in": r(q_mu),
            "cosine_lsa": dict(zip(TAI_LIEU, r(lsa.diem(q).ravel(), 4))),
            "folding_in_tai_lieu_kho": fold,
        }
    tho = (q.T @ X).ravel() / (np.linalg.norm(q) * np.linalg.norm(X, axis=0))
    ra["cosine_tan_so_tho"] = dict(zip(TAI_LIEU, r(tho, 4)))
    ra["lech_cosine_S0_S2"] = float(np.abs(cos["S0"] - cos["S2"]).max())
    with open("results/l1/deerwester_folding_in.json", "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print(json.dumps({k: ra["S0"][k] for k in ("sigma", "U_T_q", "q_mu_folding_in", "cosine_lsa")},
                     ensure_ascii=False))
    print(json.dumps(ra["S0"]["folding_in_tai_lieu_kho"]), ra["cosine_tan_so_tho"])


if __name__ == "__main__":
    main()
