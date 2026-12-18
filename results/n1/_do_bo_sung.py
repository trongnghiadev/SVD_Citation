"""Đo bổ sung cho N1 (tập chính), không chạy lại bảng N1.

1. ``khoi_dong.json``: ảnh hưởng của lần chạy đầu. Với ba cấu hình có seed 0 chậm rõ trong ``n1.json`` (S1 ε = 1e-4
   k = 100, S4 k = 100, S5 toán tử k = 300): một lần khởi động (seed 0, có ghi giờ) rồi 5 lần đo seed 0–4, như
   giao thức có khởi động của ``_do_n1.py``. So trung vị, min, max với ``n1.json`` (đo không khởi động).
2. ``s5_tach_thoi_gian.json``: thời gian của S5 đặc tách thành dựng Gram :math:`A^TA` (tích thưa rồi đổi sang đặc)
   và ``eigh(subset_by_index)``, k = 100 và 300; một lần khởi động rồi 3 lần đo.

Cùng giao thức luồng với ``_do_n1.py`` (4 luồng BLAS, dừng nếu sai). Chạy::

    docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \\
        lab python results/n1/_do_bo_sung.py "<ghi chú máy>"
"""
import json
import sys
import time

import numpy as np
import scipy.linalg as sl

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
sys.path.insert(0, "results/n1")
import _do_n1 as n1  # noqa: E402
from _do_s2 import ma_tran_chinh_thuc  # noqa: E402
from src.svd import dem_phep_nhan  # noqa: E402

CAU_HINH = (("S1_eps0.0001", 100), ("S4_arpack", 100), ("S5_toan_tu", 300))


def tk(ts):
    t = np.array(ts)
    return {"trung_vi": float(np.median(t)), "min": float(t.min()), "max": float(t.max()),
            "tung_lan": [round(x, 3) for x in ts]}


def main(ghi_chu):
    n1.LOG = "results/n1/_do_bo_sung.log"
    may = n1.thong_tin_day_du(ghi_chu)
    cu = json.load(open(n1.JSON, encoding="utf8"))["chinh"]
    A = ma_tran_chinh_thuc("chinh")
    A.sort_indices()
    op, dem = dem_phep_nhan(A)
    ra = {"may": may, "ma_tran": {"kich_thuoc": list(A.shape), "nnz": int(A.nnz)}, "cau_hinh": {}}
    for ten, k in CAU_HINH:
        ham = dict(n1.cau_hinh(k, "chinh"))[ten]
        t = time.perf_counter()
        ham(A, op, 0)
        t_kd = time.perf_counter() - t
        ts = []
        for sd in n1.SEEDS:
            t = time.perf_counter()
            ham(A, op, sd)
            ts.append(time.perf_counter() - t)
        c = cu[f"k{k}"][ten]["thoi_gian_s"]
        ra["cau_hinh"][f"k{k}/{ten}"] = {
            "khoi_dong_s": round(t_kd, 3), "co_khoi_dong": tk(ts),
            "n1_khong_khoi_dong": {"trung_vi": c["trung_vi"], "min": c["min"], "max": c["max"],
                                   "tung_lan": [d["thoi_gian_s"] for d in cu[f"k{k}"][ten]["tung_lan"]]}}
        n1.ghi_log(f"{ten} k={k}: khoi dong {t_kd:.2f}s, 5 lan {[round(x, 2) for x in ts]}")
    s5 = {}
    for k in (100, 300):
        N = A.shape[1]
        tg, te = [], []
        for lan in range(4):            # lần 0 là khởi động
            t = time.perf_counter()
            G = (A.T @ A).toarray()
            t1 = time.perf_counter()
            sl.eigh(G, subset_by_index=[N - k, N - 1], driver="evr", check_finite=False)
            t2 = time.perf_counter()
            del G
            if lan:
                tg.append(t1 - t)
                te.append(t2 - t1)
        s5[f"k{k}"] = {"dung_gram_s": tk(tg), "eigh_s": tk(te)}
        n1.ghi_log(f"S5 dac k={k}: gram {[round(x, 2) for x in tg]} eigh {[round(x, 2) for x in te]}")
    ra["luong_cuoi"] = n1.kiem_tra_luong()
    for ten_tep, noi_dung in (("khoi_dong", {k: v for k, v in ra.items()}),
                              ("s5_tach_thoi_gian", {"may": may, "ma_tran": ra["ma_tran"], "s5_dac": s5})):
        with open(f"results/n1/{ten_tep}.json", "w", encoding="utf8", newline="\n") as f:
            json.dump(noi_dung, f, ensure_ascii=False, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
