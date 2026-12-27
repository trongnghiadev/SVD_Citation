"""N4, hướng 7 – phép đo bổ sung: các phép BLAS nền ở **mọi** số luồng 1–8, tập chính.

Lượt đo chính (``_n4_huong7_luong.py``) cho thấy 8 luồng chậm hơn 4 luồng nhiều lần ở ``gemv`` và QR. Phép đo này
xem thời gian xấu đi dần từ 5 luồng (hai luồng chung một nhân vật lý) hay chỉ gãy khi dùng hết 8 luồng logic
(không còn chỗ cho việc khác của máy). Chỉ dùng ma trận ngẫu nhiên cỡ của tập chính, không dùng truy vấn hay nhãn.

Chạy: như ``_n4_huong7_luong.py`` với trần 8 luồng; ghi ``results/n4/huong7_bo_sung.json``.
"""
import importlib.util
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from src import do_luong as dl  # noqa: E402
from src import svd as sv  # noqa: E402

_spec = importlib.util.spec_from_file_location("n4h7", "results/n4/_n4_huong7_luong.py")
h7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h7)

M, L, B = 11220, 400, 100
SO_VONG = 9


def main():
    rng = np.random.default_rng(0)
    U, Y, y = np.asfortranarray(rng.standard_normal((M, L))), rng.standard_normal((M, B)), rng.standard_normal(M)

    def gemv():
        for _ in range(50):
            y - U @ (U.T @ y)

    viec = {"gemv_400_cot_x50": gemv, "gemm_UtY_x10": lambda: [U.T @ Y for _ in range(10)],
            "qr_householder_100_cot_x3": lambda: [sv.sl.qr(Y, mode="economic", check_finite=False) for _ in range(3)]}
    lan = defaultdict(list)
    for v in viec.values():
        v()
    for i in range(SO_VONG):
        for v, p in dl.thu_tu_xao([(v, p) for v in viec for p in range(1, 9)], 1, seed=i)[0]:
            with dl.dat_luong(p):
                dl.cho_lang()
                t, c, _ = dl.do_mot_lan(viec[v])
            lan[(v, p)].append((t, c))
    ra = {"kich_thuoc": {"U": [M, L], "Y": [M, B]}, "so_vong": SO_VONG, "ghi_chu": sys.argv[1] if len(sys.argv) > 1 else "",
          "thoi_gian_ms": {v: {str(p): {"trung_vi": round(1e3 * float(np.median([x[0] for x in lan[(v, p)]])), 2),
                                        "min": round(1e3 * min(x[0] for x in lan[(v, p)]), 2),
                                        "max": round(1e3 * max(x[0] for x in lan[(v, p)]), 2),
                                        "cpu_tren_dong_ho": round(float(np.median([x[1] / x[0] for x in lan[(v, p)]])), 2)}
                               for p in range(1, 9)} for v in viec}}
    with open("results/n4/huong7_bo_sung.json", "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")
    for v, x in ra["thoi_gian_ms"].items():
        h7.ghi_log("  bổ sung", v, {p: (z["trung_vi"], z["min"], z["max"]) for p, z in x.items()})


if __name__ == "__main__":
    main()
