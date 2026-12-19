"""Kiểm tra lại phép đo nhân khối của N4 hướng 1 (ngày 16).

Lượt đo chính (``_n4_huong1.py``) đo các biến thể lần lượt, mỗi biến thể một lần 21 lần lặp; ở tập chính, :math:`AX`
với CSR chỉ số int32 (đo đầu tiên) chậm hơn int64 khoảng 3,7 lần, trái với dự đoán (int32 đọc ít byte hơn). Script
này đo lại :math:`Ax`, :math:`AX`, :math:`A^TY` (CSR lưu sẵn và ``A.T`` CSC) với int32 và int64 **xen kẽ** trong
5 vòng (mỗi vòng 21 lần lặp sau 2 lần khởi động), cùng :math:`x, X, Y` như lượt chính, để tách hiệu ứng thứ tự đo
khỏi hiệu ứng kiểu chỉ số. Ghi ``results/n4/kiem_tra_nhan_khoi.json``.

Chạy: ``docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 lab python
results/n4/_n4_kiem_tra_nhan_khoi.py "<ghi chú máy>"``.
"""
import importlib.util
import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
from src import evaluation as ev  # noqa: E402
from src import luu_tru as lt  # noqa: E402


def _nap(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


h1 = _nap("n4h1", "results/n4/_n4_huong1.py")


def main():
    ghi_chu = sys.argv[1] if len(sys.argv) > 1 else ""
    with open("configs/khoa.json", encoding="utf8") as g:
        khoa = json.load(g)
    docs = h1.kh.dt.doc_ban_ghi(h1.kh.dt.DOCS)
    ra = {"may": h1.n1.thong_tin_day_du(ghi_chu), "so_vong": 5, "ket_qua": {}}
    for tap in ("chinh", "mo_rong"):
        _, m1, *_ = h1.dung_kho(tap, khoa, docs, ev.doc_bang_gop_tap_chi())
        A = m1.A.tocsr()
        m, n = A.shape
        rng = np.random.default_rng(0)
        x, _y = rng.standard_normal(n), rng.standard_normal(m)
        X, Y = rng.standard_normal((n, h1.COT_KHOI)), rng.standard_normal((m, h1.COT_KHOI))
        A64 = lt.doi_chi_so(A, np.int64)
        At, At64 = A.T.tocsr(), lt.doi_chi_so(A.T.tocsr(), np.int64)
        phep = {"int32_Ax": lambda: A @ x, "int64_Ax": lambda: A64 @ x,
                "int32_AX": lambda: A @ X, "int64_AX": lambda: A64 @ X,
                "int32_AtY_luu_At": lambda: At @ Y, "int64_AtY_luu_At": lambda: At64 @ Y,
                "int32_AtY_A.T_csc": lambda: A.T @ Y}
        vong = {k: [] for k in phep}
        for v in range(ra["so_vong"]):
            ten = list(phep) if v % 2 == 0 else list(reversed(phep))
            for k in ten:
                vong[k].append(lt.do_thoi_gian(phep[k], h1.SO_LAN_NHAN, h1.KHOI_DONG_NHAN)["trung_vi"] * 1e3)
        ra["ket_qua"][tap] = {k: {"trung_vi_cac_vong_ms": round(float(np.median(t)), 3),
                                  "tung_vong_ms": [round(z, 3) for z in t]} for k, t in vong.items()}
        print(tap, {k: v["trung_vi_cac_vong_ms"] for k, v in ra["ket_qua"][tap].items()}, flush=True)
    with open("results/n4/kiem_tra_nhan_khoi.json", "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")


if __name__ == "__main__":
    main()
