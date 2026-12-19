"""N4, hướng 2 – phân rã ma trận và giảm chiều: S1, S2, S3, S6 so với S0 (đề cương 4.7 dòng 2; checklist ngày 16).

Hai phần:

1. ``tu_n1`` (không tính lại): **tái dùng** ``results/n1/n1.json`` (N1, ngày 9: tập chính 11.155 × 5.496, ngưỡng df
   10%, *k* = 100 và 300, 5 seed, 4 luồng BLAS, trung vị thời gian; bộ nhớ đỉnh đo bằng ``tracemalloc``). Rút bảng
   S0, S1 (ε = 1e-4, 1e-6), S2, S3 (*q* = 0, 1, 2, 4, 5), S6: thời gian trung vị, hệ số nhanh hơn S0, sai số σ
   (trung bình qua seed của :math:`\\max_i|\\tilde\\sigma_i-\\sigma_i|/\\sigma_i`), độ vượt tối ưu, số cột nhân với
   :math:`A` và :math:`A^T`, bộ nhớ đỉnh. Tập mở rộng không có S0 (ma trận đặc 1,9 GB, ``gesdd`` vượt giới hạn
   6 GB); bảng phụ của N1 so với S2 tol 1e-10 được chép kèm.
2. ``truy_hoi`` (tính mới, chỉ tập chính, truy vấn phát triển): ảnh hưởng của thuật toán SVD lên truy hồi ở cấu
   hình khoá của tập chính (kho 11.220 × 5.496, ngưỡng df 0,5; L1 *k* = 100; H2 (100; 0,5)). S0 (một lần, toàn bộ
   phổ rồi lấy 100 bộ ba), S2 (tol 1e-8, trần 1.000), S1 (ε = 1e-4), S3 (*q* = 0, 2), S6 (*b* = 20, *q* = 18), mỗi
   thuật toán có yếu tố ngẫu nhiên chạy seed 0–4. Ghi thời gian (trung vị), số cột nhân, sai số σ so với S0, P@10,
   R@100, nDCG@10 của L1 và H2 (trung bình, min, max qua seed) và chênh so với S0. Đây là mô tả, không chọn
   thuật toán hay tham số (cấu hình khoá dùng S2).

Chạy: ``sh results/n4/_chay_n4.sh "<ghi chú máy>"`` (phần ``tu_n1`` chạy được riêng, không cần dữ liệu).
Ghi ``results/n4/huong2.json``, ``huong2_tu_n1.csv``.
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
from src import evaluation as ev  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.svd import (block_krylov, dem_phep_nhan, golub_kahan_lanczos, lap_khong_gian_con,  # noqa: E402
                     s0_tham_chieu, svd_ngau_nhien)

THU_MUC = "results/n4"
JSON = f"{THU_MUC}/huong2.json"
LOG = f"{THU_MUC}/_n4_huong2.log"
SEEDS = (0, 1, 2, 3, 4)
K = 100


def _nap(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ghi_log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


def r4(x):
    return round(float(x), 4)


def e3(x):
    return float(f"{float(x):.3e}")


# --------------------------------------------------------------------------- phần 1: tái dùng N1

THUAT_TOAN_H2 = ("S1_eps0.0001", "S1_eps1e-06", "S2_tai_truc_giao", "S3_q0", "S3_q1", "S3_q2", "S3_q4", "S3_q5",
                 "S6_b20_q18", "S6_b60_q18")


def tu_n1():
    with open("results/n1/n1.json", encoding="utf8") as g:
        n1 = json.load(g)
    ra = {"nguon": "results/n1/n1.json (N1, ngày 9; không tính lại)", "bang": {}}
    c = n1["chinh"]
    s0 = c["S0"]
    t0 = s0["thoi_gian_s"]["trung_vi"]
    ra["ma_tran"] = {x: c["ma_tran"][x] for x in ("kich_thuoc", "nnz")}
    ra["may"] = {x: n1["may"]["chinh"].get(x) for x in ("cpu_model", "ghi_chu", "bien_moi_truong")}
    hang = []
    for k in ("k100", "k300"):
        b = {"S0": {"thoi_gian_s_trung_vi": r4(t0), "nhanh_hon_S0": 1.0,
                    "sai_so_sigma": e3(s0[k]["sai_so_sigma"]), "do_vuot_toi_uu": e3(s0[k]["do_vuot_toi_uu"]),
                    "cot_A": None, "cot_At": None, "bo_nho_dinh_MB": s0["bo_nho_dinh_tracemalloc_MB"],
                    "ghi_chu": "toàn bộ phổ, ma trận đặc; sai số so với S0 ngày 6"}}
        for ma in THUAT_TOAN_H2:
            if ma not in c[k]:
                continue
            x = c[k][ma]
            b[ma] = {"thoi_gian_s_trung_vi": x["thoi_gian_s"]["trung_vi"],
                     "nhanh_hon_S0": r4(t0 / x["thoi_gian_s"]["trung_vi"]),
                     "sai_so_sigma": e3(x["sai_so_sigma"]["trung_binh"]),
                     "do_vuot_toi_uu": e3(x["do_vuot_toi_uu"]["trung_binh"]),
                     "cot_A": x["cot_A"]["trung_binh"], "cot_At": x["cot_At"]["trung_binh"],
                     "bo_nho_dinh_MB": x["bo_nho_dinh_tracemalloc_MB"]}
        ra["bang"][k] = b
        for ma, x in b.items():
            hang.append({"k": k[1:], "thuat_toan": ma, **{y: x[y] for y in ("thoi_gian_s_trung_vi", "nhanh_hon_S0",
                                                                             "sai_so_sigma", "do_vuot_toi_uu",
                                                                             "cot_A", "cot_At", "bo_nho_dinh_MB")}})
    if "mo_rong" in n1:
        m = n1["mo_rong"]
        ra["mo_rong_khong_co_S0"] = {
            "tham_chieu": {x: y for x, y in m.get("tham_chieu", {}).items() if x != "sigma"},
            "bang": {k: {ma: {"thoi_gian_s_trung_vi": m[k][ma]["thoi_gian_s"]["trung_vi"],
                              "sai_so_sigma": e3(m[k][ma]["sai_so_sigma"]["trung_binh"])}
                         for ma in THUAT_TOAN_H2 if ma in m.get(k, {})} for k in ("k100", "k300") if k in m}}
    with open(f"{THU_MUC}/huong2_tu_n1.csv", "w", encoding="utf8", newline="") as g:
        w = csv.DictWriter(g, fieldnames=list(hang[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(hang)
    return ra


# --------------------------------------------------------------------------- phần 2: truy hồi

def truy_hoi(ghi_chu):
    kh = _nap("kh13", "results/ket_hop/_ket_hop.py")
    n1m = _nap("n1", "results/n1/_do_n1.py")
    h1 = _nap("n4h1", "results/n4/_n4_huong1.py")
    with open("configs/khoa.json", encoding="utf8") as g:
        khoa = json.load(g)
    docs = kh.dt.doc_ban_ghi(kh.dt.DOCS)
    c, m1, m2, tu_q, lq, k_hh = h1.dung_kho("chinh", khoa, docs, ev.doc_bang_gop_tap_chi())
    del docs
    if (c["L1"]["k"], c["H2"]["k"]) != (K, K):
        raise SystemExit("cấu hình khoá tập chính không còn k = 100")
    a = c["H2"]["alpha"]
    A = m1.A
    Aq, Q2 = m1.bien_doi_truy_van(tu_q), m2.bien_doi_truy_van(tu_q)
    S_bm = m2.diem(Q2)
    Bn = chuan_hoa_min_max(S_bm)
    rong_bm = truy_van_rong(m2, tu_q)

    def cham(U, s, Vt):
        l = LSA(U[:, :K], s[:K], Vt[:K].T)
        S, rong = l.diem(Aq), l.truy_van_rong(Aq)
        cs_l1 = ev.chi_so(top_k(S, 100, k_hh), lq, rong)
        Sh = ket_hop_tuyen_tinh(chuan_hoa_min_max(S), Bn, a, da_chuan_hoa=True)
        cs_h2 = ev.chi_so(top_k(Sh, 100, k_hh), lq, rong & rong_bm)
        return ev.trung_binh(cs_l1), ev.trung_binh(cs_h2)

    ra = {"may": n1m.thong_tin_day_du(ghi_chu), "kho": c["kho"], "k": K, "alpha_H2": a,
          "so_truy_van_phat_trien": len(tu_q), "thuat_toan": {}}
    # S0: một lần (tất định), toàn bộ phổ.
    t0 = time.perf_counter()
    U0, s0, Vt0 = s0_tham_chieu(A)
    t_s0 = time.perf_counter() - t0
    l1_0, h2_0 = cham(U0, s0, Vt0)
    s0k = s0[:K].copy()
    ra["thuat_toan"]["S0"] = {"thoi_gian_s": {"tung_lan": [r4(t_s0)]}, "L1": {k: r4(v) for k, v in l1_0.items()},
                              "H2": {k: r4(v) for k, v in h2_0.items()}, "ghi_chu": "một lần; toàn bộ phổ"}
    del U0, Vt0
    ghi_log("S0", r4(t_s0), "s", ra["thuat_toan"]["S0"])
    with open("results/ket_hop/quet_phat_trien.json", encoding="utf8") as g:
        qp = json.load(g)["ket_qua"]["chinh"]
    ra["so_da_commit_cau_hinh_khoa"] = {"L1": qp[f"L1_k{K}"], "H2": next(
        {x: o[x] for x in ev.TEN_CHI_SO} for o in qp["luoi_H2"] if o["k"] == K and o["alpha"] == a),
        "ghi_chu": "S2 seed 0 ở k_max = 800 rồi cắt (mã chấm)"}

    cau_hinh = {
        "S1_eps1e-4": lambda op, sd: lap_khong_gian_con(op, K, p=20, so_vong_toi_da=300, tol=1e-4, seed=sd),
        "S2_tol1e-8": lambda op, sd: golub_kahan_lanczos(op, K, so_buoc_toi_da=1000, tol=1e-8, seed=sd),
        "S3_q0": lambda op, sd: svd_ngau_nhien(op, K, p=20, q=0, seed=sd),
        "S3_q2": lambda op, sd: svd_ngau_nhien(op, K, p=20, q=2, seed=sd),
        "S6_b20_q18": lambda op, sd: block_krylov(op, K, b=20, q=18, seed=sd)}
    for ma, f in cau_hinh.items():
        tg, cot, ss, L1s, H2s = [], [], [], [], []
        for sd in SEEDS:
            op, dem = dem_phep_nhan(A)
            t0 = time.perf_counter()
            r = f(op, sd)
            tg.append(time.perf_counter() - t0)
            cot.append(dem.thanh_dict())
            ss.append(float(np.max(np.abs(r.s[:K] - s0k) / s0k)))
            x1, x2 = cham(r.U, r.s, r.Vt)
            L1s.append(x1)
            H2s.append(x2)

        def tom(ds, goc):
            return {t: {"trung_binh": r4(np.mean([d[t] for d in ds])), "min": r4(min(d[t] for d in ds)),
                        "max": r4(max(d[t] for d in ds)),
                        "chenh_tb_so_voi_S0": e3(np.mean([d[t] for d in ds]) - goc[t])} for t in ev.TEN_CHI_SO}
        ra["thuat_toan"][ma] = {
            "thoi_gian_s": {"trung_vi": r4(np.median(tg)), "min": r4(min(tg)), "max": r4(max(tg))},
            "nhanh_hon_S0_mot_lan": r4(t_s0 / np.median(tg)),
            "cot_A": [x["cot_A"] for x in cot], "cot_At": [x["cot_At"] for x in cot],
            "sai_so_sigma_so_voi_S0": {"trung_binh": e3(np.mean(ss)), "max": e3(max(ss))},
            "L1": tom(L1s, l1_0), "H2": tom(H2s, h2_0),
            "dat_nguong_0_002_L1": bool(all(d["nDCG@10"] - l1_0["nDCG@10"] >= -0.002 and d["R@100"] - l1_0["R@100"]
                                            >= -0.002 for d in L1s)),
            "dat_nguong_0_002_H2": bool(all(d["nDCG@10"] - h2_0["nDCG@10"] >= -0.002 and d["R@100"] - h2_0["R@100"]
                                            >= -0.002 for d in H2s))}
        ghi_log(ma, ra["thuat_toan"][ma]["thoi_gian_s"], "σ", ra["thuat_toan"][ma]["sai_so_sigma_so_voi_S0"],
                "L1 nDCG", ra["thuat_toan"][ma]["L1"]["nDCG@10"]["trung_binh"],
                "H2 R@100", ra["thuat_toan"][ma]["H2"]["R@100"]["trung_binh"])
    return ra


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ghi_chu", nargs="?", default="")
    ap.add_argument("--phan", nargs="+", default=["tu_n1", "truy_hoi"])
    a = ap.parse_args()
    os.makedirs(THU_MUC, exist_ok=True)
    ra = json.load(open(JSON, encoding="utf8")) if os.path.exists(JSON) else {}
    ra["tap_truy_van"] = "phat_trien"
    if "tu_n1" in a.phan:
        ra["tu_n1"] = tu_n1()
        ghi_log("tu_n1 xong")
    if "truy_hoi" in a.phan:
        t0 = time.time()
        ra["truy_hoi_tap_chinh"] = tru = truy_hoi(a.ghi_chu)
        tru["thoi_gian_chay_s"] = round(time.time() - t0, 1)
    with open(JSON, "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    ghi_log("xong")


if __name__ == "__main__":
    main()
