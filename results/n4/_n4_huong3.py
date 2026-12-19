"""N4, hướng 3 – chiếu ngẫu nhiên và lấy mẫu (đề cương 4.7 dòng 3, 5.1 dòng N4; checklist ngày 17).

Chỉ truy vấn **phát triển**, cấu hình **khoá** của từng tập (``configs/khoa.json``), kho tiêu đề kèm tóm tắt như
khi chấm tự động. Phân tích mô tả: không chọn tham số nào, không thay cấu hình khoá.

Mỗi tập cần SVD ở :math:`k_{can}=\\max(k_{L1},k_{H2})` (tập chính 100, tập mở rộng 800); L1 và H2 cắt từ đó.

- **Bản chính xác (tham chiếu chất lượng):** ``svd_lsa`` của mã chấm (S2 seed 0, :math:`k_{\\max}` = 800 rồi cắt),
  kiểm trung bình trùng ``results/ket_hop/quet_phat_trien.json``. **Tham chiếu thời gian:** S2 ở đúng
  :math:`k_{can}` trên :math:`A` đầy đủ (tol 1e-8, trần 3.200 bước như ``svd_lsa``); tập chính đo 3 lần (seed 0,
  tất định), tập mở rộng dùng chính lần ``svd_lsa`` (:math:`k_{can}=k_{\\max}`, một lần).
- **S3** (``src.svd.svd_ngau_nhien``, Gauss, *p* = 20) với *q* = 0, 2, 4; **S6** (``src.svd.block_krylov``):
  tập chính *b* = 20, *q* = 18 (1.120 cột cơ sở 400 ≥ 100); tập mở rộng *b* = 60, *q* = 18 (cơ sở 1.140 ≥ 800).
- **JL** (``src.toi_uu.ChieuJL``) với *d* = 100, 300, 800: thay điểm LSA của L1 và H2 bằng cosine trong không gian
  chiếu; so thêm với T1 (TF-IDF cosine), vì JL xấp xỉ T1 chứ không phải LSA.
- **Lấy mẫu rồi folding-in** (``src.toi_uu.lsa_lay_mau``), tỉ lệ mẫu 0,2; 0,4; 0,6 số tài liệu của kho, S2 seed 0
  trên mẫu (chỉ ngẫu nhiên ở bước chọn mẫu).

Mỗi phương pháp ngẫu nhiên chạy seed 0–4. Ghi: thời gian (trung vị, min, max; chỉ phần tính SVD/chiếu, gồm cả
folding-in với lấy mẫu), số cột nhân (S3, S6), sai số σ (:math:`\\max_{i\\le k}|\\tilde\\sigma_i-\\sigma_i|/\\sigma_i`
so với bản chính xác), độ vượt tối ưu ở :math:`k_{can}` (:math:`\\|A\\|_F^2-\\|U^TA\\|_F^2`, đề cương 4.12), P@10,
R@100, nDCG@10 của L1, H2 (trung bình, min, max qua seed) và chênh so với bản chính xác, đạt ngưỡng 0,002 ở
**mọi** seed hay không (mục 4.7). Bộ nhớ đỉnh: một lần chạy thêm (seed 0, không tính giờ) dưới ``tracemalloc``
(MiB, chỉ mảng cấp phát trong lời gọi).

Chạy: ``sh results/n4/_chay_ngay17.sh n4 "<ghi chú máy>" results/n4/_n4_huong3.py chinh`` (rồi ``mo_rong``).
Ghi ``results/n4/huong3.json`` và ``_n4_huong3.log``; không ghi ma trận hay vector ra đĩa.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import tracemalloc
import warnings

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
from src import evaluation as ev  # noqa: E402
from src import svd as sv  # noqa: E402
from src import toi_uu as tu  # noqa: E402
from src.retrieval import (LSA, chuan_hoa_min_max, diem_tf_idf, ket_hop_tuyen_tinh, top_k,  # noqa: E402
                           truy_van_rong)

THU_MUC = "results/n4"
JSON = f"{THU_MUC}/huong3.json"
LOG = f"{THU_MUC}/_n4_huong3.log"
SEEDS = (0, 1, 2, 3, 4)
P_S3 = 20
CAC_Q_S3 = (0, 2, 4)
S6 = {"chinh": (20, 18), "mo_rong": (60, 18)}
CAC_D_JL = (100, 300, 800)
CAC_TI_LE_MAU = (0.2, 0.4, 0.6)
TRAN_S2 = 3200
KIEM_TRA_MOI = 50
NGUONG = 0.002
MIB = 2 ** 20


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


def luu(ra, duong=JSON):
    with open(duong + ".tam", "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(duong + ".tam", duong)


def r4(x):
    return round(float(x), 4)


def e3(x):
    return float(f"{float(x):.3e}")


def dinh_bo_nho(f):
    """Bộ nhớ đỉnh (MiB) của các mảng numpy cấp phát trong ``f()`` theo ``tracemalloc``."""
    tracemalloc.start()
    try:
        f()
        _, dinh = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return round(dinh / MIB, 2)


# --------------------------------------------------------------------------- bối cảnh chấm của một tập

class BoiCanh:
    """Dựng kho của một tập ở cấu hình khoá và các hàm chấm L1, H2 (dùng chung cho hướng 3, hướng 4, N5)."""

    def __init__(self, tap, ghi_chu=""):
        self.kh = _nap("kh13", "results/ket_hop/_ket_hop.py")
        self.l1m = self.kh.l1
        h1 = _nap("n4h1", "results/n4/_n4_huong1.py")
        with open("configs/khoa.json", encoding="utf8") as g:
            khoa = json.load(g)
        docs = self.kh.dt.doc_ban_ghi(self.kh.dt.DOCS)
        c, self.m1, self.m2, self.tu_q, self.lq, self.k_hh = h1.dung_kho(tap, khoa, docs, ev.doc_bang_gop_tap_chi())
        del docs
        self.tap, self.c = tap, c
        self.kL1, self.kH2, self.a = c["L1"]["k"], c["H2"]["k"], c["H2"]["alpha"]
        self.k_can = max(self.kL1, self.kH2)
        self.A = self.m1.A
        self.Aq = self.m1.bien_doi_truy_van(self.tu_q)
        Q2 = self.m2.bien_doi_truy_van(self.tu_q)
        self.S_bm = self.m2.diem(Q2)
        self.Bn = chuan_hoa_min_max(self.S_bm)
        self.rong_bm = truy_van_rong(self.m2, self.tu_q)
        self.fro2 = sv.frobenius_binh_phuong(self.A)
        with open("results/ket_hop/quet_phat_trien.json", encoding="utf8") as g:
            qp = json.load(g)["ket_qua"][tap]
        self.so_commit = {"T1": qp["T1"], "T2": qp["T2"], "L1": qp[f"L1_k{self.kL1}"],
                          "H2": next({x: o[x] for x in ev.TEN_CHI_SO} for o in qp["luoi_H2"]
                                     if o["k"] == self.kH2 and o["alpha"] == self.a)}

    def cham_diem(self, S_l1, rong_l1, S_h, rong_h):
        """Chỉ số trung bình đầy đủ (float64) của L1 và H2 từ điểm LSA (hoặc thay thế) của hai *k*."""
        cs1 = ev.trung_binh(ev.chi_so(top_k(S_l1, 100, self.k_hh), self.lq, rong_l1))
        Sh = ket_hop_tuyen_tinh(chuan_hoa_min_max(S_h), self.Bn, self.a, da_chuan_hoa=True)
        cs2 = ev.trung_binh(ev.chi_so(top_k(Sh, 100, self.k_hh), self.lq, rong_h & self.rong_bm))
        return cs1, cs2

    def cham_lsa(self, l: LSA):
        """L1 ở k_L1 và H2 ở k_H2, cắt từ ``l`` (``l.k`` ≥ cả hai)."""
        a, b = l.cat(self.kL1), l.cat(self.kH2)
        return self.cham_diem(a.diem(self.Aq), a.truy_van_rong(self.Aq), b.diem(self.Aq), b.truy_van_rong(self.Aq))

    def cham_t1(self):
        S = diem_tf_idf(self.m1, self.tu_q)
        return ev.trung_binh(ev.chi_so(top_k(S, 100, self.k_hh), self.lq, truy_van_rong(self.m1, self.tu_q)))


def tom_tat(ds, goc):
    """Trung bình, min, max qua seed và chênh trung bình so với ``goc`` cho từng chỉ số."""
    return {t: {"trung_binh": r4(np.mean([d[t] for d in ds])), "min": r4(min(d[t] for d in ds)),
                "max": r4(max(d[t] for d in ds)), "chenh_tb": e3(np.mean([d[t] for d in ds]) - goc[t]),
                "chenh_min": e3(min(d[t] for d in ds) - goc[t])} for t in ev.TEN_CHI_SO}


def dat(ds, goc):
    return bool(all(d["nDCG@10"] - goc["nDCG@10"] >= -NGUONG and d["R@100"] - goc["R@100"] >= -NGUONG
                    for d in ds))


def thoi_gian(ts):
    return {"trung_vi": r4(np.median(ts)), "min": r4(min(ts)), "max": r4(max(ts)), "so_lan": len(ts)}


# --------------------------------------------------------------------------- chạy một tập

def chay_tap(tap, ghi_chu):
    n1m = _nap("n1", "results/n1/_do_n1.py")
    bc = BoiCanh(tap)
    A, k = bc.A, bc.k_can
    m, n = A.shape
    ra = {"may": n1m.thong_tin_day_du(ghi_chu), "kho": bc.c["kho"], "kich_thuoc": [m, n], "nnz": int(A.nnz),
          "k_L1": bc.kL1, "k_H2": bc.kH2, "alpha_H2": bc.a, "k_can": k, "so_truy_van_phat_trien": len(bc.tu_q),
          "phuong_phap": {}}
    ghi_log("==== tập", tap, "k_can", k, "kích thước", (m, n))

    # Bản chính xác: svd_lsa (mã chấm).
    t0 = time.perf_counter()
    lsa_ref, tt = bc.l1m.svd_lsa(A)
    t_lsa = time.perf_counter() - t0
    l1_0, h2_0 = bc.cham_lsa(lsa_ref)
    khop = {"L1": {x: r4(v) for x, v in l1_0.items()} == bc.so_commit["L1"],
            "H2": {x: r4(v) for x, v in h2_0.items()} == bc.so_commit["H2"]}
    if not all(khop.values()):
        raise SystemExit(f"tham chiếu không trùng số đã commit: {khop}")
    s_ref = lsa_ref.s[:k].copy()
    nl_ref = tu.nang_luong_chieu(A, lsa_ref.U[:, :k])
    t1 = bc.cham_t1()
    ra["chinh_xac"] = {"L1": {x: r4(v) for x, v in l1_0.items()}, "H2": {x: r4(v) for x, v in h2_0.items()},
                       "khop_so_da_commit": khop, "svd_lsa": {x: tt[x] for x in ("so_buoc", "hoi_tu", "thoi_gian_s")},
                       "T1": {x: r4(v) for x, v in t1.items()},
                       "kiem_vuot_toi_uu_tham_chieu": e3(tu.do_vuot_toi_uu_chieu(bc.fro2, nl_ref, s_ref))}
    ghi_log("  chính xác", ra["chinh_xac"])

    # Tham chiếu thời gian: S2 ở đúng k_can.
    if k == bc.l1m.K_MAX:
        ra["chinh_xac"]["thoi_gian_S2_k_can_s"] = {"trung_vi": r4(t_lsa), "so_lan": 1,
                                                    "ghi_chu": "k_can = k_max: chính lần svd_lsa"}
        ra["chinh_xac"]["bo_nho_dinh_MiB"] = None
        t_ref = t_lsa
    else:
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            r = sv.golub_kahan_lanczos(A, k, so_buoc_toi_da=min(min(m, n), TRAN_S2), tol=1e-8, seed=0,
                                       kiem_tra_moi=KIEM_TRA_MOI)
            ts.append(time.perf_counter() - t0)
        lk = LSA(r.U[:, :k], r.s[:k], r.Vt[:k].T)
        x1, x2 = bc.cham_lsa(lk)
        ra["chinh_xac"]["thoi_gian_S2_k_can_s"] = {**thoi_gian(ts), "so_buoc": int(r.so_buoc),
                                                    "ghi_chu": "S2 seed 0 ở k_can, tất định, 3 lần"}
        ra["chinh_xac"]["S2_k_can_chi_so"] = {"L1": {x: r4(v) for x, v in x1.items()},
                                               "H2": {x: r4(v) for x, v in x2.items()}}
        ra["chinh_xac"]["bo_nho_dinh_MiB"] = dinh_bo_nho(lambda: sv.golub_kahan_lanczos(
            A, k, so_buoc_toi_da=min(min(m, n), TRAN_S2), tol=1e-8, seed=0, kiem_tra_moi=KIEM_TRA_MOI))
        t_ref = float(np.median(ts))
    ghi_log("  tham chiếu thời gian", ra["chinh_xac"]["thoi_gian_S2_k_can_s"], "bộ nhớ",
            ra["chinh_xac"]["bo_nho_dinh_MiB"])

    def ghi(ma, ts, L1s, H2s, them, f_bo_nho):
        ra["phuong_phap"][ma] = {
            "thoi_gian_s": thoi_gian(ts), "nhanh_hon_S2_k_can": r4(t_ref / np.median(ts)), **them,
            "bo_nho_dinh_MiB": dinh_bo_nho(f_bo_nho),
            "L1": tom_tat(L1s, l1_0), "H2": tom_tat(H2s, h2_0),
            "dat_nguong_L1_moi_seed": dat(L1s, l1_0), "dat_nguong_H2_moi_seed": dat(H2s, h2_0)}
        x = ra["phuong_phap"][ma]
        ghi_log("  ", ma, x["thoi_gian_s"]["trung_vi"], "s", "×", x["nhanh_hon_S2_k_can"], "MiB",
                x["bo_nho_dinh_MiB"], "L1 nDCG", x["L1"]["nDCG@10"]["trung_binh"], "R100", x["L1"]["R@100"]["trung_binh"],
                "H2 nDCG", x["H2"]["nDCG@10"]["trung_binh"], "R100", x["H2"]["R@100"]["trung_binh"],
                "đạt", x["dat_nguong_L1_moi_seed"], x["dat_nguong_H2_moi_seed"])
        luu_tap()

    def luu_tap():
        tong = json.load(open(JSON, encoding="utf8")) if os.path.exists(JSON) else {}
        tong["tap_truy_van"] = "phat_trien"
        tong[tap] = ra
        luu(tong)

    def chay_svd(ma, f, them_f):
        ts, L1s, H2s, ss, vv, cot = [], [], [], [], [], []
        for sd in SEEDS:
            t0 = time.perf_counter()
            r = f(sd)
            ts.append(time.perf_counter() - t0)
            U, s = r.U[:, :k], r.s[:k]
            l = LSA(U, s, r.Vt[:k].T)
            x1, x2 = bc.cham_lsa(l)
            L1s.append(x1)
            H2s.append(x2)
            ss.append(float(np.max(np.abs(s - s_ref) / s_ref)))
            vv.append(tu.do_vuot_toi_uu_chieu(bc.fro2, tu.nang_luong_chieu(A, U), s_ref))
            cot.append(them_f(r))
        ghi(ma, ts, L1s, H2s, {"sai_so_sigma": {"trung_binh": e3(np.mean(ss)), "max": e3(max(ss))},
                               "do_vuot_toi_uu": {"trung_binh": e3(np.mean(vv)), "max": e3(max(vv))},
                               "so_cot_nhan": cot[0]}, lambda: f(0))

    for q in CAC_Q_S3:
        chay_svd(f"S3_q{q}", lambda sd, q=q: sv.svd_ngau_nhien(A, k, p=P_S3, q=q, seed=sd),
                 lambda r: r.so_cot_nhan)
    b, q = S6[tap]
    chay_svd(f"S6_b{b}_q{q}", lambda sd: sv.block_krylov(A, k, b=b, q=q, seed=sd), lambda r: r.so_cot_nhan)

    # JL: không có σ; so thêm với T1.
    for d in CAC_D_JL:
        ts, L1s, H2s = [], [], []
        for sd in SEEDS:
            t0 = time.perf_counter()
            jl = tu.ChieuJL.hoc(A, d, seed=sd)
            ts.append(time.perf_counter() - t0)
            S, rong = jl.diem(bc.Aq), jl.truy_van_rong(bc.Aq)
            x1, x2 = bc.cham_diem(S, rong, S, rong)
            L1s.append(x1)
            H2s.append(x2)
        ghi(f"JL_d{d}", ts, L1s, H2s, {"so_voi_T1": tom_tat(L1s, t1), "ghi_chu": "L1 và H2 dùng cosine JL thay LSA"},
            lambda: tu.ChieuJL.hoc(A, d, seed=0))

    # Lấy mẫu rồi folding-in.
    for tl in CAC_TI_LE_MAU:
        so_mau = int(round(tl * n))
        ts, L1s, H2s, ss, vv, buoc = [], [], [], [], [], []
        for sd in SEEDS:
            t0 = time.perf_counter()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                l, info = tu.lsa_lay_mau(A, k, so_mau, seed=sd, kiem_tra_moi=KIEM_TRA_MOI, tran_buoc=TRAN_S2)
            ts.append(time.perf_counter() - t0)
            buoc.append({"so_buoc": info["so_buoc"], "hoi_tu": info["hoi_tu"] and not w})
            x1, x2 = bc.cham_lsa(l)
            L1s.append(x1)
            H2s.append(x2)
            ss.append(float(np.max(np.abs(l.s - s_ref) / s_ref)))
            vv.append(tu.do_vuot_toi_uu_chieu(bc.fro2, tu.nang_luong_chieu(A, l.U), s_ref))
        ghi(f"mau_{tl:g}", ts, L1s, H2s, {
            "so_mau": so_mau, "s2_tren_mau": buoc,
            "sai_so_sigma_mau_so_voi_day_du": {"trung_binh": e3(np.mean(ss)), "max": e3(max(ss)),
                                               "ghi_chu": "σ của A_S, không cùng thang với σ của A"},
            "do_vuot_toi_uu": {"trung_binh": e3(np.mean(vv)), "max": e3(max(vv))}},
            lambda: tu.lsa_lay_mau(A, k, so_mau, seed=0, kiem_tra_moi=KIEM_TRA_MOI, tran_buoc=TRAN_S2))
    return ra


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tap", choices=("chinh", "mo_rong"))
    ap.add_argument("ghi_chu", nargs="?", default="")
    a = ap.parse_args()
    os.makedirs(THU_MUC, exist_ok=True)
    t0 = time.time()
    ra = chay_tap(a.tap, a.ghi_chu)
    ra["thoi_gian_chay_s"] = round(time.time() - t0, 1)
    tong = json.load(open(JSON, encoding="utf8")) if os.path.exists(JSON) else {}
    tong["tap_truy_van"] = "phat_trien"
    tong[a.tap] = ra
    luu(tong)
    ghi_log("xong", a.tap, ra["thoi_gian_chay_s"], "s")


if __name__ == "__main__":
    main()
