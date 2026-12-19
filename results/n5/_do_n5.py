"""N5 – cấu hình gộp các tối ưu hiệu quả (đề cương 4.7 "nguyên tắc chấp nhận", 5.1 dòng N5; checklist ngày 17).

Đây là **phân tích tối ưu tính toán**, không thay cấu hình khoá (ngày 20 vẫn chấm bằng mã và image của tag).
Chỉ truy vấn phát triển, cấu hình khoá của từng tập.

Các tối ưu được gộp là những tối ưu đã đạt ngưỡng (nDCG@10 và R@100 không giảm quá 0,002) khi bật riêng ở
N4 ngày 16–17:

1. CSR chỉ số int32, lưu sẵn :math:`A^T` dạng CSR (hướng 1; mặc định của ``src.svd.toan_tu``, có cả ở bản khoá).
2. SVD chỉ tính đúng :math:`k_{can}=\\max(k_{L1},k_{H2})` bộ ba (bản khoá tính :math:`k_{\\max}` = 800 cho lưới
   *k* rồi cắt), bằng một trong ba thuật toán: S2 (như bản khoá), S4 ARPACK (hướng 6: trị riêng của :math:`A^TA`
   qua toán tử, không lập ma trận), S6 Block Krylov (hướng 2–3; tập chính *b* = 20, *q* = 18; tập mở rộng
   *b* = 60, *q* = 18).
3. Toạ độ tài liệu nén int8 theo hàng, truy vấn chiếu float32 (hướng 1, ``src.luu_tru``); ma trận BM25 và điểm
   BM25 float32 (hướng 1, biến thể ``luu_f32``).
4. Truy vấn theo lô và ``argpartition`` (hướng 4; có cả ở bản khoá).

Không gộp: S3 và JL, lấy mẫu (không đạt ngưỡng ở hướng 3), CholeskyQR2 (S6 không dùng QR Householder cỡ lớn ở
bước chính; thay QR trong S3 không cứu được S3), float32 cho chính SVD (S6 của ``src.svd`` tính float64; ngày 16
chỉ đo float32 với S2).

Trong **cùng một lượt** đo các biến thể (seed 0–4 cho S4 và S6; S2 tất định):

- ``khoa``: ``svd_lsa`` của mã chấm, chấm float64 (kiểm trùng số đã commit);
- ``chi_nen``: SVD khoá, chấm int8 + BM25 float32 (đóng góp riêng của lưu trữ);
- ``chi_<SVD>``: SVD ở :math:`k_{can}`, chấm float64 (đóng góp riêng của thuật toán SVD);
- ``gop_<SVD>``: SVD ở :math:`k_{can}` + int8 + BM25 float32.

Ghi: chỉ số T2, L1, H2 (trung bình, min, max), chênh so với ``khoa`` và đạt ngưỡng ở **mọi** seed; thời gian SVD
(trung vị; ``khoa`` so với S2 ở đúng :math:`k_{can}`, tập chính 3 lần, tập mở rộng một lần), thời gian chấm mọi
truy vấn (L1 + H2 + top 100, trung vị 5 lần sau 1 lần khởi động), bộ nhớ toạ độ tài liệu và ma trận BM25 (MiB).

Chạy: ``sh results/n4/_chay_ngay17.sh n5 "<ghi chú máy>" results/n5/_do_n5.py chinh`` (rồi ``mo_rong``).
Ghi ``results/n5/n5.json``, ``_do_n5.log``.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, ".")
from src import evaluation as ev  # noqa: E402
from src import luu_tru as lt  # noqa: E402
from src import svd as sv  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k  # noqa: E402

THU_MUC = "results/n5"
JSON = f"{THU_MUC}/n5.json"
LOG = f"{THU_MUC}/_do_n5.log"
SEEDS = (0, 1, 2, 3, 4)
S6 = {"chinh": (20, 18), "mo_rong": (60, 18)}
TRAN_S2 = 3200
MIB = 2 ** 20


def _nap(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


h3 = _nap("n4h3", "results/n4/_n4_huong3.py")
r4, e3 = h3.r4, h3.e3


def ghi_log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


class Cham:
    """Hai cách chấm L1 + H2 (+ T2) từ một bộ (U, s, V) ở k_can."""

    def __init__(self, bc):
        self.bc = bc
        self.W32 = bc.m2.W.astype(np.float32)
        Q2 = bc.m2.bien_doi_truy_van(bc.tu_q)
        self.Q2_32 = Q2.astype(np.float32)
        self.S_bm32 = bc.m2.diem(self.Q2_32, self.W32)
        self.Bn32 = chuan_hoa_min_max(self.S_bm32)

    def f64(self, l: LSA):
        """Như mã chấm: LSA.diem float64, BM25 float64."""
        bc = self.bc
        a, b = l.cat(bc.kL1), l.cat(bc.kH2)
        r1, r2 = a.truy_van_rong(bc.Aq), b.truy_van_rong(bc.Aq)
        X1 = top_k(a.diem(bc.Aq), 100, bc.k_hh)
        Sh = ket_hop_tuyen_tinh(chuan_hoa_min_max(b.diem(bc.Aq)), bc.Bn, bc.a, da_chuan_hoa=True)
        X2 = top_k(Sh, 100, bc.k_hh)
        return X1, r1, X2, r2 & bc.rong_bm

    def chuan_bi_nen(self, l: LSA):
        """Nén toạ độ tài liệu int8 cho hai k (làm một lần sau SVD, không tính vào thời gian chấm)."""
        bc = self.bc
        ra = {}
        for k in {bc.kL1, bc.kH2}:
            c = l.cat(k)
            Z, thang = lt.nen_int8(lt.toa_do_tai_lieu(c.V, c.s))
            ra[k] = (c.U.astype(np.float32), Z, thang)
        return ra

    def nen(self, nen):
        """Truy vấn chiếu float32, toạ độ tài liệu int8, BM25 float32 (đã tính sẵn ``S_bm32`` như ma trận lưu)."""
        bc = self.bc
        out = []
        for k in (bc.kL1, bc.kH2):
            U32, Z, thang = nen[k]
            Qn, rong = lt.truy_van_chuan_hoa(U32, bc.Aq, np.float32)
            out.append((lt.diem_int8(Qn, Z, thang), rong))
        (S1, r1), (S2, r2) = out
        X1 = top_k(S1, 100, bc.k_hh)
        Sh = ket_hop_tuyen_tinh(chuan_hoa_min_max(S2), self.Bn32, bc.a, da_chuan_hoa=True)
        X2 = top_k(Sh, 100, bc.k_hh)
        return X1, r1, X2, r2 & bc.rong_bm

    def chi_so(self, X1, r1, X2, r2):
        bc = self.bc
        return (ev.trung_binh(ev.chi_so(X1, bc.lq, r1)), ev.trung_binh(ev.chi_so(X2, bc.lq, r2)))


def bo_nho(bc, k, nen: bool):
    n = bc.A.shape[1]
    m = bc.A.shape[0]
    toa_do = (n * k + 4 * n) if nen else 8 * n * k
    U = (4 if nen else 8) * m * k
    W = lt.bo_nho_csr(bc.m2.W.astype(np.float32) if nen else bc.m2.W)
    return {"toa_do_tai_lieu_MiB": round(toa_do / MIB, 2), "U_k_MiB": round(U / MIB, 2),
            "W_bm25_csr_MiB": round(W / MIB, 2)}


def chay_tap(tap, ghi_chu):
    n1m = _nap("n1", "results/n1/_do_n1.py")
    bc = h3.BoiCanh(tap)
    ch = Cham(bc)
    A, k = bc.A, bc.k_can
    b6, q6 = S6[tap]
    ra = {"may": n1m.thong_tin_day_du(ghi_chu), "kich_thuoc": list(A.shape), "k_L1": bc.kL1, "k_H2": bc.kH2,
          "alpha_H2": bc.a, "k_can": k, "S6": {"b": b6, "q": q6}, "so_truy_van_phat_trien": len(bc.tu_q)}
    ghi_log("==== tập", tap)

    # khoa
    t0 = time.perf_counter()
    lsa_k, _ = bc.l1m.svd_lsa(A)
    t_lsa = time.perf_counter() - t0
    l1_0, h2_0 = ch.chi_so(*ch.f64(lsa_k))
    if {x: r4(v) for x, v in l1_0.items()} != bc.so_commit["L1"] or \
            {x: r4(v) for x, v in h2_0.items()} != bc.so_commit["H2"]:
        raise SystemExit("tham chiếu không trùng số đã commit")
    t2_0 = ev.trung_binh(ev.chi_so(top_k(bc.S_bm, 100, bc.k_hh), bc.lq, bc.rong_bm))
    t2_32 = ev.trung_binh(ev.chi_so(top_k(ch.S_bm32, 100, bc.k_hh), bc.lq, bc.rong_bm))
    lk = lsa_k.cat(k)
    if k == bc.l1m.K_MAX:
        ts_ref = [t_lsa]
    else:
        ts_ref = []
        for _ in range(3):
            t0 = time.perf_counter()
            sv.golub_kahan_lanczos(A, k, so_buoc_toi_da=min(min(A.shape), TRAN_S2), tol=1e-8, seed=0, kiem_tra_moi=50)
            ts_ref.append(time.perf_counter() - t0)
    t_cham_f64 = lt.do_thoi_gian(lambda: ch.f64(lk), 5, 1)
    nen_k = ch.chuan_bi_nen(lk)
    t_cham_nen = lt.do_thoi_gian(lambda: ch.nen(nen_k), 5, 1)
    ra["khoa"] = {"L1": {x: r4(v) for x, v in l1_0.items()}, "H2": {x: r4(v) for x, v in h2_0.items()},
                  "T2": {x: r4(v) for x, v in t2_0.items()},
                  "thoi_gian_svd_s": h3.thoi_gian(ts_ref),
                  "thoi_gian_svd_ghi_chu": "S2 seed 0 ở đúng k_can" + (" (chính lần svd_lsa)" if len(ts_ref) == 1 else ""),
                  "thoi_gian_svd_lsa_k800_s": r4(t_lsa),
                  "thoi_gian_cham_ms": {x: round(v * 1e3, 2) if x != "so_lan" else v for x, v in t_cham_f64.items()},
                  "bo_nho": {str(kk): bo_nho(bc, kk, False) for kk in sorted({bc.kL1, bc.kH2})}}
    ghi_log("  khoá", ra["khoa"])

    # chi_nen (SVD khoá)
    x1, x2 = ch.chi_so(*ch.nen(nen_k))
    ra["chi_nen"] = {"L1": h3.tom_tat([x1], l1_0), "H2": h3.tom_tat([x2], h2_0),
                     "T2_float32": h3.tom_tat([t2_32], t2_0),
                     "dat_nguong_L1": h3.dat([x1], l1_0), "dat_nguong_H2": h3.dat([x2], h2_0),
                     "dat_nguong_T2": h3.dat([t2_32], t2_0),
                     "thoi_gian_cham_ms": {x: round(v * 1e3, 2) if x != "so_lan" else v for x, v in t_cham_nen.items()},
                     "bo_nho": {str(kk): bo_nho(bc, kk, True) for kk in sorted({bc.kL1, bc.kH2})}}
    ghi_log("  chỉ nén", {x: ra["chi_nen"][x] for x in ("dat_nguong_L1", "dat_nguong_H2", "dat_nguong_T2")})

    # Ba thuật toán SVD ở đúng k_can; mỗi thuật toán: chấm float64 ("chi_<SVD>") và chấm nén ("gop_<SVD>").
    def s2_k_can(sd):
        if k == bc.l1m.K_MAX:          # tập mở rộng: k_can = k_max, chính là SVD khoá (không tính lại)
            return SimpleNamespace(U=lsa_k.U, s=lsa_k.s, Vt=lsa_k.V.T)
        return sv.golub_kahan_lanczos(A, k, so_buoc_toi_da=min(min(A.shape), TRAN_S2), tol=1e-8, seed=0,
                                      kiem_tra_moi=50)

    svd = {"S2_k_can": (s2_k_can, (0,)),
           "S4_arpack": (lambda sd: sv.s4_arpack(A, k, seed=sd), SEEDS),
           f"S6_b{b6}_q{q6}": (lambda sd: sv.block_krylov(A, k, b=b6, q=q6, seed=sd), SEEDS)}
    tr = float(np.median(ts_ref))
    ra["bien_the"] = {}
    for ten, (f, seeds) in svd.items():
        ts, L1a, H2a, L1g, H2g, tc = [], [], [], [], [], None
        for sd in seeds:
            t0 = time.perf_counter()
            r = f(sd)
            ts.append(time.perf_counter() - t0)
            l = LSA(r.U[:, :k], r.s[:k], r.Vt[:k].T)
            a1, a2 = ch.chi_so(*ch.f64(l))
            L1a.append(a1)
            H2a.append(a2)
            nn = ch.chuan_bi_nen(l)
            g1, g2 = ch.chi_so(*ch.nen(nn))
            L1g.append(g1)
            H2g.append(g2)
            if tc is None:
                tc = lt.do_thoi_gian(lambda: ch.nen(nn), 5, 1)
            ghi_log("  ", ten, "seed", sd, round(ts[-1], 3), "s", "f64 L1", r4(a1["nDCG@10"]), r4(a1["R@100"]),
                    "H2", r4(a2["nDCG@10"]), r4(a2["R@100"]), "| nén L1", r4(g1["nDCG@10"]), r4(g1["R@100"]),
                    "H2", r4(g2["nDCG@10"]), r4(g2["R@100"]))
        if ten == "S2_k_can":
            ts = list(ts_ref)          # thời gian: 3 lần đo ở trên (tất định, cùng phép tính)
        tsvd = h3.thoi_gian(ts)
        tcm = {x: round(v * 1e3, 2) if x != "so_lan" else v for x, v in tc.items()}
        ra["bien_the"][f"chi_{ten}"] = {
            "thoi_gian_svd_s": tsvd, "so_seed": len(seeds), "L1": h3.tom_tat(L1a, l1_0), "H2": h3.tom_tat(H2a, h2_0),
            "dat_nguong_L1_moi_seed": h3.dat(L1a, l1_0), "dat_nguong_H2_moi_seed": h3.dat(H2a, h2_0),
            "thoi_gian_cham_ms": ra["khoa"]["thoi_gian_cham_ms"]}
        ra["bien_the"][f"gop_{ten}"] = {
            "thoi_gian_svd_s": tsvd, "so_seed": len(seeds), "L1": h3.tom_tat(L1g, l1_0), "H2": h3.tom_tat(H2g, h2_0),
            "T2_float32": h3.tom_tat([t2_32], t2_0),
            "dat_nguong_L1_moi_seed": h3.dat(L1g, l1_0), "dat_nguong_H2_moi_seed": h3.dat(H2g, h2_0),
            "dat_nguong_T2": h3.dat([t2_32], t2_0), "thoi_gian_cham_ms": tcm, "bo_nho": ra["chi_nen"]["bo_nho"],
            "nhanh_hon_svd_so_voi_S2_k_can": r4(tr / tsvd["trung_vi"]),
            "nhanh_hon_svd_so_voi_svd_lsa_k800": r4(t_lsa / tsvd["trung_vi"]),
            "svd_cong_cham_s": r4(tsvd["trung_vi"] + tc["trung_vi"])}
        ghi_log("  ", ten, {x: ra["bien_the"][f"gop_{ten}"][x] for x in ra["bien_the"][f"gop_{ten}"]
                            if x.startswith(("dat", "nhanh", "svd_cong"))})
    ra["khoa"]["svd_cong_cham_s"] = {"S2_k_can": r4(tr + t_cham_f64["trung_vi"]),
                                     "svd_lsa_k800": r4(t_lsa + t_cham_f64["trung_vi"])}
    ra["ghi_chu"] = ("SVD và chấm đo riêng trong cùng lượt; không nhân các hệ số riêng lẻ với nhau. S2_k_can tất "
                     "định (một lần tính chỉ số, thời gian 3 lần ở tập chính).")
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
    h3.luu(tong, JSON)
    ghi_log("xong", a.tap, ra["thoi_gian_chay_s"], "s")


if __name__ == "__main__":
    main()
