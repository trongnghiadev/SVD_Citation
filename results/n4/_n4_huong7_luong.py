"""N4, hướng 7, phần CPU – thời gian SVD và chấm điểm theo số luồng BLAS 1/2/4/8 (đề cương 4.7 dòng 7).

Chỉ truy vấn **phát triển**, cấu hình **khoá**. Phân tích mô tả, không đổi cấu hình khoá (4 luồng).

Số luồng đổi **trong cùng một tiến trình** bằng ``threadpoolctl`` cho cả hai bản OpenBLAS của image, đọc lại để
kiểm (``src.do_luong.dat_luong``). Mỗi vòng chạy mọi cặp (việc, số luồng) một lần theo hoán vị ngẫu nhiên riêng,
sau một lần khởi động (và chờ luồng BLAS của phép trước nghỉ hẳn, ``src.do_luong.cho_lang``), nên trôi nhiệt độ của máy ảnh hưởng đều lên mọi số luồng.

- ``svd``: S2 (thuật toán khoá), S4 (ARPACK), S6 (Block Krylov) ở *k* = 100 trên tập chính, ``SO_VONG`` lần; S2 và S6
  ở *k* = 800 trên tập mở rộng (S2 3 lần vì mỗi lần vài phút, S6 5 lần). Cùng seed 0 ở mọi lần, nên khác nhau chỉ
  do số luồng. Mỗi lần ghi thời gian riêng của từng phần: phép nhân ma trận thưa (SciPy, một luồng) và các phần
  còn lại (BLAS/LAPACK).
- ``cham``: chấm mọi truy vấn phát triển: ``bm25`` (thưa × thưa), ``lsa`` (chiếu truy vấn + ``gemm``, *k* của L1),
  ``ket_hop`` (chuẩn hoá min-max hai ma trận điểm, cộng, NumPy một luồng), ``top_k`` (một ma trận điểm) và ``toan_bo``
  (T2, L1, H2 từ đầu đến top 100).
- ``nhan``: các phép nền: :math:`Ax` và :math:`AX` thưa, ``gemv``, ``gemm``, QR Householder, QR có chọn trụ. Tỉ số
  thời gian CPU trên thời gian đồng hồ cho biết phép nào thật sự dùng nhiều nhân.

Kiểm: σ, chỉ số L1/H2 và top 100 ở mỗi số luồng so với 4 luồng; bản S2 4 luồng phải trùng số đã commit.

Chạy: ``sh results/n4/_chay_huong7.sh "<ghi chú máy>" chinh`` (rồi ``mo_rong``). Ghi ``results/n4/huong7_luong.json``,
``_n4_huong7_luong.log``; ``docker ps`` trước và sau ở ``_may.log``.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
from src import do_luong as dl  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import svd as sv  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k  # noqa: E402

THU_MUC = "results/n4"
JSON = f"{THU_MUC}/huong7_luong.json"
LOG = f"{THU_MUC}/_n4_huong7_luong.log"
CAC_P = (1, 2, 4, 8)
P_KHOA = 4
SO_VONG = {"chinh": {"S2": 7, "S4": 7, "S6": 7}, "mo_rong": {"S2": 3, "S6": 5}}
SO_VONG_CHAM = 15
SO_VONG_NHAN = 9
S6 = {"chinh": (20, 18), "mo_rong": (60, 18)}

_spec = importlib.util.spec_from_file_location("n4h3", "results/n4/_n4_huong3.py")
h3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h3)
r4, e3 = h3.r4, h3.e3


def ghi_log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


def r6(x):
    return round(float(x), 6)


def tong_hop(lan):
    """``{(việc, p): [(giây, giây CPU, {phần: giây})]}`` → trung vị, min, max, tăng tốc, hiệu suất, tỉ số CPU."""
    ra = {}
    for v in dict.fromkeys(x[0] for x in lan):
        tv = {p: float(np.median([z[0] for z in lan[(v, p)]])) for p in CAC_P}
        tt = dl.tang_toc(tv)
        ra[v] = {}
        for p in CAC_P:
            ds = lan[(v, p)]
            ts = [z[0] for z in ds]
            # Cặp trong cùng vòng: tỉ số T_1/T_p của từng vòng, để thấy độ dao động của hệ số tăng tốc.
            cap = [a[0] / b[0] for a, b in zip(lan[(v, 1)], ds)]
            d = {"trung_vi": r6(tv[p]), "min": r6(min(ts)), "max": r6(max(ts)), "so_lan": len(ts),
                 "cac_lan": [r6(x) for x in ts], "tang_toc": r4(tt[p]["tang_toc"]), "hieu_suat": r4(tt[p]["hieu_suat"]),
                 "tang_toc_tung_vong_min_max": [r4(min(cap)), r4(max(cap))],
                 "cpu_tren_dong_ho": r4(np.median([z[1] / z[0] for z in ds]))}
            if ds[0][2]:
                d["phan_s"] = {k: r4(np.median([z[2].get(k, 0.0) for z in ds])) for k in ds[0][2]}
            ra[v][str(p)] = d
    return ra


def chay_xen_ke(viec, so_vong, ten, seed=0, giu=None):
    """``viec``: ``{tên: hàm trả (kết quả, {phần: giây} hoặc None)}``. ``so_vong``: số vòng, hoặc ``{tên: số vòng}``.
    ``giu(tên, p, kết quả)`` gọi ở lần đo đầu của mỗi cặp (ngoài phần tính giờ).

    Hạn chế: seed xáo chỉ phụ thuộc số thứ tự vòng, nên **mọi lượt chạy cùng một dãy hoán vị**. Chạy lại lượt hai không
    kiểm được ảnh hưởng của thứ tự, và với 3 vòng (S2 ở *k* = 800) dãy này không cân bằng vị trí: 1 luồng luôn chạy
    ngay trước 2 luồng, 4 luồng luôn chạy trước 8 luồng. Giữ nguyên để mã khớp số đã đo (``report/21`` mục 3.2).
    """
    sl = so_vong if isinstance(so_vong, dict) else {v: so_vong for v in viec}
    lan = defaultdict(list)
    for v in viec:                                      # khởi động, 4 luồng
        with dl.dat_luong(P_KHOA):
            viec[v]()
    rng_seed = seed
    for i in range(max(sl.values())):
        cap = [(v, p) for v in viec if i < sl[v] for p in CAC_P]
        for v, p in dl.thu_tu_xao(cap, 1, seed=1000 * rng_seed + i)[0]:
            with dl.dat_luong(p):
                dl.cho_lang()
                t, c, (kq, phan) = dl.do_mot_lan(viec[v])
            lan[(v, p)].append((t, c, dict(phan) if phan else None))
            if giu is not None and len(lan[(v, p)]) == 1:
                giu(v, p, kq)
            del kq
            if ten == "svd":
                ghi_log("   ", ten, "vòng", i + 1, v, p, "luồng", r4(t), "s, CPU", r4(c / t),
                        {k: r4(x) for k, x in (phan or {}).items()})
    # Giữ thứ tự (việc, p) cố định trong json.
    return tong_hop({(v, p): lan[(v, p)] for v in viec for p in CAC_P})


# --------------------------------------------------------------------------- SVD

def viec_svd(bc):
    A, k = bc.A, bc.k_can
    b, q = S6[bc.tap]

    def s2():
        dh = dl.DongHo()
        op = dl.boc_toan_tu(A, dh)
        with dl.tam_thay(sv, uoc_luong_phan_du=dh.boc("uoc_luong_phan_du", sv.uoc_luong_phan_du)):
            r = dh.boc("tai_truc_giao_va_con_lai", sv.golub_kahan_lanczos)(
                op, k, so_buoc_toi_da=min(min(A.shape), 3200), tol=1e-8, seed=0, kiem_tra_moi=50)
        return r, dh.rieng

    def s4():
        dh = dl.DongHo()
        r = dh.boc("arpack_va_con_lai", sv.s4_arpack)(dl.boc_toan_tu(A, dh), k, seed=0)
        return r, dh.rieng

    def s6():
        dh = dl.DongHo()
        op = dl.boc_toan_tu(A, dh)
        with dl.tam_thay(sv, _truc_giao_khoi=dh.boc("truc_giao_khoi", sv._truc_giao_khoi),
                         _rayleigh_ritz=dh.boc("rayleigh_ritz", sv._rayleigh_ritz)):
            r = dh.boc("con_lai", sv.block_krylov)(op, k, b=b, q=q, seed=0)
        return r, dh.rieng

    return {"S2": s2, "S4": s4, "S6": s6}


def phan_svd(bc):
    sl = SO_VONG[bc.tap]
    viec = {v: f for v, f in viec_svd(bc).items() if v in sl}
    k = bc.k_can
    giu = {}

    def luu_kq(v, p, r):
        l = LSA(r.U[:, :k], r.s[:k], r.Vt[:k].T)
        a, b = l.cat(bc.kL1), l.cat(bc.kH2)
        Sh = ket_hop_tuyen_tinh(chuan_hoa_min_max(b.diem(bc.Aq)), bc.Bn, bc.a, da_chuan_hoa=True)
        giu[(v, p)] = {"s": l.s.copy(), "buoc": getattr(r, "so_buoc", None),
                       "X1": top_k(a.diem(bc.Aq), 100, bc.k_hh), "X2": top_k(Sh, 100, bc.k_hh), "cs": bc.cham_lsa(l)}

    ra = {"k": k, "S6": dict(zip(("b", "q"), S6[bc.tap])), "thoi_gian_s": chay_xen_ke(viec, sl, "svd", giu=luu_kq)}
    kiem = {}
    for v in viec:
        g0 = giu[(v, P_KHOA)]
        kiem[v] = {}
        for p in CAC_P:
            g = giu[(v, p)]
            kiem[v][str(p)] = {
                "so_buoc": g["buoc"], "lech_sigma_tuong_doi_max": e3(np.max(np.abs(g["s"] - g0["s"]) / g0["s"])),
                "lech_chi_so_max": e3(max(abs(a[t] - b[t]) for a, b in zip(g["cs"], g0["cs"]) for t in ev.TEN_CHI_SO)),
                "so_truy_van_khac_top10": {"L1": int((g["X1"][:, :10] != g0["X1"][:, :10]).any(axis=1).sum()),
                                           "H2": int((g["X2"][:, :10] != g0["X2"][:, :10]).any(axis=1).sum())},
                "so_truy_van_khac_top100": {"L1": int((g["X1"] != g0["X1"]).any(axis=1).sum()),
                                            "H2": int((g["X2"] != g0["X2"]).any(axis=1).sum())},
                "L1": {t: r4(x) for t, x in g["cs"][0].items()}, "H2": {t: r4(x) for t, x in g["cs"][1].items()}}
            ghi_log("  kiểm", v, p, kiem[v][str(p)])
    khop = {ma: kiem["S2"][str(P_KHOA)][ma] == bc.so_commit[ma] for ma in ("L1", "H2")}
    if not all(khop.values()):
        raise SystemExit(f"S2 4 luồng không trùng số đã commit: {khop}")
    ra["kiem_so_voi_4_luong"] = kiem
    ra["S2_4_luong_khop_so_da_commit"] = khop
    # Amdahl: nếu chỉ phép nhân thưa là tuần tự. Với S2 ở k = 800 cận này quá lỏng, vì uoc_luong_phan_du cũng chạy một
    # luồng; cận dùng trong báo cáo tính lại từ phan_s ở _bang_huong5_7.py.
    ra["phan_nhan_thua_khi_1_luong"] = {
        v: {"ti_le": r4(x["1"]["phan_s"]["nhan_thua"] / x["1"]["trung_vi"]),
            "can_amdahl": {str(p): r4(dl.amdahl(x["1"]["phan_s"]["nhan_thua"] / x["1"]["trung_vi"], p)) for p in CAC_P}}
        for v, x in ra["thoi_gian_s"].items()}
    ghi_log("  phần nhân thưa", ra["phan_nhan_thua_khi_1_luong"])
    return ra


# --------------------------------------------------------------------------- chấm điểm

def phan_cham(bc):
    with dl.dat_luong(P_KHOA):
        # Tập mở rộng cần k = 800; ở đây chỉ đo tốc độ chấm nên lấy S6 cho nhanh (cùng cỡ mảng).
        b, q = S6[bc.tap]
        r = sv.block_krylov(bc.A, bc.k_can, b=b, q=q, seed=0)
    l = LSA(r.U, r.s, r.Vt.T)
    a, h = l.cat(bc.kL1), l.cat(bc.kH2)
    Q2 = bc.m2.bien_doi_truy_van(bc.tu_q)
    S1, S2 = a.diem(bc.Aq), bc.m2.diem(Q2)
    kh = bc.k_hh

    def toan_bo():
        sb = bc.m2.diem(Q2)
        x2 = top_k(sb, 100, kh)
        x1 = top_k(a.diem(bc.Aq), 100, kh)
        return (x1, x2, top_k(ket_hop_tuyen_tinh(h.diem(bc.Aq), sb, bc.a), 100, kh)), None

    viec = {"bm25": lambda: (bc.m2.diem(Q2), None), "lsa": lambda: (a.diem(bc.Aq), None),
            "ket_hop": lambda: (ket_hop_tuyen_tinh(S1, S2, bc.a), None), "top_k": lambda: (top_k(S1, 100, kh), None),
            "toan_bo": toan_bo}
    giu = {}

    def luu_kq(v, p, kq):
        giu[(v, p)] = [x.copy() for x in kq] if isinstance(kq, tuple) else kq

    ra = {"so_truy_van": len(bc.tu_q), "so_tai_lieu": int(bc.A.shape[1]), "k_L1": bc.kL1, "k_H2": bc.kH2,
          "thoi_gian_s": chay_xen_ke(viec, SO_VONG_CHAM, "cham", seed=1, giu=luu_kq)}
    ra["kiem"] = {str(p): {"lech_diem_lsa_max": e3(np.abs(giu[("lsa", p)] - giu[("lsa", P_KHOA)]).max()),
                           "lech_diem_bm25_max": e3(np.abs(giu[("bm25", p)] - giu[("bm25", P_KHOA)]).max()),
                           "so_truy_van_khac_top100_T2_L1_H2":
                               [int((x != y).any(axis=1).sum())
                                for x, y in zip([giu[("toan_bo", p)][i] for i in (1, 0, 2)],
                                                [giu[("toan_bo", P_KHOA)][i] for i in (1, 0, 2)])]} for p in CAC_P}
    for v, x in ra["thoi_gian_s"].items():
        ghi_log("  chấm", v, {p: (r4(1e3 * y["trung_vi"]), y["tang_toc"], y["cpu_tren_dong_ho"]) for p, y in x.items()})
    ghi_log("  kiểm chấm", ra["kiem"])
    return ra


# --------------------------------------------------------------------------- phép nền

def phan_nhan(bc):
    A = bc.A
    At = A.T.tocsr()
    m, n = A.shape
    rng = np.random.default_rng(0)
    x, y, X = rng.standard_normal(n), rng.standard_normal(m), rng.standard_normal((n, 100))
    U = np.asfortranarray(rng.standard_normal((m, 400)))
    Y = rng.standard_normal((m, 100))

    def lap(f, so):
        def g():
            for _ in range(so):
                z = f()
            return z, None
        return g

    viec = {"Ax_thua_va_Aty_thua_x100": lap(lambda: (A @ x, At @ y), 100), "AX_thua_100_cot_x10": lap(lambda: A @ X, 10),
            "gemv_tai_truc_giao_400_cot_x50": lap(lambda: y - U @ (U.T @ y), 50),
            "gemm_UtY_400x100_x10": lap(lambda: U.T @ Y, 10),
            "qr_householder_100_cot_x3": lap(lambda: sv.sl.qr(Y, mode="economic", check_finite=False), 3),
            "qr_chon_tru_100_cot_x3": lap(lambda: sv.sl.qr(Y, mode="economic", pivoting=True, check_finite=False), 3)}
    ra = {"thoi_gian_s": chay_xen_ke(viec, SO_VONG_NHAN, "nhan", seed=2),
          "ghi_chu": f"A {m}×{n}, nnz {A.nnz}; U {m}×400, Y {m}×100; mỗi lần đo gồm số lần lặp ghi ở tên"}
    for v, z in ra["thoi_gian_s"].items():
        ghi_log("  phép nền", v, {p: (r4(1e3 * u["trung_vi"]), u["tang_toc"], u["cpu_tren_dong_ho"]) for p, u in z.items()})
    return ra


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tap", choices=("chinh", "mo_rong"))
    ap.add_argument("ghi_chu", nargs="?", default="")
    ap.add_argument("--khoa", help="khoá ghi trong json (mặc định: tên tập); dùng cho lượt lặp lại, không đè lượt đầu")
    a = ap.parse_args()
    t0 = time.time()
    n1m = h3._nap("n1", "results/n1/_do_n1.py")
    bc = h3.BoiCanh(a.tap)
    with dl.dat_luong(P_KHOA):
        may = n1m.thong_tin_day_du(a.ghi_chu)
    may["so_cpu_nhin_thay"] = len(os.sched_getaffinity(0))
    may["kiem_luong"] = {}
    for p in CAC_P:
        with dl.dat_luong(p) as thuc:
            may["kiem_luong"][str(p)] = thuc
    ghi_log("====", a.tap, "CPU", may["so_cpu_nhin_thay"], "luồng thật", may["kiem_luong"])
    ra = {"may": may, "cac_so_luong": list(CAC_P)}
    ra["nhan"] = phan_nhan(bc)
    ra["cham"] = phan_cham(bc)
    ra["svd"] = phan_svd(bc)
    ra["thoi_gian_chay_s"] = round(time.time() - t0, 1)
    tong = json.load(open(JSON, encoding="utf8")) if os.path.exists(JSON) else {}
    tong["tap_truy_van"] = "phat_trien"
    tong[a.khoa or a.tap] = ra
    h3.luu(tong, JSON)
    ghi_log("xong", a.tap, ra["thoi_gian_chay_s"], "s")


if __name__ == "__main__":
    main()
