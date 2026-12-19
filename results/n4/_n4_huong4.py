"""N4, hướng 4 – tối ưu phép toán ma trận trên kho của cấu hình khoá (đề cương 4.7 dòng 4; checklist ngày 17).

Chỉ truy vấn **phát triển**. Phân tích mô tả, không đổi cấu hình khoá. Không gian LSA lấy từ ``svd_lsa`` của mã
chấm (S2 seed 0, *k*\\ :sub:`max` = 800 rồi cắt) ở *k* của L1 và H2 của tập.

1. ``truy_van``: điểm cosine LSA của mọi truy vấn phát triển, **từng truy vấn** (``diem_lsa_tung_truy_van``,
   ma trận – vector) so với **theo lô** (``diem_lsa_theo_lo``, một ``gemm``) và với ``LSA.diem`` của mã chấm;
   thêm một cặp với ma trận truy vấn đã đổi sang đặc, để vòng lặp không tốn công cắt cột của ma trận thưa.
   Kiểm lệch điểm lớn nhất và top 100 trùng.
2. ``top_k``: chọn top 100 từ ma trận điểm L1: ``retrieval.top_k`` (``argpartition`` cả ma trận, mã chấm),
   ``evaluation.xep_hang`` (``partition`` từng hàng), sắp xếp đầy đủ từng hàng có quy tắc hoà
   (``top_k_sap_xep_day_du``) và ``np.argsort`` cả ma trận (không xử lý hoà, chỉ để so tốc độ). Kiểm kết quả trùng.
3. ``qr``: QR của khối :math:`Y=A\\Omega` (:math:`m\\times120` và, với tập mở rộng, :math:`m\\times820` như S3 ở
   *k* = 800): Householder (``scipy.linalg.qr``), CholeskyQR2 có quay về (``src.toi_uu.cholesky_qr2``); mất trực
   giao. Số 🔢 (0,55 s so với 5,46 s; thất bại ở :math:`10^{10}`) đo trên ma trận 103 GB, nằm ở N10
   (``results/n10``).
4. ``s3_cqr2``: S3 *q* = 2, *p* = 20 ở :math:`k_{can}` với QR Householder (``svd_ngau_nhien_qr``, cùng phép tính như
   ``src.svd.svd_ngau_nhien``) so với CholeskyQR2, seed 0–4: thời gian, lệch σ giữa hai bản, số lần quay về, chỉ
   số L1/H2 và top 100 trùng.

Thời gian: trung vị ``SO_LAN`` lần sau 1 lần khởi động (``src.luu_tru.do_thoi_gian``). Chạy:
``sh results/n4/_chay_ngay17.sh n4 "<ghi chú máy>" results/n4/_n4_huong4.py chinh`` (rồi ``mo_rong``).
Ghi ``results/n4/huong4.json``, ``_n4_huong4.log``.
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from src import evaluation as ev  # noqa: E402
from src import luu_tru as lt  # noqa: E402
from src import svd as sv  # noqa: E402
from src import toi_uu as tu  # noqa: E402
from src.retrieval import LSA, top_k  # noqa: E402

THU_MUC = "results/n4"
JSON = f"{THU_MUC}/huong4.json"
LOG = f"{THU_MUC}/_n4_huong4.log"
SEEDS = (0, 1, 2, 3, 4)
SO_LAN = 7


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


def ms(t):
    return {k: (round(v * 1e3, 3) if k != "so_lan" else v) for k, v in t.items()}


def do(f, so_lan=SO_LAN):
    return ms(lt.do_thoi_gian(f, so_lan, 1))


def phan_truy_van(bc, lsa):
    ra = {}
    for ma, k in (("L1", bc.kL1), ("H2", bc.kH2)):
        if f"k{k}" in ra:
            ra[f"k{k}"]["dung_cho"].append(ma)
            continue
        l = lsa.cat(k)
        D = tu.toa_do_lsa(l.U, l.s, l.V)
        U, Aq = l.U, bc.Aq
        Aqd = np.asfortranarray(Aq.toarray())     # truy vấn dạng đặc: vòng lặp không tốn công cắt cột thưa
        S_ma, S_tung, S_lo = l.diem(Aq), tu.diem_lsa_tung_truy_van(U, D, Aq), tu.diem_lsa_theo_lo(U, D, Aq)
        x = {"dung_cho": [ma],
             "tung_truy_van_ms": do(lambda: tu.diem_lsa_tung_truy_van(U, D, Aq), 3),
             "tung_truy_van_Aq_dac_ms": do(lambda: tu.diem_lsa_tung_truy_van(U, D, Aqd), 3),
             "theo_lo_ms": do(lambda: tu.diem_lsa_theo_lo(U, D, Aq)),
             "theo_lo_Aq_dac_ms": do(lambda: tu.diem_lsa_theo_lo(U, D, Aqd)),
             "LSA_diem_ma_cham_ms": do(lambda: l.diem(Aq)),
             "lech_tung_so_voi_lo_max": e3(np.abs(S_tung - S_lo).max()),
             "lech_lo_so_voi_ma_cham_max": e3(np.abs(S_lo - S_ma).max()),
             "top100_trung_tung_va_lo": bool(np.array_equal(top_k(S_tung, 100, bc.k_hh), top_k(S_lo, 100, bc.k_hh))),
             "top100_trung_lo_va_ma_cham": bool(np.array_equal(top_k(S_lo, 100, bc.k_hh),
                                                               top_k(S_ma, 100, bc.k_hh)))}
        x["nhanh_hon"] = r4(x["tung_truy_van_ms"]["trung_vi"] / x["theo_lo_ms"]["trung_vi"])
        x["nhanh_hon_Aq_dac"] = r4(x["tung_truy_van_Aq_dac_ms"]["trung_vi"] / x["theo_lo_Aq_dac_ms"]["trung_vi"])
        ra[f"k{k}"] = x
        ghi_log("  truy vấn", k, {y: x[y]["trung_vi"] for y in x if y.endswith("_ms")},
                "×", x["nhanh_hon"], x["nhanh_hon_Aq_dac"], x["lech_tung_so_voi_lo_max"], x["top100_trung_tung_va_lo"])
    ra["ghi_chu"] = (f"{bc.Aq.shape[1]} truy vấn × {bc.A.shape[1]} tài liệu; từng truy vấn: trung vị 3 lần, theo lô "
                     f"và mã chấm: trung vị {SO_LAN} lần, sau 1 lần khởi động")
    return ra


def phan_top_k(bc, lsa):
    S = lsa.cat(bc.kL1).diem(bc.Aq)
    kh = bc.k_hh
    X0 = top_k(S, 100, kh)
    X1 = ev.xep_hang(S, 100, kh)
    X2 = tu.top_k_sap_xep_day_du(S, 100, kh)
    X3 = np.argsort(-S, axis=1, kind="stable")[:, :100]
    ra = {"kich_thuoc_S": list(S.shape),
          "argpartition_ca_ma_tran_ms": do(lambda: top_k(S, 100, kh)),
          "partition_tung_hang_ms": do(lambda: ev.xep_hang(S, 100, kh)),
          "sap_xep_day_du_tung_hang_co_hoa_ms": do(lambda: tu.top_k_sap_xep_day_du(S, 100, kh), 3),
          "argsort_ca_ma_tran_khong_xu_ly_hoa_ms": do(lambda: np.argsort(-S, axis=1, kind="stable")[:, :100], 3),
          "trung_ket_qua": {"partition_tung_hang": bool(np.array_equal(X0, X1)),
                            "sap_xep_day_du_co_hoa": bool(np.array_equal(X0, X2)),
                            "argsort_khong_xu_ly_hoa_so_hang_khac": int((X0 != X3).any(axis=1).sum())},
          "ghi_chu": "ma trận điểm L1 ở k của L1; sắp xếp đầy đủ và argsort: trung vị 3 lần"}
    t0 = ra["argpartition_ca_ma_tran_ms"]["trung_vi"]
    ra["he_so_so_voi_argpartition"] = {x: r4(ra[x]["trung_vi"] / t0) for x in (
        "partition_tung_hang_ms", "sap_xep_day_du_tung_hang_co_hoa_ms", "argsort_ca_ma_tran_khong_xu_ly_hoa_ms")}
    ghi_log("  top k", {x: ra[x]["trung_vi"] for x in ra if x.endswith("_ms")}, ra["trung_ket_qua"])
    return ra


def phan_qr(bc):
    A = bc.A
    m, n = A.shape
    ra = {}
    for l in ((120,) if bc.k_can <= 100 else (120, bc.k_can + 20)):
        Y = np.asarray(A @ np.random.default_rng(9).standard_normal((n, l)))
        rc = tu.cholesky_qr2(Y)
        Qh, _ = tu.qr_householder(Y)
        sR = np.linalg.svd(Qh.T @ Y, compute_uv=False)
        x = {"kich_thuoc": [m, l], "so_dieu_kien_Y": e3(sR[0] / sR[-1]),
             "householder_ms": do(lambda: tu.qr_householder(Y)),
             "cholesky_qr2_co_kiem_truc_giao_ms": do(lambda: tu.cholesky_qr2(Y)),
             "cholesky_qr2_khong_kiem_ms": do(lambda: tu.cholesky_qr2(Y, kiem_truc_giao=False)),
             "cach_cqr2": rc.cach, "mat_truc_giao": {"householder": e3(tu.mat_truc_giao(Qh)),
                                                    "cholesky_qr2": e3(tu.mat_truc_giao(rc.Q))}}
        x["nhanh_hon_khong_kiem"] = r4(x["householder_ms"]["trung_vi"] / x["cholesky_qr2_khong_kiem_ms"]["trung_vi"])
        x["nhanh_hon_co_kiem"] = r4(x["householder_ms"]["trung_vi"] / x["cholesky_qr2_co_kiem_truc_giao_ms"]["trung_vi"])
        ra[f"l{l}"] = x
        ghi_log("  QR", m, l, {y: x[y]["trung_vi"] for y in x if y.endswith("_ms")}, x["mat_truc_giao"], x["cach_cqr2"])
    return ra


def phan_s3_cqr2(bc):
    A, k = bc.A, bc.k_can
    ra = {"k": k, "p": 20, "q": 2}
    tg = {"householder": [], "cholesky_qr2": []}
    lech, quay_ve, trung, chi_so = [], [], [], {"householder": [], "cholesky_qr2": []}
    for sd in SEEDS:
        kq = {}
        for cach in tg:
            t0 = time.perf_counter()
            r, dem = tu.svd_ngau_nhien_qr(A, k, p=20, q=2, seed=sd, qr=cach)
            tg[cach].append(time.perf_counter() - t0)
            kq[cach] = r
            if cach == "cholesky_qr2":
                quay_ve.append(dem["quay_ve"])
                ra["so_qr_moi_lan"] = dem["so_qr"]
            l = LSA(r.U[:, :k], r.s[:k], r.Vt[:k].T)
            chi_so[cach].append(bc.cham_lsa(l))
        lech.append(float(np.max(np.abs(kq["cholesky_qr2"].s - kq["householder"].s) / kq["householder"].s)))
        Sa = LSA(kq["householder"].U, kq["householder"].s, kq["householder"].Vt.T).cat(bc.kL1).diem(bc.Aq)
        Sb = LSA(kq["cholesky_qr2"].U, kq["cholesky_qr2"].s, kq["cholesky_qr2"].Vt.T).cat(bc.kL1).diem(bc.Aq)
        trung.append(bool(np.array_equal(top_k(Sa, 100, bc.k_hh), top_k(Sb, 100, bc.k_hh))))
    ra["thoi_gian_s"] = {c: h3.thoi_gian(v) for c, v in tg.items()}
    ra["nhanh_hon"] = r4(np.median(tg["householder"]) / np.median(tg["cholesky_qr2"]))
    ra["lech_sigma_hai_ban_max"] = e3(max(lech))
    ra["so_lan_quay_ve"] = quay_ve
    ra["top100_L1_trung_moi_seed"] = trung
    ra["chi_so"] = {c: {"L1": {t: r4(np.mean([d[0][t] for d in v])) for t in ev.TEN_CHI_SO},
                        "H2": {t: r4(np.mean([d[1][t] for d in v])) for t in ev.TEN_CHI_SO}} for c, v in chi_so.items()}
    ra["ghi_chu"] = "không có lần khởi động riêng; hai bản chạy xen kẽ cùng seed"
    ghi_log("  S3 q2 QR", ra["thoi_gian_s"], "×", ra["nhanh_hon"], "lệch σ", ra["lech_sigma_hai_ban_max"], quay_ve, trung)
    return ra


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tap", choices=("chinh", "mo_rong"))
    ap.add_argument("ghi_chu", nargs="?", default="")
    a = ap.parse_args()
    n1m = _nap("n1", "results/n1/_do_n1.py")
    t0 = time.time()
    ghi_log("==== tập", a.tap)
    bc = h3.BoiCanh(a.tap)
    lsa, tt = bc.l1m.svd_lsa(bc.A)
    l1_0, h2_0 = bc.cham_lsa(lsa)
    if {x: r4(v) for x, v in l1_0.items()} != bc.so_commit["L1"] or \
            {x: r4(v) for x, v in h2_0.items()} != bc.so_commit["H2"]:
        raise SystemExit("tham chiếu không trùng số đã commit")
    ra = {"may": n1m.thong_tin_day_du(a.ghi_chu), "kich_thuoc": list(bc.A.shape), "k_L1": bc.kL1, "k_H2": bc.kH2,
          "so_truy_van_phat_trien": len(bc.tu_q)}
    ra["truy_van"] = phan_truy_van(bc, lsa)
    ra["top_k"] = phan_top_k(bc, lsa)
    ra["qr"] = phan_qr(bc)
    ra["s3_cqr2"] = phan_s3_cqr2(bc)
    ra["thoi_gian_chay_s"] = round(time.time() - t0, 1)
    tong = json.load(open(JSON, encoding="utf8")) if os.path.exists(JSON) else {}
    tong["tap_truy_van"] = "phat_trien"
    tong[a.tap] = ra
    h3.luu(tong, JSON)
    ghi_log("xong", a.tap, ra["thoi_gian_chay_s"], "s")


if __name__ == "__main__":
    main()
