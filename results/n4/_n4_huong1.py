"""N4, hướng 1 – biểu diễn và lưu trữ ma trận (đề cương 4.7 dòng 1, 5.1 dòng N4; checklist ngày 16).

Chỉ truy vấn **phát triển**, cấu hình **khoá** của từng tập (``configs/khoa.json``), kho tiêu đề kèm tóm tắt như
khi chấm tự động. Đây là phân tích mô tả: không chọn tham số nào.

Phần ``ma_tran`` (ma trận tf×idf :math:`A`, từ × tài liệu, chỉ kho):

- bộ nhớ: CSR float64 chỉ số int32 (đo thật và công thức :math:`12\\,\\mathrm{nnz}+4(m+1)`), CSR chỉ số int64, CSR
  float32, ma trận đặc float64 và float32;
- thời gian (trung vị 21 lần sau 2 lần khởi động): :math:`Ax`, :math:`A^Ty` (một vector) và :math:`AX`,
  :math:`A^TY` (khối 100 cột), với CSR int32, CSR int64, CSR float32, đặc float64, đặc float32; :math:`A^Ty` bằng
  ``A.T`` (CSC, không chép) so với :math:`A^T` lưu sẵn dạng CSR;
- SVD S2 ở *k* = 100 (tol 1e-8, trần 1.000 bước, như N1), seed 0–4, trung vị thời gian, với sáu biểu diễn: CSR có
  :math:`A^T` lưu sẵn (mặc định của ``src.svd.toan_tu``), CSR không lưu :math:`A^T`, CSR chỉ số int64, CSR float32,
  đặc float64, đặc float32. Ghi số bước (= số lần nhân với :math:`A` và với :math:`A^T`) và lệch σ so với CSR
  float64 cùng seed.

Phần ``kieu_so`` (cấu hình khoá: S2 seed 0, *k*\\ :sub:`max` = 800 rồi cắt; L1 *k* của tập, H2 (100; 0,5)):

- ``f64``: tham chiếu, đúng mã chấm (kiểm trung bình trùng ``results/ket_hop/quet_phat_trien.json``);
- ``luu_f32``: SVD float64, lưu :math:`U_k,\\Sigma_k,V_k` và ma trận BM25 ở float32, chấm điểm float32;
- ``svd_f32``: SVD S2 trên :math:`A` float32 (mọi vector Lanczos float32), lưu và chấm float32;
- ``int8``: SVD float64, toạ độ tài liệu nén int8 theo từng hàng (``src.luu_tru.nen_int8``), truy vấn float32;
  BM25 giữ float64 để tách riêng ảnh hưởng của nén.

Với mỗi biến thể: sai số σ (so với S2 float64), lệch điểm (lớn nhất, trung bình), chồng lấn top 10/top 100 với
tham chiếu, số truy vấn đổi top 10, P@10, R@100, nDCG@10 và chênh so với tham chiếu (trung bình đầy đủ), thời gian
chấm điểm 1.000/500 truy vấn (trung vị 5 lần), bộ nhớ vector tài liệu. Nguyên tắc chấp nhận (mục 4.7): nDCG@10
và R@100 không giảm quá 0,002.

Chạy (4 luồng BLAS): ``sh results/n4/_chay_n4.sh "<ghi chú máy>"``. Ghi ``results/n4/huong1_<tập>.json`` và
``_n4_huong1.log``; không ghi ma trận hay vector ra đĩa.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import warnings

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
from src import evaluation as ev  # noqa: E402
from src import luu_tru as lt  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.svd import ToanTu, golub_kahan_lanczos, toan_tu  # noqa: E402
from src.weighting import BM25, TfIdf  # noqa: E402

THU_MUC = "results/n4"
LOG = f"{THU_MUC}/_n4_huong1.log"
SEEDS = (0, 1, 2, 3, 4)
K_SVD = 100
TRAN_S2 = 1000
SO_LAN_NHAN, KHOI_DONG_NHAN = 21, 2
SO_LAN_CHAM = 5
COT_KHOI = 100


def _nap(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kh = _nap("kh13", "results/ket_hop/_ket_hop.py")
n1 = _nap("n1", "results/n1/_do_n1.py")
l1 = kh.l1


def ghi_log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


def luu(duong, ra):
    with open(duong + ".tam", "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(duong + ".tam", duong)


def r4(x):
    return round(float(x), 4)


def e3(x):
    return float(f"{float(x):.3e}")


def ms(t):
    return {k: (round(v * 1e3, 3) if k != "so_lan" else v) for k, v in t.items()}


# --------------------------------------------------------------------------- dựng kho

def dung_kho(tap, khoa, docs, bang):
    c = khoa["cau_hinh"][tap]
    v = dict(kh.doc_v2(docs, "phat_trien"))[tap]
    nhan_q = ev.nhan_danh_gia(v["tc_q"], bang)
    p = kh.tien_xu_ly(v, "tieu_de_tom_tat", kh.NGUONG_TT)
    lq = ev.ma_tran_lien_quan(nhan_q, kh.kho_sau_7(p, v, bang))
    tu_q = p.bien_doi_truy_van([v["bai"][d].tieu_de for d in v["dq"]])
    m1 = TfIdf().hoc(p.tu_kho, p.tu_vung)
    if {"so_tai_lieu_sau_buoc_7": m1.n, "so_tu": len(p.tu_vung)} != c["kho"]:
        raise SystemExit("cỡ kho khác khoa.json")
    m2 = BM25.tu_tf_idf(m1)
    m2.dat_tham_so(c["T2"]["k1"], c["T2"]["b"])
    return c, m1, m2, tu_q, lq, ev.khoa_hoa_ngau_nhien(m1.n)


# --------------------------------------------------------------------------- phần ma trận

def phan_ma_tran(A):
    m, n = A.shape
    A = A.tocsr()
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal(n), rng.standard_normal(m)
    X, Y = rng.standard_normal((n, COT_KHOI)), rng.standard_normal((m, COT_KHOI))
    ra = {"kich_thuoc": [m, n], "nnz": int(A.nnz), "mat_do": e3(A.nnz / (m * n))}
    A64i = lt.doi_chi_so(A, np.int64)
    A32 = A.astype(np.float32)
    At = A.T.tocsr()
    At64i = lt.doi_chi_so(At, np.int64)
    At32 = A32.T.tocsr()
    ra["bo_nho_byte"] = {
        "csr_f64_int32": lt.bo_nho_csr(A), "csr_f64_int32_cong_thuc": lt.uoc_luong_csr(A.nnz, m),
        "csr_f64_int64": lt.bo_nho_csr(A64i), "csr_f32_int32": lt.bo_nho_csr(A32),
        "csr_f64_int32_ca_A_va_At": lt.bo_nho_csr(A) + lt.bo_nho_csr(At),
        "dac_f64": lt.bo_nho_dac(m, n), "dac_f32": lt.bo_nho_dac(m, n, 4)}
    ra["bo_nho_byte"]["ti_le_dac_f64_tren_csr"] = r4(ra["bo_nho_byte"]["dac_f64"] / ra["bo_nho_byte"]["csr_f64_int32"])
    ghi_log("  bộ nhớ", ra["bo_nho_byte"])
    x32, y32, X32, Y32 = (z.astype(np.float32) for z in (x, y, X, Y))
    t = {}

    def do(ten, f):
        t[ten] = ms(lt.do_thoi_gian(f, SO_LAN_NHAN, KHOI_DONG_NHAN))
        ghi_log("   ", ten, t[ten]["trung_vi"], "ms")

    do("csr_int32_Ax", lambda: A @ x)
    do("csr_int32_Aty_luu_At", lambda: At @ y)
    do("csr_int32_Aty_A.T_csc", lambda: A.T @ y)
    do("csr_int32_AX", lambda: A @ X)
    do("csr_int32_AtY_luu_At", lambda: At @ Y)
    do("csr_int32_AtY_A.T_csc", lambda: A.T @ Y)
    do("csr_int64_Ax", lambda: A64i @ x)
    do("csr_int64_Aty_luu_At", lambda: At64i @ y)
    do("csr_int64_AX", lambda: A64i @ X)
    do("csr_f32_Ax", lambda: A32 @ x32)
    do("csr_f32_Aty_luu_At", lambda: At32 @ y32)
    do("csr_f32_AX", lambda: A32 @ X32)
    kiem = {"csr_int64_bang_int32": float(np.abs(A64i @ x - A @ x).max()),
            "At_csr_bang_csc": float(np.abs(At @ y - A.T @ y).max())}
    D = A.toarray()
    do("dac_f64_Ax", lambda: D @ x)
    do("dac_f64_Aty", lambda: D.T @ y)
    do("dac_f64_AX", lambda: D @ X)
    do("dac_f64_AtY", lambda: D.T @ Y)
    kiem["dac_bang_csr_Ax"] = float(np.abs(D @ x - A @ x).max())
    del D
    D32 = A32.toarray()
    do("dac_f32_Ax", lambda: D32 @ x32)
    do("dac_f32_Aty", lambda: D32.T @ y32)
    do("dac_f32_AX", lambda: D32 @ X32)
    del D32
    ra["thoi_gian_nhan_ms"] = t
    ra["kiem_tra_ket_qua_nhan"] = {k: e3(v) for k, v in kiem.items()}
    ra["thoi_gian_nhan_ghi_chu"] = (f"trung vị {SO_LAN_NHAN} lần sau {KHOI_DONG_NHAN} lần khởi động; x, y ngẫu nhiên "
                                    f"(seed 0); khối {COT_KHOI} cột")
    return ra


def _toan_tu_bien_the(A, ten):
    if ten == "csr_luu_At":
        return toan_tu(A)
    if ten == "csr_khong_luu_At":
        return ToanTu(tuple(A.shape), A.__matmul__, A.T.__matmul__, A.dtype)
    if ten == "csr_int64":
        A64, At64 = lt.doi_chi_so(A, np.int64), lt.doi_chi_so(A.T.tocsr(), np.int64)
        return ToanTu(tuple(A.shape), A64.__matmul__, At64.__matmul__, A.dtype)
    if ten == "csr_f32":
        return toan_tu(A.astype(np.float32))
    if ten == "dac_f64":
        return toan_tu(A.toarray())
    if ten == "dac_f32":
        return toan_tu(A.astype(np.float32).toarray())
    raise ValueError(ten)


def phan_svd(A):
    """S2, k = 100, sáu biểu diễn, seed 0–4."""
    bien_the = ("csr_luu_At", "csr_khong_luu_At", "csr_int64", "csr_f32", "dac_f64", "dac_f32")
    ra, s_tc = {}, {}
    for ten in bien_the:
        op = _toan_tu_bien_the(A, ten)        # dựng ngoài phần đo giờ
        tg, buoc, lech, hoi_tu = [], [], [], []
        for s in SEEDS:
            t0 = time.perf_counter()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                r = golub_kahan_lanczos(op, K_SVD, so_buoc_toi_da=TRAN_S2, tol=1e-8, seed=s)
            tg.append(time.perf_counter() - t0)
            buoc.append(r.so_buoc)
            hoi_tu.append(bool(r.hoi_tu) and not w)
            if ten == "csr_luu_At":
                s_tc[s] = r.s
            lech.append(float(np.max(np.abs(r.s - s_tc[s]) / s_tc[s])))
        del op
        ra[ten] = {"thoi_gian_s": {"trung_vi": r4(np.median(tg)), "min": r4(min(tg)), "max": r4(max(tg))},
                   "so_buoc": buoc, "cot_A_moi_lan": buoc, "cot_At_moi_lan": buoc, "hoi_tu": hoi_tu,
                   "lech_sigma_so_voi_csr_f64_max": e3(max(lech))}
        ghi_log("  S2", ten, ra[ten]["thoi_gian_s"], "bước", buoc, "lệch σ", ra[ten]["lech_sigma_so_voi_csr_f64_max"])
    return {"k": K_SVD, "tol": 1e-8, "tran_buoc": TRAN_S2, "seeds": list(SEEDS),
            "ghi_chu": "mỗi bước GKL nhân một lần với A và một lần với Aᵀ; thời gian không gồm dựng toán tử",
            "bien_the": ra}


# --------------------------------------------------------------------------- phần kiểu số

def _cham(S, rong, lq, k_hh):
    xep = top_k(S, 100, k_hh)
    return xep, ev.chi_so(xep, lq, rong)


def _so_sanh(S, xep, cs, S0, xep0, cs0):
    """Lệch điểm, chồng lấn và chênh chỉ số của một biến thể so với tham chiếu."""
    d = np.abs(np.asarray(S, dtype=np.float64) - S0)
    tb, tb0 = ev.trung_binh(cs), ev.trung_binh(cs0)
    return {"lech_diem_max": e3(d.max()), "lech_diem_tb": e3(d.mean()),
            "chong_lan_top10_tb": r4(lt.chong_lan(xep, xep0, 10).mean()),
            "chong_lan_top100_tb": r4(lt.chong_lan(xep, xep0, 100).mean()),
            "so_truy_van_doi_top10": int((xep[:, :10] != xep0[:, :10]).any(axis=1).sum()),
            "chi_so": {k: r4(v) for k, v in tb.items()},
            "chenh": {k: e3(tb[k] - tb0[k]) for k in ev.TEN_CHI_SO},
            "dat_nguong_0_002": bool(tb["nDCG@10"] - tb0["nDCG@10"] >= -0.002 and tb["R@100"] - tb0["R@100"] >= -0.002)}


def phan_kieu_so(c, m1, m2, tu_q, lq, k_hh, tap):
    ra = {}
    kL1, kH2, a = c["L1"]["k"], c["H2"]["k"], c["H2"]["alpha"]
    A = m1.A
    Aq, Q2 = m1.bien_doi_truy_van(tu_q), m2.bien_doi_truy_van(tu_q)
    rong_bm = truy_van_rong(m2, tu_q)

    # Tham chiếu float64 (đúng mã chấm).
    lsa64, tt = l1.svd_lsa(A)
    ra["svd_f64"] = {x: tt[x] for x in ("so_buoc", "hoi_tu", "ly_do_dung", "phan_du_max_tuong_doi", "thoi_gian_s")}
    S_bm = m2.diem(Q2)
    ref = {}
    xep, cs = _cham(S_bm, rong_bm, lq, k_hh)
    ref["T2"] = (S_bm, xep, cs)
    lk = lsa64.cat(kL1)
    S, rong_l1 = lk.diem(Aq), lk.truy_van_rong(Aq)
    ref["L1"] = (S, *_cham(S, rong_l1, lq, k_hh))
    lh = lsa64.cat(kH2)
    S_lh, rong_lh = lh.diem(Aq), lh.truy_van_rong(Aq)
    S = ket_hop_tuyen_tinh(chuan_hoa_min_max(S_lh), chuan_hoa_min_max(S_bm), a, da_chuan_hoa=True)
    ref["H2"] = (S, *_cham(S, rong_lh & rong_bm, lq, k_hh))
    with open("results/ket_hop/quet_phat_trien.json", encoding="utf8") as g:
        qp = json.load(g)["ket_qua"][tap]
    cu = {"T2": qp["T2"], "L1": qp[f"L1_k{kL1}"],
          "H2": next({x: o[x] for x in ev.TEN_CHI_SO} for o in qp["luoi_H2"] if o["k"] == kH2 and o["alpha"] == a)}
    ra["tham_chieu_f64"] = {ma: {"chi_so": kh.tb(ref[ma][2]), "khop_so_da_commit": kh.tb(ref[ma][2]) == cu[ma]}
                            for ma in ref}
    ghi_log("  tham chiếu f64", ra["tham_chieu_f64"])
    if not all(x["khop_so_da_commit"] for x in ra["tham_chieu_f64"].values()):
        raise SystemExit("tham chiếu không trùng số đã commit")

    # SVD float32.
    J = min(min(A.shape), 4 * l1.K_MAX)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lsa32 = LSA.hoc(A.astype(np.float32), l1.K_MAX, thuat_toan="S2", seed=l1.SEED_SVD, so_buoc_toi_da=J,
                        kiem_tra_moi=l1.KIEM_TRA_MOI)
    t32 = time.perf_counter() - t0
    tt32 = lsa32.thong_tin
    lech = np.abs(lsa32.s - lsa64.s) / lsa64.s
    ra["svd_f32"] = {"so_buoc": tt32["so_buoc"], "hoi_tu": tt32["hoi_tu"], "ly_do_dung": tt32["ly_do_dung"],
                     "phan_du_max_tuong_doi": e3(tt32["phan_du_max_tuong_doi"]), "thoi_gian_s": r4(t32),
                     "canh_bao": [str(x.message) for x in w],
                     "sai_so_sigma_max": {str(k): e3(lech[:k].max()) for k in sorted({100, kL1, kH2, l1.K_MAX})},
                     "sai_so_sigma_trung_binh": {str(k): e3(lech[:k].mean()) for k in sorted({100, kL1, kH2, l1.K_MAX})},
                     "ghi_chu": "một lần chạy (seed 0, như cấu hình khoá); thời gian tham khảo"}
    ghi_log("  SVD f32", ra["svd_f32"])

    W32, Q2_32 = m2.W.astype(np.float32), Q2.astype(np.float32)
    S_bm32 = m2.diem(Q2_32, W32)
    bt = {}
    # luu_f32 và svd_f32: lưu và chấm float32 (cả BM25).
    for ten, l in (("luu_f32", lsa64), ("svd_f32", lsa32)):
        bt[ten] = {}
        S2_, xep, cs = S_bm32, *_cham(S_bm32, rong_bm, lq, k_hh)
        bt[ten]["T2"] = _so_sanh(S2_, xep, cs, *ref["T2"])
        S, rong = lt.diem_lsa_kieu(l.U[:, :kL1], l.s[:kL1], l.V[:, :kL1], Aq, np.float32)
        bt[ten]["L1"] = _so_sanh(S, *_cham(S, rong, lq, k_hh), *ref["L1"])
        S_l, rong = lt.diem_lsa_kieu(l.U[:, :kH2], l.s[:kH2], l.V[:, :kH2], Aq, np.float32)
        S = ket_hop_tuyen_tinh(chuan_hoa_min_max(S_l), chuan_hoa_min_max(S_bm32), a, da_chuan_hoa=True)
        bt[ten]["H2"] = _so_sanh(S, *_cham(S, rong & rong_bm, lq, k_hh), *ref["H2"])
        ghi_log("  ", ten, {ma: (x["chenh"], x["chong_lan_top10_tb"]) for ma, x in bt[ten].items()})
    # int8: toạ độ tài liệu nén, truy vấn float32, BM25 float64.
    bt["int8"] = {}
    nen = {}
    for ma, k in (("L1", kL1), ("H2", kH2)):
        l = lsa64.cat(k)
        Z, cthang = lt.nen_int8(lt.toa_do_tai_lieu(l.V, l.s))
        Qn, rong = lt.truy_van_chuan_hoa(l.U, Aq, np.float32)
        S = lt.diem_int8(Qn, Z, cthang)
        can = float(lt.can_sai_so_int8(cthang, k).max())
        nen[ma] = (Z, cthang, Qn)
        if ma == "L1":
            bt["int8"]["L1"] = _so_sanh(S, *_cham(S, rong, lq, k_hh), *ref["L1"])
        else:
            Sh = ket_hop_tuyen_tinh(chuan_hoa_min_max(S), chuan_hoa_min_max(S_bm), a, da_chuan_hoa=True)
            bt["int8"]["H2"] = _so_sanh(Sh, *_cham(Sh, rong & rong_bm, lq, k_hh), *ref["H2"])
            bt["int8"]["H2"]["lech_diem_lsa_max"] = e3(np.abs(S - S_lh).max())
        bt["int8"][ma]["can_ly_thuyet_lech_diem_lsa"] = e3(can)
    ghi_log("   int8", {ma: (x["chenh"], x["chong_lan_top10_tb"]) for ma, x in bt["int8"].items()})
    ra["bien_the"] = bt

    # Thời gian chấm điểm mọi truy vấn phát triển (trung vị) và bộ nhớ vector tài liệu.
    tg, bn = {}, {}
    for ma, k in (("L1", kL1), ("H2", kH2)):
        l = lsa64.cat(k)
        U32, s32, V32 = l.U.astype(np.float32), l.s.astype(np.float32), l.V.astype(np.float32)
        D64, D32 = lt.toa_do_tai_lieu(l.V, l.s), lt.toa_do_tai_lieu(V32, s32, np.float32)
        Qn64, _ = lt.truy_van_chuan_hoa(l.U, Aq)
        Qn32, _ = lt.truy_van_chuan_hoa(U32, Aq, np.float32)
        Z, cthang, _ = nen[ma]
        tg[f"{ma}_k{k}"] = {
            "f64_QDt": ms(lt.do_thoi_gian(lambda: Qn64 @ D64.T, SO_LAN_CHAM, 1)),
            "f32_QDt": ms(lt.do_thoi_gian(lambda: Qn32 @ D32.T, SO_LAN_CHAM, 1)),
            "int8_QZt_khoi": ms(lt.do_thoi_gian(lambda: lt.diem_int8(Qn32, Z, cthang), SO_LAN_CHAM, 1))}
        n_, kk = D64.shape
        bn[f"{ma}_k{k}"] = {"toa_do_tai_lieu": lt.bo_nho_vector_tai_lieu(n_, kk),
                            "U_k": {"float64": int(l.U.nbytes), "float32": int(U32.nbytes)}}
        ghi_log("  chấm điểm", ma, {x: y["trung_vi"] for x, y in tg[f"{ma}_k{k}"].items()}, "ms")
    ra["thoi_gian_cham_ms"] = tg
    ra["thoi_gian_cham_ghi_chu"] = (f"{len(tu_q)} truy vấn phát triển × {m1.n} tài liệu; chỉ phép nhân truy vấn "
                                    f"(đã chiếu, chuẩn hoá) với toạ độ tài liệu; trung vị {SO_LAN_CHAM} lần sau 1 lần "
                                    "khởi động")
    ra["bo_nho_byte"] = bn
    return ra


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tap", choices=("chinh", "mo_rong"))
    ap.add_argument("ghi_chu")
    ap.add_argument("--phan", nargs="+", default=["ma_tran", "svd", "kieu_so"])
    a = ap.parse_args()
    os.makedirs(THU_MUC, exist_ok=True)
    duong = f"{THU_MUC}/huong1_{a.tap}.json"
    ra = json.load(open(duong, encoding="utf8")) if os.path.exists(duong) else {}
    ra["may"] = n1.thong_tin_day_du(a.ghi_chu)
    ra["tap_truy_van"] = "phat_trien"
    with open("configs/khoa.json", encoding="utf8") as g:
        khoa = json.load(g)
    t0 = time.time()
    ghi_log("==== tập", a.tap, "phần", a.phan)
    docs = kh.dt.doc_ban_ghi(kh.dt.DOCS)
    c, m1, m2, tu_q, lq, k_hh = dung_kho(a.tap, khoa, docs, ev.doc_bang_gop_tap_chi())
    del docs
    ra["cau_hinh_khoa"] = {"T2": c["T2"], "L1": c["L1"], "H2": c["H2"], "kho": c["kho"],
                           "so_truy_van_phat_trien": len(tu_q)}
    if "ma_tran" in a.phan:
        ra["ma_tran"] = phan_ma_tran(m1.A)
        luu(duong, ra)
    if "svd" in a.phan:
        ra["svd_theo_bieu_dien"] = phan_svd(m1.A)
        luu(duong, ra)
    if "kieu_so" in a.phan:
        ra["kieu_so"] = phan_kieu_so(c, m1, m2, tu_q, lq, k_hh, a.tap)
    ra.setdefault("thoi_gian_chay_s", {})[" ".join(a.phan)] = round(time.time() - t0, 1)
    luu(duong, ra)
    ghi_log("xong", a.tap, round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
