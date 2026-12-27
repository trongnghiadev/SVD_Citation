"""N4, hướng 5 – feature hashing so với từ điển đầy đủ: va chạm, bộ nhớ và chất lượng (đề cương 4.7 dòng 5; [18]).

Chỉ truy vấn **phát triển**, cấu hình **khoá** của từng tập (``configs/khoa.json``). Phân tích mô tả: không chọn tham
số nào, không thay cấu hình khoá. Hàm băm, lý do không dấu, thứ tự tính trọng số: xem ``src/bam_tu.py``.

Các bản được chấm (T1, T2, L1, H2 với tham số khoá của tập):

- ``tu_dien``: từ điển đầy đủ, lọc df như bản khoá (**bản đối chứng**; phải trùng
  ``results/ket_hop/quet_phat_trien.json``, nếu không thì dừng);
- ``tu_dien_khong_loc``: từ điển đầy đủ, giữ **mọi** từ (không va chạm, chỉ bỏ bước lọc);
- ``loc_tu``: băm các từ đã lọc (chỉ có va chạm); ``khong_loc``: băm mọi từ; ``loc_o``: băm mọi từ rồi lọc df theo ô.

Tách nguyên nhân: ``loc_tu`` − ``tu_dien`` là va chạm trên từ vựng đã lọc; ``tu_dien_khong_loc`` − ``tu_dien`` là
việc bỏ lọc; ``khong_loc`` − ``tu_dien_khong_loc`` là va chạm khi không lọc (gồm cả từ của truy vấn không có trong
kho rơi nhầm vào ô của từ khác).

Số chiều :math:`2^b`: T1, T2 với *b* = 10–20; L1, H2 với các *b* trong ``B_SVD``. Seed của hàm băm 0–4.

SVD: tập chính dùng S2 (thuật toán khoá, seed 0, tol 1e-8) ở *k* = 100. Tập mở rộng cần *k* = 800, 60 SVD; dùng S4
(ARPACK, tol 1e-6) vì S2 mất khoảng 4 phút mỗi lần. ``report/18`` mục 4.2 cho thấy S4 và S2 cho cùng chỉ số; ở đây
kiểm lại trên bản đối chứng (``kiem_svd_dung_o_day_so_voi_svd_lsa``). Các SVD này chạy 3 tiến trình song song, mỗi
tiến trình một luồng BLAS, nên trường ``svd.giay`` **không** dùng để so thời gian (thời gian đo riêng ở
``_n4_huong5_thoi_gian.py``). Hàng 0 của :math:`A` (ô trống) được bỏ trước SVD.

Đạt nguyên tắc 0,002: nDCG@10 và R@100 không thấp hơn bản đối chứng quá 0,002 ở **mọi** seed.

Chạy: ``sh results/n4/_chay_ngay17.sh n4 "<ghi chú máy>" results/n4/_n4_huong5_chat_luong.py chinh`` (rồi
``mo_rong``). Ghi ``results/n4/huong5_chat_luong.json`` (ghi sau mỗi cấu hình, chạy lại thì làm tiếp) và
``_n4_huong5_chat_luong.log``. Không ghi từ, văn bản, ma trận hay vector ra đĩa.
"""
import argparse
import importlib.util
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
from src import bam_tu as bt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import luu_tru as lt  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src import svd as sv  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.weighting import BM25, TfIdf  # noqa: E402

THU_MUC = "results/n4"
JSON = f"{THU_MUC}/huong5_chat_luong.json"
LOG = f"{THU_MUC}/_n4_huong5_chat_luong.log"
SEEDS = (0, 1, 2, 3, 4)
B_T = tuple(range(10, 21))
B_SVD = {"chinh": (12, 14, 16, 18, 20), "mo_rong": (12, 14, 16, 18)}
BIEN_THE = ("loc_tu", "khong_loc", "loc_o")
TOL_S4 = 1e-6
SO_TIEN_TRINH = {"chinh": 1, "mo_rong": 3}    # tập mở rộng: 60 SVD ở k = 800, chạy song song vì không đo giờ ở đây
NGUONG = 0.002


def _nap(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


h3 = _nap("n4h3", "results/n4/_n4_huong3.py")
r4, e3 = h3.r4, h3.e3


def ghi_log(*a, log=LOG):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(log, "a", encoding="utf8") as f:
        f.write(s + "\n")


# --------------------------------------------------------------------------- kho

def nap_kho(tap):
    """Kho của cấu hình khoá, danh sách từ **trước** bước 6 của kho và của truy vấn phát triển."""
    kh = _nap("kh13", "results/ket_hop/_ket_hop.py")
    with open("configs/khoa.json", encoding="utf8") as g:
        c = json.load(g)["cau_hinh"][tap]
    v = dict(kh.doc_v2(kh.dt.doc_ban_ghi(kh.dt.DOCS), "phat_trien"))[tap]
    bang = ev.doc_bang_gop_tap_chi()
    p = kh.tien_xu_ly(v, "tieu_de_tom_tat", kh.NGUONG_TT)
    if not p.giu.all():
        raise SystemExit("bước 7 bỏ tài liệu: kho của các bản băm sẽ khác kho khoá")
    tieu_de = [v["bai"][d].tieu_de for d in v["kho"]]
    tom_tat = [v["tt"][d] for d in v["kho"]]
    tu_kho = [pp.tien_xu_ly_tai_lieu(a, b, "tieu_de_tom_tat") for a, b in zip(tieu_de, tom_tat)]
    tieu_de_q = [v["bai"][d].tieu_de for d in v["dq"]]
    tu_q = [pp.tien_xu_ly(t) for t in tieu_de_q]
    if p.bien_doi_truy_van(tieu_de_q) != [[w for w in x if w in p.chi_so] for x in tu_q]:
        raise SystemExit("truy vấn tiền xử lý không khớp")
    if {"so_tai_lieu_sau_buoc_7": len(tu_kho), "so_tu": len(p.tu_vung)} != c["kho"]:
        raise SystemExit("cỡ kho khác khoa.json")
    lq = ev.ma_tran_lien_quan(ev.nhan_danh_gia(v["tc_q"], bang), kh.kho_sau_7(p, v, bang))
    with open("results/ket_hop/quet_phat_trien.json", encoding="utf8") as g:
        qp = json.load(g)["ket_qua"][tap]
    kL1, kH2, al = c["L1"]["k"], c["H2"]["k"], c["H2"]["alpha"]
    commit = {"T1": qp["T1"], "T2": qp["T2"], "L1": qp[f"L1_k{kL1}"],
              "H2": next({x: o[x] for x in ev.TEN_CHI_SO} for o in qp["luoi_H2"]
                         if o["k"] == kH2 and o["alpha"] == al)}
    return SimpleNamespace(tap=tap, c=c, kh=kh, tieu_de=tieu_de, tom_tat=tom_tat, tu_kho=tu_kho, tu_q=tu_q,
                           tu_vung=p.tu_vung, df=p.df, n=len(tu_kho), lq=lq, khoa_hoa=ev.khoa_hoa_ngau_nhien(len(tu_kho)),
                           kL1=kL1, kH2=kH2, alpha=al, k1=c["T2"]["k1"], b=c["T2"]["b"], commit=commit)


# --------------------------------------------------------------------------- chấm

def svd_lsa_rut(A, k, thuat_toan):
    """LSA hạng *k* của :math:`A` sau khi bỏ hàng 0; trả (LSA với U chỉ gồm hàng khác 0, chỉ số hàng, thông tin)."""
    hang = bt.hang_khac_0(A)
    B = A[hang]
    t0 = time.perf_counter()
    if thuat_toan == "S2":
        r = sv.golub_kahan_lanczos(B, k, so_buoc_toi_da=min(min(B.shape), 3200), tol=1e-8, seed=0, kiem_tra_moi=50)
        if not r.hoi_tu:
            raise SystemExit("S2 chưa hội tụ")
    else:
        r = sv.s4_arpack(B, k, tol=TOL_S4, seed=0)
    t = time.perf_counter() - t0
    return LSA(r.U[:, :k], r.s[:k], r.Vt[:k].T), hang, {"thuat_toan": thuat_toan, "k": k, "so_buoc": int(r.so_buoc),
                                                       "giay": r4(t), "so_hang_khac_0": int(hang.size)}


def cham(kho, m1, tu_q, svd=None):
    """Chỉ số trung bình đầy đủ của T1, T2 và (nếu ``svd``) L1, H2 trên mô hình ``m1`` (``TfIdf`` hoặc ``TfIdfBam``)."""
    kh, lq = kho.khoa_hoa, kho.lq
    m2 = BM25.tu_tf_idf(m1, kho.k1, kho.b)
    Aq = m1.bien_doi_truy_van(tu_q)
    r1, r2 = truy_van_rong(m1, tu_q), truy_van_rong(m2, tu_q)
    S2 = m2.diem(m2.bien_doi_truy_van(tu_q))
    xep = {"T1": (top_k(np.asarray((Aq.T.tocsr() @ m1.A).toarray()), 100, kh), r1), "T2": (top_k(S2, 100, kh), r2)}
    tt = None
    if svd:
        l, hang, tt = svd_lsa_rut(m1.A, max(kho.kL1, kho.kH2), svd)
        Aqh = Aq[hang]
        a, b = l.cat(kho.kL1), l.cat(kho.kH2)
        xep["L1"] = (top_k(a.diem(Aqh), 100, kh), a.truy_van_rong(Aqh))
        S = ket_hop_tuyen_tinh(chuan_hoa_min_max(b.diem(Aqh)), chuan_hoa_min_max(S2), kho.alpha, da_chuan_hoa=True)
        xep["H2"] = (top_k(S, 100, kh), b.truy_van_rong(Aqh) & r2)
    return {ma: ev.trung_binh(ev.chi_so(x, lq, r)) for ma, (x, r) in xep.items()}, tt, xep


def lam_tron(cs):
    return {ma: {t: round(float(v), 6) for t, v in d.items()} for ma, d in cs.items()}


def chenh(cs_seeds, goc):
    """Trung bình qua seed, chênh trung bình, chênh của seed kém nhất và tốt nhất so với ``goc``; đạt 0,002 hay không
    (so ngưỡng trên chênh lệch chưa làm tròn)."""
    ra = {}
    for ma in cs_seeds[0]:
        ra[ma], dat = {}, []
        for t in ev.TEN_CHI_SO:
            d = [x[ma][t] - goc[ma][t] for x in cs_seeds]
            ra[ma][t] = {"trung_binh": r4(np.mean([x[ma][t] for x in cs_seeds])), "chenh_tb": e3(np.mean(d)),
                         "chenh_min": e3(min(d)), "chenh_max": e3(max(d))}
            if t in ("nDCG@10", "R@100"):
                dat.append(bt.dat_nguong(d, NGUONG))
        ra[ma]["dat"] = all(dat)
    return ra


_VIEC = [None]


def _goi(v):
    return v, _VIEC[0](v)


def chay_viec(f, viec, so_tien_trinh):
    """Sinh ``(việc, f(việc))``. Nhiều tiến trình: ``fork`` sau khi đã nạp kho (dùng chung bộ nhớ), mỗi tiến trình một
    luồng BLAS. Thứ tự hoàn thành không ảnh hưởng kết quả: mỗi việc độc lập, seed cố định."""
    if so_tien_trinh == 1:
        for v in viec:
            yield v, f(v)
        return
    _VIEC[0] = f
    with ProcessPoolExecutor(so_tien_trinh, mp_context=multiprocessing.get_context("fork"),
                             initializer=threadpool_limits, initargs=(1,)) as ex:
        for x in as_completed([ex.submit(_goi, v) for v in viec]):
            yield x.result()


# --------------------------------------------------------------------------- một tập

def chay_tap(tap, ghi_chu):
    n1m = _nap("n1", "results/n1/_do_n1.py")
    kho = nap_kho(tap)
    n = kho.n
    tong = json.load(open(JSON, encoding="utf8")) if os.path.exists(JSON) else {}
    ra = tong.get(tap, {"theo_seed": {}})
    ra["may"] = n1m.thong_tin_day_du(ghi_chu)

    def luu():
        t = json.load(open(JSON, encoding="utf8")) if os.path.exists(JSON) else {}
        t["tap_truy_van"] = "phat_trien"
        t[tap] = ra
        h3.luu(t, JSON)

    # Từ vựng: đã lọc (khoá) và mọi từ; số lượt xuất hiện của từng từ.
    tv_loc = kho.tu_vung
    tv_het = sorted(kho.df)
    m_het = TfIdf().hoc(kho.tu_kho, tv_het)
    m0 = TfIdf().hoc(kho.tu_kho, tv_loc)
    X_loc, X_het = m0.X, m_het.X
    luot_loc, luot_het = np.asarray(X_loc.sum(axis=1)).ravel(), np.asarray(X_het.sum(axis=1)).ravel()
    df_het = m_het.df
    het = set(tv_het)
    loc = set(tv_loc)
    tu_q_khac = [set(x) for x in kho.tu_q]
    ra["tu_vung"] = {
        "so_tai_lieu": n, "so_token": int(luot_het.sum()), "so_tu_het": len(tv_het), "so_tu_loc": len(tv_loc),
        "so_tu_df_1": int((df_het == 1).sum()), "so_tu_df_tren_50pt": int((df_het > 0.5 * n).sum()),
        "ti_le_token_cua_tu_df_1": e3(luot_het[df_het == 1].sum() / luot_het.sum()),
        "so_tu_khac_nhau_trong_truy_van_tong": sum(len(x) for x in tu_q_khac),
        "tu_truy_van_khong_co_trong_kho": sum(len(x - het) for x in tu_q_khac),
        "tu_truy_van_bi_buoc_6_loai": sum(len((x & het) - loc) for x in tu_q_khac)}
    ghi_log("====", tap, ra["tu_vung"])

    # Bản đối chứng: trùng số đã commit bằng đúng svd_lsa của mã chấm.
    alg = "S2" if kho.kL1 == 100 else "S4"
    if "tu_dien" not in ra:
        l_ref, tt_ref = kho.kh.l1.svd_lsa(m0.A)
        m2 = BM25.tu_tf_idf(m0, kho.k1, kho.b)
        Aq = m0.bien_doi_truy_van(kho.tu_q)
        a, b = l_ref.cat(kho.kL1), l_ref.cat(kho.kH2)
        Sb = m2.diem(m2.bien_doi_truy_van(kho.tu_q))
        x1 = top_k(a.diem(Aq), 100, kho.khoa_hoa)
        x2 = top_k(ket_hop_tuyen_tinh(b.diem(Aq), Sb, kho.alpha), 100, kho.khoa_hoa)
        cs0, tt0, xep0 = cham(kho, m0, kho.tu_q, alg)
        cs_s2 = {**cs0, "L1": ev.trung_binh(ev.chi_so(x1, kho.lq, a.truy_van_rong(Aq))),
                 "H2": ev.trung_binh(ev.chi_so(x2, kho.lq, b.truy_van_rong(Aq) & truy_van_rong(m2, kho.tu_q)))}
        khop = {ma: {t: r4(v) for t, v in cs_s2[ma].items()} == kho.commit[ma] for ma in cs_s2}
        if not all(khop.values()):
            raise SystemExit(f"bản đối chứng không trùng số đã commit: {khop}")
        ra["tu_dien"] = {
            "chi_so": lam_tron(cs_s2), "khop_so_da_commit": khop, "svd": tt0,
            "svd_lsa": {x: tt_ref[x] for x in ("so_buoc", "hoi_tu", "thoi_gian_s")},
            "kiem_svd_dung_o_day_so_voi_svd_lsa": {
                "thuat_toan": alg, "lech_chi_so_max": e3(max(abs(cs0[ma][t] - cs_s2[ma][t]) for ma in ("L1", "H2")
                                                             for t in ev.TEN_CHI_SO)),
                "so_truy_van_khac_top100": {"L1": int((x1 != xep0["L1"][0]).any(axis=1).sum()),
                                            "H2": int((x2 != xep0["H2"][0]).any(axis=1).sum())}},
            "nnz": int(m0.A.nnz)}
        ghi_log("  từ điển (đối chứng)", ra["tu_dien"])
        luu()
    goc = ra["tu_dien"]["chi_so"]
    if "tu_dien_khong_loc" not in ra:
        cs, tt, _ = cham(kho, m_het, kho.tu_q, alg)
        ra["tu_dien_khong_loc"] = {"chi_so": lam_tron(cs), "svd": tt, "nnz": int(m_het.A.nnz),
                                   "so_voi_tu_dien": chenh([cs], goc)}
        ghi_log("  từ điển không lọc", lam_tron(cs), tt)
        luu()

    # Kiểm: băm qua ma trận P trùng với băm trực tiếp từng token.
    X_tt = bt.dem_tf_bam(kho.tu_kho, 2 ** 14, 3)
    X_P = bt.ma_tran_bam(tv_het, 2 ** 14, 3) @ X_het
    if abs(X_tt - X_P).max() != 0:
        raise SystemExit("hai cách băm khác nhau")
    tu_q_loc = [[w for w in x if w in loc] for x in kho.tu_q]

    def mo_hinh(bien_the, so_o, seed):
        if bien_the == "loc_tu":
            return bt.TfIdfBam().tu_tf(bt.ma_tran_bam(tv_loc, so_o, seed) @ X_loc, seed), tu_q_loc
        X = bt.ma_tran_bam(tv_het, so_o, seed) @ X_het
        ld = (pp.DF_TOI_THIEU, pp.TI_LE_DF_TOI_DA_TOM_TAT) if bien_the == "loc_o" else None
        return bt.TfIdfBam().tu_tf(X, seed, ld), kho.tu_q

    if "va_cham" not in ra:
        ra["va_cham"] = {}
        for b in B_T:
            for ten, tv, luot in (("tu_vung_loc", tv_loc, luot_loc), ("tu_vung_het", tv_het, luot_het)):
                ds = [bt.thong_ke_va_cham(tv, 2 ** b, s, luot) for s in SEEDS]
                ra["va_cham"][f"{ten}_2^{b}"] = {
                    x: (e3(np.mean([d[x] for d in ds])) if isinstance(ds[0][x], float) else
                        round(float(np.mean([d[x] for d in ds])), 1)) for x in ds[0]}
        luu()

    # Việc rẻ (T1, T2 mọi b) trước, rồi việc có SVD.
    viec = [(b, bt_, s, None) for b in B_T if b not in B_SVD[tap] for bt_ in BIEN_THE for s in SEEDS] + \
           [(b, bt_, s, alg) for b in B_SVD[tap] for bt_ in BIEN_THE for s in SEEDS]
    viec = [v for v in viec if str(v[2]) not in ra["theo_seed"].get(f"{v[1]}_2^{v[0]}", {})]

    def mot_viec(v):
        b, ten, s, sv_ = v
        m, tq = mo_hinh(ten, 2 ** b, s)
        cs, tt, _ = cham(kho, m, tq, sv_)
        return {"chi_so": lam_tron(cs), "nnz": int(m.A.nnz), "so_o_khac_0": int((m.df > 0).sum()),
                "bo_nho_csr_A_byte": lt.bo_nho_csr(m.A), **({"svd": tt} if tt else {})}

    for (b, ten, s, _), kq in chay_viec(mot_viec, viec, SO_TIEN_TRINH[tap]):
        khoa = f"{ten}_2^{b}"
        ra["theo_seed"].setdefault(khoa, {})[str(s)] = kq
        ghi_log("  ", khoa, "seed", s, {ma: (r4(d["nDCG@10"]), r4(d["R@100"])) for ma, d in kq["chi_so"].items()},
                kq.get("svd", ""))
        luu()

    ra["tong_hop"] = {k: {"so_voi_tu_dien": chenh([x["chi_so"] for x in o.values()], goc),
                          "so_voi_tu_dien_khong_loc": chenh([x["chi_so"] for x in o.values()],
                                                            ra["tu_dien_khong_loc"]["chi_so"]),
                          "so_seed": len(o), "nnz_tb": round(float(np.mean([x["nnz"] for x in o.values()]))),
                          "so_o_khac_0_tb": round(float(np.mean([x["so_o_khac_0"] for x in o.values()])))}
                      for k, o in ra["theo_seed"].items()}
    luu()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tap", choices=("chinh", "mo_rong"))
    ap.add_argument("ghi_chu", nargs="?", default="")
    a = ap.parse_args()
    t0 = time.time()
    chay_tap(a.tap, a.ghi_chu)
    ghi_log("xong", a.tap, round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
