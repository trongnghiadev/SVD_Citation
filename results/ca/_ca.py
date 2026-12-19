"""Phân tích tương ứng CA1, CA2 và (+) T3 (đề cương mục 4.8, 4.11, 5.1, 5.3; checklist ngày 14).

Ba phần (``--phan``, mặc định cả ba):

1. ``kiem_tra_ma``: chỉ tiêu đề, dữ liệu và truy vấn phát triển **cũ** (``/data/tham_do/ma/truy_van_chinh.csv``),
   tiền xử lý thăm dò (như ngày 11–13), BM25 mặc định, nhãn gốc. (a) Ma trận đặc trên 800 tài liệu đầu của kho
   (bỏ cột 0): :math:`Sx` thưa so với đặc (🔢 3,4e-15) và 20 giá trị kỳ dị của S2 trên toán tử so với LAPACK
   trên :math:`S` đặc (🔢 2,8e-15). (b) CA1 *k* = 100, 300, 500 và CA2 α = 0,2 (🔢 log
   ``nhat_ky_phan_tich_tuong_ung.txt``: CA1 *k* = 100 nDCG@10 0,1797, R@100 0,1422; CA2 *k* = 100 nDCG@10
   0,1921). (c) T3 với *a* ∈ {0,1; …; 0,9} (🔢 log ``nhat_ky_he_tuyen_tinh.txt``: *a* = 0,5 R@100 0,1128).
2. ``quet``: tiêu đề kèm tóm tắt, ngưỡng df 50% (``preprocess.TI_LE_DF_TOI_DA_TOM_TAT``), tập chính và mở
   rộng, truy vấn ``--tap`` (mặc định ``phat_trien``), nhãn sau gộp. Mỗi tập chọn riêng, so trên số đầy đủ:

   - BM25: :math:`(k_1,b)` trên lưới 5 × 4 theo nDCG@10 của riêng BM25 (bước 1 mục 4.6, như ngày 13).
   - L1 và H2 dựng lại như ngày 13 (S2 *k* = 800 rồi cắt) để có cặp CA1 − L1 và CA2 − H2 trên cùng lần chạy;
     cấu hình chọn được đối chiếu với ``results/ket_hop/quet_<tap>.json``.
   - CA1: *k* ∈ {100, 200, 300, 500, 800}; *k* chọn theo **cùng quy tắc như L1 trong H2b** (nDCG@10 cao nhất
     của riêng CA1; hoà: R@100 cao hơn, rồi *k* nhỏ hơn).
   - CA2 = min-max(CA) và min-max(BM25 đã chọn), α ∈ {0; …; 0,5}; :math:`(k,\\alpha)` theo bước 2 mục 4.6
     (R@100 cao nhất trong các cấu hình có nDCG@10 không thấp hơn BM25 quá 0,002; hoà: nDCG@10, rồi *k*, α
     nhỏ hơn). α = 0 phải cho đúng thứ hạng BM25.
   - Hai cặp bổ trợ (mục 5.3): CA1 − L1 (nDCG@10) và CA2 − T2 (R@100), CI 95% bootstrap theo cụm tạp chí
     (10.000 lần), p hoán vị ở mức tạp chí (10.000 lần), **chưa hiệu chỉnh Holm** (Holm riêng cho hai cặp này ở
     ngày 20). Độ nhạy: CA1 − L1 ở từng *k*; mô tả thêm CA2 − H2, CA1 − T2.
   - Khảo sát phụ *k* = 50 cho CA1 và CA2 (α ∈ {0; …; 0,5}), cắt từ cùng SVD *k* = 800 như L1 ngày 12; chỉ
     truy vấn phát triển, **không tham gia chọn *k*** (quyết định ngày 18/12/2026). Ghi :math:`\\sigma_{50}-\\sigma_{51}`
     so với phần dư ước lượng tuyệt đối (cùng đơn vị).
   - Kiểm tra ma trận đặc 800 tài liệu trên kho chính thức (tập chính) và đối chiếu 50 σ đầu của S2 với S4
     (ARPACK) trên toán tử của kho đầy đủ (tập chính).
   - **Điều kiện dừng**: đồ thị tài liệu – từ của kho có hơn một thành phần liên thông, hoặc S2 trả σ > 0,999,
     thì script dừng có thông báo (S có σ = 1 bội, S2 có thể bỏ sót bản bội; xem ``src/ca.py``).
3. ``t3``: T3 trên cùng kho của phần 2 (BM25 đã chọn làm :math:`b`), *a* ∈ {0,1; 0,2; 0,3; 0,5; 0,7; 0,9}, CG tol
   1e-6. Quyết định ngày 18/12/2026: T3 tham gia chọn cấu hình; *a* chọn theo quy tắc của checklist ngày 15 –
   nDCG@10 cao nhất của riêng T3 (hoà: R@100 cao hơn, rồi *a* nhỏ hơn), số đầy đủ, mỗi tập riêng. Lần thăm dò
   (mục 5.6f) chọn *a* bằng kiểm định chéo 5 phần; ở đây chọn thẳng trên truy vấn phát triển như các tham số
   khác. Bảng mọi *a* giữ làm độ nhạy; T3 − T2 báo riêng, không thuộc 4 cặp chính hay 2 cặp bổ trợ.

Phần ``kiem_thu`` bị từ chối khi repo chưa có tag ``khoa-cau-hinh``. Không ghi ma trận hay vector kỳ dị ra đĩa;
CSV theo truy vấn chỉ có DOI, tạp chí, nhãn và chỉ số.

Chạy: ``sh results/ca/_chay_ca.sh "<ghi chú máy>" [phần...]``.
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import svd as sv  # noqa: E402
from src.ca import CA, ma_tran_ca_dac, thanh_phan_ca, toan_tu_ca  # noqa: E402
from src.do_thi import CAC_A, SO_LANG_GIENG, TOL_CG, do_thi_lang_gieng, lam_tron_t3  # noqa: E402
from src.retrieval import (CAC_ALPHA, DUNG_SAI_CHON, chon_cau_hinh, chuan_hoa_min_max,  # noqa: E402
                           ket_hop_tuyen_tinh, top_k, truy_van_rong)
from src.weighting import B_MAC_DINH, K1_MAC_DINH, BM25, TfIdf, dem_tf  # noqa: E402


def _nap(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


d11 = _nap("d11", "results/danh_gia/_danh_gia_t1_t2.py")
l1 = _nap("l1", "results/l1/_l1.py")
kh13 = _nap("kh13", "results/ket_hop/_ket_hop.py")

THU_MUC = "results/ca"
CAC_K = l1.CAC_K                       # (100, 200, 300, 500, 800)
K_MAX = l1.K_MAX
SEED_SVD = l1.SEED_SVD
KIEM_TRA_MOI = l1.KIEM_TRA_MOI         # 50
SO_TAI_LIEU_KIEM_TRA = 800
K_PHU = 50                             # khảo sát phụ, không tham gia chọn k (quyết định 18/12/2026)
SO_SIGMA_DOI_CHIEU_S4 = 50
SO_THAM_DO_CA = {   # log thăm dò nhat_ky_phan_tich_tuong_ung.txt (tập chính, chỉ tiêu đề, BM25 mặc định)
    "CA1": {100: {"P@10": 0.1720, "R@100": 0.1422, "nDCG@10": 0.1797},
            300: {"P@10": 0.1617, "R@100": 0.1291, "nDCG@10": 0.1710},
            500: {"P@10": 0.1554, "R@100": 0.1175, "nDCG@10": 0.1653}},
    "CA2_a0.2": {100: {"P@10": 0.1770, "R@100": 0.1194, "nDCG@10": 0.1921},
                 300: {"P@10": 0.1709, "R@100": 0.1125, "nDCG@10": 0.1862},
                 500: {"P@10": 0.1705, "R@100": 0.1084, "nDCG@10": 0.1858}},
    "kiem_tra": {"Sx": 3.4e-15, "sigma_20": 2.8e-15}}
SO_THAM_DO_T3 = {   # log thăm dò nhat_ky_he_tuyen_tinh.txt (tập chính, chỉ tiêu đề)
    0.1: {"P@10": 0.1668, "R@100": 0.1068, "nDCG@10": 0.1822}, 0.2: {"P@10": 0.1685, "R@100": 0.1080, "nDCG@10": 0.1832},
    0.3: {"P@10": 0.1692, "R@100": 0.1096, "nDCG@10": 0.1841}, 0.5: {"P@10": 0.1699, "R@100": 0.1128, "nDCG@10": 0.1847},
    0.7: {"P@10": 0.1698, "R@100": 0.1154, "nDCG@10": 0.1834}, 0.9: {"P@10": 0.1637, "R@100": 0.1175, "nDCG@10": 0.1754}}

r4, tb, tbd, lam_tron, ss, ten_a, cham = kh13.r4, kh13.tb, kh13.tbd, kh13.lam_tron, kh13.ss, kh13.ten_a, kh13.cham


def sci(x):
    return float(f"{x:.2e}")


# ---------------------------------------------------------------------------
# Kiểm tra ma trận đặc
# ---------------------------------------------------------------------------


def so_thanh_phan(F):
    """Số thành phần liên thông của đồ thị hai phía tài liệu – từ (cạnh là phần tử khác 0 của F)."""
    from scipy.sparse.csgraph import connected_components
    n, m = F.shape
    B = sp.bmat([[None, sp.csr_matrix(F)], [sp.csr_matrix(F).T, None]]).tocsr()
    return int(connected_components(B, directed=False)[0])


def kiem_tra_dac(F_kho):
    """800 tài liệu đầu của kho (bỏ cột 0): Sx thưa – đặc, 20 σ của S2 trên toán tử – LAPACK, nghiệm tầm thường,
    công thức chuyển."""
    F = sp.csr_matrix(F_kho[:SO_TAI_LIEU_KIEM_TRA])
    F = F[:, np.flatnonzero(np.asarray(F.sum(axis=0)).ravel() > 0)]
    Sd = ma_tran_ca_dac(F)
    tp = thanh_phan_ca(F)
    op = toan_tu_ca(tp)
    rng = np.random.default_rng(5)
    x, y = rng.standard_normal(F.shape[1]), rng.standard_normal(F.shape[0])
    s_dac = np.linalg.svd(Sd, compute_uv=False)
    ca = CA.hoc(F, 20, seed=SEED_SVD, tol=1e-12)
    prof = sp.diags(1.0 / np.asarray(F.sum(axis=1)).ravel()) @ F
    T_dac = tp.T.toarray()
    s4 = sv.s4_arpack(op, 20, seed=SEED_SVD)
    # Bội của σ = 1: T có σ = 1 với bội bằng số thành phần liên thông của đồ thị hai phía tài liệu – từ; S chỉ trừ
    # một bản, nên S còn σ = 1 với bội (số thành phần − 1). Lanczos một vector khởi đầu (S2) về lý thuyết chỉ
    # thấy một bản của mỗi giá trị kỳ dị bội; so S2 với LAPACK sau khi bỏ các bản σ = 1.
    so_tp = so_thanh_phan(F)
    boi_1 = int((s_dac > 1 - 1e-10).sum())
    s2_1 = int((ca.s > 1 - 1e-10).sum())
    s2_con = ca.s[s2_1:]
    ra = {"kich_thuoc": list(F.shape), "nnz": int(F.nnz),
          "Sx_lech_max": sci(np.abs(op.matvec(x) - Sd @ x).max()),
          "STy_lech_max": sci(np.abs(op.rmatvec(y) - Sd.T @ y).max()),
          "sigma_20_S4_ARPACK_lech_LAPACK_max": sci(np.abs(s4.s - s_dac[:20]).max()),
          "so_thanh_phan_lien_thong": so_tp, "boi_sigma_1_LAPACK": boi_1, "boi_sigma_1_S2": s2_1,
          "sigma_20_S2_lech_LAPACK_max": sci(np.abs(ca.s - s_dac[:20]).max()),
          "sigma_S2_duoi_1_lech_LAPACK_duoi_1_max": sci(np.abs(s2_con - s_dac[boi_1:boi_1 + s2_con.size]).max()),
          "S2_so_buoc": ca.thong_tin["so_buoc"],
          "T_can_c_lech_can_r": sci(np.abs(tp.T @ tp.sc - tp.sr).max()),
          "sigma_max_T": float(np.linalg.svd(T_dac, compute_uv=False)[0]), "sigma_1_S": float(s_dac[0]),
          "cong_thuc_chuyen_lech_max": sci(np.abs((prof @ (tp.ic[:, None] * ca.V)) - ca.toa_do_tai_lieu()).max()),
          "bo_nho_S_dac_MB": round(Sd.nbytes / 2**20, 1),
          "bo_nho_T_thua_MB": round((tp.T.data.nbytes + tp.T.indices.nbytes + tp.T.indptr.nbytes) / 2**20, 2),
          "so_tham_do": SO_THAM_DO_CA["kiem_tra"]}
    print("  kiểm tra đặc:", json.dumps(ra, ensure_ascii=False), flush=True)
    return ra


# ---------------------------------------------------------------------------
# SVD của CA
# ---------------------------------------------------------------------------


def svd_ca(F, k_max):
    n = min(F.shape)
    J = min(n, 4 * k_max)
    t0 = time.perf_counter()
    ca = CA.hoc(F, k_max, seed=SEED_SVD, so_buoc_toi_da=J, kiem_tra_moi=KIEM_TRA_MOI)
    t = time.perf_counter() - t0
    s = ca.s
    so_tp = so_thanh_phan(F)
    if so_tp > 1 or (s > 0.999).any():
        raise SystemExit(f"Dừng: đồ thị tài liệu – từ có {so_tp} thành phần liên thông, σ₁ = {s[0]:.6f}. S có σ = 1 "
                         "bội, S2 (một véc-tơ khởi đầu) có thể bỏ sót bản bội; cần S4 hoặc tách thành phần.")
    r_uoc = ca.thong_tin["phan_du_max_tuong_doi"] * s[0]
    tt = {**ca.thong_tin, "so_buoc_toi_da": J, "thoi_gian_s": round(t, 2),
          "ms_moi_buoc": round(1000 * t / ca.thong_tin["so_buoc"], 1),
          "phan_du_uoc_luong_tuyet_doi_max": float(f"{r_uoc:.3e}"),
          "k_phu": {"k": K_PHU, "gap_tuyet_doi_sigma_50_51": float(f"{s[K_PHU - 1] - s[K_PHU]:.4e}"),
                    "khoang_cach_tuong_doi": float(f"{(s[K_PHU - 1] - s[K_PHU]) / s[K_PHU - 1]:.4e}"),
                    "phan_du_tren_gap": float(f"{r_uoc / (s[K_PHU - 1] - s[K_PHU]):.3e}")},
          "sigma": {str(k): r4(s[k - 1]) for k in (1,) + tuple(k for k in CAC_K if k <= k_max)},
          "so_sigma_lon_hon_0_999": int((s > 0.999).sum()),
          "so_thanh_phan_lien_thong": so_tp,
          "ghi_chu_boi": "S có σ = 1 với bội (số thành phần liên thông − 1); S2 có thể chỉ thấy một bản; "
                         "script dừng nếu số thành phần > 1 hoặc có σ > 0,999",
          "khoang_cach_tuong_doi_sigma_k_k1": {str(k): float(f"{(s[k - 1] - s[k]) / s[k - 1]:.3e}")
                                              for k in CAC_K if k < k_max}}
    print("  SVD CA", json.dumps({x: tt[x] for x in ("so_buoc", "hoi_tu", "ly_do_dung", "phan_du_max_tuong_doi",
                                                     "thoi_gian_s")}), flush=True)
    return ca, tt


# ---------------------------------------------------------------------------
# Lõi: một kho
# ---------------------------------------------------------------------------


def cham_kho(tu_kho, tu_vung, tu_q, nhan_kho, nhan_q, ten, cac_k=CAC_K, k1b=None, luoi_bm25=True, co_l1=True,
             cac_alpha=CAC_ALPHA, co_t3=False, co_ca=True, k_phu=False, doi_chieu_s4=False):
    """T2, (L1, H2), CA1, CA2 và (T3) trên một kho. Trả ``(json, cs)``; ``cs[mã]`` là chỉ số theo truy vấn."""
    t_bd = time.perf_counter()
    kh = ev.khoa_hoa_ngau_nhien(len(tu_kho))
    lq = ev.ma_tran_lien_quan(nhan_q, nhan_kho)
    m1 = TfIdf().hoc(tu_kho, tu_vung)
    m2 = BM25.tu_tf_idf(m1)
    Q2 = m2.bien_doi_truy_van(tu_q)
    rong_bm = truy_van_rong(m2, tu_q)
    F = m1.X.T.tocsr()                                       # tài liệu × từ, số đếm thô của kho
    Fq = dem_tf(tu_q, m1.chi_so, len(m1.tu_vung)).T.tocsr()  # truy vấn × từ, số đếm
    ra = {"kho": {"so_tai_lieu": m1.n, "so_tu": len(tu_vung), "nnz": int(m1.X.nnz), "tong_dem": float(m1.X.sum())},
          "so_truy_van": len(tu_q), "so_tap_chi_truy_van": len(set(nhan_q)), "so_truy_van_rong_T2": int(rong_bm.sum())}
    cs = {}
    luoi = {}
    if luoi_bm25:
        for k1 in kh13.LUOI_K1:
            for b in kh13.LUOI_B:
                luoi[(k1, b)] = tbd(cham(m2.diem(Q2, m2.tinh_W(k1, b)), lq, rong_bm, kh))
        ra["luoi_bm25"] = [{"k1": k1, "b": b, **lam_tron(v)} for (k1, b), v in luoi.items()]
    if k1b is None:
        k1b = max(sorted(luoi), key=lambda x: (luoi[x]["nDCG@10"], luoi[x]["R@100"]))
        ra["chon_bm25"] = {"k1": k1b[0], "b": k1b[1], "quy_tac": "nDCG@10 cao nhất của riêng BM25 (mục 4.6)"}
    else:
        ra["chon_bm25"] = {"k1": k1b[0], "b": k1b[1], "quy_tac": "cố định (truyền vào)"}
    m2.dat_tham_so(*k1b)
    S_bm = m2.diem(Q2)
    cs["T2"] = cham(S_bm, lq, rong_bm, kh)
    ra["T2"] = tb(cs["T2"])
    xep_bm = top_k(S_bm, 100, kh)
    Bn = chuan_hoa_min_max(S_bm)
    print(f"  {ten} T2 {k1b} {ra['T2']}", flush=True)

    kiem_a0 = {}

    def quet_ket_hop(ma_goc, S_goc, rong_goc, k, bang):
        Gn = chuan_hoa_min_max(S_goc)
        for a in cac_alpha:
            xep = top_k(ket_hop_tuyen_tinh(Gn, Bn, a, da_chuan_hoa=True), 100, kh)
            if a == 0.0:     # α = 0 phải cho đúng thứ hạng BM25 (mục 5.5)
                kiem_a0[f"{ma_goc}_k{k}"] = int((xep != xep_bm).any(axis=1).sum())
            ma = f"{ma_goc}_k{k}_a{ten_a(a)}"
            cs[ma] = ev.chi_so(xep, lq, rong_goc & rong_bm)
            bang[(k, a)] = tbd(cs[ma])

    def chon_k_rieng(ma_goc):
        d = {k: tbd(cs[f"{ma_goc}_k{k}"]) for k in cac_k}
        k = max(sorted(d), key=lambda k: (d[k]["nDCG@10"], d[k]["R@100"], -k))
        cs[f"{ma_goc}_chon"] = cs[f"{ma_goc}_k{k}"]
        return {"k": k, "quy_tac": "nDCG@10 cao nhất của riêng phương pháp (hoà: R@100, rồi k nhỏ hơn); "
                                   "như L1 trong H2b", "o_bien_luoi": k in (min(cac_k), max(cac_k)),
                **ra[f"{ma_goc}_k{k}"]}

    def chon_kh(ma_goc, bang):
        r = chon_cau_hinh(bang, tbd(cs["T2"])["nDCG@10"])
        k, a = r["chon"]
        ma = f"{ma_goc}_k{k}_a{ten_a(a)}"
        cs[f"{ma_goc}_chon"] = cs[ma]
        return {"k": k, "alpha": a, "ma": ma, "so_cau_hinh_dat": r["so_cau_hinh_dat"], "so_cau_hinh": r["so_cau_hinh"],
                "nguong_ndcg": r4(r["nguong_ndcg"]), "alpha_o_bien_luoi_tren": a == max(cac_alpha),
                "k_o_bien_luoi": k in (min(cac_k), max(cac_k)), **lam_tron(bang[(k, a)])}

    chon = {}
    if co_l1:
        Aq = m1.bien_doi_truy_van(tu_q)
        lsa, ra["svd_lsa"] = l1.svd_lsa(m1.A)
        h2 = {}
        for k in cac_k:
            l = lsa.cat(k)
            S_l = l.diem(Aq)
            rong_l = l.truy_van_rong(Aq)
            cs[f"L1_k{k}"] = cham(S_l, lq, rong_l, kh)
            ra[f"L1_k{k}"] = tb(cs[f"L1_k{k}"])
            quet_ket_hop("H2", S_l, rong_l, k, h2)
            print(f"  {ten} k={k} L1 {ra[f'L1_k{k}']}", flush=True)
        del lsa
        ra["luoi_H2"] = [{"k": k, "alpha": a, **lam_tron(v)} for (k, a), v in h2.items()]
        chon["L1"] = chon_k_rieng("L1")
        chon["H2"] = chon_kh("H2", h2)
    if co_ca:
        ca, ra["svd_ca"] = svd_ca(F, max(cac_k))
        ca2 = {}
        for k in cac_k:
            c = ca.cat(k)
            S_c = c.diem(Fq)
            rong_c = c.truy_van_rong(Fq)
            ra.setdefault("so_truy_van_rong_CA", {})[str(k)] = int(rong_c.sum())
            cs[f"CA1_k{k}"] = cham(S_c, lq, rong_c, kh)
            ra[f"CA1_k{k}"] = tb(cs[f"CA1_k{k}"])
            quet_ket_hop("CA2", S_c, rong_c, k, ca2)
            print(f"  {ten} k={k} CA1 {ra[f'CA1_k{k}']} | CA2 α=0,2 {lam_tron(ca2.get((k, 0.2), {}))}", flush=True)
        if k_phu:     # khảo sát phụ k = 50: không tham gia chọn k (quyết định 18/12/2026)
            c = ca.cat(K_PHU)
            S_c = c.diem(Fq)
            rong_c = c.truy_van_rong(Fq)
            cs[f"CA1_k{K_PHU}"] = cham(S_c, lq, rong_c, kh)
            ra[f"CA1_k{K_PHU}"] = tb(cs[f"CA1_k{K_PHU}"])
            ca2_phu = {}
            quet_ket_hop("CA2", S_c, rong_c, K_PHU, ca2_phu)
            ra["luoi_CA2_k_phu"] = [{"k": k, "alpha": a, **lam_tron(v)} for (k, a), v in ca2_phu.items()]
            print(f"  {ten} k={K_PHU} (phụ) CA1 {ra[f'CA1_k{K_PHU}']}", flush=True)
        if doi_chieu_s4:   # 50 σ đầu của S2 so với ARPACK trên toán tử của kho đầy đủ
            t0 = time.perf_counter()
            r4_ = sv.s4_arpack(toan_tu_ca(thanh_phan_ca(F)), SO_SIGMA_DOI_CHIEU_S4, seed=SEED_SVD)
            d = np.abs(r4_.s - ca.s[:SO_SIGMA_DOI_CHIEU_S4])
            ra["doi_chieu_S2_S4_kho_day_du"] = {"so_sigma": SO_SIGMA_DOI_CHIEU_S4, "lech_max": sci(d.max()),
                                                "lech_tuong_doi_max": sci((d / r4_.s).max()),
                                                "thoi_gian_S4_s": round(time.perf_counter() - t0, 1)}
            print("  đối chiếu S2–S4:", ra["doi_chieu_S2_S4_kho_day_du"], flush=True)
        del ca
        ra["luoi_CA2"] = [{"k": k, "alpha": a, **lam_tron(v)} for (k, a), v in ca2.items()]
        chon["CA1"] = chon_k_rieng("CA1")
        chon["CA2"] = chon_kh("CA2", ca2)
    ra["kiem_tra_alpha_0_so_hang_khac"] = kiem_a0
    ra["chon"] = chon
    if co_t3:
        t0 = time.perf_counter()
        S_g = do_thi_lang_gieng(m1.A, SO_LANG_GIENG)
        ra["T3_do_thi"] = {"so_lang_gieng": SO_LANG_GIENG, "so_canh_khac_0": int(S_g.nnz),
                           "thoi_gian_dung_s": round(time.perf_counter() - t0, 2), "tol_cg": TOL_CG}
        t3 = []
        for a in CAC_A:
            t0 = time.perf_counter()
            X, vong, pd = lam_tron_t3(S_g, S_bm, a)
            tg = time.perf_counter() - t0
            cs[f"T3_a{a}"] = cham(X, lq, rong_bm, kh)
            t3.append({"a": a, "so_vong_cg": vong, "phan_du_tuong_doi_max": sci(pd), "thoi_gian_s": round(tg, 2),
                       **tb(cs[f"T3_a{a}"])})
            print(f"  {ten} T3 a={a}: {t3[-1]}", flush=True)
        ra["T3"] = t3
        # Quyết định 18/12/2026: a theo checklist ngày 15 – nDCG@10 cao nhất của riêng T3 (hoà: R@100, rồi a nhỏ hơn).
        d = {a: tbd(cs[f"T3_a{a}"]) for a in CAC_A}
        a_chon = max(sorted(d), key=lambda a: (d[a]["nDCG@10"], d[a]["R@100"], -a))
        cs["T3_chon"] = cs[f"T3_a{a_chon}"]
        chon["T3"] = {"a": a_chon, "quy_tac": "nDCG@10 cao nhất của riêng T3 (hoà: R@100 cao hơn, rồi a nhỏ hơn); "
                                             "checklist ngày 15, quyết định 18/12/2026",
                      "o_bien_luoi": a_chon in (min(CAC_A), max(CAC_A)), **lam_tron(d[a_chon])}
    ra["thoi_gian_s"] = round(time.perf_counter() - t_bd, 1)
    print(f"  {ten} chọn: {json.dumps(chon, ensure_ascii=False)}", flush=True)
    return ra, cs


# ---------------------------------------------------------------------------
# Phần 1: kiểm tra mã trên dữ liệu cũ
# ---------------------------------------------------------------------------


def kiem_tra_ma(docs, co_t3):
    bai, _, _ = dt.pheu_loc(docs, {})
    cu = dt.loc_theo_nguong(bai, dt.NGUONG_CHINH)
    q = dt.doc_truy_van_csv(d11.TRUY_VAN_CU)
    kho = sorted((b for b in cu if b.doi not in q["phat_trien"] | q["kiem_thu"]), key=lambda b: b.doi)
    pt = sorted(q["phat_trien"])
    tc_q = [docs[d][2] for d in pt]
    tv, tu_kho, giu = d11.buoc_6_7([d11.tu_tho(b.tieu_de) for b in kho])
    tc_kho = [b.tap_chi for b, g in zip(kho, giu) if g]
    s = set(tv)
    tu_q = [[w for w in d11.tu_tho(docs[d][1]) if w in s] for d in pt]
    ra = {"so_tham_do_CA": {m: {str(k): v for k, v in d.items()} for m, d in SO_THAM_DO_CA.items() if m != "kiem_tra"},
          "so_tham_do_T3": {str(a): v for a, v in SO_THAM_DO_T3.items()},
          "sha16_truy_van_cu": d11.sha16(d11.TRUY_VAN_CU), "nhan": "gốc (như số thăm dò)",
          "tien_xu_ly": "thăm dò (tiêu đề thô, stop word scikit-learn giữ 20 từ, df ≥ 2, df ≤ 10%)",
          "cau_hinh": {"k1": K1_MAC_DINH, "b": B_MAC_DINH, "alpha": 0.2, "cac_k": [100, 300, 500],
                       "F": "số đếm thô"}}
    m1 = TfIdf().hoc(tu_kho, tv)
    ra["kiem_tra_dac_800"] = kiem_tra_dac(m1.X.T.tocsr())
    r, _ = cham_kho(tu_kho, tv, tu_q, tc_kho, tc_q, "cu/tham_do", cac_k=(100, 300, 500), k1b=(K1_MAC_DINH, B_MAC_DINH),
                    luoi_bm25=False, co_l1=False, cac_alpha=(0.0, 0.2), co_t3=co_t3)
    ca2 = {x["k"]: x for x in r["luoi_CA2"] if x["alpha"] == 0.2}
    r["lech_so_voi_tham_do"] = {
        "CA1": {str(k): {t: r4(r[f"CA1_k{k}"][t] - v[t]) for t in v} for k, v in SO_THAM_DO_CA["CA1"].items()},
        "CA2_a0.2": {str(k): {t: r4(ca2[k][t] - v[t]) for t in v} for k, v in SO_THAM_DO_CA["CA2_a0.2"].items()}}
    if co_t3:
        r["lech_so_voi_tham_do"]["T3"] = {str(x["a"]): {t: r4(x[t] - SO_THAM_DO_T3[x["a"]][t]) for t in ev.TEN_CHI_SO}
                                         for x in r["T3"]}
    ra["tham_do"] = r
    return ra


# ---------------------------------------------------------------------------
# Phần 2 (+3): dữ liệu có tóm tắt
# ---------------------------------------------------------------------------


def so_sanh(cs, nhan_q, co_t3):
    cap = {"CA1_tru_L1": ("CA1_chon", "L1_chon"), "CA2_tru_T2": ("CA2_chon", "T2"),
           "CA2_tru_H2": ("CA2_chon", "H2_chon"), "CA1_tru_T2": ("CA1_chon", "T2"), "H2_tru_T2": ("H2_chon", "T2")}
    cap.update({f"CA1_tru_L1_k{k}": (f"CA1_k{k}", f"L1_k{k}") for k in CAC_K})
    cap.update({f"CA1_k{K_PHU}_tru_CA1_k100": (f"CA1_k{K_PHU}", "CA1_k100"),
                f"CA2_k{K_PHU}_a0.5_tru_CA2_k100_a0.5": (f"CA2_k{K_PHU}_a0.5", "CA2_k100_a0.5")})
    if co_t3:
        cap["T3_tru_T2"] = ("T3_chon", "T2")
        cap.update({f"T3_a{a}_tru_T2": (f"T3_a{a}", "T2") for a in CAC_A})
    return {ten: ss(cs[a], cs[b], nhan_q) for ten, (a, b) in cap.items()}


def quet(docs, tap, bang, co_t3):
    ra, theo_q = {}, {}
    with open(os.path.join("results/ket_hop", f"quet_{tap}.json"), encoding="utf8") as g:
        ngay13 = json.load(g)
    for t, v in kh13.doc_v2(docs, tap):
        nhan_q = ev.nhan_danh_gia(v["tc_q"], bang)
        p = kh13.tien_xu_ly(v, "tieu_de_tom_tat", kh13.NGUONG_TT)
        nhan_kho = kh13.kho_sau_7(p, v, bang)
        r = {}
        if t == "chinh":
            m1 = TfIdf().hoc(p.tu_kho, p.tu_vung)
            r["kiem_tra_dac_800"] = kiem_tra_dac(m1.X.T.tocsr())
            del m1
        r2, cs = cham_kho(p.tu_kho, p.tu_vung, p.bien_doi_truy_van([v["bai"][d].tieu_de for d in v["dq"]]),
                          nhan_kho, nhan_q, f"{t}/tt50", co_t3=co_t3, k_phu=True, doi_chieu_s4=(t == "chinh"))
        r.update(r2)
        r["sha16_truy_van"] = d11.SHA_KHOA[t]
        c13 = ngay13["cau_hinh_chon"][t]
        r["doi_chieu_ngay_13"] = {
            "cau_hinh_ngay_13": c13, "L1_chon_ngay_13": ngay13["ket_qua"][t]["L1_chon"]["k"],
            "khop": (r["chon_bm25"]["k1"], r["chon_bm25"]["b"], r["chon"]["H2"]["k"], r["chon"]["H2"]["alpha"])
            == (c13["k1"], c13["b"], c13["k"], c13["alpha"]) and r["chon"]["L1"]["k"] == ngay13["ket_qua"][t]["L1_chon"]["k"],
            "H2_chon_ngay_13": {x: ngay13["ket_qua"][t]["chon"]["H2"][x] for x in ev.TEN_CHI_SO}}
        r["so_sanh"] = so_sanh(cs, nhan_q, co_t3)
        r["cap_bo_tro"] = {"CA1_tru_L1": "nDCG@10", "CA2_tru_T2": "R@100",
                           "ghi_chu": "hai cặp bổ trợ mục 5.3; p chưa hiệu chỉnh Holm (Holm riêng cho hai cặp này ở ngày 20)"}
        r["thong_ke"] = {"so_lan": ev.SO_LAN, "seed": ev.SEED, "so_cum": len(set(nhan_q)), "holm": "chưa hiệu chỉnh"}
        ra[t] = r
        theo_q[t] = (v["dq"], v["tc_q"], nhan_q, cs)
        print(t, "so sánh:", json.dumps({x: (y["nDCG@10"]["chenh"], y["R@100"]["chenh"]) for x, y in r["so_sanh"].items()},
                                        ensure_ascii=False), flush=True)
    return ra, theo_q


# ---------------------------------------------------------------------------
# Ghi file và hình
# ---------------------------------------------------------------------------


def ghi_csv(ten, dq, tc_q, nhan_q, cs, cot):
    """Chỉ số theo truy vấn: DOI, tạp chí, nhãn sau gộp và ba chỉ số của mỗi phương pháp (không có văn bản)."""
    with open(os.path.join(THU_MUC, ten), "w", encoding="utf8", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["doi", "tap_chi", "nhan"] + [f"{ma}_{c}" for ma in cot for c in ("nDCG@10", "R@100", "P@10")])
        for i, (d, j, n) in enumerate(zip(dq, tc_q, nhan_q)):
            w.writerow([d, j, n] + [f"{cs[ma][c][i]:.6g}" for ma in cot for c in ("nDCG@10", "R@100", "P@10")])


def ghi_json(ten, ra):
    with open(os.path.join(THU_MUC, ten), "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")


def ve(ra, tap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ten_tap = {"chinh": "Tập chính", "mo_rong": "Tập mở rộng"}
    ten_phan = {"phat_trien": "phát triển", "kiem_thu": "kiểm thử"}[tap]
    # Hình 1: CA1 và L1 theo k.
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.4), constrained_layout=True)
    for i, t in enumerate(("chinh", "mo_rong")):
        r = ra[t]
        for j, c in enumerate(("nDCG@10", "R@100")):
            a = ax[i, j]
            for ma, mau, nhan in (("CA1", "#f47230", "CA1 (phân tích tương ứng)"), ("L1", "#257de0", "L1 (LSA)")):
                a.plot(CAC_K, [r[f"{ma}_k{k}"][c] for k in CAC_K], marker="o", ms=5, lw=2, color=mau, label=nhan)
                kc = r["chon"][ma]["k"]
                a.plot([kc], [r[f"{ma}_k{kc}"][c]], marker="o", ms=13, mfc="none", mec=mau, mew=2.2)
            a.axhline(r["T2"][c], color="#191919", ls=":", lw=1.5, label="T2 (BM25 đã chọn)")
            a.set_xscale("log")
            a.set_xticks(CAC_K, [str(k) for k in CAC_K])
            a.minorticks_off()
            a.set_xlabel("k")
            a.set_ylabel(c)
            a.set_title(f"{ten_tap[t]}: {c}", fontsize=11)
            a.grid(alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
    hh, nn = ax[0, 0].get_legend_handles_labels()
    fig.legend(hh, nn, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle(f"CA1 và L1 theo k (vòng tròn: k chọn), tiêu đề kèm tóm tắt, truy vấn {ten_phan}", fontsize=12)
    fig.savefig(os.path.join(THU_MUC, f"ca1_theo_k_{tap}.png"), dpi=150)
    plt.close(fig)
    # Hình 2: CA2 theo α.
    mau_k = {100: "#fbc8a6", 200: "#f9a46d", 300: "#f47230", 500: "#c9541b", 800: "#8a3810"}
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.4), constrained_layout=True)
    for i, t in enumerate(("chinh", "mo_rong")):
        r = ra[t]
        for j, c in enumerate(("nDCG@10", "R@100")):
            a = ax[i, j]
            for k in CAC_K:
                pts = sorted((x["alpha"], x[c]) for x in r["luoi_CA2"] if x["k"] == k)
                a.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=5, lw=2, color=mau_k[k], label=f"k = {k}")
            a.axhline(r["T2"][c], color="#191919", ls=":", lw=1.5, label="BM25 đã chọn (α = 0)")
            a.axhline(r["chon"]["H2"][c], color="#257de0", ls="-.", lw=1.3, label="H2 đã chọn (BM25 + LSA)")
            if c == "nDCG@10":
                a.axhline(r["T2"][c] - DUNG_SAI_CHON, color="#666666", ls="--", lw=1, label="BM25 − 0,002 (ngưỡng chọn)")
            h = r["chon"]["CA2"]
            a.plot([h["alpha"]], [h[c]], marker="o", ms=13, mfc="none", mec="#191919", mew=2.2, ls="none", label="cấu hình chọn")
            a.set_xticks(CAC_ALPHA)
            a.set_xlabel("α (trọng số của CA)")
            a.set_ylabel(c)
            a.set_title(f"{ten_tap[t]}: {c} của CA2", fontsize=11)
            a.grid(alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
    hh, nn = ax[0, 0].get_legend_handles_labels()
    fig.legend(hh, nn, loc="outside lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle(f"CA2 (BM25 + CA) theo α và k, tiêu đề kèm tóm tắt, truy vấn {ten_phan}", fontsize=12)
    fig.savefig(os.path.join(THU_MUC, f"ca2_theo_alpha_{tap}.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tap", choices=("phat_trien",), default="phat_trien",
                    help="chỉ truy vấn phát triển: script này chọn tham số trên tập được truyền vào; tập kiểm thử chỉ chấm bằng results/kiem_thu/_cham_khoa.py (cấu hình khoá)")
    ap.add_argument("--phan", nargs="+", default=["kiem_tra_ma", "quet", "t3"], choices=("kiem_tra_ma", "quet", "t3"))
    ap.add_argument("--chi_ve", action="store_true")
    a = ap.parse_args()
    if a.tap != "phat_trien" and not d11.co_tag_khoa():
        raise SystemExit("Từ chối: chưa có tag khoa-cau-hinh; chỉ chạy phần phát triển (đề cương mục 3.5).")
    os.makedirs(THU_MUC, exist_ok=True)
    if a.chi_ve:
        with open(os.path.join(THU_MUC, f"ca_{a.tap}.json"), encoding="utf8") as g:
            ve(json.load(g)["ket_qua"], a.tap)
        return
    t0 = time.time()
    docs = dt.doc_ban_ghi(dt.DOCS)
    bang = ev.doc_bang_gop_tap_chi()
    co_t3 = "t3" in a.phan
    chung = {"tap": a.tap, "may": d11.thong_tin_may(), "cac_k": list(CAC_K), "cac_alpha": list(CAC_ALPHA),
             "dung_sai_chon": DUNG_SAI_CHON, "nguong_df_tom_tat": kh13.NGUONG_TT, "F_ca": "số đếm thô (tài liệu × từ)",
             "svd": {"thuat_toan": "S2", "seed": SEED_SVD, "k_max": K_MAX, "kiem_tra_moi": KIEM_TRA_MOI, "tol": sv.TOL_S2_MAC_DINH},
             "t3": {"cac_a": list(CAC_A), "so_lang_gieng": SO_LANG_GIENG, "tol_cg": TOL_CG} if co_t3 else None,
             "bang_gop_tap_chi": {"file": "configs/gop_tap_chi.csv", "sha16": d11.sha16("configs/gop_tap_chi.csv"),
                                  "so_cap": len(bang)}}
    if "kiem_tra_ma" in a.phan:
        t1 = time.time()
        ra = kiem_tra_ma(docs, co_t3)
        ghi_json("kiem_tra_ma.json", {**chung, "ket_qua": ra, "thoi_gian_s": round(time.time() - t1, 1)})
    if "quet" in a.phan:
        t1 = time.time()
        ra, theo_q = quet(docs, a.tap, bang, co_t3)
        for t, (dq, tc_q, nhan_q, cs) in theo_q.items():
            cot = ["T2", "L1_chon"] + [f"L1_k{k}" for k in CAC_K] + ["CA1_chon"] + [f"CA1_k{k}" for k in CAC_K] \
                + [f"CA1_k{K_PHU}", "H2_chon", "CA2_chon", "CA2_k100_a0.5", f"CA2_k{K_PHU}_a0.5"] \
                + (["T3_chon"] + [f"T3_a{x}" for x in CAC_A] if co_t3 else [])
            ghi_csv(f"theo_truy_van_{t}_{a.tap}.csv", dq, tc_q, nhan_q, cs, cot)
        cau_hinh = {t: {"k1": r["chon_bm25"]["k1"], "b": r["chon_bm25"]["b"], "CA1_k": r["chon"]["CA1"]["k"],
                        "CA2_k": r["chon"]["CA2"]["k"], "CA2_alpha": r["chon"]["CA2"]["alpha"],
                        "L1_k": r["chon"]["L1"]["k"], "H2_k": r["chon"]["H2"]["k"], "H2_alpha": r["chon"]["H2"]["alpha"],
                        **({"T3_a": r["chon"]["T3"]["a"]} if "T3" in r["chon"] else {})}
                    for t, r in ra.items()}
        ghi_json(f"ca_{a.tap}.json", {**chung, "cau_hinh_chon": cau_hinh, "ket_qua": ra,
                                           "thoi_gian_s": round(time.time() - t1, 1)})
        ve(ra, a.tap)
    print("xong", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
