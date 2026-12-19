"""Kết hợp LSA với so khớp từ (H1, H2, H3), quét tham số, E1 và P1 (đề cương mục 4.6, 5.1; checklist ngày 13).

Bốn phần, chạy theo thứ tự (``--phan``, mặc định cả bốn):

1. ``kiem_tra_ma``: chỉ tiêu đề, dữ liệu và truy vấn phát triển **cũ** (``/data/tham_do/ma/truy_van_chinh.csv``),
   tiền xử lý thăm dò (như ngày 11, 12), BM25 mặc định, H2 với α = 0,2 ở *k* = 100, 300, 500, 800; nhãn gốc.
   🔢 H2 *k* = 100, α = 0,2: R@100 0,108 (bảng 5.6a; log ``nhat_ky_phan_tich_tuong_ung.txt`` trên đúng kho
   6.164 × 4.679: P@10 0,1661, R@100 0,1077, nDCG@10 0,1815; *k* = 300: 0,1056 / 0,1808; *k* = 500: 0,1049 /
   0,1809). Thêm biến thể tiền xử lý chính thức (7 bước, chỉ tiêu đề) để ghi độ lệch.
2. ``quet``: tiêu đề kèm tóm tắt, ngưỡng bỏ từ phổ biến 50% (``preprocess.TI_LE_DF_TOI_DA_TOM_TAT``, khoá
   18/12/2026), tập chính và mở rộng, truy vấn ``--tap`` (mặc định ``phat_trien``). Theo quy tắc mục 4.6:
   bước 1 chọn :math:`(k_1,b)` trên lưới 5 × 4 theo nDCG@10 của riêng BM25; bước 2 chọn :math:`(k,\\alpha)`
   của H2 (BM25 đã chọn + LSA) có R@100 cao nhất trong các cấu hình có nDCG@10 không thấp hơn BM25 quá
   0,002. *k* ∈ {100, 200, 300, 500, 800} (như L1), α ∈ {0; 0,1; …; 0,5}. H1 (tf×idf + LSA) cùng lưới, cùng
   quy tắc với T1 làm tham chiếu; H3 (RRF, c = 60) theo *k*, cùng quy tắc với BM25 làm tham chiếu. Mỗi tập
   chọn riêng (hai kho khác nhau).
3. ``e1``: T2, L1, H2 trên **cùng tài liệu** (bài còn lại sau bước 7 ở cả hai chế độ) và cùng truy vấn: chỉ
   tiêu đề (ngưỡng 10%) so với tiêu đề kèm tóm tắt (ngưỡng 50%). (a) cấu hình cố định = cấu hình chọn ở
   phần 2; (b) cấu hình chọn riêng cho từng chế độ bằng cùng quy tắc. Kiểm H2c: khoảng cách T2 − L1 hẹp hơn
   khi có tóm tắt. Phương án chính (quyết định ngày 18/12/2026): L1 ở mỗi chế độ dùng *k* chọn riêng theo quy tắc
   của H2b (``L1_chon``, trường ``H2c_phuong_an_chinh``); L1 *k* = 100 cố định là phân tích độ nhạy.
4. ``p1``: không stemming (tiêu đề kèm tóm tắt, 50%), cấu hình cố định của phần 2 và cấu hình chọn riêng.

**SVD** như ngày 12 (``results/l1/_l1.py::svd_lsa``): S2, seed 0, tol 1e-8, một lần ở *k* = 800 rồi cắt.
**Thống kê**: chênh lệch với CI 95% bootstrap theo cụm tạp chí (10.000 lần) và p hoán vị theo cặp ở mức tạp
chí (10.000 lần), **chưa hiệu chỉnh Holm** (Holm ở ngày 20, trên tập kiểm thử). Nhãn sau gộp (``configs/gop_tap_chi.csv``) làm
chính cho dữ liệu v2.

Phần ``kiem_thu`` bị từ chối khi repo chưa có tag ``khoa-cau-hinh``. Không ghi ma trận hay vector kỳ dị ra đĩa;
CSV theo truy vấn chỉ có DOI, tạp chí, nhãn và chỉ số.

Chạy: ``sh results/ket_hop/_chay_ket_hop.sh "<ghi chú máy>"``.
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
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402
from src.retrieval import (CAC_ALPHA, DUNG_SAI_CHON, HANG_SO_RRF, chon_cau_hinh, chuan_hoa_min_max,  # noqa: E402
                           diem_tf_idf, ket_hop_rrf, ket_hop_tuyen_tinh, top_k, truy_van_rong)
from src.weighting import B_MAC_DINH, K1_MAC_DINH, BM25, TfIdf  # noqa: E402


def _nap(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


d11 = _nap("d11", "results/danh_gia/_danh_gia_t1_t2.py")
l1 = _nap("l1", "results/l1/_l1.py")

THU_MUC = "results/ket_hop"
CAC_K = l1.CAC_K                                   # (100, 200, 300, 500, 800)
LUOI_K1 = (0.6, 0.9, 1.2, 1.5, 2.0)                # đề cương mục 4.2
LUOI_B = (0.25, 0.5, 0.75, 1.0)
NGUONG_TT = pp.TI_LE_DF_TOI_DA_TOM_TAT             # 0,5
NGUONG_TD = pp.TI_LE_DF_TOI_DA                     # 0,1
SO_THAM_DO_H2 = {100: {"P@10": 0.1661, "R@100": 0.1077, "nDCG@10": 0.1815},
                 300: {"R@100": 0.1056, "nDCG@10": 0.1808},
                 500: {"R@100": 0.1049, "nDCG@10": 0.1809}}
SO_BANG_DE_CUONG_H2 = {100: {"P@10": 0.167, "R@100": 0.108, "nDCG@10": 0.182},
                       300: {"P@10": 0.165, "R@100": 0.106, "nDCG@10": 0.181}}


def r4(x):
    return round(float(x), 4)


def tb(cs):
    """Trung bình làm tròn 4 chữ số: **chỉ để ghi json/log**, không dùng để chọn cấu hình."""
    return {t: r4(v) for t, v in ev.trung_binh(cs).items()}


def tbd(cs):
    """Trung bình đầy đủ (float64): dùng cho mọi phép so sánh của quy tắc chọn."""
    return ev.trung_binh(cs)


def lam_tron(d):
    return {t: r4(v) for t, v in d.items()}


def ss(a, b, cum):
    return l1.tom_tat_ss(ev.so_sanh(a, b, cum))


def ten_a(a):
    return f"{a:.1f}"


def cham(S, lq, rong, kh):
    return ev.chi_so(top_k(S, 100, kh), lq, rong)


# ---------------------------------------------------------------------------
# Lõi: quét một kho
# ---------------------------------------------------------------------------


def quet_kho(tu_kho, tu_vung, tu_q, nhan_kho, nhan_q, ten, co_dinh=None, cac_k=CAC_K, chi_h2_alpha=None,
             k1b=None, luoi_bm25=True, co_h1=True, co_h3=True):
    """T1, lưới BM25, L1 theo *k*, lưới H1, H2, và H3 trên một kho; áp quy tắc chọn.

    ``co_dinh``: ``{"k1", "b", "k", "alpha"}`` — chấm thêm H2 (và T2) ở đúng cấu hình này (E1, P1).
    ``k1b``: dùng :math:`(k_1,b)` này thay vì chọn trên lưới. ``chi_h2_alpha``: chỉ quét các α này.
    Trả ``(json, cs)`` với ``cs[mã]`` là chỉ số theo truy vấn.
    """
    t_bat_dau = time.perf_counter()
    kh = ev.khoa_hoa_ngau_nhien(len(tu_kho))
    lq = ev.ma_tran_lien_quan(nhan_q, nhan_kho)
    m1 = TfIdf().hoc(tu_kho, tu_vung)
    m2 = BM25.tu_tf_idf(m1)
    Aq = m1.bien_doi_truy_van(tu_q)
    Q2 = m2.bien_doi_truy_van(tu_q)
    rong_t1 = truy_van_rong(m1, tu_q)
    rong_bm = truy_van_rong(m2, tu_q)
    ra = {"kho": {"so_tai_lieu": m1.n, "so_tu": len(tu_vung), "nnz": int(m1.A.nnz),
                  "ti_le_tf_lon_hon_1": r4((m1.X.data > 1).mean())},
          "so_truy_van": len(tu_q), "so_tap_chi_truy_van": len(set(nhan_q)),
          "so_truy_van_rong_T1": int(rong_t1.sum()), "so_truy_van_rong_T2": int(rong_bm.sum())}
    cs = {}
    S_t1 = diem_tf_idf(m1, tu_q)
    cs["T1"] = cham(S_t1, lq, rong_t1, kh)
    ra["T1"] = tb(cs["T1"])

    # Bước 1: (k1, b) của BM25.
    luoi = {}
    if luoi_bm25:
        for k1 in LUOI_K1:
            for b in LUOI_B:
                c = cham(m2.diem(Q2, m2.tinh_W(k1, b)), lq, rong_bm, kh)
                luoi[(k1, b)] = tbd(c)
                if (k1, b) == (K1_MAC_DINH, B_MAC_DINH):
                    cs["T2_mac_dinh"] = c
        ra["luoi_bm25"] = [{"k1": k1, "b": b, **lam_tron(v)} for (k1, b), v in luoi.items()]
        ra["T2_mac_dinh"] = lam_tron(luoi[(K1_MAC_DINH, B_MAC_DINH)])
    if k1b is None:
        k1b = max(sorted(luoi), key=lambda x: (luoi[x]["nDCG@10"], luoi[x]["R@100"]))
        ra["chon_bm25"] = {"k1": k1b[0], "b": k1b[1], "quy_tac": "nDCG@10 cao nhất của riêng BM25 (mục 4.6)"}
    else:
        ra["chon_bm25"] = {"k1": k1b[0], "b": k1b[1], "quy_tac": "cố định (truyền vào)"}
    m2.dat_tham_so(*k1b)
    S_bm = m2.diem(Q2)
    cs["T2"] = cham(S_bm, lq, rong_bm, kh)
    ra["T2"] = tb(cs["T2"])
    if "T2_mac_dinh" not in cs:
        cs["T2_mac_dinh"] = cham(m2.diem(Q2, m2.tinh_W(K1_MAC_DINH, B_MAC_DINH)), lq, rong_bm, kh)
        ra["T2_mac_dinh"] = tb(cs["T2_mac_dinh"])
    S_bm_co_dinh = None
    if co_dinh is not None:
        S_bm_co_dinh = m2.diem(Q2, m2.tinh_W(co_dinh["k1"], co_dinh["b"]))
        cs["T2_co_dinh"] = cham(S_bm_co_dinh, lq, rong_bm, kh)
        ra["T2_co_dinh"] = tb(cs["T2_co_dinh"])
    print(f"  {ten} T1 {ra['T1']} | T2 chọn {k1b} {ra['T2']} | T2 mặc định {ra['T2_mac_dinh']}", flush=True)
    Bn, Tn = chuan_hoa_min_max(S_bm), chuan_hoa_min_max(S_t1)

    # SVD một lần ở k_max rồi cắt.
    lsa, ra["svd"] = l1.svd_lsa(m1.A)
    cac_alpha = CAC_ALPHA if chi_h2_alpha is None else chi_h2_alpha
    h2, h1, h3 = {}, {}, {}
    kiem_alpha0 = {}
    for k in cac_k:
        l = lsa.cat(k)
        S_l = l.diem(Aq)
        rong_l = l.truy_van_rong(Aq)
        cs[f"L1_k{k}"] = cham(S_l, lq, rong_l, kh)
        ra[f"L1_k{k}"] = tb(cs[f"L1_k{k}"])
        Ln = chuan_hoa_min_max(S_l)
        for a in cac_alpha:
            S = ket_hop_tuyen_tinh(Ln, Bn, a, da_chuan_hoa=True)
            xep = top_k(S, 100, kh)
            if a == 0.0:   # α = 0 phải cho đúng thứ hạng BM25 (đề cương mục 5.5)
                kiem_alpha0[f"H2_k{k}"] = int((xep != top_k(S_bm, 100, kh)).any(axis=1).sum())
            ma = f"H2_k{k}_a{ten_a(a)}"
            cs[ma] = ev.chi_so(xep, lq, rong_l & rong_bm)
            h2[(k, a)] = tbd(cs[ma])
            if co_h1:
                S = ket_hop_tuyen_tinh(Ln, Tn, a, da_chuan_hoa=True)
                xep = top_k(S, 100, kh)
                if a == 0.0:
                    kiem_alpha0[f"H1_k{k}"] = int((xep != top_k(S_t1, 100, kh)).any(axis=1).sum())
                ma = f"H1_k{k}_a{ten_a(a)}"
                cs[ma] = ev.chi_so(xep, lq, rong_l & rong_t1)
                h1[(k, a)] = tbd(cs[ma])
        if co_h3:
            ma = f"H3_k{k}"
            cs[ma] = cham(ket_hop_rrf(S_l, S_bm), lq, rong_l & rong_bm, kh)
            h3[(k,)] = tbd(cs[ma])
        if co_dinh is not None and k == co_dinh["k"]:
            S = ket_hop_tuyen_tinh(Ln, chuan_hoa_min_max(S_bm_co_dinh), co_dinh["alpha"], da_chuan_hoa=True)
            cs["H2_co_dinh"] = cham(S, lq, rong_l & rong_bm, kh)
            ra["H2_co_dinh"] = tb(cs["H2_co_dinh"])
            cs["L1_co_dinh"] = cs[f"L1_k{k}"]
            ra["L1_co_dinh"] = {"k": k, **ra[f"L1_k{k}"]}
        print(f"  {ten} k={k} L1 {ra[f'L1_k{k}']} | H2 α=0,2 {h2.get((k, 0.2))}", flush=True)
    ra["kiem_tra_alpha_0_so_hang_khac"] = kiem_alpha0
    ra["luoi_H2"] = [{"k": k, "alpha": a, **lam_tron(v)} for (k, a), v in h2.items()]
    ra["luoi_H1"] = [{"k": k, "alpha": a, **lam_tron(v)} for (k, a), v in h1.items()]
    ra["H3"] = [{"k": k[0], **lam_tron(v)} for k, v in h3.items()]
    # Bước 2: chọn (k, α).
    chon = {}
    t2d, t1d = tbd(cs["T2"]), tbd(cs["T1"])
    for ma, bang, tham_chieu in (("H2", h2, t2d), ("H1", h1, t1d), ("H3", h3, t2d)):
        if not bang:
            continue
        r = chon_cau_hinh(bang, tham_chieu["nDCG@10"])
        kq = r["chon"]
        if kq is None:      # chỉ có thể xảy ra với H3 (không có α = 0): ghi lại, lấy nDCG@10 cao nhất
            kq = max(sorted(bang), key=lambda x: bang[x]["nDCG@10"])
            r["ghi_chu"] = "không cấu hình nào đạt ngưỡng; báo cấu hình nDCG@10 cao nhất"
        ma_cs = f"H3_k{kq[0]}" if ma == "H3" else f"{ma}_k{kq[0]}_a{ten_a(kq[1])}"
        cs[f"{ma}_chon"] = cs[ma_cs]
        chon[ma] = {"k": kq[0], **({"alpha": kq[1]} if ma != "H3" else {}), "ma": ma_cs,
                    "so_cau_hinh_dat": r["so_cau_hinh_dat"], "so_cau_hinh": r["so_cau_hinh"],
                    "nguong_ndcg": r4(r["nguong_ndcg"]), **lam_tron(bang[kq]), **({"ghi_chu": r["ghi_chu"]} if "ghi_chu" in r else {})}
    ra["chon"] = chon
    # L1 cho cặp H2b (T2 − L1). Quyết định ngày 18/12/2026: k của L1 chọn riêng theo nDCG@10 của chính L1 trên
    # truy vấn phát triển (mỗi tập riêng; hoà: R@100 cao hơn, rồi k nhỏ hơn; so trên số đầy đủ). T2 − L1 ở mọi k
    # được ghi thêm làm phân tích độ nhạy (so_sanh_chinh).
    l1d = {k: tbd(cs[f"L1_k{k}"]) for k in cac_k}
    k_l1 = max(sorted(l1d), key=lambda k: (l1d[k]["nDCG@10"], l1d[k]["R@100"], -k))
    cs["L1_chon"] = cs[f"L1_k{k_l1}"]
    ra["L1_chon"] = {"k": k_l1, "quy_tac": "nDCG@10 cao nhất của riêng L1 (hoà: R@100, rồi k nhỏ hơn)",
                     **ra[f"L1_k{k_l1}"]}
    ra["thoi_gian_s"] = round(time.perf_counter() - t_bat_dau, 1)
    print(f"  {ten} chọn: {json.dumps(chon, ensure_ascii=False)}", flush=True)
    return ra, cs


# ---------------------------------------------------------------------------
# Dữ liệu
# ---------------------------------------------------------------------------


def doc_v2(docs, tap):
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, {b["doi"]: b["so_tu"] for b in bg})
    hai = dt.tao_hai_tap(co)
    for t in ("chinh", "mo_rong"):
        duong = f"configs/truy_van_{t}_v2.csv"
        if d11.sha16(duong) != d11.SHA_KHOA[t]:
            raise SystemExit(f"{duong}: SHA-256 khác bản đã khoá")
        q = dt.doc_truy_van_csv(duong)
        bai = {b.doi: b for b in hai[t]["bai"]}
        kho = sorted(set(bai) - q["phat_trien"] - q["kiem_thu"])
        dq = sorted(q[tap])
        yield t, {"bai": bai, "kho": kho, "dq": dq, "tt": tt, "tc_q": [bai[d].tap_chi for d in dq]}


def tien_xu_ly(v, che_do, nguong, stem=True):
    p = pp.TienXuLy(che_do, ti_le_df_toi_da=nguong, stem=stem)
    td = [v["bai"][d].tieu_de for d in v["kho"]]
    p.hoc(td, [v["tt"][d] for d in v["kho"]] if che_do == "tieu_de_tom_tat" else None)
    return p


def kho_sau_7(p, v, bang):
    tc = [v["bai"][d].tap_chi for d, g in zip(v["kho"], p.giu) if g]
    return ev.nhan_danh_gia(tc, bang)


# ---------------------------------------------------------------------------
# Phần 1: kiểm tra mã
# ---------------------------------------------------------------------------


def kiem_tra_ma(docs):
    bai, _, _ = dt.pheu_loc(docs, {})
    cu = dt.loc_theo_nguong(bai, dt.NGUONG_CHINH)
    q = dt.doc_truy_van_csv(d11.TRUY_VAN_CU)
    kho = sorted((b for b in cu if b.doi not in q["phat_trien"] | q["kiem_thu"]), key=lambda b: b.doi)
    pt = sorted(q["phat_trien"])
    td_q = [docs[d][1] for d in pt]
    tc_q = [docs[d][2] for d in pt]
    ra = {"so_tham_do_log": {str(k): v for k, v in SO_THAM_DO_H2.items()},
          "so_bang_5_6a": {str(k): v for k, v in SO_BANG_DE_CUONG_H2.items()},
          "sha16_truy_van_cu": d11.sha16(d11.TRUY_VAN_CU), "nhan": "gốc (như số thăm dò)",
          "cau_hinh": {"k1": K1_MAC_DINH, "b": B_MAC_DINH, "alpha": 0.2, "cac_k": [100, 300, 500, 800]}}
    # Biến thể thăm dò.
    tv, tu_kho, giu = d11.buoc_6_7([d11.tu_tho(b.tieu_de) for b in kho])
    tc_kho = [b.tap_chi for b, g in zip(kho, giu) if g]
    s = set(tv)
    tu_q = [[w for w in d11.tu_tho(t) if w in s] for t in td_q]
    bien_the = {"tham_do": (tu_kho, tv, tu_q, tc_kho)}
    p = pp.TienXuLy("tieu_de").hoc([b.tieu_de for b in kho])
    bien_the["chinh_thuc"] = (p.tu_kho, p.tu_vung, p.bien_doi_truy_van(td_q),
                              [b.tap_chi for b, g in zip(kho, p.giu) if g])
    for ten, (tk, tvv, tq, tck) in bien_the.items():
        r, _ = quet_kho(tk, tvv, tq, tck, tc_q, f"cu/{ten}", cac_k=(100, 300, 500, 800), chi_h2_alpha=(0.0, 0.2),
                        k1b=(K1_MAC_DINH, B_MAC_DINH), luoi_bm25=False, co_h1=False, co_h3=True)
        h2 = {x["k"]: x for x in r["luoi_H2"] if x["alpha"] == 0.2}
        r["lech_H2_a0.2_so_voi_log"] = {str(k): {t: r4(h2[k][t] - v[t]) for t in v} for k, v in SO_THAM_DO_H2.items()}
        ra[ten] = r
    return ra


# ---------------------------------------------------------------------------
# Phần 2: quét tham số trên tiêu đề kèm tóm tắt
# ---------------------------------------------------------------------------


def so_sanh_chinh(cs, nhan_q):
    """Các cặp so sánh. ``T2_tru_L1`` (H2b) dùng L1 ở *k* chọn riêng; ``T2_tru_L1_k*``: độ nhạy theo *k*."""
    cap = {"T2_tru_T1": ("T2", "T1"), "T2_tru_T2_mac_dinh": ("T2", "T2_mac_dinh"),
           "T2_tru_L1": ("T2", "L1_chon"), "H2_tru_T2": ("H2_chon", "T2"), "H2_tru_H1": ("H2_chon", "H1_chon"),
           "H3_tru_T2": ("H3_chon", "T2"), "H2_tru_H3": ("H2_chon", "H3_chon"), "H2_tru_L1": ("H2_chon", "L1_chon"),
           "H1_tru_T1": ("H1_chon", "T1"), "H2_tru_L1_k100": ("H2_chon", "L1_k100")}
    cap.update({f"T2_tru_L1_k{k}": ("T2", f"L1_k{k}") for k in CAC_K})
    return {ten: ss(cs[a], cs[b], nhan_q) for ten, (a, b) in cap.items()}


def quet(docs, tap, bang):
    ra, theo_q, cau_hinh = {}, {}, {}
    for t, v in doc_v2(docs, tap):
        nhan_q = ev.nhan_danh_gia(v["tc_q"], bang)
        p = tien_xu_ly(v, "tieu_de_tom_tat", NGUONG_TT)
        r, cs = quet_kho(p.tu_kho, p.tu_vung, p.bien_doi_truy_van([v["bai"][d].tieu_de for d in v["dq"]]),
                         kho_sau_7(p, v, bang), nhan_q, f"{t}/tt50")
        r["sha16_truy_van"] = d11.SHA_KHOA[t]
        r["so_sanh"] = so_sanh_chinh(cs, nhan_q)
        r["thong_ke"] = {"so_lan": ev.SO_LAN, "seed": ev.SEED, "so_cum": len(set(nhan_q)), "holm": "chưa hiệu chỉnh"}
        h2 = r["chon"]["H2"]
        cau_hinh[t] = {"k1": r["chon_bm25"]["k1"], "b": r["chon_bm25"]["b"], "k": h2["k"], "alpha": h2["alpha"]}
        ra[t] = r
        theo_q[t] = (v["dq"], v["tc_q"], nhan_q, cs)
        print(t, "so sánh:", json.dumps({x: y["R@100"] for x, y in r["so_sanh"].items()}, ensure_ascii=False),
              flush=True)
    return ra, theo_q, cau_hinh


# ---------------------------------------------------------------------------
# Phần 3: E1
# ---------------------------------------------------------------------------


def _loc(p, chung):
    """Danh sách từ của các tài liệu trong ``chung`` (mảng bool theo kho trước bước 7)."""
    vi_tri = np.cumsum(p.giu) - 1
    return [p.tu_kho[vi_tri[i]] for i in np.flatnonzero(chung)]


def _hieu(cs, a, b):
    return {t: np.asarray(cs[a][t]) - np.asarray(cs[b][t]) for t in ev.TEN_CHI_SO}


def e1(docs, tap, bang, cau_hinh):
    ra, theo_q = {}, {}
    for t, v in doc_v2(docs, tap):
        nhan_q = ev.nhan_danh_gia(v["tc_q"], bang)
        p_td = tien_xu_ly(v, "tieu_de", NGUONG_TD)
        p_tt = tien_xu_ly(v, "tieu_de_tom_tat", NGUONG_TT)
        chung = p_td.giu & p_tt.giu
        tc_kho = ev.nhan_danh_gia([v["bai"][d].tap_chi for d, g in zip(v["kho"], chung) if g], bang)
        td_q = [v["bai"][d].tieu_de for d in v["dq"]]
        cd = cau_hinh[t]
        ra[t] = {"cau_hinh_co_dinh": cd, "so_tai_lieu_kho_truoc_7": len(v["kho"]),
                 "so_tai_lieu_chung": int(chung.sum()), "bo_vi_tieu_de": int((p_tt.giu & ~p_td.giu).sum()),
                 "bo_vi_tom_tat": int((p_td.giu & ~p_tt.giu).sum())}
        cs = {}
        for che_do, p in (("tieu_de", p_td), ("tieu_de_tom_tat", p_tt)):
            r, c = quet_kho(_loc(p, chung), p.tu_vung, p.bien_doi_truy_van(td_q), tc_kho, nhan_q,
                            f"{t}/E1/{che_do}", co_dinh=cd, co_h1=False, co_h3=False)
            ra[t][che_do] = {x: r[x] for x in r if not x.startswith("luoi_")}
            ra[t][che_do]["luoi_H2"] = r["luoi_H2"]
            for ma in ("T2_co_dinh", "L1_co_dinh", "H2_co_dinh", "T2", "L1_chon", "H2_chon", "L1_k100"):
                cs[f"{ma}|{che_do}"] = c[ma]
        # Chênh tiêu đề kèm tóm tắt − chỉ tiêu đề, cấu hình cố định và cấu hình riêng.
        so = {}
        for ma in ("T2_co_dinh", "L1_co_dinh", "H2_co_dinh", "T2", "L1_chon", "H2_chon", "L1_k100"):
            so[f"{ma}: tom_tat_tru_tieu_de"] = ss(cs[f"{ma}|tieu_de_tom_tat"], cs[f"{ma}|tieu_de"], nhan_q)
        # H2c: khoảng cách T2 − L1 hẹp hơn khi có tóm tắt ⇔ (T2 − L1)_tiêu đề − (T2 − L1)_tóm tắt > 0.
        for t2, l in (("T2_co_dinh", "L1_co_dinh"), ("T2_co_dinh", "L1_k100"), ("T2_co_dinh", "L1_chon")):
            g_td = _hieu(cs, f"{t2}|tieu_de", f"{l}|tieu_de")
            g_tt = _hieu(cs, f"{t2}|tieu_de_tom_tat", f"{l}|tieu_de_tom_tat")
            so[f"H2c: ({t2} - {l})_tieu_de - ({t2} - {l})_tom_tat"] = ss(g_td, g_tt, nhan_q)
            ra[t][f"khoang_cach_{t2}_tru_{l}"] = {"tieu_de": {x: r4(np.mean(y)) for x, y in g_td.items()},
                                                  "tieu_de_tom_tat": {x: r4(np.mean(y)) for x, y in g_tt.items()}}
        ra[t]["so_sanh"] = so
        # Quyết định ngày 18/12/2026: H2c dùng L1 với k chọn riêng ở mỗi chế độ (cùng quy tắc như H2b) làm phương
        # án chính; L1 k = 100 cố định (và k của H2 cố định) là phân tích độ nhạy.
        ra[t]["H2c_phuong_an_chinh"] = {"khoa_so_sanh": "H2c: (T2_co_dinh - L1_chon)_tieu_de - (T2_co_dinh - L1_chon)_tom_tat",
                                        "khoa_khoang_cach": "khoang_cach_T2_co_dinh_tru_L1_chon",
                                        "do_nhay": ["T2_co_dinh - L1_k100", "T2_co_dinh - L1_co_dinh"]}
        theo_q[t] = (v["dq"], v["tc_q"], nhan_q, cs)
        print(t, "E1 xong", flush=True)
    return ra, theo_q


# ---------------------------------------------------------------------------
# Phần 4: P1
# ---------------------------------------------------------------------------


def p1(docs, tap, bang, cau_hinh, cs_stem):
    ra = {}
    for t, v in doc_v2(docs, tap):
        nhan_q = ev.nhan_danh_gia(v["tc_q"], bang)
        p = tien_xu_ly(v, "tieu_de_tom_tat", NGUONG_TT, stem=False)
        r, cs = quet_kho(p.tu_kho, p.tu_vung, p.bien_doi_truy_van([v["bai"][d].tieu_de for d in v["dq"]]),
                         kho_sau_7(p, v, bang), nhan_q, f"{t}/P1", co_dinh=cau_hinh[t], co_h1=False, co_h3=False)
        r = {x: y for x, y in r.items() if x != "luoi_bm25"}
        cd = cau_hinh[t]
        cs_s = cs_stem[t]
        ma_h2 = f"H2_k{cd['k']}_a{ten_a(cd['alpha'])}"
        r["so_sanh_khong_stem_tru_stem"] = {
            "T1": ss(cs["T1"], cs_s["T1"], nhan_q),
            "T2_co_dinh": ss(cs["T2_co_dinh"], cs_s["T2"], nhan_q),
            "L1_co_dinh": ss(cs["L1_co_dinh"], cs_s[f"L1_k{cd['k']}"], nhan_q),
            "L1_k100": ss(cs["L1_k100"], cs_s["L1_k100"], nhan_q),
            "H2_co_dinh": ss(cs["H2_co_dinh"], cs_s[ma_h2], nhan_q)}
        ra[t] = r
        print(t, "P1 xong", flush=True)
    return ra


# ---------------------------------------------------------------------------
# Ghi file
# ---------------------------------------------------------------------------


def ghi_csv(ten, dq, tc_q, nhan_q, cs, cot):
    with open(os.path.join(THU_MUC, ten), "w", encoding="utf8", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["doi", "tap_chi", "nhan"] + [f"{ma}_{c}" for ma in cot for c in ("nDCG@10", "R@100", "P@10")])
        for i, (d, j, n) in enumerate(zip(dq, tc_q, nhan_q)):
            w.writerow([d, j, n] + [f"{cs[ma][c][i]:.6g}" for ma in cot for c in ("nDCG@10", "R@100", "P@10")])


def ghi_json(ten, ra):
    with open(os.path.join(THU_MUC, ten), "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")


def ve_quet(ra, tap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mau_k = {100: "#9dc8f7", 200: "#6aabf1", 300: "#338ced", 500: "#2370cd", 800: "#0f4a96"}
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.4), constrained_layout=True)
    ten_tap = {"chinh": "Tập chính", "mo_rong": "Tập mở rộng"}
    for i, t in enumerate(("chinh", "mo_rong")):
        r = ra[t]
        for j, c in enumerate(("nDCG@10", "R@100")):
            a = ax[i, j]
            for k in CAC_K:
                pts = sorted((x["alpha"], x[c]) for x in r["luoi_H2"] if x["k"] == k)
                a.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=5, lw=2, color=mau_k[k],
                       label=f"k = {k}")
            v = r["T2"][c]
            a.axhline(v, color="#191919", ls=":", lw=1.5, label="BM25 đã chọn (α = 0)")
            if c == "nDCG@10":
                a.axhline(v - DUNG_SAI_CHON, color="#666666", ls="--", lw=1, label="BM25 − 0,002 (ngưỡng chọn)")
            h = r["chon"]["H2"]
            a.plot([h["alpha"]], [h[c]], marker="o", ms=13, mfc="none", mec="#f47230", mew=2.2,
                   label="cấu hình chọn")
            a.set_xticks(CAC_ALPHA)
            a.set_xlabel("α (trọng số của LSA)")
            a.set_ylabel(c)
            a.set_title(f"{ten_tap[t]}: {c} của H2", fontsize=11)
            a.grid(alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
    hh, nn = ax[0, 0].get_legend_handles_labels()
    fig.legend(hh, nn, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
    ten_phan = {"phat_trien": "phát triển", "kiem_thu": "kiểm thử"}[tap]
    fig.suptitle(f"H2 (BM25 + LSA) theo α và k, tiêu đề kèm tóm tắt, truy vấn {ten_phan}", fontsize=12)
    fig.savefig(os.path.join(THU_MUC, f"h2_theo_alpha_{tap}.png"), dpi=150)
    plt.close(fig)


def ve_e1(ra, tap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MAU = {"tieu_de": "#257de0", "tieu_de_tom_tat": "#f47230"}
    NHAN = {"tieu_de": "Chỉ tiêu đề", "tieu_de_tom_tat": "Tiêu đề kèm tóm tắt"}
    PP = (("T2_co_dinh", "T2 (BM25)"), ("L1_chon", "L1 (LSA, k chọn riêng)"), ("H2_co_dinh", "H2 (kết hợp)"))
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    ten_tap = {"chinh": "Tập chính", "mo_rong": "Tập mở rộng"}
    x = np.arange(len(PP))
    for i, t in enumerate(("chinh", "mo_rong")):
        for j, c in enumerate(("nDCG@10", "R@100")):
            a = ax[i, j]
            for s, cd in enumerate(("tieu_de", "tieu_de_tom_tat")):
                y = [ra[t][cd][ma][c] for ma, _ in PP]
                b = a.bar(x + (s - 0.5) * 0.36, y, width=0.34, color=MAU[cd], label=NHAN[cd],
                          edgecolor="white", linewidth=2)
                a.bar_label(b, fmt="%.3f", fontsize=8, color="#191919", padding=2)
            a.set_xticks(x, [n for _, n in PP])
            a.set_ylabel(c)
            a.set_title(f"{ten_tap[t]}: {c}", fontsize=11)
            a.grid(axis="y", alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
            a.set_ylim(0, max(ra[t][cd][ma][c] for cd in MAU for ma, _ in PP) * 1.18)
    hh, nn = ax[0, 0].get_legend_handles_labels()
    fig.legend(hh, nn, loc="outside lower center", ncol=2, fontsize=9, frameon=False)
    ten_phan = {"phat_trien": "phát triển", "kiem_thu": "kiểm thử"}[tap]
    fig.suptitle(f"E1: cùng tài liệu, cùng truy vấn {ten_phan}; T2, H2: cấu hình chọn ở tiêu đề kèm tóm tắt; "
                 "L1: k chọn riêng mỗi chế độ", fontsize=11)
    fig.savefig(os.path.join(THU_MUC, f"e1_{tap}.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tap", choices=("phat_trien",), default="phat_trien",
                    help="chỉ truy vấn phát triển: script này chọn tham số trên tập được truyền vào; tập kiểm thử chỉ chấm bằng results/kiem_thu/_cham_khoa.py (cấu hình khoá)")
    ap.add_argument("--phan", nargs="+", default=["kiem_tra_ma", "quet", "e1", "p1"],
                    choices=("kiem_tra_ma", "quet", "e1", "p1"))
    ap.add_argument("--chi_ve", action="store_true", help="chỉ vẽ lại hình từ json đã có")
    a = ap.parse_args()
    if a.tap != "phat_trien" and not d11.co_tag_khoa():
        raise SystemExit("Từ chối: chưa có tag khoa-cau-hinh; chỉ chạy phần phát triển (đề cương mục 3.5).")
    os.makedirs(THU_MUC, exist_ok=True)
    if a.chi_ve:
        with open(os.path.join(THU_MUC, f"quet_{a.tap}.json"), encoding="utf8") as g:
            ve_quet(json.load(g)["ket_qua"], a.tap)
        with open(os.path.join(THU_MUC, f"e1_{a.tap}.json"), encoding="utf8") as g:
            ve_e1(json.load(g)["ket_qua"], a.tap)
        return
    t0 = time.time()
    docs = dt.doc_ban_ghi(dt.DOCS)
    bang = ev.doc_bang_gop_tap_chi()
    chung = {"tap": a.tap, "may": d11.thong_tin_may(), "cac_k": list(CAC_K), "cac_alpha": list(CAC_ALPHA),
             "luoi_k1": list(LUOI_K1), "luoi_b": list(LUOI_B), "hang_so_rrf": HANG_SO_RRF,
             "dung_sai_chon": DUNG_SAI_CHON, "nguong_df_tom_tat": NGUONG_TT, "nguong_df_tieu_de": NGUONG_TD,
             "svd": {"thuat_toan": "S2", "seed": l1.SEED_SVD, "k_max": l1.K_MAX, "kiem_tra_moi": l1.KIEM_TRA_MOI},
             "bang_gop_tap_chi": {"file": "configs/gop_tap_chi.csv",
                                  "sha16": d11.sha16("configs/gop_tap_chi.csv"), "so_cap": len(bang)}}
    if "kiem_tra_ma" in a.phan:
        t1 = time.time()
        ra = kiem_tra_ma(docs)
        ghi_json("kiem_tra_ma.json", {**chung, "ket_qua": ra, "thoi_gian_s": round(time.time() - t1, 1)})
    cau_hinh, cs_stem = None, None
    if "quet" in a.phan:
        t1 = time.time()
        ra, theo_q, cau_hinh = quet(docs, a.tap, bang)
        cs_stem = {t: x[3] for t, x in theo_q.items()}
        for t, (dq, tc_q, nhan_q, cs) in theo_q.items():
            ghi_csv(f"theo_truy_van_{t}_{a.tap}.csv", dq, tc_q, nhan_q, cs,
                    ["T1", "T2_mac_dinh", "T2", "L1_chon"] + [f"L1_k{k}" for k in CAC_K] + ["H1_chon", "H2_chon", "H3_chon"])
        ghi_json(f"quet_{a.tap}.json", {**chung, "cau_hinh_chon": cau_hinh, "ket_qua": ra,
                                        "thoi_gian_s": round(time.time() - t1, 1)})
        ve_quet(ra, a.tap)
    if cau_hinh is None and ({"e1", "p1"} & set(a.phan)):
        with open(os.path.join(THU_MUC, f"quet_{a.tap}.json"), encoding="utf8") as g:
            cau_hinh = json.load(g)["cau_hinh_chon"]
    if "e1" in a.phan:
        t1 = time.time()
        ra, theo_q = e1(docs, a.tap, bang, cau_hinh)
        for t, (dq, tc_q, nhan_q, cs) in theo_q.items():
            ghi_csv(f"e1_theo_truy_van_{t}_{a.tap}.csv", dq, tc_q, nhan_q, cs,
                    [f"{ma}|{cd}" for cd in ("tieu_de", "tieu_de_tom_tat")
                     for ma in ("T2_co_dinh", "L1_co_dinh", "L1_chon", "L1_k100", "H2_co_dinh")])
        ghi_json(f"e1_{a.tap}.json", {**chung, "ket_qua": ra, "thoi_gian_s": round(time.time() - t1, 1)})
        ve_e1(ra, a.tap)
    if "p1" in a.phan:
        if cs_stem is None:
            raise SystemExit("p1 cần chạy cùng phần quet (dùng chỉ số theo truy vấn của bản có stemming)")
        t1 = time.time()
        ra = p1(docs, a.tap, bang, cau_hinh, cs_stem)
        ghi_json(f"p1_{a.tap}.json", {**chung, "cau_hinh_co_dinh": cau_hinh, "ket_qua": ra,
                                      "thoi_gian_s": round(time.time() - t1, 1)})
    print("xong", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
