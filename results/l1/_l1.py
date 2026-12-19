"""L1 – LSA trên ma trận tf×idf theo *k* (đề cương mục 4.3–4.5, 5.1; checklist ngày 12).

Mỗi phương pháp chạy hai lần (checklist mục 6):

1. **Kiểm tra mã** (``kiem_tra_ma``): chỉ tiêu đề, dữ liệu và truy vấn phát triển **cũ**
   (``/data/tham_do/ma/truy_van_chinh.csv``), như ngày 11. 🔢 L1 *k* = 100: nDCG@10 0,1232 (log thăm dò
   ``nhat_ky_phan_tich_tuong_ung.txt``; *k* = 300: 0,1385; *k* = 500: 0,1472; *k* = 800: 0,158 ở bảng 5.6a).
   Hai biến thể tiền xử lý: ``tham_do`` (như mã thăm dò) và ``chinh_thuc`` (7 bước, chế độ ``tieu_de``).
   Nhãn gốc làm chính (số thăm dò đo với nhãn gốc), số sau gộp ghi kèm.
2. **Kết quả thật** (``ket_qua_that``): tiêu đề kèm tóm tắt, tập chính và mở rộng, truy vấn phần ``--tap``
   (mặc định ``phat_trien``) của ``configs/truy_van_*_v2.csv`` (SHA kiểm trước khi chạy). Hai ngưỡng bỏ từ
   phổ biến ở bước 6: df > 10% (đề cương mục 3.4) và df > 50% (mục 3.6: "So 10% với 50% trên truy vấn phát
   triển rồi khoá"). Nhãn sau gộp (``configs/gop_tap_chi.csv``) làm chính.

**SVD.** S2 (Golub–Kahan–Lanczos có tái trực giao hai lần, thuật toán chính của mục 4.4, đã kiểm ở N1/N2),
``tol`` = 1e-8 theo :math:`\\theta_1`, seed 0, **một lần ở** :math:`k_{\\max}=800` rồi cắt cho *k* = 100,
200, 300, 500 (Eckart–Young: *k* bộ ba đầu là SVD hạng *k*). Trần số bước :math:`J=4k_{\\max}` để giới hạn
bộ nhớ (:math:`8(m+n)J` byte); ước lượng phần dư mỗi 50 bước thay vì 10 (mỗi lần ~1 s ở *k* = 800). Log ghi số bước, phần dư, khoảng cách :math:`\\sigma_k-\\sigma_{k+1}`.

**Xếp hạng.** ``retrieval.top_k`` (``argpartition``), đối chiếu từng truy vấn với ``evaluation.xep_hang``
(100 kết quả) và với sắp xếp đầy đủ (10 kết quả đầu).

**So sánh** (CI 95% bootstrap theo cụm tạp chí, 10.000 lần; p hoán vị theo cặp ở mức tạp chí, **chưa
hiệu chỉnh Holm** — Holm áp dụng ở ngày 20 cho bốn cặp chỉ định trước): L1 − T1, L1 − T2 ở mỗi *k*
(ngưỡng 10%); L1 50% − L1 10% ở mỗi *k*; T1, T2 50% − 10%.

Phần ``kiem_thu`` bị từ chối khi repo chưa có tag ``khoa-cau-hinh``.

Chạy: ``sh results/l1/_chay_l1.sh`` (ghi docker ps trước/sau, 4 luồng BLAS) hoặc
``docker compose run --rm lab python results/l1/_l1.py --tap phat_trien``.
Ghi ``results/l1/l1_<phần>.json``, ``theo_truy_van_<tập>_<phần>.csv`` (DOI, tạp chí, nhãn, chỉ số; không có
văn bản) và hình ``l1_theo_k_<phần>.png``. Không ghi ma trận hay vector kỳ dị ra đĩa.
"""
import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src import svd as sv  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402
from src.retrieval import LSA, diem_bm25, diem_tf_idf, top_k, truy_van_rong  # noqa: E402
from src.weighting import BM25, TfIdf  # noqa: E402

_spec = importlib.util.spec_from_file_location("d11", "results/danh_gia/_danh_gia_t1_t2.py")
d11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d11)

THU_MUC = "results/l1"
CAC_K = (100, 200, 300, 500, 800)
K_MAX = max(CAC_K)
SEED_SVD = 0
KIEM_TRA_MOI = 50    # chu kỳ ước lượng phần dư của S2 (mặc định 10 tốn ~1 s mỗi lần ở k = 800)
NGUONG = (0.1, 0.5)
SO_THAM_DO_L1 = {100: 0.1232, 300: 0.1385, 500: 0.1472, 800: 0.158}   # nDCG@10, tập chính cũ, chỉ tiêu đề


def r4(x):
    return round(float(x), 4)


def tom_tat_ss(ss):
    return {t: {"chenh": r4(v["chenh"]), "ci_cum": [r4(v["ci_cum"]["duoi"]), r4(v["ci_cum"]["tren"])],
                "p_hoan_vi_cum": r4(v["hoan_vi"]["p"])} for t, v in ss.items()}


def svd_lsa(A):
    """S2 ở k_max; trả (LSA, thông tin log)."""
    n = min(A.shape)
    J = min(n, 4 * K_MAX)
    t0 = time.perf_counter()
    lsa = LSA.hoc(A, K_MAX, thuat_toan="S2", seed=SEED_SVD, so_buoc_toi_da=J, kiem_tra_moi=KIEM_TRA_MOI)
    t = time.perf_counter() - t0
    fro2 = sv.frobenius_binh_phuong(A)
    # Bỏ trường NaN (cận dưới cần σ_{k+1} … không có khi chỉ tính k_max bộ ba) để file là JSON chuẩn.
    nl = [{x: v for x, v in d.items() if not (isinstance(v, float) and math.isnan(v))}
          for d in sv.nang_luong_va_sai_so(lsa.s, fro2, CAC_K)]
    s = lsa.s
    tt = {**lsa.thong_tin, "so_buoc_toi_da": J, "thoi_gian_s": round(t, 2), "fro2": r4(fro2),
          "sigma": {str(k): r4(s[k - 1]) for k in (1,) + CAC_K},
          "khoang_cach_tuong_doi_sigma_k_k1": {str(k): float(f"{(s[k - 1] - s[k]) / s[k - 1]:.3e}")
                                              for k in CAC_K if k < K_MAX},
          "nang_luong_va_sai_so": nl}
    print("  SVD", json.dumps({x: tt[x] for x in ("so_buoc", "hoi_tu", "ly_do_dung", "phan_du_max_tuong_doi",
                                                  "thoi_gian_s")}), flush=True)
    return lsa, tt


def cham_tap(tu_kho, tu_vung, tu_q, nhan_kho, nhan_q, ten, co_t=True, nhan_phu=None):
    """Dựng T1, T2, L1 (mọi k) trên một kho; trả (json, chỉ số theo truy vấn {mã: cs})."""
    kh = ev.khoa_hoa_ngau_nhien(len(tu_kho))
    m1 = TfIdf().hoc(tu_kho, tu_vung)
    Aq = m1.bien_doi_truy_van(tu_q)
    lq = ev.ma_tran_lien_quan(nhan_q, nhan_kho)
    lq_phu = ev.ma_tran_lien_quan(nhan_phu[0], nhan_phu[1]) if nhan_phu else None
    ra = {"kho": {"so_tai_lieu": m1.n, "so_tu": len(tu_vung), "nnz": int(m1.A.nnz)}, "so_truy_van": len(tu_q),
          "so_tap_chi_truy_van": len(set(nhan_q))}
    cs = {}
    if co_t:
        m2 = BM25.tu_tf_idf(m1)
        for ma, f, mh in (("T1", diem_tf_idf, m1), ("T2", diem_bm25, m2)):
            S = f(mh, tu_q)
            cs[ma] = ev.chi_so(top_k(S, 100, kh), lq, truy_van_rong(mh, tu_q))
            ra[ma] = {t: r4(v) for t, v in ev.trung_binh(cs[ma]).items()}
    lsa, ra["svd"] = svd_lsa(m1.A)
    rong = lsa.truy_van_rong(Aq)
    ra["so_truy_van_rong_L1"] = int(rong.sum())
    ra["so_truy_van_rong_T1"] = int(truy_van_rong(m1, tu_q).sum())
    lech_top = {}
    for k in CAC_K:
        l = lsa.cat(k)
        t0 = time.perf_counter()
        S = l.diem(Aq)
        t_diem = time.perf_counter() - t0
        t0 = time.perf_counter()
        xep = top_k(S, 100, kh)
        t_top = time.perf_counter() - t0
        # Kiểm tra: argpartition so với xep_hang (100) và với sắp xếp đầy đủ (10 đầu).
        t0 = time.perf_counter()
        xep_ref = ev.xep_hang(S, 100, kh)
        t_ref = time.perf_counter() - t0
        day_du = np.array([np.lexsort((kh, -s))[:10] for s in S])
        lech_top[str(k)] = {"so_hang_khac_xep_hang_100": int((xep != xep_ref).any(axis=1).sum()),
                            "so_hang_khac_sap_xep_day_du_10": int((xep[:, :10] != day_du).any(axis=1).sum()),
                            "thoi_gian_top_k_argpartition_s": round(t_top, 3),
                            "thoi_gian_xep_hang_vong_lap_s": round(t_ref, 3)}
        ma = f"L1_k{k}"
        cs[ma] = ev.chi_so(xep, lq, rong)
        ra[ma] = {**{t: r4(v) for t, v in ev.trung_binh(cs[ma]).items()}, "thoi_gian_cham_s": round(t_diem, 3)}
        if lq_phu is not None:
            ra[ma]["nhan_phu"] = {t: r4(v) for t, v in ev.trung_binh(ev.chi_so(xep, lq_phu, rong)).items()}
        print(f"  {ten} {ma}", json.dumps(ra[ma], ensure_ascii=False), flush=True)
    ra["kiem_tra_top_k"] = lech_top
    return ra, cs


def kiem_tra_ma(docs, bang):
    bai, _, _ = dt.pheu_loc(docs, {})
    cu = dt.loc_theo_nguong(bai, dt.NGUONG_CHINH)
    q = dt.doc_truy_van_csv(d11.TRUY_VAN_CU)
    bo = q["phat_trien"] | q["kiem_thu"]
    kho = sorted((b for b in cu if b.doi not in bo), key=lambda b: b.doi)
    pt = sorted(q["phat_trien"])
    ra = {"so_tham_do_nDCG@10": {str(k): v for k, v in SO_THAM_DO_L1.items()},
          "sha16_truy_van_cu": d11.sha16(d11.TRUY_VAN_CU), "so_truy_van_phat_trien": len(pt)}
    tieu_de_q = [docs[d][1] for d in pt]
    tc_q = [docs[d][2] for d in pt]
    # Biến thể thăm dò.
    tv, tu_kho, giu = d11.buoc_6_7([d11.tu_tho(b.tieu_de) for b in kho])
    tc_kho = [b.tap_chi for b, g in zip(kho, giu) if g]
    s = set(tv)
    tu_q = [[w for w in d11.tu_tho(t) if w in s] for t in tieu_de_q]
    nhan_phu = (ev.nhan_danh_gia(tc_q, bang), ev.nhan_danh_gia(tc_kho, bang))
    ra["tham_do"], _ = cham_tap(tu_kho, tv, tu_q, tc_kho, tc_q, "cu/tham_do", co_t=True, nhan_phu=nhan_phu)
    # Quy trình chính thức, chỉ tiêu đề.
    p = pp.TienXuLy("tieu_de").hoc([b.tieu_de for b in kho])
    tc_kho = [b.tap_chi for b, g in zip(kho, p.giu) if g]
    nhan_phu = (ev.nhan_danh_gia(tc_q, bang), ev.nhan_danh_gia(tc_kho, bang))
    ra["chinh_thuc"], _ = cham_tap(p.tu_kho, p.tu_vung, p.bien_doi_truy_van(tieu_de_q), tc_kho, tc_q,
                                   "cu/chinh_thuc", co_t=True, nhan_phu=nhan_phu)
    for bt in ("tham_do", "chinh_thuc"):
        ra[bt]["lech_so_voi_tham_do_nDCG@10"] = {str(k): r4(ra[bt][f"L1_k{k}"]["nDCG@10"] - v)
                                                 for k, v in SO_THAM_DO_L1.items()}
    ra["nhan_chinh"] = "truoc_gop (nhãn gốc); 'nhan_phu' = sau gộp"
    return ra


def ket_qua_that(docs, tap, bang):
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, {b["doi"]: b["so_tu"] for b in bg})
    hai = dt.tao_hai_tap(co)
    ra, theo_q = {}, {}
    for t in ("chinh", "mo_rong"):
        duong = f"configs/truy_van_{t}_v2.csv"
        if d11.sha16(duong) != d11.SHA_KHOA[t]:
            raise SystemExit(f"{duong}: SHA-256 khác bản đã khoá")
        q = dt.doc_truy_van_csv(duong)
        bai = {b.doi: b for b in hai[t]["bai"]}
        kho = sorted(set(bai) - q["phat_trien"] - q["kiem_thu"])
        dq = sorted(q[tap])
        tc_q = [bai[d].tap_chi for d in dq]
        nhan_q = ev.nhan_danh_gia(tc_q, bang)
        ra[t] = {"sha16_truy_van": d11.SHA_KHOA[t], "kho_truoc_buoc_7": len(kho)}
        cs = {}
        for ng in NGUONG:
            p = pp.TienXuLy("tieu_de_tom_tat", ti_le_df_toi_da=ng).hoc([bai[d].tieu_de for d in kho],
                                                                      [tt[d] for d in kho])
            tc_kho = [bai[d].tap_chi for d, g in zip(kho, p.giu) if g]
            nhan_kho = ev.nhan_danh_gia(tc_kho, bang)
            phu = (tc_q, tc_kho) if any(x in bang for x in tc_q + tc_kho) else None
            khoa = f"nguong_{int(ng * 100)}"
            r, cs[khoa] = cham_tap(p.tu_kho, p.tu_vung, p.bien_doi_truy_van([bai[d].tieu_de for d in dq]),
                                   nhan_kho, nhan_q, f"{t}/{khoa}", co_t=True, nhan_phu=phu)
            r["so_tu_truoc_buoc_6"] = p.so_tu_truoc_buoc_6
            r["so_tai_lieu_bo_o_buoc_7"] = int((~p.giu).sum())
            ra[t][khoa] = r
        # So sánh.
        a, b = cs["nguong_10"], cs["nguong_50"]
        ss = {}
        for k in CAC_K:
            ma = f"L1_k{k}"
            ss[f"{ma}_tru_T1"] = tom_tat_ss(ev.so_sanh(a[ma], a["T1"], nhan_q))
            ss[f"{ma}_tru_T2"] = tom_tat_ss(ev.so_sanh(a[ma], a["T2"], nhan_q))
            ss[f"{ma}_nguong50_tru_nguong10"] = tom_tat_ss(ev.so_sanh(b[ma], a[ma], nhan_q))
        for ma in ("T1", "T2"):
            ss[f"{ma}_nguong50_tru_nguong10"] = tom_tat_ss(ev.so_sanh(b[ma], a[ma], nhan_q))
        ra[t]["so_sanh"] = ss
        ra[t]["thong_ke"] = {"so_lan": ev.SO_LAN, "seed": ev.SEED, "seed_pha_hoa": ev.SEED_HOA_DIEM,
                             "so_cum": len(set(nhan_q)), "holm": "chưa hiệu chỉnh"}
        print(t, "so sánh nDCG@10:", json.dumps({x: v["nDCG@10"] for x, v in ss.items()}, ensure_ascii=False),
              flush=True)
        theo_q[t] = (dq, tc_q, nhan_q, cs)
    return ra, theo_q


def ghi_csv(t, tap, dq, tc_q, nhan_q, cs):
    cot = [(khoa, ma) for khoa in ("nguong_10", "nguong_50") for ma in ["T1", "T2"] + [f"L1_k{k}" for k in CAC_K]]
    with open(os.path.join(THU_MUC, f"theo_truy_van_{t}_{tap}.csv"), "w", encoding="utf8", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["doi", "tap_chi", "nhan"] + [f"{ma}_{khoa[-2:]}_{c}" for khoa, ma in cot
                                                 for c in ("nDCG@10", "R@100", "P@10")])
        for i, (d, j, n) in enumerate(zip(dq, tc_q, nhan_q)):
            w.writerow([d, j, n] + [f"{cs[khoa][ma][c][i]:.6g}" for khoa, ma in cot
                                    for c in ("nDCG@10", "R@100", "P@10")])


def ve_hinh(ra, tap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MAU = {"L1_10": "#2a6fb0", "L1_50": "#d9822b", "T1": "#6b6b6b", "T2": "#1a1a1a"}
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.2), constrained_layout=True)
    ten_tap = {"chinh": "Tập chính", "mo_rong": "Tập mở rộng"}
    for i, t in enumerate(("chinh", "mo_rong")):
        for j, cs in enumerate(("nDCG@10", "R@100")):
            a = ax[i, j]
            for ng, ma in (("nguong_10", "L1_10"), ("nguong_50", "L1_50")):
                y = [ra[t][ng][f"L1_k{k}"][cs] for k in CAC_K]
                a.plot(CAC_K, y, marker="o", color=MAU[ma], lw=2,
                       label=f"L1, bỏ từ df > {ng[-2:]}%")
                a.annotate(f"{y[-1]:.3f}", (CAC_K[-1], y[-1]), textcoords="offset points", xytext=(6, -3),
                           fontsize=8, color=MAU[ma])
            for ma, ls in (("T1", "--"), ("T2", ":")):
                v = ra[t]["nguong_10"][ma][cs]
                a.axhline(v, color=MAU[ma], ls=ls, lw=1.5, label=f"{ma} (df > 10%) = {v:.3f}")
            a.set_xticks(CAC_K)
            a.set_xlabel("k (số chiều LSA)")
            a.set_ylabel(cs)
            a.set_title(f"{ten_tap[t]}: {cs}", fontsize=11)
            a.grid(alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
    h, nhan = ax[0, 0].get_legend_handles_labels()
    nhan = [x.split(" = ")[0] for x in nhan]          # giá trị T1, T2 khác nhau giữa hai tập: ghi ở bảng
    fig.legend(h, nhan, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
    ten_phan = {"phat_trien": "phát triển", "kiem_thu": "kiểm thử"}[tap]
    fig.suptitle(f"L1 theo k, tiêu đề kèm tóm tắt, truy vấn {ten_phan} (T1, T2: đường ngang tham chiếu)",
                 fontsize=12)
    fig.savefig(os.path.join(THU_MUC, f"l1_theo_k_{tap}.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tap", choices=("phat_trien",), default="phat_trien",
                    help="chỉ truy vấn phát triển: script này chọn tham số trên tập được truyền vào; tập kiểm thử chỉ chấm bằng results/kiem_thu/_cham_khoa.py (cấu hình khoá)")
    ap.add_argument("--chi_ve", action="store_true", help="chỉ vẽ lại hình từ l1_<phần>.json đã có")
    a = ap.parse_args()
    if a.chi_ve:
        with open(os.path.join(THU_MUC, f"l1_{a.tap}.json"), encoding="utf8") as g:
            ve_hinh(json.load(g)["ket_qua_that"], a.tap)
        return
    if a.tap != "phat_trien" and not d11.co_tag_khoa():
        raise SystemExit("Từ chối: chưa có tag khoa-cau-hinh; chỉ chạy phần phát triển (đề cương mục 3.5).")
    os.makedirs(THU_MUC, exist_ok=True)
    t0 = time.time()
    docs = dt.doc_ban_ghi(dt.DOCS)
    bang = ev.doc_bang_gop_tap_chi()
    ra = {"tap": a.tap, "may": d11.thong_tin_may(), "cac_k": list(CAC_K),
          "svd": {"thuat_toan": "S2", "seed": SEED_SVD, "tol": sv.TOL_S2_MAC_DINH, "k_max": K_MAX,
                  "kiem_tra_moi": KIEM_TRA_MOI},
          "bang_gop_tap_chi": {"file": "configs/gop_tap_chi.csv", "sha16": d11.sha16("configs/gop_tap_chi.csv"),
                               "so_cap": len(bang)}}
    ra["kiem_tra_ma"] = kiem_tra_ma(docs, bang)
    ra["ket_qua_that"], theo_q = ket_qua_that(docs, a.tap, bang)
    for t, (dq, tc_q, nhan_q, cs) in theo_q.items():
        ghi_csv(t, a.tap, dq, tc_q, nhan_q, cs)
    ve_hinh(ra["ket_qua_that"], a.tap)
    ra["thoi_gian_tong_s"] = round(time.time() - t0, 1)
    with open(os.path.join(THU_MUC, f"l1_{a.tap}.json"), "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print("xong", ra["thoi_gian_tong_s"], "s")


if __name__ == "__main__":
    main()
