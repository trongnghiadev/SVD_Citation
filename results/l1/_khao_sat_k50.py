"""Khảo sát phụ L1 *k* = 50 (sinh viên quyết định 18/12/2026; lưới chính *k* = 100, 200, 300, 500, 800 giữ nguyên).

Lý do: ở ngày 12, R@100 tập chính của L1 vẫn tăng khi *k* giảm tới biên dưới *k* = 100 của lưới. Khảo sát này
chỉ để biết xu hướng ngoài biên; **không dùng để chọn *k* chính** (đề cương mục 5.1 cố định lưới).

Giao thức giống hệt ``results/l1/_l1.py`` (phần ``ket_qua_that``): tiêu đề kèm tóm tắt, tập chính và mở rộng,
truy vấn phần ``--tap`` (mặc định ``phat_trien``; ``kiem_thu`` bị từ chối khi chưa có tag ``khoa-cau-hinh``),
hai ngưỡng bỏ từ phổ biến 10% và 50% (50% là cấu hình đã khoá), nhãn sau gộp (``nhan_danh_gia``), phá hoà
theo khoá ngẫu nhiên seed 0, CI bootstrap theo cụm tạp chí và p hoán vị 10.000 lần, **chưa hiệu chỉnh Holm**.

**SVD.** S2, seed 0, tol 1e-8, chu kỳ kiểm tra 50, :math:`k_{\\max}=800`, trần :math:`J=3200` bước — đúng như
lần chạy ngày 12, nên (cùng máy, cùng BLAS, cùng 4 luồng) các bộ ba giống từng bit và L1 *k* = 100 phải cho
lại đúng số của ``l1_phat_trien.json`` (kiểm tra ``khop_l1_phat_trien``). *k* = 50 là 50 bộ ba đầu (cắt).
Đối chiếu thêm: S2 tính thẳng *k* = 50 (``doi_chieu_s2_k50``): lệch giá trị kỳ dị, sin góc lớn nhất giữa hai
không gian :math:`V_{50}`, số truy vấn có 100 kết quả khác nhau và chênh chỉ số.

**Điều kiện cắt.** So **cùng đơn vị tuyệt đối**: phần dư thật của từng bộ ba
:math:`r_i=\\|Av_i-\\sigma_iu_i\\|+\\|A^Tu_i-\\sigma_iv_i\\|` (:math:`i\\le51`), phần dư ước lượng của S2
:math:`\\max_i\\beta_j|e_j^Tx_i|` (= ``phan_du_max_tuong_doi`` × :math:`\\sigma_1`), và khoảng cách
:math:`\\sigma_{50}-\\sigma_{51}`; cận bậc nhất :math:`\\sin\\Theta\\lesssim r/\\text{gap}` (Wedin).

**So sánh** (mỗi ngưỡng, mỗi tập): L1 *k* = 50 − L1 *k* = 100, L1 *k* = 50 − T2, L1 *k* = 50 − T1; và
L1 *k* = 50 ở ngưỡng 50% − 10%.

Chạy: ``sh results/l1/_chay_khao_sat_k50.sh "<ghi chú máy>"``. Ghi ``results/l1/khao_sat_k50.json``,
``theo_truy_van_k50_<tập>_<phần>.csv`` (DOI, tạp chí, nhãn, chỉ số; không có văn bản) và hình
``l1_theo_k_co_k50_<phần>.png`` (các *k* của lưới chính lấy từ ``l1_<phần>.json``, không chạy lại).
Không ghi ma trận hay vector kỳ dị ra đĩa; không sửa ``l1_<phần>.json``.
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
from src import svd as sv  # noqa: E402
from src.hinh import dau_phay  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402
from src.retrieval import LSA, diem_bm25, diem_tf_idf, top_k, truy_van_rong  # noqa: E402
from src.weighting import BM25, TfIdf  # noqa: E402

_spec = importlib.util.spec_from_file_location("l1", "results/l1/_l1.py")
l1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(l1)
d11 = l1.d11

THU_MUC = "results/l1"
K_PHU = 50
K_SO = 100           # k nhỏ nhất của lưới chính
CHI_SO = ("nDCG@10", "P@10", "R@100")
r4 = l1.r4


def sin_goc_lon_nhat(V1, V2):
    """sin của góc chính lớn nhất giữa span(V1) và span(V2) (cột trực chuẩn, cùng số cột)."""
    c = np.linalg.svd(V1.T @ V2, compute_uv=False)
    return float(np.sqrt(max(0.0, 1.0 - float(c.min()) ** 2)))


def phan_du_that(A, lsa, k):
    """r_i = ||A v_i − σ_i u_i|| + ||Aᵀu_i − σ_i v_i||, i = 1..k (tuyệt đối)."""
    U, s, V = lsa.U[:, :k], lsa.s[:k], lsa.V[:, :k]
    r1 = np.linalg.norm(A @ V - U * s, axis=0)
    r2 = np.linalg.norm(np.asarray(A.T @ U) - V * s, axis=0)
    return r1 + r2


def cham(lsa, Aq, kh, lq, rong):
    S = lsa.diem(Aq)
    xep = top_k(S, 100, kh)
    xep_ref = ev.xep_hang(S, 100, kh)
    return xep, ev.chi_so(xep, lq, rong), int((xep != xep_ref).any(axis=1).sum())


def mot_cau_hinh(tu_kho, tu_vung, tu_q, nhan_kho, nhan_q, ten, so_cu):
    kh = ev.khoa_hoa_ngau_nhien(len(tu_kho))
    m1 = TfIdf().hoc(tu_kho, tu_vung)
    m2 = BM25.tu_tf_idf(m1)
    Aq = m1.bien_doi_truy_van(tu_q)
    lq = ev.ma_tran_lien_quan(nhan_q, nhan_kho)
    ra = {"kho": {"so_tai_lieu": m1.n, "so_tu": len(tu_vung), "nnz": int(m1.A.nnz)}, "so_truy_van": len(tu_q)}
    cs = {}
    for ma, f, mh in (("T1", diem_tf_idf, m1), ("T2", diem_bm25, m2)):
        cs[ma] = ev.chi_so(top_k(f(mh, tu_q), 100, kh), lq, truy_van_rong(mh, tu_q))
        ra[ma] = {t: r4(v) for t, v in ev.trung_binh(cs[ma]).items()}
    # SVD k_max = 800 như ngày 12, cắt 50 và 100.
    t0 = time.perf_counter()
    lsa = LSA.hoc(m1.A, l1.K_MAX, thuat_toan="S2", seed=l1.SEED_SVD, so_buoc_toi_da=min(min(m1.A.shape),
                  4 * l1.K_MAX), kiem_tra_moi=l1.KIEM_TRA_MOI)
    t_svd = time.perf_counter() - t0
    s = lsa.s
    r = phan_du_that(m1.A, lsa, K_PHU + 1)
    r_uoc = lsa.thong_tin["phan_du_max_tuong_doi"] * s[0]
    gap = {k: float(s[k - 1] - s[k]) for k in (K_PHU, K_SO)}
    ra["svd"] = {**lsa.thong_tin, "thoi_gian_s": round(t_svd, 2),
                 "sigma": {str(i): r4(s[i - 1]) for i in (1, 49, 50, 51, 52, 100, 101)},
                 "gap_tuyet_doi": {str(k): float(f"{g:.4e}") for k, g in gap.items()},
                 "khoang_cach_tuong_doi_sigma_k_k1": {str(k): float(f"{g / s[k - 1]:.4e}") for k, g in gap.items()},
                 "phan_du_uoc_luong_tuyet_doi_max": float(f"{r_uoc:.3e}"),
                 "phan_du_that_tuyet_doi_max_i_le_51": float(f"{r.max():.3e}"),
                 "r_tren_gap_50": float(f"{max(r.max(), r_uoc) / gap[K_PHU]:.3e}")}
    print(f"  {ten} SVD", json.dumps({x: ra["svd"][x] for x in ("so_buoc", "thoi_gian_s", "gap_tuyet_doi",
          "phan_du_uoc_luong_tuyet_doi_max", "phan_du_that_tuyet_doi_max_i_le_51", "r_tren_gap_50")}), flush=True)
    rong = lsa.truy_van_rong(Aq)
    ra["so_truy_van_rong_L1"] = int(rong.sum())
    xep = {}
    for k in (K_PHU, K_SO):
        ma = f"L1_k{k}"
        xep[k], cs[ma], lech = cham(lsa.cat(k), Aq, kh, lq, lsa.cat(k).truy_van_rong(Aq))
        ra[ma] = {t: r4(v) for t, v in ev.trung_binh(cs[ma]).items()}
        ra[ma]["so_hang_top_k_khac_xep_hang"] = lech
        print(f"  {ten} {ma}", json.dumps(ra[ma]), flush=True)
    # Khớp với l1_phat_trien.json (T1, T2, L1 k=100).
    ra["khop_l1_phat_trien"] = None if so_cu is None else {
        ma: {t: r4(ra[ma][t] - so_cu[ma][t]) for t in CHI_SO} for ma in ("T1", "T2", f"L1_k{K_SO}")}
    # Đối chiếu S2 tính thẳng k = 50.
    t0 = time.perf_counter()
    l50 = LSA.hoc(m1.A, K_PHU, thuat_toan="S2", seed=l1.SEED_SVD, kiem_tra_moi=10)
    t50 = time.perf_counter() - t0
    x50, c50, _ = cham(l50, Aq, kh, lq, l50.truy_van_rong(Aq))
    ra["doi_chieu_s2_k50"] = {
        "so_buoc": l50.thong_tin["so_buoc"], "thoi_gian_s": round(t50, 2),
        "phan_du_max_tuong_doi": float(f"{l50.thong_tin['phan_du_max_tuong_doi']:.3e}"),
        "lech_sigma_tuong_doi_max": float(f"{np.max(np.abs(l50.s - s[:K_PHU]) / s[:K_PHU]):.3e}"),
        "sin_goc_V50_max": float(f"{sin_goc_lon_nhat(l50.V, lsa.V[:, :K_PHU]):.3e}"),
        "so_truy_van_top100_khac": int((x50 != xep[K_PHU]).any(axis=1).sum()),
        "chenh_chi_so": {t: float(f"{np.mean(c50[t]) - np.mean(cs[f'L1_k{K_PHU}'][t]):.2e}") for t in CHI_SO}}
    print(f"  {ten} đối chiếu k=50 thẳng", json.dumps(ra["doi_chieu_s2_k50"]), flush=True)
    return ra, cs


def tom_tat_ss(ss):
    return {t: {"chenh": r4(v["chenh"]), "ci_cum": [r4(v["ci_cum"]["duoi"]), r4(v["ci_cum"]["tren"])],
                "p_hoan_vi_cum": r4(v["hoan_vi"]["p"])} for t, v in ss.items()}


def chay(docs, tap, bang, cu):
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
        ra[t] = {"sha16_truy_van": d11.SHA_KHOA[t], "so_cum": len(set(nhan_q))}
        cs = {}
        for ng in l1.NGUONG:
            khoa = f"nguong_{int(ng * 100)}"
            p = pp.TienXuLy("tieu_de_tom_tat", ti_le_df_toi_da=ng).hoc([bai[d].tieu_de for d in kho],
                                                                      [tt[d] for d in kho])
            nhan_kho = ev.nhan_danh_gia([bai[d].tap_chi for d, g in zip(kho, p.giu) if g], bang)
            so_cu = cu[t][khoa] if cu is not None else None
            ra[t][khoa], cs[khoa] = mot_cau_hinh(p.tu_kho, p.tu_vung, p.bien_doi_truy_van(
                [bai[d].tieu_de for d in dq]), nhan_kho, nhan_q, f"{t}/{khoa}", so_cu)
            ss = {}
            c = cs[khoa]
            for ma in (f"L1_k{K_SO}", "T2", "T1"):
                ss[f"L1_k{K_PHU}_tru_{ma}"] = tom_tat_ss(ev.so_sanh(c[f"L1_k{K_PHU}"], c[ma], nhan_q))
            ss[f"L1_k{K_SO}_tru_T2"] = tom_tat_ss(ev.so_sanh(c[f"L1_k{K_SO}"], c["T2"], nhan_q))
            ra[t][khoa]["so_sanh"] = ss
            print(f"{t}/{khoa} so sánh nDCG@10/R@100:", json.dumps(
                {x: (v["nDCG@10"]["chenh"], v["R@100"]["chenh"]) for x, v in ss.items()}), flush=True)
        ra[t][f"L1_k{K_PHU}_nguong50_tru_nguong10"] = tom_tat_ss(
            ev.so_sanh(cs["nguong_50"][f"L1_k{K_PHU}"], cs["nguong_10"][f"L1_k{K_PHU}"], nhan_q))
        theo_q[t] = (dq, tc_q, nhan_q, cs)
    return ra, theo_q


def ghi_csv(t, tap, dq, tc_q, nhan_q, cs):
    cot = [(khoa, f"L1_k{K_PHU}") for khoa in ("nguong_10", "nguong_50")]
    with open(os.path.join(THU_MUC, f"theo_truy_van_k50_{t}_{tap}.csv"), "w", encoding="utf8", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["doi", "tap_chi", "nhan"] + [f"{ma}_{khoa[-2:]}_{c}" for khoa, ma in cot
                                                 for c in ("nDCG@10", "R@100", "P@10")])
        for i, (d, j, n) in enumerate(zip(dq, tc_q, nhan_q)):
            w.writerow([d, j, n] + [f"{cs[khoa][ma][c][i]:.6g}" for khoa, ma in cot
                                    for c in ("nDCG@10", "R@100", "P@10")])


def ve_hinh(ra, cu, tap):
    """Như hình ngày 12 nhưng thêm điểm k = 50 (rỗng, nét đứt nối tới k = 100)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MAU = {"nguong_10": "#2a6fb0", "nguong_50": "#d9822b", "T1": "#6b6b6b", "T2": "#1a1a1a"}
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.2), constrained_layout=True)
    ten_tap = {"chinh": "Tập chính", "mo_rong": "Tập mở rộng"}
    for i, t in enumerate(("chinh", "mo_rong")):
        for j, c in enumerate(("nDCG@10", "R@100")):
            a = ax[i, j]
            for ng in ("nguong_10", "nguong_50"):
                y = [cu[t][ng][f"L1_k{k}"][c] for k in l1.CAC_K]
                a.plot(l1.CAC_K, y, marker="o", color=MAU[ng], lw=2, label=f"L1, bỏ từ df > {ng[-2:]}%")
                y50 = ra[t][ng][f"L1_k{K_PHU}"][c]
                a.plot([K_PHU, K_SO], [y50, y[0]], color=MAU[ng], lw=1.2, ls="--")
                a.plot([K_PHU], [y50], marker="o", mfc="white", mec=MAU[ng], mew=1.8, ls="none")
            for ma, ls in (("T1", "--"), ("T2", ":")):
                v = cu[t]["nguong_50"][ma][c]
                a.axhline(v, color=MAU[ma], ls=ls, lw=1.5, label=f"{ma} (df > 50%)")
            a.set_xticks((K_PHU,) + l1.CAC_K)
            a.set_xlabel("k (số chiều LSA); k = 50: khảo sát phụ, điểm rỗng")
            a.set_ylabel(c)
            a.set_title(f"{ten_tap[t]}: {c}", fontsize=11)
            a.grid(alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
    h, nhan = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, nhan, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
    ten_phan = {"phat_trien": "phát triển", "kiem_thu": "kiểm thử"}[tap]
    fig.suptitle(f"L1 theo k kèm khảo sát phụ k = 50, tiêu đề kèm tóm tắt, truy vấn {ten_phan}", fontsize=12)
    dau_phay(fig)
    fig.savefig(os.path.join(THU_MUC, f"l1_theo_k_co_k50_{tap}.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tap", choices=("phat_trien",), default="phat_trien",
                    help="chỉ truy vấn phát triển: script này chọn tham số trên tập được truyền vào; tập kiểm thử chỉ chấm bằng results/kiem_thu/_cham_khoa.py (cấu hình khoá)")
    ap.add_argument("--chi_ve", action="store_true", help="chỉ vẽ lại hình từ khao_sat_k50.json đã có")
    a = ap.parse_args()
    if a.tap != "phat_trien" and not d11.co_tag_khoa():
        raise SystemExit("Từ chối: chưa có tag khoa-cau-hinh; chỉ chạy phần phát triển (đề cương mục 3.5).")
    duong_cu = os.path.join(THU_MUC, f"l1_{a.tap}.json")
    cu = None
    if os.path.exists(duong_cu):
        with open(duong_cu, encoding="utf8") as g:
            cu = json.load(g)["ket_qua_that"]
    ten_json = "khao_sat_k50.json" if a.tap == "phat_trien" else f"khao_sat_k50_{a.tap}.json"
    if a.chi_ve:
        with open(os.path.join(THU_MUC, ten_json), encoding="utf8") as g:
            ve_hinh(json.load(g)["ket_qua"], cu, a.tap)
        return
    t0 = time.time()
    docs = dt.doc_ban_ghi(dt.DOCS)
    bang = ev.doc_bang_gop_tap_chi()
    ra = {"tap": a.tap, "loai": "khảo sát phụ, không dùng để chọn k chính", "may": d11.thong_tin_may(),
          "k_phu": K_PHU, "k_so_sanh": K_SO,
          "svd": {"thuat_toan": "S2", "seed": l1.SEED_SVD, "tol": sv.TOL_S2_MAC_DINH, "k_max": l1.K_MAX,
                  "kiem_tra_moi": l1.KIEM_TRA_MOI, "cach": "tính k_max = 800 như ngày 12 rồi cắt 50, 100"},
          "thong_ke": {"so_lan": ev.SO_LAN, "seed": ev.SEED, "seed_pha_hoa": ev.SEED_HOA_DIEM,
                       "holm": "chưa hiệu chỉnh"},
          "bang_gop_tap_chi": {"sha16": d11.sha16("configs/gop_tap_chi.csv"), "so_cap": len(bang)}}
    ra["ket_qua"], theo_q = chay(docs, a.tap, bang, cu)
    for t, v in theo_q.items():
        ghi_csv(t, a.tap, *v)
    if cu is not None:
        ve_hinh(ra["ket_qua"], cu, a.tap)
    ra["thoi_gian_tong_s"] = round(time.time() - t0, 1)
    with open(os.path.join(THU_MUC, ten_json), "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print("xong", ra["thoi_gian_tong_s"], "s")


if __name__ == "__main__":
    main()
