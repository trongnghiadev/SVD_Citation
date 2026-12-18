"""Các phép đo bổ sung cho L1 sau rà soát (checklist ngày 12; ngưỡng 10%, truy vấn phát triển).

1. ``theo_tap_chi``: tách chênh L1 (*k* = 100) − T2 theo tạp chí từ ``theo_truy_van_*_phat_trien.csv``
   (không chấm lại): đóng góp của từng tạp chí vào tổng chênh R@100 và nDCG@10, và chênh khi bỏ các tạp
   chí có tóm tắt tiếng Đức hoặc khuôn mẫu đã biết (danh sách ``TAP_CHI_NGHI``).
2. ``thanh_phan_1``: SVD hạng 101 (S2, seed 0; *k* bộ ba đầu trùng SVD hạng 800 đã dùng) trên kho mỗi tập.
   (a) Tài liệu nghiêng về trục 1: cosine giữa :math:`\\Sigma_{101}v_j` và trục 1 lớn hơn 0,5, đếm theo
   tạp chí ở mỗi đầu (dấu). (b) Chấm lại L1 với thành phần 2..100 (bỏ thành phần 1, 99 chiều) và 2..101
   (100 chiều), so với L1 *k* = 100 đầy đủ: trung bình, CI theo cụm tạp chí, p hoán vị (chưa Holm), và tách
   theo nhóm truy vấn (tạp chí nghi / còn lại).
3. ``cat_k``: so khoảng cách giá trị kỳ dị **tuyệt đối** :math:`\\sigma_k-\\sigma_{k+1}` với chặn phần dư
   tuyệt đối :math:`r=\\max_i\\beta_j|e_j^Tx_i|` (từ ``l1_phat_trien.json``: phần dư tương đối × θ₁) trên mỗi
   ma trận; cận :math:`\\sin\\Theta\\lesssim r/\\text{gap}` (Wedin/Davis–Kahan, bậc nhất).
4. ``--s4``: đối chiếu S2 với S4 (ARPACK) ở *k* = 800 trên tập chính, ngưỡng 10%: lệch tương đối của σ.

Chỉ dùng kho và truy vấn phát triển; nhãn sau gộp. Ghi ``results/l1/bo_sung.json`` (và ``bo_sung_s4.json``
với ``--s4``). Chạy: ``docker compose run --rm lab python results/l1/_bo_sung.py [--s4]``.
"""
import argparse
import csv
import importlib.util
import json
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402
from src.retrieval import LSA, top_k  # noqa: E402
from src.weighting import TfIdf  # noqa: E402

_spec = importlib.util.spec_from_file_location("d11", "results/danh_gia/_danh_gia_t1_t2.py")
d11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d11)

THU_MUC = "results/l1"
# Tạp chí đã biết có tóm tắt tiếng Đức hoặc khuôn mẫu riêng (chương 12, mục 4); so khớp đúng tên (sau gộp).
TAP_CHI_NGHI = frozenset({"Angewandte Chemie", "Angewandte Chemie International Edition", "Cancer Research",
                          "DMW - Deutsche Medizinische Wochenschrift", "The American Historical Review"})


def r4(x):
    return round(float(x), 4)


def nghi(ten):
    return ten in TAP_CHI_NGHI


def theo_tap_chi():
    ra = {}
    for t in ("chinh", "mo_rong"):
        with open(f"{THU_MUC}/theo_truy_van_{t}_phat_trien.csv", encoding="utf8") as g:
            hang = list(csv.DictReader(g))
        ra[t] = {}
        for cs in ("R@100", "nDCG@10"):
            d = np.array([float(h[f"L1_k100_10_{cs}"]) - float(h[f"T2_10_{cs}"]) for h in hang])
            nhan = [h["nhan"] for h in hang]
            tong = d.sum()
            theo = defaultdict(list)
            for x, n in zip(d, nhan):
                theo[n].append(x)
            bang = sorted(({"tap_chi": n, "so_truy_van": len(v), "chenh_tb": r4(np.mean(v)),
                            "ti_le_dong_gop": r4(np.sum(v) / tong) if tong else None, "nghi": bool(nghi(n))}
                           for n, v in theo.items()), key=lambda z: -abs(z["chenh_tb"] * z["so_truy_van"]))
            m = np.array([nghi(n) for n in nhan])
            ci = ev.bootstrap_cum(d[~m], [n for n, z in zip(nhan, m) if not z])
            ra[t][cs] = {"chenh_tb": r4(d.mean()), "so_tap_chi": len(theo),
                         "so_tap_chi_chenh_duong": int(sum(np.mean(v) > 0 for v in theo.values())),
                         "so_tap_chi_chenh_am": int(sum(np.mean(v) < 0 for v in theo.values())),
                         "tap_chi_nghi_co_truy_van": sorted({n for n in nhan if nghi(n)}),
                         "so_truy_van_nghi": int(m.sum()),
                         "ti_le_dong_gop_cua_tap_chi_nghi": r4(d[m].sum() / tong) if tong else None,
                         "chenh_bo_tap_chi_nghi": {"chenh": r4(d[~m].mean()),
                                                   "ci_cum": [r4(ci["duoi"]), r4(ci["tren"])]},
                         "top10_dong_gop": bang[:10]}
            # 10 tạp chí đóng góp lớn nhất chiếm bao nhiêu tổng chênh.
            ra[t][cs]["ti_le_cua_top10"] = r4(sum(b["chenh_tb"] * b["so_truy_van"] for b in bang[:10]) / tong)
            print(t, cs, json.dumps({x: ra[t][cs][x] for x in ("chenh_tb", "so_tap_chi_chenh_duong",
                                                               "so_tap_chi_chenh_am", "ti_le_dong_gop_cua_tap_chi_nghi",
                                                               "chenh_bo_tap_chi_nghi", "ti_le_cua_top10")},
                                    ensure_ascii=False), flush=True)
    return ra


def doc_kho():
    docs = dt.doc_ban_ghi(dt.DOCS)
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, {b["doi"]: b["so_tu"] for b in bg})
    hai = dt.tao_hai_tap(co)
    bang = ev.doc_bang_gop_tap_chi()
    for t in ("chinh", "mo_rong"):
        duong = f"configs/truy_van_{t}_v2.csv"
        if d11.sha16(duong) != d11.SHA_KHOA[t]:
            raise SystemExit(f"{duong}: SHA-256 khác bản đã khoá")
        q = dt.doc_truy_van_csv(duong)
        bai = {b.doi: b for b in hai[t]["bai"]}
        kho = sorted(set(bai) - q["phat_trien"] - q["kiem_thu"])
        dq = sorted(q["phat_trien"])
        p = pp.TienXuLy("tieu_de_tom_tat").hoc([bai[d].tieu_de for d in kho], [tt[d] for d in kho])
        tc_kho = [bai[d].tap_chi for d, g in zip(kho, p.giu) if g]
        yield t, p, tc_kho, [bai[d].tieu_de for d in dq], [bai[d].tap_chi for d in dq], bang


def cham(lsa, Aq, lq, kh):
    return ev.chi_so(top_k(lsa.diem(Aq), 100, kh), lq, lsa.truy_van_rong(Aq))


def thanh_phan_1():
    ra = {}
    for t, p, tc_kho, td_q, tc_q, bang in doc_kho():
        m = TfIdf().hoc(p.tu_kho, p.tu_vung)
        t0 = time.perf_counter()
        lsa = LSA.hoc(m.A, 101, thuat_toan="S2", seed=0)
        t_svd = time.perf_counter() - t0
        # (a) tài liệu nghiêng về trục 1
        D = lsa.V * lsa.s
        c1 = D[:, 0] / np.linalg.norm(D, axis=1)
        ten_tv = np.array(m.tu_vung)
        u1 = lsa.U[:, 0]
        dau = {}
        for ten, mask in (("duong", c1 > 0.5), ("am", c1 < -0.5)):
            dem = Counter(np.array(tc_kho)[mask])
            o = np.argsort(u1)
            tu = ten_tv[o[::-1][:15]] if ten == "duong" else ten_tv[o[:15]]
            o_tl = np.argsort(c1)[::-1][:30] if ten == "duong" else np.argsort(c1)[:30]
            dau[ten] = {"so_tai_lieu_cos_tren_0_5": int(mask.sum()), "theo_tap_chi": dem.most_common(15),
                        "tu_dau": tu.tolist(),
                        "cos_truc_1_cuc_tri": r4(c1[o_tl[0]]),
                        "30_tai_lieu_xa_nhat_theo_tap_chi": Counter(np.array(tc_kho)[o_tl].tolist()).most_common(10),
                        "cos_truc_1_cua_tai_lieu_thu_30": r4(c1[o_tl[-1]])}
        # (b) bỏ thành phần 1
        nhan_kho = ev.nhan_danh_gia(tc_kho, bang)
        nhan_q = ev.nhan_danh_gia(tc_q, bang)
        lq = ev.ma_tran_lien_quan(nhan_q, nhan_kho)
        kh = ev.khoa_hoa_ngau_nhien(m.n)
        Aq = m.bien_doi_truy_van(p.bien_doi_truy_van(td_q))
        day_du = cham(lsa.cat(100), Aq, lq, kh)
        bo_2_100 = cham(LSA(lsa.U[:, 1:100], lsa.s[1:100], lsa.V[:, 1:100]), Aq, lq, kh)
        bo_2_101 = cham(LSA(lsa.U[:, 1:101], lsa.s[1:101], lsa.V[:, 1:101]), Aq, lq, kh)
        mq = np.array([nghi(x) for x in nhan_q])
        # truy vấn có thành phần 1 đáng kể: |cos(Uᵀq, e_1)| > 0,5
        Z = lsa._UTq(Aq)[:, :100]
        cq = np.abs(Z[:, 0]) / np.maximum(np.linalg.norm(Z, axis=1), 1e-300)
        mq1 = cq > 0.5
        r = {"thoi_gian_svd_k101_s": round(t_svd, 1), "so_buoc": lsa.thong_tin["so_buoc"],
             "sigma_1_2": [r4(lsa.s[0]), r4(lsa.s[1])], "tai_lieu_nghieng_truc_1": dau,
             "so_truy_van": len(nhan_q), "so_truy_van_tap_chi_nghi": int(mq.sum()),
             "so_truy_van_cos_truc_1_tren_0_5": int(mq1.sum()),
             "tap_chi_truy_van_cos_truc_1_tren_0_5": Counter(np.array(nhan_q)[mq1]).most_common(10),
             "L1_k100": {c: r4(np.mean(day_du[c])) for c in ev.TEN_CHI_SO}}
        for ten, x in (("bo_tp1_2_100", bo_2_100), ("bo_tp1_2_101", bo_2_101)):
            ss = ev.so_sanh(x, day_du, nhan_q)
            r[ten] = {**{c: r4(np.mean(x[c])) for c in ev.TEN_CHI_SO},
                      "tru_L1_k100": {c: {"chenh": r4(ss[c]["chenh"]),
                                          "ci_cum": [r4(ss[c]["ci_cum"]["duoi"]), r4(ss[c]["ci_cum"]["tren"])],
                                          "p_hoan_vi_cum": r4(ss[c]["hoan_vi"]["p"])} for c in ("nDCG@10", "R@100")},
                      "chenh_theo_nhom": {nh: {c: r4(np.mean(x[c][mk] - day_du[c][mk])) if mk.any() else None
                                               for c in ("nDCG@10", "R@100")}
                                          for nh, mk in (("tap_chi_nghi", mq), ("con_lai", ~mq),
                                                         ("cos_truc_1_tren_0_5", mq1), ("cos_truc_1_duoi_0_5", ~mq1))}}
        ra[t] = r
        print(t, json.dumps({x: r[x] for x in ("sigma_1_2", "L1_k100", "bo_tp1_2_100", "bo_tp1_2_101",
                                                "so_truy_van_cos_truc_1_tren_0_5")}, ensure_ascii=False), flush=True)
        for x in ("duong", "am"):
            print(t, x, json.dumps({y: v for y, v in dau[x].items() if y != "theo_tap_chi"}, ensure_ascii=False),
                  flush=True)
    return ra


def cat_k():
    with open(f"{THU_MUC}/l1_phat_trien.json", encoding="utf8") as g:
        d = json.load(g)
    mt = {"cu_tham_do": d["kiem_tra_ma"]["tham_do"]["svd"], "cu_chinh_thuc": d["kiem_tra_ma"]["chinh_thuc"]["svd"]}
    for t in ("chinh", "mo_rong"):
        for ng in ("nguong_10", "nguong_50"):
            mt[f"{t}_{ng}"] = d["ket_qua_that"][t][ng]["svd"]
    ra = {}
    for ten, s in mt.items():
        r_abs = s["phan_du_max_tuong_doi"] * float(s["sigma"]["1"])
        hang = {}
        for k, g_rel in s["khoang_cach_tuong_doi_sigma_k_k1"].items():
            gap = g_rel * float(s["sigma"][k])
            hang[k] = {"gap_tuyet_doi": float(f"{gap:.3e}"), "r_tren_gap": float(f"{r_abs / gap:.2e}")}
        ra[ten] = {"phan_du_tuyet_doi_max": float(f"{r_abs:.2e}"), "theo_k": hang,
                   "r_tren_gap_max": max(v["r_tren_gap"] for v in hang.values())}
    print("cat_k r/gap lớn nhất:", {x: v["r_tren_gap_max"] for x, v in ra.items()}, flush=True)
    return ra


def doi_chieu_s4():
    for t, p, *_ in doc_kho():
        if t != "chinh":
            continue
        m = TfIdf().hoc(p.tu_kho, p.tu_vung)
        t0 = time.perf_counter()
        a = LSA.hoc(m.A, 800, thuat_toan="S2", seed=0, so_buoc_toi_da=3200, kiem_tra_moi=50)
        t2 = time.perf_counter() - t0
        t0 = time.perf_counter()
        b = LSA.hoc(m.A, 800, thuat_toan="S4", seed=0)
        t4 = time.perf_counter() - t0
        lech = np.abs(a.s - b.s) / b.s
        # góc giữa hai không gian con V_k (k = 100, 300, 500, 800): sin góc lớn nhất
        goc = {}
        for k in (100, 300, 500, 800):
            sv_ = np.linalg.svd(a.V[:, :k].T @ b.V[:, :k], compute_uv=False)
            goc[str(k)] = float(f"{np.sqrt(max(0.0, 1 - sv_.min() ** 2)):.2e}")
        ra = {"ma_tran": "chinh, nguong 10%", "thoi_gian_S2_s": round(t2, 1), "thoi_gian_S4_s": round(t4, 1),
              "lech_sigma_tuong_doi_max": float(f"{lech.max():.2e}"),
              "lech_sigma_tuong_doi_theo_k": {str(k): float(f"{lech[:k].max():.2e}") for k in (100, 300, 500, 800)},
              "sin_goc_lon_nhat_V_k": goc}
        print(json.dumps(ra, ensure_ascii=False), flush=True)
        with open(f"{THU_MUC}/bo_sung_s4.json", "w", encoding="utf8", newline="\n") as g:
            json.dump(ra, g, ensure_ascii=False, indent=1)
            g.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--s4", action="store_true", help="chỉ chạy đối chiếu S2 với S4 ở k = 800")
    a = ap.parse_args()
    if a.s4:
        doi_chieu_s4()
        return
    ra = {"theo_tap_chi": theo_tap_chi(), "cat_k": cat_k(), "thanh_phan_1": thanh_phan_1()}
    with open(f"{THU_MUC}/bo_sung.json", "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1, default=int)
        g.write("\n")


if __name__ == "__main__":
    main()
