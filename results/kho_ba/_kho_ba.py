"""Lặp lại so sánh LSA trên tf×idf và tf×idf² ở kho thứ ba. Thiết kế: ``THIET_KE.md``.

    python results/kho_ba/_kho_ba.py khong-nhan            # MRR không nhãn của 18 ma trận → khong_nhan.json
    python results/kho_ba/_kho_ba.py kiem --tap chinh      # cùng mã trên truy vấn phát triển của tập cũ
    python results/kho_ba/_kho_ba.py khoa                  # khoa.json (SHA-256)
    python results/kho_ba/_kho_ba.py cham                  # chỉ chạy một lần → diem.npz (không commit)
    python results/kho_ba/_kho_ba.py gop                   # kho_ba.json, theo_truy_van.csv
"""
import argparse
import csv
import importlib.util
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.weighting import dem_tf  # noqa: E402

THU_MUC = "results/kho_ba"


def nap_mo_dun(duong):
    spec = importlib.util.spec_from_file_location(os.path.basename(duong)[1:-3], duong)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


xn = nap_mo_dun("results/xac_nhan/_xac_nhan.py")
ckn = nap_mo_dun("results/xac_nhan/_chon_khong_nhan.py")
tl = nap_mo_dun("results/xac_nhan/_tim_lai.py")
lk = nap_mo_dun(f"{THU_MUC}/_lap_kho.py")
K, ALPHA, CHI_SO = xn.K_COT, xn.ALPHA, xn.CHI_SO
MT = {"L1": ("1 + ln tf", 1, 1.0), "L3": ("1 + ln tf", 2, 1.0), "L5": ("1 + ln tf", 2, 0.5)}
LAI = {"H2": "L1", "H4": "L3", "H6": "L5"}
PP = ("T2", "L1", "H2", "L3", "H4", "L5", "H6")
LUOI = [(a, p, b) for a in ckn.DANG_TF for p in ckn.CAC_P for b in ckn.CAC_BETA]
HO = {"chinh": (("H2", "T2", "R@100"), ("H4", "H2", "R@100"), ("H4", "H2", "nDCG@10")), "bo_tro": (("H6", "H4", "R@100"), ("H6", "H4", "nDCG@10"))}
MO_TA = (("H2", "T2", "nDCG@10"), ("H4", "T2", "R@100"), ("H4", "T2", "nDCG@10"), ("L3", "L1", "R@100"), ("L3", "L1", "nDCG@10"), ("L1", "T2", "R@100"), ("L1", "T2", "nDCG@10"),
         ("L3", "T2", "R@100"), ("L3", "T2", "nDCG@10"), ("L5", "L3", "R@100"), ("L5", "L3", "nDCG@10"))
KHOA = ("THIET_KE.md", "_lap_kho.py", "_kho_ba.py", "truy_van.csv", "tap_chi.csv", "kho.json", "khong_nhan.json",
        "../xac_nhan/_chon_khong_nhan.py", "../xac_nhan/_tim_lai.py", "../xac_nhan/_xac_nhan.py")


def nap(t):
    """Kho và truy vấn phát triển của tập cũ, hoặc kho thứ ba (``t == "ba"``); cùng cấu trúc với ``_xac_nhan.nap``."""
    ck, docs = xn.nap_ma_khoa(), dt.doc_ban_ghi(dt.DOCS)
    if t != "ba":
        d = xn.nap(ck, docs, t, "phat_trien")
        return ck, docs, {**d, "k1b": (d["c"]["T2"]["k1"], d["c"]["T2"]["b"])}
    bai, nhan, dq, _ = lk.lap()
    tt = {b["doi"]: b["tom_tat"] for b in ck.kh.doc_tom_tat_sach(dt.TOM_TAT)}
    q = set(dq)
    v = {"bai": bai, "kho": [d for d in sorted(bai) if d not in q], "tt": tt}
    p = ck.kh.tien_xu_ly(v, "tieu_de_tom_tat", ck.kh.NGUONG_TT)
    kho = [d for d, g in zip(v["kho"], p.giu) if g]
    c = xn.doc_json("configs/khoa.json")["cau_hinh"]["mo_rong"]["T2"]
    return ck, docs, {"p": p, "kho": kho, "nhan_kho": [nhan[d] for d in kho], "dq": dq, "nhan_q": [nhan[d] for d in dq], "tieu_de": [bai[d].tieu_de for d in dq], "k1b": (c["k1"], c["b"])}


def cham_mot(ck, d, cac_ma_tran):
    """Chỉ số theo truy vấn của BM25, và của LSA, BM25 + LSA trên từng ma trận (dạng tf, p, β)."""
    p = d["p"]
    tu_q = p.bien_doi_truy_van(d["tieu_de"])
    kh, lq, m1, m2 = ck.chuan_bi(p.tu_kho, p.tu_vung, tu_q, d["nhan_kho"], d["nhan_q"], d["k1b"])
    S, r, Xq = m2.diem(m2.bien_doi_truy_van(tu_q)), truy_van_rong(m2, tu_q), dem_tf(tu_q, m1.chi_so, len(m1.tu_vung))
    Bn, ra = chuan_hoa_min_max(S), {"T2": ev.chi_so(top_k(S, 100, kh), lq, r)}
    for dang, mu, beta in cac_ma_tran:
        g = m1.idf ** mu
        lsa, Aq = LSA.hoc(ckn.trong_so(m1.X, g, dang, beta), K, thuat_toan="S4"), ckn.trong_so(Xq, g, dang, 1.0)
        L, rong = lsa.diem(Aq), lsa.truy_van_rong(Aq)
        ra["L", dang, mu, beta] = ev.chi_so(top_k(L, 100, kh), lq, rong)
        ra["H", dang, mu, beta] = ev.chi_so(top_k(ket_hop_tuyen_tinh(chuan_hoa_min_max(L), Bn, ALPHA, da_chuan_hoa=True), 100, kh), lq, rong & r)
        print("  xong", dang, mu, beta, flush=True)
    return ra, {"so_tai_lieu": int(m1.n), "so_tu": len(m1.tu_vung), "so_truy_van": len(tu_q)}


def khoa_pp(m):
    return m if m == "T2" else ("H", *MT[LAI[m]]) if m in LAI else ("L", *MT[m])


def khong_nhan():
    """Tiêu đề tìm lại tóm tắt của chính nó; không đọc nhãn, không đọc truy vấn."""
    f = f"{THU_MUC}/khong_nhan.json"
    if os.path.exists(f):
        raise SystemExit(f"{f} đã có")
    ck, docs, d = nap("ba")
    p = d["p"]
    m1 = ck.chuan_bi(p.tu_kho, p.tu_vung, [["a"]], d["nhan_kho"], d["nhan_kho"][:1], d["k1b"])[2]
    T = dem_tf([[w for w in pp.tien_xu_ly(docs[x][1], **p.tham_so) if w in m1.chi_so] for x in d["kho"]], m1.chi_so, len(m1.tu_vung)).tocsr()
    Y = (m1.X - T).tocsr()
    Y.eliminate_zeros()
    so_tu = [np.asarray(M.sum(axis=0)).ravel() for M in (T, Y)]
    q = np.sort(np.random.default_rng(tl.SEED).choice(np.flatnonzero((so_tu[0] >= tl.IT_NHAT[0]) & (so_tu[1] >= tl.IT_NHAT[1])), tl.SO_TRUY_VAN, replace=False))
    Tq, idf_y, dong = sp.csr_matrix(T[:, q]), tl.idf_tu(Y), []
    for dang, mu, beta in LUOI:
        ly = LSA.hoc(ckn.trong_so(Y, idf_y ** mu, dang, beta), K, thuat_toan="S4")
        h = tl.hang_dap_an(ly.diem(ckn.trong_so(Tq, idf_y ** mu, dang, 1.0)), q)
        dong.append({"tf": dang, "p": mu, "beta": beta, "MRR": round(float((1 / h).mean()), 4)})
        print(dong[-1], flush=True)
    xn.ghi_json(f, {"mo_ta": "Kho thứ ba, ghi trước khi chấm; không dùng nhãn", "k": K, "luoi": dong})


def kiem(t):
    """Cùng đường mã trên truy vấn phát triển của tập cũ: phải trùng lần xác nhận trước."""
    ck, _, d = nap(t)
    ra, _ = cham_mot(ck, d, list(MT.values()))
    z = np.load(f"results/xac_nhan/pt_{t}_chinh.npz")
    lech = {f"{m} {s}": float(abs(ra[khoa_pp(m)][s].mean() - z[f"{cu}|tap_chi|{s}"].mean())) for m, cu in (("T2", "T2"), ("H2", "H2"), ("L3", "LB"), ("H4", "HB")) for s in CHI_SO}
    so_khac = {m: int((abs(ra[khoa_pp(m)]["R@100"] - z[f"{cu}|tap_chi|R@100"]) > 1e-12).sum()) for m, cu in (("T2", "T2"), ("H2", "H2"), ("L3", "LB"), ("H4", "HB"))}
    moc = next(r for r in xn.doc_json(f"results/xac_nhan/chon_khong_nhan_{t}.json")["luoi"] if (r["tf"], r["p"], r["beta"]) == MT["L5"])
    lech |= {f"{m} {s}": abs(round(float(ra[khoa_pp(m)][s].mean()), 4) - moc[c][j]) for m, c in (("L5", "LSA"), ("H6", "H")) for j, s in enumerate(CHI_SO)}
    print(t, "lệch lớn nhất", max(lech.values()), "số truy vấn khác R@100", so_khac)
    if max(lech.values()) > 1.0001e-4:
        raise SystemExit(f"{t}: lệch {lech}")
    print(t, "đạt")


def khoa():
    if os.path.exists(f"{THU_MUC}/diem.npz") or os.path.exists(f"{THU_MUC}/kho_ba.json"):
        raise SystemExit("đã chấm rồi, không khoá lại")
    xn.ghi_json(f"{THU_MUC}/khoa.json", {"mo_ta": "Ghi trước khi chấm kho thứ ba", "sha256": {f: dt.sha256(f"{THU_MUC}/{f}") for f in KHOA}})


def cham():
    f = f"{THU_MUC}/diem.npz"
    if os.path.exists(f) or os.path.exists(f"{THU_MUC}/kho_ba.json"):
        raise SystemExit("kho thứ ba chỉ chấm một lần")
    for x, h in xn.doc_json(f"{THU_MUC}/khoa.json")["sha256"].items():
        if dt.sha256(f"{THU_MUC}/{x}") != h:
            raise SystemExit(f"{x} khác bản đã khoá")
    ck, _, d = nap("ba")
    ra, co = cham_mot(ck, d, LUOI)
    np.savez_compressed(f, doi=np.array(d["dq"]), nhan=np.array(d["nhan_q"]), co=np.array([co["so_tai_lieu"], co["so_tu"], co["so_truy_van"]]),
                        **{f"{k if isinstance(k, str) else '|'.join(map(str, k))}|{s}": v[s] for k, v in ra.items() for s in CHI_SO})


def gop():
    z = np.load(f"{THU_MUC}/diem.npz")
    cum = z["nhan"].tolist()

    def lay(m, s):
        k = khoa_pp(m) if isinstance(m, str) else m
        return z[f"{k if isinstance(k, str) else '|'.join(map(str, k))}|{s}"]

    def so_sanh(a, b, s):
        x, y = lay(a, s), lay(b, s)
        h, q = ev.hoan_vi_cum(x, y, cum), ev.bootstrap_cum(x - y, cum)
        g = np.bincount(np.unique(cum, return_inverse=True)[1], x - y)
        return {"cap": f"{a} − {b}", "chi_so": s, "chenh": h["chenh"], "ci": [q["duoi"], q["tren"]], "p": h["p"], "tap_chi_tang_giam": [int((g > 1e-12).sum()), int((g < -1e-12).sum())]}

    ho = {}
    for ten, cap in HO.items():
        ho[ten] = [so_sanh(*c) for c in cap]
        for r, p in zip(ho[ten], ev.holm([r["p"] for r in ho[ten]])):
            r["p_holm"] = float(p)
            r["ket_luan"] = ("đạt" if r["chenh"] > 0 else "ngược giả thuyết") if p <= 0.05 else "chưa đủ bằng chứng"
    mrr = [r["MRR"] for r in xn.doc_json(f"{THU_MUC}/khong_nhan.json")["luoi"]]
    tb = {(c, s): [round(float(lay((c, *m), s).mean()), 4) for m in LUOI] for c in "LH" for s in CHI_SO}
    i = int(np.argmax(mrr))
    kn = {"luoi": [{"tf": m[0], "p": m[1], "beta": m[2], "MRR": mrr[j], "LSA": [tb["L", s][j] for s in CHI_SO], "H": [tb["H", s][j] for s in CHI_SO]} for j, m in enumerate(LUOI)],
          "spearman": {f"{ten} {s}": round(float(spearmanr(mrr, tb[c, s])[0]), 2) for c, ten in (("L", "LSA"), ("H", "H")) for s in CHI_SO},
          "duoc_chon": dict(zip(("tf", "p", "beta"), LUOI[i])), "hang_cua_ma_tran_duoc_chon": {f"{ten} {s}": 1 + sum(x > tb[c, s][i] for x in tb[c, s]) for c, ten in (("L", "LSA"), ("H", "H")) for s in CHI_SO}}
    co = z["co"].tolist()
    xn.ghi_json(f"{THU_MUC}/kho_ba.json", {"mo_ta": "Kho thứ ba, chấm một lần; thiết kế ở THIET_KE.md", "kho": {"so_tai_lieu": co[0], "so_tu": co[1], "so_truy_van": co[2], "so_tap_chi": len(set(cum))},
                                          "trung_binh": {m: {s: round(float(lay(m, s).mean()), 4) for s in CHI_SO} for m in PP}, **ho, "mo_ta_cap": [so_sanh(*c) for c in MO_TA], "khong_nhan": kn})
    with open(f"{THU_MUC}/theo_truy_van.csv", "w", encoding="utf8", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["doi", "nhan", *(f"{m}|{s}" for m in PP for s in CHI_SO)])
        w.writerows([z["doi"][i], cum[i], *(f"{lay(m, s)[i]:.6g}" for m in PP for s in CHI_SO)] for i in range(len(cum)))
    for r in (*ho["chinh"], *ho["bo_tro"]):
        print(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("viec", choices=("khong-nhan", "kiem", "khoa", "cham", "gop"))
    ap.add_argument("--tap", choices=xn.TAP)
    a = ap.parse_args()
    if a.viec == "kiem" and a.tap is None:
        ap.error("cần --tap")
    {"khong-nhan": khong_nhan, "kiem": lambda: kiem(a.tap), "khoa": khoa, "cham": cham, "gop": gop}[a.viec]()
