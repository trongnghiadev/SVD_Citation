"""Kho thứ tư: α = 0,7 có hơn α = 0,5 cho BM25 + L3 không? Thiết kế: ``THIET_KE.md``.

    python results/kho_tu/_kho_tu.py lap [--kiem]    # truy_van.csv, kho.json
    python results/kho_tu/_kho_tu.py khoa            # khoa.json (SHA-256)
    python results/kho_tu/_kho_tu.py cham            # chỉ chạy một lần → diem.npz (không commit)
    python results/kho_tu/_kho_tu.py gop             # kho_tu.json, theo_truy_van.csv
    python results/kho_tu/_kho_tu.py kiem --tap chinh    # cùng mã trên truy vấn phát triển của tập cũ

Cùng cách lập và cách chấm với ``results/kho_ba``; chỉ khác tạp chí (5 đến 9 bài) và số truy vấn mỗi tạp chí (1).
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.weighting import dem_tf, trong_so_tf_idf  # noqa: E402

THU_MUC = "results/kho_tu"
SEED, IT_NHAT_BAI, NHIEU_NHAT_BAI, SO_TRUY_VAN = 20270104, 5, 9, 1


def nap_mo_dun(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


kb = nap_mo_dun("kho_ba", "results/kho_ba/_kho_ba.py")
xn, CHI_SO = kb.xn, kb.CHI_SO
# tên: (số mũ p của idf, α); α = 1 là LSA dùng riêng, α = 0 là BM25
PP = {"T2": (1, 0.0), "L1": (1, 1.0), "L3": (2, 1.0), "H2": (1, 0.5), "H4": (2, 0.5), "H7": (2, 0.7)}
HO = {"chinh": (("H7", "H4", "R@100"), ("H7", "H4", "nDCG@10")), "lap_lai": (("H4", "H2", "R@100"), ("H4", "H2", "nDCG@10"))}
MO_TA = (("H2", "T2", "R@100"), ("H2", "T2", "nDCG@10"), ("H7", "T2", "R@100"), ("H7", "T2", "nDCG@10"), ("L3", "T2", "R@100"), ("L3", "T2", "nDCG@10"), ("H7", "L3", "R@100"), ("H7", "L3", "nDCG@10"))
KHOA = ("THIET_KE.md", "_kho_tu.py", "truy_van.csv", "kho.json", "../kho_ba/_kho_ba.py", "../kho_ba/_lap_kho.py")


def lap():
    """Như ``_lap_kho.lap`` của kho thứ ba, với hằng số của kho thứ tư, rồi bỏ các tạp chí có trên 9 bài."""
    lk = nap_mo_dun("lap_kho_tu", "results/kho_ba/_lap_kho.py")
    ba = set(lk.lap()[1].values())
    lk.SEED, lk.IT_NHAT_BAI, lk.SO_TRUY_VAN = SEED, IT_NHAT_BAI, SO_TRUY_VAN
    bai, nhan, dq, _ = lk.lap()
    dem = Counter(nhan.values())
    giu = {k for k, n in dem.items() if n <= NHIEU_NHAT_BAI}
    if giu & ba:
        raise SystemExit("kho thứ tư có tạp chí của kho thứ ba")
    return {d: b for d, b in bai.items() if nhan[d] in giu}, {d: k for d, k in nhan.items() if k in giu}, [d for d in dq if nhan[d] in giu]


def ghi_lap(kiem):
    bai, nhan, dq = lap()
    dem = Counter(nhan.values())
    so = {"so_bai": len(bai), "so_tap_chi": len(dem), "so_truy_van": len(dq), "so_bai_kho": len(bai) - len(dq), "bai_moi_tap_chi": [min(dem.values()), max(dem.values())],
          "sha256_danh_sach_bai": hashlib.sha256("\n".join(f"{d}\t{nhan[d]}" for d in sorted(bai)).encode()).hexdigest()}
    print(so)
    ra = {"truy_van.csv": kb.lk.chuoi_csv(["doi", "nam", "nhan"], [(d, bai[d].nam[:4], nhan[d]) for d in dq]), "kho.json": json.dumps(so, ensure_ascii=False, indent=1) + "\n"}
    for f, s in ra.items():
        if kiem:
            with open(f"{THU_MUC}/{f}", encoding="utf8", newline="") as g:
                if g.read().replace("\r\n", "\n") != s:
                    raise SystemExit(f"{f} khác bản lập lại")
        else:
            with open(f"{THU_MUC}/{f}", "w", encoding="utf8", newline="") as g:
                g.write(s)
    print("khớp" if kiem else "đã ghi")


def nap(t):
    if t != "tu":
        return kb.nap(t)
    ck, docs = xn.nap_ma_khoa(), dt.doc_ban_ghi(dt.DOCS)
    bai, nhan, dq = lap()
    tt, q = {b["doi"]: b["tom_tat"] for b in ck.kh.doc_tom_tat_sach(dt.TOM_TAT)}, set(dq)
    v = {"bai": bai, "kho": [d for d in sorted(bai) if d not in q], "tt": tt}
    p = ck.kh.tien_xu_ly(v, "tieu_de_tom_tat", ck.kh.NGUONG_TT)
    kho = [d for d, g in zip(v["kho"], p.giu) if g]
    c = xn.doc_json("configs/khoa.json")["cau_hinh"]["mo_rong"]["T2"]
    return ck, docs, {"p": p, "kho": kho, "nhan_kho": [nhan[d] for d in kho], "dq": dq, "nhan_q": [nhan[d] for d in dq], "tieu_de": [bai[d].tieu_de for d in dq], "k1b": (c["k1"], c["b"])}


def cham_mot(ck, d):
    p = d["p"]
    tu_q = p.bien_doi_truy_van(d["tieu_de"])
    kh, lq, m1, m2 = ck.chuan_bi(p.tu_kho, p.tu_vung, tu_q, d["nhan_kho"], d["nhan_q"], d["k1b"])
    S, r, Xq, ra = m2.diem(m2.bien_doi_truy_van(tu_q)), truy_van_rong(m2, tu_q), dem_tf(tu_q, m1.chi_so, len(m1.tu_vung)), {}
    B, L = chuan_hoa_min_max(S), {}
    for mu in (1, 2):
        lsa, Aq = LSA.hoc(trong_so_tf_idf(m1.X, m1.idf ** mu), kb.K), trong_so_tf_idf(Xq, m1.idf ** mu)
        if not lsa.thong_tin["hoi_tu"]:
            raise SystemExit("S2 chưa hội tụ")
        L[mu] = lsa.diem(Aq), lsa.truy_van_rong(Aq)
    for m, (mu, a) in PP.items():
        D, rong = (S, r) if a == 0 else L[mu] if a == 1 else (ket_hop_tuyen_tinh(chuan_hoa_min_max(L[mu][0]), B, a, da_chuan_hoa=True), L[mu][1] & r)
        ra[m] = ev.chi_so(top_k(D, 100, kh), lq, rong)
    return ra, [int(m1.n), len(m1.tu_vung), len(tu_q)]


def kiem(t):
    ck, _, d = nap(t)
    ra, _ = cham_mot(ck, d)
    moc = xn.doc_json(f"results/xac_nhan/truy_van_ngan_{t}.json")
    al = next(r for r in moc["theo_alpha"] if r["alpha"] == 0.7)
    tb = {**moc["theo_so_tu"]["đủ"]["trung_binh"], "H7": al}
    lech = {f"{m} {s}": abs(round(float(ra[m][s].mean()), 4) - tb[m][s]) for m in PP for s in CHI_SO}
    print(t, "lệch lớn nhất", max(lech.values()))
    if max(lech.values()) > 1.0001e-4:
        raise SystemExit(f"lệch {lech}")


def khoa():
    if os.path.exists(f"{THU_MUC}/diem.npz") or os.path.exists(f"{THU_MUC}/kho_tu.json"):
        raise SystemExit("đã chấm rồi, không khoá lại")
    xn.ghi_json(f"{THU_MUC}/khoa.json", {"mo_ta": "Ghi trước khi chấm kho thứ tư", "sha256": {f: dt.sha256(f"{THU_MUC}/{f}") for f in KHOA}})


def cham():
    if os.path.exists(f"{THU_MUC}/diem.npz") or os.path.exists(f"{THU_MUC}/kho_tu.json"):
        raise SystemExit("kho thứ tư chỉ chấm một lần")
    for x, h in xn.doc_json(f"{THU_MUC}/khoa.json")["sha256"].items():
        if dt.sha256(f"{THU_MUC}/{x}") != h:
            raise SystemExit(f"{x} khác bản đã khoá")
    ck, _, d = nap("tu")
    ra, co = cham_mot(ck, d)
    np.savez_compressed(f"{THU_MUC}/diem.npz", doi=np.array(d["dq"]), nhan=np.array(d["nhan_q"]), co=np.array(co), **{f"{m}|{s}": v[s] for m, v in ra.items() for s in CHI_SO})


def gop():
    z = np.load(f"{THU_MUC}/diem.npz")
    cum, co = z["nhan"].tolist(), z["co"].tolist()

    def so_sanh(a, b, s):
        x, y = z[f"{a}|{s}"], z[f"{b}|{s}"]
        h, q = ev.hoan_vi_cum(x, y, cum), ev.bootstrap_cum(x - y, cum)
        return {"cap": f"{a} − {b}", "chi_so": s, "chenh": h["chenh"], "ci": [q["duoi"], q["tren"]], "p": h["p"], "truy_van_tang_giam": [int((x - y > 1e-12).sum()), int((x - y < -1e-12).sum())]}

    ho = {}
    for ten, cap in HO.items():
        ho[ten] = [so_sanh(*c) for c in cap]
        for r, p in zip(ho[ten], ev.holm([r["p"] for r in ho[ten]])):
            r["p_holm"] = float(p)
            r["ket_luan"] = ("đạt" if r["chenh"] > 0 else "ngược giả thuyết") if p <= 0.05 else "chưa đủ bằng chứng"
    xn.ghi_json(f"{THU_MUC}/kho_tu.json", {"mo_ta": "Kho thứ tư, chấm một lần; thiết kế ở THIET_KE.md", "kho": {"so_tai_lieu": co[0], "so_tu": co[1], "so_truy_van": co[2], "so_tap_chi": len(set(cum))},
                                          "trung_binh": {m: {s: round(float(z[f"{m}|{s}"].mean()), 4) for s in CHI_SO} for m in PP}, **ho, "mo_ta_cap": [so_sanh(*c) for c in MO_TA]})
    with open(f"{THU_MUC}/theo_truy_van.csv", "w", encoding="utf8", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["doi", "nhan", *(f"{m}|{s}" for m in PP for s in CHI_SO)])
        w.writerows([z["doi"][i], cum[i], *(f"{z[f'{m}|{s}'][i]:.6g}" for m in PP for s in CHI_SO)] for i in range(len(cum)))
    for r in (*ho["chinh"], *ho["lap_lai"]):
        print(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("viec", choices=("lap", "kiem", "khoa", "cham", "gop"))
    ap.add_argument("--tap", choices=xn.TAP)
    ap.add_argument("--kiem", action="store_true")
    a = ap.parse_args()
    if a.viec == "kiem" and a.tap is None:
        ap.error("cần --tap")
    {"lap": lambda: ghi_lap(a.kiem), "kiem": lambda: kiem(a.tap), "khoa": khoa, "cham": cham, "gop": gop}[a.viec]()
