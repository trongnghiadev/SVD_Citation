"""Tách bốn yếu tố của CA1 so với L1 (khảo sát A) và L1 với k > 800 (khảo sát B). Thiết kế: ``THIET_KE.md``.

Chỉ truy vấn **phát triển**, tiêu đề kèm tóm tắt, ngưỡng df 50%, nhãn sau gộp, như ``results/ca/_ca.py``.

    python results/ca_tach/_tach_ca.py a --tap chinh --phan 0/2     # một phần của 16 biến thể
    python results/ca_tach/_tach_ca.py b --tap mo_rong
    python results/ca_tach/_tach_ca.py gop                          # tach_ca.json và CSV theo truy vấn

Các phần ``a``, ``b`` ghi chỉ số theo truy vấn vào ``tam_*.npz`` (không commit); ``gop`` đọc chúng, đối chiếu hai góc
L1, CA1 với ``results/ca/ca_phat_trien.json`` và dừng nếu lệch quá 0,0001.
"""
import argparse
import csv
import glob
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import svd as sv  # noqa: E402
from src.retrieval import top_k, truy_van_rong  # noqa: E402
from src.tach_ca import CAC_MA, YEU_TO, BienThe, KhongGian, cap_theo_yeu_to  # noqa: E402
from src.weighting import BM25, TfIdf, dem_tf  # noqa: E402

THU_MUC = "results/ca_tach"
CAC_K = (100, 200, 300, 500, 800)
CAC_K_LON = (800, 1000, 1500, 2000, 3000, 4000)
TAP = ("chinh", "mo_rong")
CHI_SO = ("nDCG@10", "R@100", "P@10")
CU = "results/ca/ca_phat_trien.json"
DUNG_SAI_DOI_CHIEU = 1.0001e-4


def nap_kho(t):
    spec = importlib.util.spec_from_file_location("kh13", "results/ket_hop/_ket_hop.py")
    kh13 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kh13)
    bang = ev.doc_bang_gop_tap_chi()
    v = dict(kh13.doc_v2(dt.doc_ban_ghi(dt.DOCS), "phat_trien"))[t]
    p = kh13.tien_xu_ly(v, "tieu_de_tom_tat", kh13.NGUONG_TT)
    tu_q = p.bien_doi_truy_van([v["bai"][d].tieu_de for d in v["dq"]])
    nhan_q = ev.nhan_danh_gia(v["tc_q"], bang)
    m = TfIdf().hoc(p.tu_kho, p.tu_vung)
    return {"m": m, "tu_q": tu_q, "X": m.X.T.tocsr(), "Xq": dem_tf(tu_q, m.chi_so, len(m.tu_vung)).T.tocsr(),
            "lq": ev.ma_tran_lien_quan(nhan_q, kh13.kho_sau_7(p, v, bang)), "nhan_q": nhan_q, "dq": v["dq"],
            "kh": ev.khoa_hoa_ngau_nhien(len(p.tu_kho))}


def cham(d, S, rong):
    cs = ev.chi_so(top_k(S, 100, d["kh"]), d["lq"], rong)
    return np.stack([np.asarray(cs[c], dtype=np.float64) for c in CHI_SO])


def ghi(ten, d, kq, tt):
    np.savez_compressed(os.path.join(THU_MUC, f"tam_{ten}.npz"), doi=np.array(d["dq"]), nhan=np.array(d["nhan_q"]),
                        tt=json.dumps(tt), **kq)


def svd_gram(op, k):
    """S5: trị riêng của Gram đặc phía tài liệu; chính xác như S4 khi σ_1/σ_k nhỏ, nhanh hơn ở k = 800 (tập chính)."""
    r = sv.s5_tri_rieng_gram(op, k)
    return r.U, r.s, r.Vt


def chay_a(t, i, n):
    d = nap_kho(t)
    for ma in CAC_MA[i::n]:
        t0 = time.perf_counter()
        kg = KhongGian(d["X"], BienThe.tu_ma(ma), max(CAC_K), svd_gram if t == "chinh" else None)
        kq = {f"{ma}_k{k}": cham(d, *kg.diem(d["Xq"], k)) for k in CAC_K}
        tt = {"sigma_1": float(kg.s[0]), "sigma_800": float(kg.s[-1]), "giay": round(time.perf_counter() - t0, 1),
              "lech_truc_giao": float(np.abs(kg.V.T @ kg.V - np.eye(kg.s.size)).max())}
        ghi(f"a_{t}_{ma}", d, kq, tt)
        print(t, ma, tt, {k: [round(float(x), 4) for x in kq[f"{ma}_k{k}"].mean(1)[:2]] for k in CAC_K}, flush=True)


def chay_b(t):
    d = nap_kho(t)
    with open(CU, encoding="utf8") as g:
        c = json.load(g)["ket_qua"][t]["chon_bm25"]
    m2 = BM25.tu_tf_idf(d["m"], c["k1"], c["b"])
    A, Aq = d["m"].A, d["m"].bien_doi_truy_van(d["tu_q"])
    kq = {"T1": cham(d, np.asarray((Aq.T @ A).todense()), truy_van_rong(d["m"], d["tu_q"])),
          "T2": cham(d, m2.diem(m2.bien_doi_truy_van(d["tu_q"])), truy_van_rong(m2, d["tu_q"]))}
    t0 = time.perf_counter()
    kg = KhongGian(d["X"], BienThe(), max(CAC_K_LON), svd_gram)
    tt = {"sigma_cuoi": float(kg.s[-1]), "giay": round(time.perf_counter() - t0, 1), "bm25": c,
          "nang_luong": {str(k): float((kg.s[:k] ** 2).sum() / A.shape[1]) for k in CAC_K_LON}}
    for k in CAC_K_LON:
        kq[f"L1_k{k}"] = cham(d, *kg.diem(d["Xq"], k))
        print(t, k, kq[f"L1_k{k}"].mean(1)[:2], flush=True)
    ghi(f"b_{t}", d, kq, tt)
    print(t, tt, {x: kq[x].mean(1)[:2] for x in ("T1", "T2")}, flush=True)


def ci(x, nhan):
    b = ev.bootstrap_cum(x, nhan)
    lo, hi = b["duoi"], b["tren"]
    return {"chenh": round(float(np.mean(x)), 4), "ci": [round(float(lo), 4), round(float(hi), 4)]}


def gop():
    with open(CU, encoding="utf8") as g:
        cu = json.load(g)["ket_qua"]
    ra = {"mo_ta": "Khảo sát thêm trên truy vấn phát triển; thiết kế ở THIET_KE.md", "cac_k": list(CAC_K),
          "yeu_to": {y: {"muc_L1": str(a), "muc_CA1": str(b)} for y, (_, a, b) in YEU_TO.items()}, "tap": {}}
    for t in TAP:
        cs, tt = {}, {}
        for f in sorted(glob.glob(os.path.join(THU_MUC, f"tam_?_{t}*.npz"))):
            z = np.load(f)
            doi, nhan = z["doi"], z["nhan"].tolist()
            tt[os.path.basename(f)[4:-4]] = json.loads(str(z["tt"]))
            cs.update({k: z[k] for k in z.files if k not in ("doi", "nhan", "tt")})
        thieu = [f"{m}_k{k}" for m in CAC_MA for k in CAC_K if f"{m}_k{k}" not in cs]
        if thieu:
            raise SystemExit(f"{t}: thiếu {thieu[:5]}")
        lech = max(abs(round(float(cs[f"{m}_k{k}"][j].mean()), 4) - cu[t][f"{ten}_k{k}"][c])
                   for m, ten in (("0", "L1"), ("DCHE", "CA1")) for k in CAC_K for j, c in enumerate(CHI_SO))
        if lech > DUNG_SAI_DOI_CHIEU:
            raise SystemExit(f"{t}: góc L1/CA1 lệch {lech} so với {CU}")
        tb = {x: v.mean(1) for x, v in cs.items()}
        k_chon = {m: max(CAC_K, key=lambda k: (tb[f"{m}_k{k}"][0], tb[f"{m}_k{k}"][1], -k)) for m in CAC_MA}

        def lay(m, che_do):
            return cs[f"{m}_k{k_chon[m] if che_do == 'k_rieng' else che_do}"]

        def hieu(a, b, che_do="k_rieng"):
            x = lay(a, che_do) - lay(b, che_do)
            return {c: ci(x[j], nhan) for j, c in enumerate(CHI_SO[:2])}

        def chinh(y, che_do):
            x = np.mean([lay(a, che_do) - lay(b, che_do) for a, b in cap_theo_yeu_to(y)], axis=0)
            return {c: ci(x[j], nhan) for j, c in enumerate(CHI_SO[:2])}

        r = {"so_truy_van": len(nhan), "so_cum": len(set(nhan)), "lech_lon_nhat_so_voi_ban_cu": round(lech, 6),
             "bien_the": {m: {"k": k_chon[m], **{c: round(float(v), 4) for c, v in zip(CHI_SO, tb[f"{m}_k{k_chon[m]}"])},
                              "theo_k": {str(k): [round(float(v), 4) for v in tb[f"{m}_k{k}"][:2]] for k in CAC_K}}
                          for m in CAC_MA},
             "tac_dong_chinh": {str(cd): {y: chinh(y, cd) for y in YEU_TO} for cd in ("k_rieng", 100, 300)},
             "them_vao_L1": {y: hieu(y, "0") for y in YEU_TO},
             "bot_khoi_CA1": {y: hieu("DCHE", "DCHE".replace(y, "")) for y in YEU_TO},
             "CA1_tru_L1": hieu("DCHE", "0"),
             "k_lon": {"T1": [round(float(v), 4) for v in tb["T1"][:2]], "T2": [round(float(v), 4) for v in tb["T2"][:2]],
                       "L1": {str(k): [round(float(v), 4) for v in tb[f"L1_k{k}"][:2]] for k in CAC_K_LON},
                       "T2_tru_L1": {str(k): {c: ci(cs["T2"][j] - cs[f"L1_k{k}"][j], nhan) for j, c in enumerate(CHI_SO[:2])}
                                     for k in CAC_K_LON},
                       "L1_tru_L1_k800": {str(k): {c: ci(cs[f"L1_k{k}"][j] - cs["L1_k800"][j], nhan)
                                                   for j, c in enumerate(CHI_SO[:2])} for k in CAC_K_LON[1:]}},
             "svd": tt}
        ra["tap"][t] = r
        cot = [x for x in cs if x.startswith(("T", "L1")) or any(x == f"{m}_k{k_chon[m]}" for m in CAC_MA)]
        with open(os.path.join(THU_MUC, f"theo_truy_van_{t}.csv"), "w", encoding="utf8", newline="") as g:
            w = csv.writer(g, lineterminator="\n")
            w.writerow(["doi", "nhan"] + [f"{x}_{c}" for x in cot for c in CHI_SO[:2]])
            for i, (a, b) in enumerate(zip(doi, nhan)):
                w.writerow([a, b] + [f"{cs[x][j][i]:.6g}" for x in cot for j in range(2)])
    ra["ro_o_ca_hai_tap"] = {y: {c: (lambda q: bool(all(v[0] > 0 for v in q) or all(v[1] < 0 for v in q)))(
        [ra["tap"][t]["tac_dong_chinh"]["k_rieng"][y][c]["ci"] for t in TAP]) for c in CHI_SO[:2]} for y in YEU_TO}
    with open(os.path.join(THU_MUC, "tach_ca.json"), "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print(json.dumps(ra["ro_o_ca_hai_tap"], ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("viec", choices=("a", "b", "gop"))
    ap.add_argument("--tap", choices=TAP)
    ap.add_argument("--phan", default="0/1")
    x = ap.parse_args()
    if x.viec == "gop":
        gop()
    elif x.tap is None:
        ap.error("cần --tap")
    elif x.viec == "a":
        chay_a(x.tap, *map(int, x.phan.split("/")))
    else:
        chay_b(x.tap)
