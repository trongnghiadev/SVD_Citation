"""Kiểm bằng nhãn trích dẫn (truy vấn phát triển) và xác nhận cách cân từ mới của LSA trên bộ truy vấn mới. Thiết kế: ``THIET_KE.md``.

    python results/xac_nhan/_xac_nhan.py tham-khao                     # lấy danh sách tham khảo từ OpenAlex (cần mạng)
    python results/xac_nhan/_xac_nhan.py phat-trien --tap mo_rong      # truy vấn phát triển; đối chiếu số chính thức
    python results/xac_nhan/_xac_nhan.py khoa                          # ghi khoa.json (SHA-256) trước khi chấm
    python results/xac_nhan/_xac_nhan.py cham --tap mo_rong            # bộ truy vấn mới, chỉ chạy một lần
    python results/xac_nhan/_xac_nhan.py gop                           # xac_nhan.json, nhan_trich_dan.json

Dùng lại nguyên mã chấm đã khoá (``results/kiem_thu/_cham_khoa.py``, ``src/``). Không đọc danh sách truy vấn kiểm thử để
chấm; các bài đó chỉ bị loại khỏi kho như trong lần chấm chính thức.
"""
import argparse
import csv
import importlib.util
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src.ca import CA, thanh_phan_ca  # noqa: E402
from src.nhan_trich_dan import cap_trich_dan, chenh_co_nhan, ma_tran_nhan  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.tach_ca import BienThe, KhongGian  # noqa: E402
from src.weighting import dem_tf, trong_so_tf_idf  # noqa: E402

THU_MUC = "results/xac_nhan"
THO = f"{THU_MUC}/openalex.json.tam"            # dữ liệu thô, không commit; dùng lại thì không cần mạng
TAP = ("chinh", "mo_rong")
CHI_SO = ("nDCG@10", "R@100")
K_COT, ALPHA = 100, 0.5                          # LB, LC dùng đúng k, α của H2 đã khoá; không chọn lại
NHOM = {"chinh": ("T2", "H2", "LB", "HB", "LC", "HC", "HC7"), "phu": ("L1", "CA1", "CA2")}
PP = NHOM["chinh"] + NHOM["phu"]               # nhóm phụ cần SVD tới k = 800, chỉ mô tả; tính riêng, sau nhóm chính
# LB: LSA trên tf×idf²; LC: LSA với idf thay bằng một chia căn tổng cột; HB, HC: kết hợp với BM25; HC7: HC với α = 0,7
KHOA = ("THIET_KE.md", "truy_van.csv", "_truy_van.py", "_xac_nhan.py", "cap_moi_mo_rong.csv", "cap_moi_chinh.csv", "../../src/nhan_trich_dan.py")
NHAN = {"tap_chi": None, "trich_1": (1, False), "trich_2": (2, False), "trich_1_khac_tap_chi": (1, True)}
CAP_MO_TA = (("H2 − T2", "H2", "T2"), ("L1 − T2", "L1", "T2"), ("LB − L1", "LB", "L1"), ("LB − T2", "LB", "T2"), ("LC − L1", "LC", "L1"), ("LC − T2", "LC", "T2"),
             ("HB − H2", "HB", "H2"), ("HB − T2", "HB", "T2"), ("HC − HB", "HC", "HB"),
             ("HC − H2", "HC", "H2"), ("HC − T2", "HC", "T2"), ("HC7 − HC", "HC7", "HC"), ("CA1 − L1", "CA1", "L1"),
             ("CA2 − T2", "CA2", "T2"), ("LC − CA1", "LC", "CA1"))


def nap_ma_khoa():
    spec = importlib.util.spec_from_file_location("cham_khoa", "results/kiem_thu/_cham_khoa.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def doc_json(f):
    with open(f, encoding="utf8") as g:
        return json.load(g)


def ghi_json(f, x):
    with open(f, "w", encoding="utf8", newline="\n") as g:
        json.dump(x, g, ensure_ascii=False, indent=1)
        g.write("\n")


def doc_truy_van_moi():
    with open(f"{THU_MUC}/truy_van.csv", encoding="utf8", newline="") as g:
        return list(csv.DictReader(g))


def nap(ck, docs, t, che_do):
    """Kho đã khoá của tập ``t`` và truy vấn: ``phat_trien`` hoặc ``moi``. Trả từ điển dùng chung cho mọi phương pháp."""
    bang = ev.doc_bang_gop_tap_chi()
    c = doc_json("configs/khoa.json")["cau_hinh"][t]
    v = dict(ck.kh.doc_v2(docs, "phat_trien"))[t]
    p = ck.kh.tien_xu_ly(v, "tieu_de_tom_tat", ck.kh.NGUONG_TT)
    nhan_kho = ck.kh.kho_sau_7(p, v, bang)
    kho = [d for d, g in zip(v["kho"], p.giu) if g]
    if che_do == "moi":
        co = set(nhan_kho)
        ds = [r for r in doc_truy_van_moi() if r["nhan"] in co]
        dq, nhan_q = [r["doi"] for r in ds], [r["nhan"] for r in ds]
        if set(dq) & set(v["bai"]):
            raise SystemExit("truy vấn mới nằm trong tập dữ liệu")
    else:
        dq, nhan_q = v["dq"], ev.nhan_danh_gia(v["tc_q"], bang)
    return {"c": c, "p": p, "kho": kho, "nhan_kho": nhan_kho, "dq": dq, "nhan_q": nhan_q, "tieu_de": [docs[d][1] for d in dq]}


def bai_openalex(ds, tho):
    return [tho.get(d) for d in ds]


def tham_khao():
    """Hỏi OpenAlex mọi bài của hai kho, truy vấn phát triển và truy vấn mới; ghi các cặp có quan hệ trích dẫn."""
    import urllib.parse
    from concurrent.futures import ThreadPoolExecutor

    from src import abstracts as ab
    ck, docs = nap_ma_khoa(), dt.doc_ban_ghi(dt.DOCS)
    tho = doc_json(THO) if os.path.exists(THO) else {}
    d = {(t, c): nap(ck, docs, t, c) for t in TAP for c in ("phat_trien", "moi")}
    can = sorted({x for v in d.values() for x in (*v["kho"], *v["dq"])} - set(tho))
    m = {ab.doi_de_hoi(x): x for x in can if ab.hoi_duoc_theo_lo(x)}
    hoi = list(m)
    print("cần", len(can), "hỏi được theo lô", len(hoi), flush=True)

    def lo(x):
        q = {"filter": "doi:" + "|".join(urllib.parse.quote(a, safe="/") for a in x), "per-page": "200", "select": "id,doi,referenced_works"}
        if os.environ.get("OPENALEX_KEY"):
            q["api_key"] = os.environ["OPENALEX_KEY"]
        return ab.hoi(ab.URL_OPENALEX + "?" + urllib.parse.urlencode(q, safe=":|/%"))[0]["results"]

    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(lo, [hoi[i:i + 100] for i in range(0, len(hoi), 100)]):
            for w in r:
                x = m.get(ab.chuan_hoa_doi_tra_ve(w.get("doi")))
                if x:
                    tho[x] = {"id": w["id"][21:], "ref": [y[21:] for y in w.get("referenced_works") or []]}
    with open(THO, "w", encoding="utf8") as g:
        json.dump({k: {"id": v["id"], "ref": v["ref"]} for k, v in sorted(tho.items())}, g)
    phu = {}
    for (t, c), v in d.items():
        cap = cap_trich_dan(bai_openalex(v["dq"], tho), bai_openalex(v["kho"], tho))
        with open(f"{THU_MUC}/cap_{c}_{t}.csv", "w", encoding="utf8", newline="") as g:
            w = csv.writer(g, lineterminator="\n")
            w.writerow(["truy_van", "tai_lieu", "tham_khao_chung", "trich_nhau"])
            w.writerows((v["dq"][i], v["kho"][j], a, b) for i, j, a, b in cap)
        co = lambda ds: float(np.mean([bool((tho.get(x) or {}).get("ref")) for x in ds]))  # noqa: E731
        so = np.bincount([i for i, *_ in cap], minlength=len(v["dq"]))
        phu[f"{c}|{t}"] = {"so_truy_van": len(v["dq"]), "so_tai_lieu": len(v["kho"]), "ti_le_truy_van_co_tham_khao": round(co(v["dq"]), 4),
                           "ti_le_tai_lieu_co_tham_khao": round(co(v["kho"]), 4), "so_cap": len(cap), "so_truy_van_co_nhan": int((so > 0).sum()),
                           "trung_vi_bai_lien_quan": float(np.median(so[so > 0]))}
        print(t, c, phu[f"{c}|{t}"], flush=True)
    ghi_json(f"{THU_MUC}/phu_trich_dan.json", phu)


def doc_cap(c, t, dq, kho):
    iq, ik = {d: i for i, d in enumerate(dq)}, {d: j for j, d in enumerate(kho)}
    with open(f"{THU_MUC}/cap_{c}_{t}.csv", encoding="utf8", newline="") as g:
        return [(iq[r["truy_van"]], ik[r["tai_lieu"]], int(r["tham_khao_chung"]), int(r["trich_nhau"])) for r in csv.DictReader(g)]


def khong_gian(t, ten, k, hoc):
    """U, s, V chỉ phụ thuộc kho, không phụ thuộc truy vấn: tính một lần bằng S2 rồi lưu lại (npz, không commit)."""
    f = f"{THU_MUC}/svd_{t}_{ten}.npz"
    if not os.path.exists(f):
        x = hoc()
        if not x.thong_tin["hoi_tu"]:
            raise SystemExit(f"{t} {ten}: S2 chưa hội tụ")
        np.savez(f, U=x.U, s=x.s, V=x.V)
        print("  SVD", t, ten, x.thong_tin["so_buoc"], "bước", flush=True)
    z = np.load(f)
    if z["s"].size != k:
        raise SystemExit(f"{f}: có {z['s'].size} chiều, cần {k}")
    return z["U"], z["s"], z["V"]


def cham_mot(ck, docs, t, che_do, nhom):
    """Chỉ số theo truy vấn của T2, L1, H2, CA1, CA2 (cấu hình khoá) và LB, HB, LC, HC, HC7 dưới bốn loại nhãn."""
    d = nap(ck, docs, t, che_do)
    c, p = d["c"], d["p"]
    tu_q = p.bien_doi_truy_van(d["tieu_de"])
    kh, lq, m1, m2 = ck.chuan_bi(p.tu_kho, p.tu_vung, tu_q, d["nhan_kho"], d["nhan_q"], (c["T2"]["k1"], c["T2"]["b"]))
    if {"so_tai_lieu_sau_buoc_7": m1.n, "so_tu": len(p.tu_vung)} != c["kho"]:
        raise SystemExit(f"{t}: cỡ kho khác khoa.json")
    S_bm, r_bm = m2.diem(m2.bien_doi_truy_van(tu_q)), truy_van_rong(m2, tu_q)
    Bn = chuan_hoa_min_max(S_bm)
    X, Xq = m1.X.T.tocsr(), dem_tf(tu_q, m1.chi_so, len(m1.tu_vung)).T.tocsr()
    def xep(S):
        return top_k(S, 100, kh)

    def ket_hop(x, a):
        return xep(ket_hop_tuyen_tinh(chuan_hoa_min_max(x[0]), Bn, a, da_chuan_hoa=True)), x[1] & r_bm

    if nhom == "chinh":
        Aq, Aq2 = m1.bien_doi_truy_van(tu_q), trong_so_tf_idf(Xq.T.tocsr(), m1.idf ** 2)
        goc = LSA(*khong_gian(t, "idf_h2", c["H2"]["k"], lambda: LSA.hoc(m1.A, c["H2"]["k"])))
        lb = LSA(*khong_gian(t, "idf2", K_COT, lambda: LSA.hoc(trong_so_tf_idf(m1.X, m1.idf ** 2), K_COT)))
        goc, lb = (goc.diem(Aq), goc.truy_van_rong(Aq)), (lb.diem(Aq2), lb.truy_van_rong(Aq2))

        class Cot:                              # KhongGian với S2 thay ARPACK, để lưu như hai không gian trên
            def __init__(self):
                self.thong_tin = {}

                def s2(op, k):
                    y = LSA.hoc(op, k)
                    self.thong_tin = y.thong_tin
                    return y.U, y.s, y.V.T
                g = KhongGian(X, BienThe.tu_ma("C"), K_COT, s2)
                self.U, self.s, self.V = g.U, g.s, g.V

        U, s, V = khong_gian(t, "cot", K_COT, Cot)
        cot = KhongGian(X, BienThe.tu_ma("C"), K_COT, lambda op, k: (U, s, V.T)).diem(Xq, K_COT)
        x = {"T2": (xep(S_bm), r_bm), "H2": ket_hop(goc, c["H2"]["alpha"]), "LB": (xep(lb[0]), lb[1]), "HB": ket_hop(lb, ALPHA),
             "LC": (xep(cot[0]), cot[1]), "HC": ket_hop(cot, ALPHA), "HC7": ket_hop(cot, 0.7)}
    else:
        Aq, k_l, k_c = m1.bien_doi_truy_van(tu_q), c["L1"]["k"], max(c["CA1"]["k"], c["CA2"]["k"])
        goc = LSA(*khong_gian(t, "idf_l1", k_l, lambda: LSA.hoc(m1.A, k_l)))
        tp = thanh_phan_ca(X)
        ca = CA(*khong_gian(t, "ca", k_c, lambda: CA.hoc(X, k_c)), tp.ir, tp.ic)
        ca = {m: (ca.cat(c[m]["k"]).diem(Xq), ca.cat(c[m]["k"]).truy_van_rong(Xq)) for m in ("CA1", "CA2")}
        x = {"L1": (xep(goc.diem(Aq)), goc.truy_van_rong(Aq)), "CA1": (xep(ca["CA1"][0]), ca["CA1"][1]), "CA2": ket_hop(ca["CA2"], c["CA2"]["alpha"])}
    if tuple(x) != NHOM[nhom]:
        raise SystemExit("sai nhóm phương pháp")
    cap = doc_cap(che_do, t, d["dq"], d["kho"])
    ra = {"doi": np.array(d["dq"]), "nhan": np.array(d["nhan_q"])}
    for ten, n in NHAN.items():
        Y = lq if n is None else ma_tran_nhan(cap, *lq.shape, n[0]) & (~lq if n[1] else True)
        ra[f"co|{ten}"] = Y.sum(axis=1) > 0
        for m, (top, rong) in x.items():
            cs = ev.chi_so(top, Y, rong)
            for s in CHI_SO:
                ra[f"{m}|{ten}|{s}"] = np.asarray(cs[s], dtype=np.float64)
    print(t, che_do, nhom, flush=True)
    for m in x:
        print(f"  {m:4s}", " | ".join(f"{ra[f'{m}|{n}|{s}'][ra[f'co|{n}']].mean():.4f}" for n in NHAN for s in CHI_SO), flush=True)
    return ra


def doi_chieu(t, ra):
    """Truy vấn phát triển: T2, L1, H2, CA1, CA2 phải trùng số đã công bố; LC trùng biến thể C của khảo sát tách CA."""
    cu = doc_json("results/kiem_thu/tong_hop_kiem_thu.json")["phat_trien"][t]
    bt = doc_json("results/ca_tach/tach_ca.json")["tap"][t]["bien_the"]["C"]["theo_k"][str(K_COT)]
    lech = {}
    for m in [m for m in ("T2", "L1", "H2", "CA1", "CA2", "LC") if f"{m}|tap_chi|R@100" in ra]:
        for j, s in enumerate(CHI_SO):
            moc = bt[j] if m == "LC" else cu["phuong_phap"][m][s]["tb"]
            lech[f"{m} {s}"] = abs(round(float(ra[f"{m}|tap_chi|{s}"].mean()), 4) - round(float(moc), 4))
    if max(lech.values()) > 1.0001e-4:
        raise SystemExit(f"{t}: lệch số chính thức {lech}")
    print("  đối chiếu đạt, lệch lớn nhất", round(max(lech.values()), 6), flush=True)


def phat_trien(t, nhom):
    ra = cham_mot(nap_ma_khoa(), dt.doc_ban_ghi(dt.DOCS), t, "phat_trien", nhom)
    doi_chieu(t, ra)
    np.savez_compressed(f"{THU_MUC}/pt_{t}_{nhom}.npz", **ra)


def khoa():
    if any(os.path.exists(f"{THU_MUC}/moi_{t}_{n}.npz") for t in TAP for n in NHOM) or os.path.exists(f"{THU_MUC}/xac_nhan.json"):
        raise SystemExit("đã chấm rồi, không khoá lại")
    ghi_json(f"{THU_MUC}/khoa.json", {"mo_ta": "Ghi trước khi chấm bộ truy vấn mới", "sha256": {f: dt.sha256(f"{THU_MUC}/{f}") for f in KHOA}})


def cham(t, nhom):
    f = f"{THU_MUC}/moi_{t}_{nhom}.npz"
    if os.path.exists(f):
        raise SystemExit(f"{f} đã có: bộ truy vấn mới chỉ chấm một lần")
    for x, h in doc_json(f"{THU_MUC}/khoa.json")["sha256"].items():
        if dt.sha256(f"{THU_MUC}/{x}") != h:
            raise SystemExit(f"{x} khác bản đã khoá")
    np.savez_compressed(f, **cham_mot(nap_ma_khoa(), dt.doc_ban_ghi(dt.DOCS), t, "moi", nhom))


def tom_tat(z, cap):
    cum = z["nhan"].tolist()
    ra = {"so_truy_van": len(cum), "so_tap_chi": len(set(cum)), "nhan": {}}
    for ten in NHAN:
        co = z[f"co|{ten}"]
        ra["nhan"][ten] = {"so_truy_van_co_nhan": int(co.sum()),
                           "trung_binh": {m: {s: round(float(z[f"{m}|{ten}|{s}"][co].mean()), 4) for s in CHI_SO} for m in PP},
                           "chenh": {n: {s: {k: (round(v, 4) if k == "chenh" else [round(x, 4) for x in v]) for k, v in
                                             chenh_co_nhan(z[f"{a}|{ten}|{s}"], z[f"{b}|{ten}|{s}"], cum, co).items()} for s in CHI_SO} for n, a, b in cap}}
    return ra


def ghi_theo_truy_van(f, z):
    cot = [k for k in z if k not in ("doi", "nhan") and not k.startswith("co|")]
    with open(f, "w", encoding="utf8", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["doi", "nhan", *cot])
        for i in range(len(z["doi"])):
            w.writerow([z["doi"][i], z["nhan"][i], *(f"{z[k][i]:.6g}" if z[f"co|{k.split('|')[1]}"][i] else "" for k in cot)])


def doc_npz(dau, t):
    """Gộp hai nhóm phương pháp của một tập; hai file phải cùng truy vấn."""
    a, b = (dict(np.load(f"{THU_MUC}/{dau}_{t}_{n}.npz")) for n in NHOM)
    if a["doi"].tolist() != b["doi"].tolist():
        raise SystemExit("hai nhóm khác truy vấn")
    return {**a, **b}


def gop():
    pt = {t: doc_npz("pt", t) for t in TAP}
    phu = doc_json(f"{THU_MUC}/phu_trich_dan.json")
    ghi_json(f"{THU_MUC}/nhan_trich_dan.json", {"mo_ta": "Truy vấn phát triển, mô tả; CI 95% bootstrap theo cụm tạp chí, 10.000 lần", "phu": phu,
                                               "tap": {t: tom_tat(pt[t], CAP_MO_TA) for t in TAP}})
    for t in TAP:
        ghi_theo_truy_van(f"{THU_MUC}/theo_truy_van_phat_trien_{t}.csv", pt[t])
    if not os.path.exists(f"{THU_MUC}/moi_mo_rong_chinh.npz"):
        print("chưa chấm bộ mới; chỉ ghi nhan_trich_dan.json")
        return
    moi = {t: doc_npz("moi", t) for t in TAP}
    z = moi["mo_rong"]
    cum = z["nhan"].tolist()
    ho = {}
    for ten_ho, m in (("chinh", "HB"), ("bo_tro", "HC")):
        ho[ten_ho] = []
        for s in ("R@100", "nDCG@10"):
            a, b = z[f"{m}|tap_chi|{s}"], z[f"H2|tap_chi|{s}"]
            h, q = ev.hoan_vi_cum(a, b, cum), ev.bootstrap_cum(a - b, cum)
            ho[ten_ho].append({"cap": f"{m} − H2", "chi_so": s, "chenh": h["chenh"], "ci": [q["duoi"], q["tren"]], "p": h["p"]})
        for r, p in zip(ho[ten_ho], ev.holm([r["p"] for r in ho[ten_ho]])):
            r["p_holm"] = float(p)
            r["ket_luan"] = ("đạt" if r["chenh"] > 0 else "ngược giả thuyết") if p <= 0.05 else "chưa đủ bằng chứng"
    x = z["HB|tap_chi|R@100"] - z["H2|tap_chi|R@100"]
    ten, ix = np.unique(z["nhan"], return_inverse=True)
    g = np.bincount(ix, x)
    ghi_json(f"{THU_MUC}/xac_nhan.json", {"mo_ta": "Bộ truy vấn mới, chấm một lần; thiết kế ở THIET_KE.md", **ho,
                                         "tap_chi_R@100": {"tang": int((g > 1e-12).sum()), "giam": int((g < -1e-12).sum()), "tong": len(ten)},
                                         "tap": {t: tom_tat(moi[t], CAP_MO_TA) for t in TAP}})
    for t in TAP:
        ghi_theo_truy_van(f"{THU_MUC}/theo_truy_van_moi_{t}.csv", moi[t])
    print(json.dumps(ho, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("viec", choices=("tham-khao", "phat-trien", "khoa", "cham", "gop"))
    ap.add_argument("--tap", choices=TAP)
    ap.add_argument("--nhom", choices=tuple(NHOM), default="chinh")
    a = ap.parse_args()
    if a.viec in ("phat-trien", "cham") and a.tap is None:
        ap.error("cần --tap")
    {"tham-khao": tham_khao, "phat-trien": lambda: phat_trien(a.tap, a.nhom), "khoa": khoa, "cham": lambda: cham(a.tap, a.nhom), "gop": gop}[a.viec]()
