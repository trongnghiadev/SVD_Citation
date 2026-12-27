"""Phân tích lỗi trên tập kiểm thử (ngày 21; đề cương 5.8). **Không xếp hạng, không chấm lại phương pháp nào.**

Điểm từng truy vấn đọc từ hai csv của lượt chấm duy nhất (``results/kiem_thu/kiem_thu/``, chỉ đọc). Phần duy nhất cần
dữ liệu là ``--phan dac_diem``: tính đặc điểm của tiêu đề truy vấn (số từ, idf, số từ chung với tài liệu cùng nhãn).

**Quy tắc, viết trước khi chạy lần đầu** (lúc đó đã biết các số trung bình ở report/22, chưa xem truy vấn nào):

1. Chênh của một truy vấn là A − B, với (A, B) là (H2, T2), (L1, T2), (CA1, L1). Chỉ số chính là R@100 (chỉ số của giả
   thuyết H3); nDCG@10 làm thêm. Thắng: chênh > 0; thua: chênh < 0; hoà: chênh = 0 (sau khi làm tròn 5 chữ số thập
   phân, vì csv chỉ ghi 6 chữ số có nghĩa).
2. 10 truy vấn thắng (thua) nhiều nhất: xếp theo chênh giảm (tăng) dần; chênh bằng nhau thì xếp theo SHA-256 của DOI,
   để không thiên vị nhà xuất bản nào. Mỗi tập một danh sách.
3. Đặc điểm (cố định): ``so_tu``, ``so_tu_vang``, ``idf_tb``, ``idf_max``, ``so_lien_quan``, ``tu_chung_tb``,
   ``ti_le_khong_chung`` (định nghĩa ở ``DAC_DIEM``).
4. Trên toàn bộ truy vấn: chia ba nhóm theo phân vị 1/3 và 2/3 của đặc điểm (giá trị bằng biên thuộc nhóm thấp), báo
   chênh trung bình và CI 95% bootstrap theo cụm tạp chí; và tương quan hạng Spearman giữa chênh và đặc điểm, CI cũng
   bootstrap theo cụm (mỗi lần lấy lại cụm rồi xếp hạng lại). 10.000 lần, seed 20261228.
5. Mọi số ở đây là **mô tả**, không kiểm định, không hiệu chỉnh, không dùng để đổi kết luận hay tham số.

Chạy: ``python results/phan_tich/_phan_tich_loi.py --phan dac_diem`` (cần /data), rồi ``--phan phan_tich`` (chỉ đọc csv).
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

GOC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GOC))
from src.evaluation import bootstrap_cum  # noqa: E402

O = GOC / "results/phan_tich"
SO_GOC = GOC / "results/kiem_thu/kiem_thu"
TAP = ("chinh", "mo_rong")
CAP = (("H2", "T2"), ("L1", "T2"), ("CA1", "L1"))
CS = ("R@100", "nDCG@10")
SO_LAN, SEED, SO_CUC_TRI = 10_000, 20261228, 10
DAC_DIEM = {
    "so_tu": "số từ khác nhau của tiêu đề sau bước 1–5 của tiền xử lý",
    "so_tu_vang": "trong đó, số từ không xuất hiện ở tài liệu nào của kho (df = 0)",
    "idf_tb": "trung bình ln(n/df) trên các từ khác nhau thuộc từ vựng của kho; 0 nếu không còn từ nào",
    "idf_max": "ln(n/df) lớn nhất trên các từ đó",
    "so_lien_quan": "số tài liệu cùng nhãn tạp chí trong kho",
    "tu_chung_tb": "số từ khác nhau chung giữa truy vấn và một tài liệu cùng nhãn, trung bình trên các tài liệu cùng nhãn",
    "ti_le_khong_chung": "phần tài liệu cùng nhãn không có từ nào chung với truy vấn",
}


# --------------------------------------------------------------------------- đặc điểm truy vấn

def dac_diem(tu_q, tu_vung, df_kho, idf, X, lien_quan):
    """Đặc điểm từng truy vấn. ``tu_q``: danh sách từ sau bước 1–5 (chưa lọc theo từ vựng); ``df_kho``: {từ: df} trước
    khi lọc; ``X``: tần số từ × tài liệu (CSR); ``lien_quan``: bool, truy vấn × tài liệu."""
    chi_so = {w: i for i, w in enumerate(tu_vung)}
    B = X.tocsr()
    B = B.astype(np.float64)
    B.data[:] = 1.0
    ra = {x: np.zeros(len(tu_q)) for x in DAC_DIEM}
    for i, tu in enumerate(tu_q):
        khac = sorted(set(tu))
        hang = [chi_so[w] for w in khac if w in chi_so]
        lq = lien_quan[i]
        ra["so_tu"][i] = len(khac)
        ra["so_tu_vang"][i] = sum(df_kho.get(w, 0) == 0 for w in khac)
        ra["so_lien_quan"][i] = lq.sum()
        if hang:
            ra["idf_tb"][i], ra["idf_max"][i] = idf[hang].mean(), idf[hang].max()
        chung = np.asarray(B[hang].sum(axis=0)).ravel()[lq] if hang else np.zeros(int(lq.sum()))
        if lq.any():
            ra["tu_chung_tb"][i], ra["ti_le_khong_chung"][i] = chung.mean(), (chung == 0).mean()
    return ra


def kiem_so_nguyen(r100, so_lien_quan):
    """R@100 × min(100, số bài liên quan) phải là số nguyên: kho và nhãn dựng lại ở đây đúng là kho đã chấm. Trả lệch lớn nhất."""
    x = np.asarray(r100) * np.minimum(100, so_lien_quan)
    return float(np.abs(x - np.round(x)).max())


def phan_dac_diem():
    import importlib.util

    from src import data as dt
    from src import evaluation as ev
    from src.preprocess import tien_xu_ly
    from src.weighting import TfIdf
    spec = importlib.util.spec_from_file_location("kh13", GOC / "results/ket_hop/_ket_hop.py")
    kh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kh)
    khoa = json.loads((GOC / "configs/khoa.json").read_text(encoding="utf8"))
    bang = ev.doc_bang_gop_tap_chi()
    for t, v in kh.doc_v2(dt.doc_ban_ghi(dt.DOCS), "kiem_thu"):
        nhan_q = ev.nhan_danh_gia(v["tc_q"], bang)
        d = doc_diem(t)
        if d["doi"] != v["dq"] or list(d["nhan"]) != list(nhan_q):
            raise SystemExit(f"{t}: danh sách truy vấn khác csv đã chấm")
        p = kh.tien_xu_ly(v, "tieu_de_tom_tat", kh.NGUONG_TT)
        m = TfIdf().hoc(p.tu_kho, p.tu_vung)
        if m.n != khoa["du_lieu"]["tap"][t]["kho_sau_buoc_7"]:
            raise SystemExit(f"{t}: cỡ kho {m.n} khác bản khoá")
        lq = ev.ma_tran_lien_quan(nhan_q, kh.kho_sau_7(p, v, bang))
        td = [v["bai"][x].tieu_de for x in v["dq"]]
        dd = dac_diem([tien_xu_ly(x, **p.tham_so) for x in td], p.tu_vung, p.df, m.idf, m.X, lq)
        lech = max(kiem_so_nguyen(d["cs"][pp]["R@100"], dd["so_lien_quan"]) for pp in ("T2", "L1", "H2", "CA1"))
        if lech > 1e-3:
            raise SystemExit(f"{t}: R@100 không khớp số bài liên quan, lệch {lech}")
        with open(O / f"dac_diem_truy_van_{t}.csv", "w", encoding="utf8", newline="") as g:
            w = csv.writer(g, lineterminator="\n")
            w.writerow(["doi", "nhan", "tieu_de", *DAC_DIEM])
            for i, x in enumerate(v["dq"]):
                w.writerow([x, nhan_q[i], " ".join(td[i].split()), *(f"{dd[c][i]:.8g}" for c in DAC_DIEM)])
        print(t, "n kho", m.n, "| lệch số nguyên lớn nhất", f"{lech:.1e}", flush=True)


# --------------------------------------------------------------------------- đọc csv

def doc_diem(t, so_goc=SO_GOC):
    with open(Path(so_goc) / f"cham_khoa_kiem_thu_{t}.csv", encoding="utf8", newline="") as g:
        dong = list(csv.DictReader(g))
    pp = sorted({x for c in CAP for x in c})
    return {"doi": [x["doi"] for x in dong], "nhan": np.array([x["nhan"] for x in dong]),
            "cs": {m: {c: np.array([float(x[f"{m}_{c}"]) for x in dong]) for c in CS} for m in pp}}


def doc_dac_diem(t, thu_muc=O):
    with open(Path(thu_muc) / f"dac_diem_truy_van_{t}.csv", encoding="utf8", newline="") as g:
        dong = list(csv.DictReader(g))
    return ([x["doi"] for x in dong], [x["tieu_de"] for x in dong],
            {c: np.array([float(x[c]) for x in dong]) for c in DAC_DIEM})


# --------------------------------------------------------------------------- phân tích

def chenh_truy_van(a, b):
    return np.round(np.asarray(a) - np.asarray(b), 5) + 0.0


def cuc_tri(d, doi, so=SO_CUC_TRI):
    """(chỉ số các truy vấn thắng nhiều nhất, thua nhiều nhất, có hoà ở biên không). Chỉ lấy truy vấn thật sự thắng/thua."""
    khoa = [hashlib.sha256(x.encode()).hexdigest() for x in doi]
    ra, bien = [], []
    for dau in (-1, 1):
        o = [i for i in sorted(range(len(d)), key=lambda i: (dau * d[i], khoa[i])) if dau * d[i] < 0]
        ra.append(o[:so])
        bien.append(int(sum(d[i] == d[o[so - 1]] for i in o[so:])) if len(o) > so else 0)
    return ra[0], ra[1], bien


def ba_nhom(x):
    """Nhóm 0, 1, 2 theo phân vị 1/3 và 2/3 (giá trị bằng biên thuộc nhóm thấp) và hai biên."""
    b = np.quantile(x, [1 / 3, 2 / 3], method="inverted_cdf")
    return np.searchsorted(b, x, side="left"), [float(v) for v in b]


def spearman_cum(cot, nhan, cap, so_lan=SO_LAN, seed=SEED):
    """Spearman cho các cặp cột ``cap`` của ma trận ``cot`` (truy vấn × đại lượng), CI 95% bootstrap theo cụm."""
    def r(M):
        R = rankdata(M, axis=0)
        R -= R.mean(axis=0)
        s = np.sqrt((R * R).sum(axis=0))
        i, j = np.array(cap).T
        with np.errstate(invalid="ignore", divide="ignore"):
            return (R[:, i] * R[:, j]).sum(axis=0) / (s[i] * s[j])
    _, ma = np.unique(nhan, return_inverse=True)
    cac = [np.flatnonzero(ma == g) for g in range(ma.max() + 1)]
    rng = np.random.default_rng(seed)
    bs = np.array([r(cot[np.concatenate([cac[g] for g in rng.integers(0, len(cac), len(cac))])]) for _ in range(so_lan)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    return [{"rho": float(a), "ci": [float(b), float(c)]} for a, b, c in zip(r(cot), lo, hi)]


def tb_ci(x, nhan):
    s = bootstrap_cum(x, nhan, SO_LAN, SEED)
    return {"tb": s["trung_binh"], "ci": [s["duoi"], s["tren"]]}


def dem(d, nhan):
    tc = np.array([d[nhan == g].mean() for g in np.unique(nhan)])
    tc = np.round(tc, 9)
    return {"thang": int((d > 0).sum()), "hoa": int((d == 0).sum()), "thua": int((d < 0).sum()),
            "tb_khi_thang": float(d[d > 0].mean()) if (d > 0).any() else 0.0,
            "tb_khi_thua": float(d[d < 0].mean()) if (d < 0).any() else 0.0,
            "tap_chi": {"duong": int((tc > 0).sum()), "khong": int((tc == 0).sum()), "am": int((tc < 0).sum())}}


def mo_ta_nhom(idx, dd, cs, nhan, d):
    return {"n": len(idx), "so_tap_chi": len(set(nhan[idx])), "trung_vi": {c: float(np.median(dd[c][idx])) for c in DAC_DIEM},
            "tb": {c: float(dd[c][idx].mean()) for c in DAC_DIEM},
            "chi_so_tb": {m: {c: float(cs[m][c][idx].mean()) for c in CS} for m in cs}, "chenh_tb": float(d[idx].mean())}


def phan_tich_tap(diem, tieu_de, dd):
    nhan, cs, doi = diem["nhan"], diem["cs"], diem["doi"]
    tat_ca = np.arange(len(doi))
    ra = {"so_truy_van": len(doi), "so_tap_chi": len(set(nhan)), "cap": {}}
    D = {(a, b, c): chenh_truy_van(cs[a][c], cs[b][c]) for a, b in CAP for c in CS}
    for a, b in CAP:
        x = {}
        for c in CS:
            d = D[a, b, c]
            thang, thua, bien = cuc_tri(d, doi)
            x[c] = {"dem": dem(d, nhan), "chenh": tb_ci(d, nhan), "hoa_o_bien_top10": {"thang": bien[0], "thua": bien[1]},
                    "nhom": {"thang": mo_ta_nhom(thang, dd, cs, nhan, d), "thua": mo_ta_nhom(thua, dd, cs, nhan, d),
                             "toan_bo": mo_ta_nhom(tat_ca, dd, cs, nhan, d)},
                    "danh_sach": {ten: [{"doi": doi[i], "tieu_de": tieu_de[i], "tap_chi": str(nhan[i]), "chenh": float(d[i]),
                                         a: float(cs[a][c][i]), b: float(cs[b][c][i]), **{k: float(dd[k][i]) for k in DAC_DIEM}}
                                        for i in o] for ten, o in (("thang", thang), ("thua", thua))}, "theo_nhom": {}}
            for k in DAC_DIEM:
                g, bien_k = ba_nhom(dd[k])
                x[c]["theo_nhom"][k] = {"bien": bien_k, "nhom": [
                    {"n": int((g == j).sum()), **tb_ci(d[g == j], nhan[g == j]), "thang": int((d[g == j] > 0).sum()),
                     "thua": int((d[g == j] < 0).sum())} if (g == j).any() else {"n": 0} for j in range(3)]}
        ra["cap"][f"{a} − {b}"] = x
    cot = np.column_stack([*D.values(), *dd.values()])
    khoa = [(i, len(D) + j) for i in range(len(D)) for j in range(len(dd))]
    for (i, j), s in zip(khoa, spearman_cum(cot, nhan, khoa)):
        a, b, c = list(D)[i]
        ra["cap"][f"{a} − {b}"][c].setdefault("spearman", {})[list(dd)[j - len(D)]] = s
    l1t2, ca1t2, ca1l1 = (chenh_truy_van(cs[a]["R@100"], cs[b]["R@100"]) for a, b in (("L1", "T2"), ("CA1", "T2"), ("CA1", "L1")))
    ra["ca1_theo_ket_qua_l1"] = {ten: {"n": int(m.sum()), "ca1_hon_l1": int((ca1l1[m] > 0).sum()), "ca1_kem_l1": int((ca1l1[m] < 0).sum()),
                                      "ca1_hon_t2": int((ca1t2[m] > 0).sum()), "ca1_kem_t2": int((ca1t2[m] < 0).sum())}
                                 for ten, m in (("l1_hon_t2", l1t2 > 0), ("bang", l1t2 == 0), ("l1_kem_t2", l1t2 < 0))}
    return ra


def phan_phan_tich():
    ra = {"nguon": "results/kiem_thu/kiem_thu/cham_khoa_kiem_thu_{chinh,mo_rong}.csv; không chấm lại", "dac_diem": DAC_DIEM,
          "bootstrap": {"so_lan": SO_LAN, "seed": SEED, "cum": "tạp chí"}, "tap": {}}
    for t in TAP:
        diem = doc_diem(t)
        doi, td, dd = doc_dac_diem(t)
        assert doi == diem["doi"]
        ra["tap"][t] = phan_tich_tap(diem, td, dd)
        print(t, "xong", flush=True)
    with open(O / "phan_tich_loi.json", "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phan", choices=("dac_diem", "phan_tich"), required=True)
    {"dac_diem": phan_dac_diem, "phan_tich": phan_phan_tich}[ap.parse_args().phan]()
