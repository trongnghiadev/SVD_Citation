"""Tổng hợp kết quả tập kiểm thử (ngày 20; đề cương 5.3, 5.7) từ json và csv đã ghi. **Không chấm lại gì.**

Lượt chấm duy nhất đã ghi ``results/kiem_thu/kiem_thu/`` (json và chỉ số từng truy vấn). Script này chỉ đọc các file đó,
bản chạy khô trên truy vấn phát triển (``chay_kho/``) và ``configs/``. Nó không nạp ma trận, không tính điểm truy hồi,
không nạp script chấm, và từ chối ghi vào thư mục số gốc (``ghi_json``).

1. **Tính lại độc lập** (``doi_chieu``): từ csv tính lại trung bình, chênh, CI cụm, p hoán vị, Holm và kết luận bằng các
   hàm viết riêng ở đây (không dùng ``src.evaluation``), với cùng chuỗi số ngẫu nhiên, rồi so với json.
   csv ghi 6 chữ số có nghĩa, chỉ số nằm trong [0, 1], nên mỗi giá trị lệch tối đa 5e-7. Trung bình, và mỗi trung bình
   bootstrap, là tổ hợp lồi của các giá trị đó, nên cũng lệch tối đa 5e-7; chênh A − B và CI của nó tối đa 1e-6;
   (A − B) − (C − D) tối đa 2e-6. Chỗ json chỉ lưu 4 chữ số thập phân thì cộng thêm 5e-5. p phải trùng.
2. **CI 95% theo cụm tạp chí của từng phương pháp** (cột còn thiếu của bảng 5.7): ``src.evaluation.bootstrap_cum``, số
   lần lặp, seed và mức tin cậy lấy từ ``configs/khoa.json``.
3. **Đổi seed** (``doi_seed``): kết luận của 12 cặp với 10 seed khác. Chỉ xem độ ổn định; seed chính thức là seed đã khoá.
4. Ghi ``results/kiem_thu/tong_hop_kiem_thu.json`` và in các bảng. Mỗi ô làm tròn **một lần** từ số thô: số đầy đủ của
   json nếu có, nếu không thì số tính từ csv. Phần chung của hai tập đọc từ ``kho_chung.json`` (``_dem_kho_chung.py``).

Phép tính lại ở mục 1 bắt đầu từ chỉ số từng truy vấn, nên không kiểm bước xếp hạng và bước tính các chỉ số đó.

Chạy: ``python results/kiem_thu/_tong_hop_kiem_thu.py`` ghi json và in bảng; ``--kiem`` so báo cáo với số gốc, không ghi gì
(mã thoát 1 nếu lệch). ``--kiem`` so nguyên khối các bảng số, bỏ qua hai bảng mô tả (``BANG_MO_TA``); với lời văn nó chỉ
kiểm mỗi số từ 3 chữ số thập phân có xuất hiện trong một bảng nào đó, không kiểm số có dùng đúng chỗ, đúng ý hay không.
"""
import csv
import hashlib
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GOC))
from src.evaluation import bootstrap_cum  # noqa: E402

SO_GOC = GOC / "results/kiem_thu/kiem_thu"       # lượt chấm duy nhất: chỉ đọc
CHAY_KHO = GOC / "results/kiem_thu/chay_kho"
RA = GOC / "results/kiem_thu/tong_hop_kiem_thu.json"
KHO_CHUNG = GOC / "results/kiem_thu/kho_chung.json"      # đếm bằng _dem_kho_chung.py
BAO_CAO = GOC / "report/22_ket_qua_kiem_thu.md"
TAP = ("chinh", "mo_rong")
TEN = {"chinh": "Chính", "mo_rong": "Mở rộng"}
CHI_SO = ("P@10", "R@100", "nDCG@10")
HAI = ("nDCG@10", "R@100")
MA = ("T1", "T2", "L1", "L2", "H1", "H2", "H3", "CA1", "CA2")      # thứ tự bảng 5.7; T3 báo riêng
E1 = ("T2_co_dinh", "L1_chon", "L1_k100", "H2_co_dinh")
P1 = {"T1": "T1", "T2_co_dinh": "T2", "L1_co_dinh": "L1_kH2", "L1_k100": "L1_k100", "H2_co_dinh": "H2"}
SAI_CSV, SAI_4 = 5e-7, 5e-5
SEED_KHAC = tuple(range(1, 11))
K_BIEN = 800       # biên trên của lưới k (đề cương 4.3); L1 khoá ở đây thì H2b chỉ nói về k <= 800


# --------------------------------------------------------------------------- đọc và ghi

def doc_json(f):
    with open(f, encoding="utf8") as g:
        return json.load(g)


def doc_csv(f):
    """(doi, nhãn, {phương pháp: {chỉ số: mảng}}) từ một csv chỉ số theo truy vấn."""
    with open(f, encoding="utf8", newline="") as g:
        dong = list(csv.DictReader(g))
    cs = {}
    for cot in dong[0]:
        ma, _, c = cot.rpartition("_")
        if c in CHI_SO:
            cs.setdefault(ma, {})[c] = np.array([float(d[cot]) for d in dong])
    return [d["doi"] for d in dong], [d["nhan"] for d in dong], cs


def them_cot_trung(cs, c):
    """csv không lưu cột L1 ở *k* = 100 và ở *k* của H2. Khi *k* khoá của L1 bằng đúng giá trị đó thì chính là cột L1."""
    for ten, k in (("L1_k100", 100), ("L1_kH2", c["H2"]["k"])):
        if c["L1"]["k"] == k:
            cs[ten] = cs["L1"]
    return cs


def ghi_json(d, ra, so_goc=SO_GOC):
    """Ghi json; từ chối nếu đích nằm trong thư mục số gốc."""
    ra, so_goc = Path(ra).resolve(), Path(so_goc).resolve()
    if ra == so_goc or so_goc in ra.parents:
        raise ValueError(f"không ghi vào thư mục số gốc: {ra}")
    with open(ra, "w", encoding="utf8", newline="\n") as g:
        json.dump(d, g, ensure_ascii=False, indent=1)
        g.write("\n")


# --------------------------------------------------------------------------- thống kê viết riêng (không dùng src)

def _cum(x, nhan):
    """Tổng của ``x`` và số truy vấn theo từng nhãn, nhãn sắp tăng dần."""
    vi_tri = {t: i for i, t in enumerate(sorted(set(nhan)))}
    tong, dem = np.zeros(len(vi_tri)), np.zeros(len(vi_tri))
    for v, t in zip(x, nhan):
        tong[vi_tri[t]] += v
        dem[vi_tri[t]] += 1
    return tong, dem


def phan_vi(day, q):
    """Phân vị ``q`` nội suy tuyến tính giữa hai thống kê thứ tự kề nhau."""
    s = np.sort(day)
    v = q * (len(s) - 1)
    i = int(np.floor(v))
    return float(s[i] + (v - i) * (s[min(i + 1, len(s) - 1)] - s[i]))


def ci_cum(x, nhan, so_lan, seed, muc):
    """CI bootstrap theo cụm: đếm số lần mỗi tạp chí được rút rồi lấy trung bình có trọng số."""
    tong, dem = _cum(x, nhan)
    G = len(tong)
    rut = np.random.default_rng(seed).integers(0, G, size=(so_lan, G))
    lan = np.bincount((rut + G * np.arange(so_lan)[:, None]).ravel(), minlength=so_lan * G).reshape(so_lan, G)
    tb = (lan @ tong) / (lan @ dem)
    return [phan_vi(tb, (1 - muc) / 2), phan_vi(tb, (1 + muc) / 2)]


def p_hoan_vi(x, nhan, so_lan, seed):
    """p hai phía: đổi dấu tổng chênh của cả tạp chí; ``p = (1 + số lần |T*| >= |T|) / (số lần + 1)``."""
    tong, _ = _cum(x, nhan)
    rng, vuot, con = np.random.default_rng(seed), 0, so_lan
    while con:
        n = min(1000, con)
        am = rng.integers(0, 2, size=(n, len(tong))) == 0
        T = tong.sum() - 2 * (am * tong).sum(axis=1)
        vuot += int((np.abs(T) >= abs(tong.sum()) - 1e-12 * len(x)).sum())
        con -= n
    return (1 + vuot) / (so_lan + 1)


def holm(p):
    """p sau Holm: p nhỏ thứ i nhân (m − i + 1), chặn ở 1, không giảm theo thứ tự."""
    ra, truoc = [0.0] * len(p), 0.0
    for i, j in enumerate(sorted(range(len(p)), key=lambda j: p[j])):
        truoc = max(truoc, min(1.0, (len(p) - i) * p[j]))
        ra[j] = truoc
    return ra


def ket_luan(chenh, p_holm, alpha, dieu_kien=True):
    """Kết luận của một cặp theo đề cương 5.3; ``dieu_kien``: điều kiện nDCG@10, chỉ dùng cho giả thuyết H3."""
    if not dieu_kien:
        return "không đạt (hỏng điều kiện nDCG@10)"
    if p_holm > alpha or chenh == 0:
        return "chưa đủ bằng chứng"
    return "đạt" if chenh > 0 else "ngược giả thuyết"


# --------------------------------------------------------------------------- đối chiếu csv với json

class So:
    """Gom các phép so thành từng nhóm: số ô, dung sai, độ lệch lớn nhất. Với số json chỉ lưu 4 chữ số, đếm thêm số ô
    mà số tính lại, làm tròn 4 chữ số, khác số trong json."""

    def __init__(self):
        self.nhom = {}

    def them(self, ten, a, b, dung_sai, tron=False):
        n = self.nhom.setdefault(ten, {"so_o": 0, "dung_sai": dung_sai, "lech_lon_nhat": 0.0, "khop": True,
                                       "so_o_lam_tron_khac": 0 if tron else None})
        lech = abs(a - b) if not isinstance(a, str) else float(a != b)
        n["so_o"] += 1
        n["lech_lon_nhat"] = max(n["lech_lon_nhat"], lech)
        n["khop"] = n["khop"] and lech <= dung_sai
        if tron:
            n["so_o_lam_tron_khac"] += so_vn(a, 4) != so_vn(b, 4)


def hieu(cs, a, b):
    return {c: cs[a][c] - cs[b][c] for c in CHI_SO}


def cac_so_sanh_rieng(cs, r):
    """[(tên, json của so sánh, {chỉ số: chênh từng truy vấn} hoặc None nếu csv không đủ cột, số lần trừ)]."""
    br, ra = r["thong_ke"]["bao_rieng"], []
    for cap in ("T3 − T2", "H3 − T2", "L2 − L1"):
        ra.append((cap, br[cap], hieu(cs, *cap.split(" − ")), 1))
    for m in E1:
        ra.append((f"E1 {m}", br[f"E1 {m}: tom_tat_tru_tieu_de"], hieu(cs, f"{m}|tieu_de_tom_tat", f"{m}|tieu_de"), 1))
    for l in ("L1_chon", "L1_k100"):
        a, b = (hieu(cs, f"T2_co_dinh|{cd}", f"{l}|{cd}") for cd in ("tieu_de", "tieu_de_tom_tat"))
        ra.append((f"E1 H2c {l}", br[f"E1 H2c: (T2_co_dinh - {l})_tieu_de - (T2_co_dinh - {l})_tom_tat"],
                   {c: a[c] - b[c] for c in CHI_SO}, 2))
    for m, goc in P1.items():
        ra.append((f"P1 {m}", br["P1 khong_stem_tru_stem"][m],
                   hieu(cs, f"P1_{m}", goc) if goc in cs else None, 1))
    return ra


def doi_chieu(r, nhan, cs, dg, so=None):
    """So mọi số tính lại từ csv với json của một tập. ``dg``: mục ``danh_gia`` của khoa.json.

    Trả ``(So, danh sách số không tính lại được, vì csv không lưu cột tương ứng)``.
    """
    so, thieu = so or So(), []
    bs, hv = dg["bootstrap"], dg["hoan_vi"]
    alpha = dg["muc_y_nghia"]

    def ci(x):
        return ci_cum(x, nhan, bs["so_lan"], bs["seed"], bs["muc"])

    def p(x):
        return p_hoan_vi(x, nhan, hv["so_lan"], hv["seed"])

    def lam_tron_4(j, d, lan):
        for c in CHI_SO:
            so.them("Chênh, json 4 chữ số", float(d[c].mean()), j[c]["chenh"], SAI_4 + 2 * lan * SAI_CSV, True)
            for a, b in zip(ci(d[c]), j[c]["ci_cum"]):
                so.them("CI cụm, json 4 chữ số", a, b, SAI_4 + 2 * lan * SAI_CSV, True)
            so.them("p hoán vị, json 4 chữ số", round(p(d[c]), 4), j[c]["p_hoan_vi_cum"], 0)

    tb = [(m, r[m], m) for m in (*MA, "T3", "L1_k100", "L1_kH2")]
    tb += [(f"E1 {m}, {cd}", r["E1"][cd][m], f"{m}|{cd}") for cd in ("tieu_de", "tieu_de_tom_tat") for m in E1]
    tb += [(f"P1 {m}", r["P1"][m], f"P1_{m}") for m in P1]
    for ten, j, cot in tb:
        if cot not in cs:
            thieu.append(f"trung bình {ten}")
            continue
        for c in CHI_SO:
            so.them("Trung bình", float(cs[cot][c].mean()), j[c], SAI_4 + SAI_CSV, True)

    tk = r["thong_ke"]
    dk = tk["dieu_kien_H3"]
    duoi = ci(hieu(cs, "H2", "T2")["nDCG@10"])[0]
    so.them("Chênh và CI của 6 cặp, json đầy đủ", duoi, dk["can_duoi_ci_H2_tru_T2_nDCG@10"], 2 * SAI_CSV)
    dat_dk = duoi > dg["dieu_kien_H3"]["nguong"]
    so.them("Kết luận", str(dat_dk), str(dk["dat"]), 0)
    for ho, khai in (("ho_chinh", "cap_chinh"), ("ho_bo_tro", "cap_bo_tro_hieu_chinh_rieng")):
        so.them("Kết luận", "; ".join(f"{x['cap']} {x['chi_so']}" for x in tk[ho]["cap"]),
                "; ".join(f"{x['cap']} {x['chi_so']}" for x in dg["holm"][khai]), 0)
        d = [hieu(cs, *x["cap"].split(" − ")) for x in tk[ho]["cap"]]
        p_tho = [p(y[x["chi_so"]]) for x, y in zip(tk[ho]["cap"], d)]
        for x, y, pt, ph in zip(tk[ho]["cap"], d, p_tho, holm(p_tho)):
            v, kl = y[x["chi_so"]], x["ket_luan"]
            lam_tron_4(x["so_sanh"], y, 1)
            for a, b in zip([float(v.mean()), *ci(v)], [kl["chenh_day_du"], *kl["ci_cum_day_du"]]):
                so.them("Chênh và CI của 6 cặp, json đầy đủ", a, b, 2 * SAI_CSV)
            so.them("p hoán vị của 6 cặp, json đầy đủ", pt, x["p_tho"], 1e-15)
            so.them("p sau Holm", ph, x["p_holm"], 1e-12)
            so.them("Kết luận", ket_luan(float(v.mean()), ph, alpha, dat_dk or x["cap"] != "H2 − T2"), kl["ket_luan"], 0)
    for ten, j, d, lan in cac_so_sanh_rieng(cs, r):
        if d is None:
            thieu.append(f"so sánh {ten}")
        else:
            lam_tron_4(j, d, lan)
    return so, thieu


# --------------------------------------------------------------------------- tổng hợp

def tham_so(c):
    """Cột "Tham số đã khoá" của bảng 5.7, đọc từ ``khoa.json`` (một tập)."""
    def bm(x):
        return f"$k_1$ = {so_vn(x['k1'])}; *b* = {so_vn(x['b'])}"

    ra = {"T1": "không có", "T2": bm(c["T2"]), "L1": f"*k* = {c['L1']['k']}",
          "L2": f"*k* = {c['L2']['k']}; {bm(c['L2'])}", "H3": f"*k* = {c['H3']['k']}; hằng số {c['H3']['hang_so_rrf']}",
          "CA1": f"*k* = {c['CA1']['k']}", "T3": f"*a* = {so_vn(c['T3']['a'])}; {c['T3']['so_lang_gieng']} láng giềng"}
    for m in ("H1", "H2", "CA2"):
        ra[m] = f"*k* = {c[m]['k']}; α = {so_vn(c[m]['alpha'])}" + (f"; {bm(c[m])}" if "k1" in c[m] else "")
    return ra


def so_sanh_tu_csv(d, nhan, dg):
    bs, hv = dg["bootstrap"], dg["hoan_vi"]
    return {c: {"chenh": float(d[c].mean()), "ci": ci_cum(d[c], nhan, bs["so_lan"], bs["seed"], bs["muc"]),
                "p": p_hoan_vi(d[c], nhan, hv["so_lan"], hv["seed"])} for c in CHI_SO}


def mot_phan(goc, phan, khoa):
    """Chỉ số từng phương pháp (kèm CI cụm) và sáu cặp của một lượt chấm (``phan``: kiem_thu hoặc phat_trien)."""
    j, ra = doc_json(goc / f"cham_khoa_{phan}.json")["ket_qua"], {}
    dg = khoa["danh_gia"]
    bs = dg["bootstrap"]
    for t in TAP:
        doi, nhan, cs = doc_csv(goc / f"cham_khoa_{phan}_{t}.csv")
        them_cot_trung(cs, khoa["cau_hinh"][t])
        pp = {}
        for m in (*MA, "T3"):
            pp[m] = {}
            for c in CHI_SO:
                b = bootstrap_cum(cs[m][c], nhan, bs["so_lan"], bs["seed"], bs["muc"])
                pp[m][c] = {"tb": b["trung_binh"], "ci": [b["duoi"], b["tren"]]}
        cap = {}
        for ho in ("ho_chinh", "ho_bo_tro"):
            for x in j[t]["thong_ke"][ho]["cap"]:
                kl, s = x["ket_luan"], so_sanh_tu_csv(hieu(cs, *x["cap"].split(" − ")), nhan, dg)
                s[x["chi_so"]] = {"chenh": kl["chenh_day_du"], "ci": kl["ci_cum_day_du"], "p": x["p_tho"]}
                cap[x["cap"]] = {"ho": ho, "chi_so": x["chi_so"], "p_holm": x["p_holm"], "ket_luan": kl["ket_luan"],
                                 "so_sanh": s}
        ra[t] = {"so_truy_van": len(doi), "so_tap_chi": len(set(nhan)), "phuong_phap": pp, "cap": cap,
                 "dieu_kien_H3": j[t]["thong_ke"]["dieu_kien_H3"]}
        if phan == "kiem_thu":
            ra[t]["bao_rieng"] = {ten: so_sanh_tu_csv(d, nhan, dg) if d is not None else
                                  {c: {"chenh": x[c]["chenh"], "ci": x[c]["ci_cum"], "p": x[c]["p_hoan_vi_cum"]}
                                   for c in CHI_SO} for ten, x, d, _ in cac_so_sanh_rieng(cs, j[t])}
            ra[t]["E1"] = {cd: {m: {c: float(cs[f"{m}|{cd}"][c].mean()) for c in CHI_SO} for m in E1} |
                           {"L1_k": j[t]["E1"][cd]["L1_k"]} for cd in ("tieu_de", "tieu_de_tom_tat")}
            ra[t]["E1"]["so_tai_lieu_chung"] = j[t]["E1"]["so_tai_lieu_chung"]
            ra[t]["P1"] = {m: {"khong_stem": {c: float(cs[f"P1_{m}"][c].mean()) for c in CHI_SO},
                               "stem": {c: float(cs[g][c].mean()) if g in cs else j[t][g][c] for c in CHI_SO}}
                           for m, g in P1.items()}
    return ra


def doi_seed(nhan, cs, dg, cap_goc, seeds=SEED_KHAC):
    """Kết luận của sáu cặp (một tập) khi đổi seed của cả bootstrap lẫn hoán vị; so với kết luận đã khoá ``cap_goc``."""
    bs, hv = dg["bootstrap"], dg["hoan_vi"]
    ra = {c: {"ket_luan_khoa": k, "p_holm": [], "so_seed_cung_ket_luan": 0} for c, k in cap_goc.items()}
    duoi = []
    for seed in seeds:
        duoi.append(ci_cum(hieu(cs, "H2", "T2")["nDCG@10"], nhan, bs["so_lan"], seed, bs["muc"])[0])
        for khai in ("cap_chinh", "cap_bo_tro_hieu_chinh_rieng"):
            ho = dg["holm"][khai]
            x = [hieu(cs, *c["cap"].split(" − "))[c["chi_so"]] for c in ho]
            for c, v, ph in zip(ho, x, holm([p_hoan_vi(v, nhan, hv["so_lan"], seed) for v in x])):
                kl = ket_luan(float(v.mean()), ph, dg["muc_y_nghia"],
                              c["cap"] != "H2 − T2" or duoi[-1] > dg["dieu_kien_H3"]["nguong"])
                ra[c["cap"]]["p_holm"].append(ph)
                ra[c["cap"]]["so_seed_cung_ket_luan"] += kl == ra[c["cap"]]["ket_luan_khoa"]
    for x in ra.values():
        x["p_holm"] = [min(x["p_holm"]), max(x["p_holm"])]
    return {"seed": list(seeds), "cap": ra, "can_duoi_ci_H2_tru_T2_nDCG@10": [min(duoi), max(duoi)],
            "ket_luan_khong_doi": all(x["so_seed_cung_ket_luan"] == len(seeds) for x in ra.values())}


def la(d):
    """Mọi giá trị bool ở lá của cây json, bỏ các cờ gộp ``tat_ca_khop``."""
    for k, v in d.items():
        if isinstance(v, dict):
            yield from la(v)
        elif isinstance(v, bool) and k != "tat_ca_khop":
            yield v


def bang_chung(so_goc=SO_GOC, chay_kho=CHAY_KHO, goc=GOC):
    """Dấu vết của lượt chấm: log máy, file đánh dấu, kiểm tra trước khi chấm, truy vấn đúng phần kiểm thử."""
    khoa, j = doc_json(goc / "configs/khoa.json"), doc_json(so_goc / "cham_khoa_kiem_thu.json")
    may, log = ((so_goc / f).read_text(encoding="utf8") for f in ("_may.log", "_cham_khoa.log"))
    dau = re.findall(r"^== (\S+) truoc khi cham \(che do kiem_thu, tap kiem_thu\)", may, re.M)
    cuoi = re.findall(r"^== (\S+) sau khi cham \(che do kiem_thu\), ma thoat (\d+)", may, re.M)
    dinh_danh = re.search(r"HEAD (\w+) \| tag khoa-cau-hinh (\w+) \| image svd-citation:khoa (\S+)", may).groups()
    k = j["kiem_tra_truoc"]
    kho = list(la(doc_json(chay_kho / "doi_chieu_phat_trien.json")["ket_qua"]))
    dung_tv = {}
    for t in TAP:
        with open(goc / f"configs/truy_van_{t}_v2.csv", encoding="utf8", newline="") as g:
            phan = {d["doi"]: d["tap"] for d in csv.DictReader(g)}
        doi = doc_csv(so_goc / f"cham_khoa_kiem_thu_{t}.csv")[0]
        dung_tv[t] = len(doi) == len(set(doi)) and set(doi) == {d for d, p in phan.items() if p == "kiem_thu"}
    ghi_log = {t: json.loads(x) for t, x in re.findall(r"^SO_CHI_SO (\w+) chính: (\{.*\})$", log, re.M)}
    return {
        "so_lan_bat_dau": len(dau), "bat_dau": dau, "ket_thuc": [c[0] for c in cuoi], "ma_thoat": [int(c[1]) for c in cuoi],
        "file_danh_dau": (so_goc / "_da_bat_dau_cham").read_text(encoding="utf8").strip(),
        "tag_commit": k["tag_commit"], "head_trung_tag": dinh_danh[0] == dinh_danh[1] == k["tag_commit"],
        "image_trung_khoa": dinh_danh[2] == k["moi_truong"]["image_id"] == khoa["moi_truong"]["image_id"],
        "so_file_khoa": k["blob_git"]["so_file"], "so_file_lech": len(k["blob_git"]["lech"]), "so_loi_truoc_cham": len(k["loi"]),
        "svd_hoi_tu": [log.count('"hoi_tu": true'), log.count('"hoi_tu":')],
        "truy_van_dung_phan_kiem_thu": dung_tv,
        "log_trung_json": all(v == j["ket_qua"][t][m]["nDCG@10"] for t, x in ghi_log.items() for m, v in x.items())
        and set(ghi_log) == set(TAP),
        "chay_kho": {"so_muc": len(kho), "so_muc_khop": sum(kho)},
        "sha256": {f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                   for f in sorted(so_goc.iterdir()) if f.is_file()}}


def tong_hop(so_goc=SO_GOC, chay_kho=CHAY_KHO):
    khoa = doc_json(GOC / "configs/khoa.json")
    dg, j = khoa["danh_gia"], doc_json(so_goc / "cham_khoa_kiem_thu.json")["ket_qua"]
    so, thieu, seed = So(), {}, {}
    for t in TAP:
        _, nhan, cs = doc_csv(so_goc / f"cham_khoa_kiem_thu_{t}.csv")
        so, thieu[t] = doi_chieu(j[t], nhan, them_cot_trung(cs, khoa["cau_hinh"][t]), dg, so)
        seed[t] = doi_seed(nhan, cs, dg, {x["cap"]: x["ket_luan"]["ket_luan"] for ho in ("ho_chinh", "ho_bo_tro")
                                          for x in j[t]["thong_ke"][ho]["cap"]})
    return {"mo_ta": "Sinh bởi results/kiem_thu/_tong_hop_kiem_thu.py từ results/kiem_thu/kiem_thu/ và chay_kho/; "
                     "không chấm lại. CI: bootstrap theo cụm tạp chí; p trong bao_rieng chưa hiệu chỉnh.",
            "bootstrap": {k: dg["bootstrap"][k] for k in ("so_lan", "seed", "muc")},
            "bang_chung": bang_chung(so_goc, chay_kho),
            "doi_chieu": {"nhom": so.nhom, "tat_ca_khop": all(n["khop"] for n in so.nhom.values()),
                          "khong_tinh_lai_duoc_tu_csv": thieu},
            "doi_seed": seed, "kho_chung": doc_json(KHO_CHUNG),
            "tham_so": {t: tham_so(khoa["cau_hinh"][t]) for t in TAP},
            "kiem_thu": mot_phan(so_goc, "kiem_thu", khoa), "phat_trien": mot_phan(chay_kho, "phat_trien", khoa)}


# --------------------------------------------------------------------------- bảng

def so_vn(x, n=None, dau=False):
    """``x`` với ``n`` chữ số thập phân (``None``: giữ nguyên), nửa làm tròn ra xa 0, dấu phẩy; ``dau``: ghi cả dấu +."""
    x = Decimal(repr(x))
    if n is not None:
        x = x.quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)
    s = f"{abs(x):f}".replace(".", ",")
    return s if x == 0 else ("+" if dau and x > 0 else "−" if x < 0 else "") + s


def khoang(ci, dau=False):
    return f"[{so_vn(ci[0], 4, dau)}; {so_vn(ci[1], 4, dau)}]"


def bang(dau, can, dong):
    return "\n".join(["| " + " | ".join(dau) + " |", "|" + "|".join(can) + "|"] +
                     ["| " + " | ".join(d) + " |" for d in dong])


def ten_pp(m):
    return "H3 (RRF)" if m == "H3" else m


def ten_cap(cap, c):
    return f"{cap.replace('H3', 'H3 (RRF)')} ({c})"


def bang_pp(d, t):
    x = d["kiem_thu"][t]["phuong_phap"]
    return bang(["Phương pháp", f"Tham số đã khoá (tập {TEN[t].lower()})", "nDCG@10", "P@10", "R@100", "CI 95% của nDCG@10"],
                ["---", "---"] + ["---:"] * 4,
                [[ten_pp(m), d["tham_so"][t][m]] + [so_vn(x[m][c]["tb"], 4) for c in ("nDCG@10", "P@10", "R@100")] +
                 [khoang(x[m]["nDCG@10"]["ci"])] for m in MA])


def bang_cap(d, t, ho):
    dong = []
    for cap, x in d["kiem_thu"][t]["cap"].items():
        if x["ho"] == ho:
            s = x["so_sanh"][x["chi_so"]]
            dong.append([ten_cap(cap, x["chi_so"]), so_vn(s["chenh"], 4, True), khoang(s["ci"], True), so_vn(s["p"], 4),
                         so_vn(x["p_holm"], 4), f"**{x['ket_luan']}**"])
    ten = f"Cặp {'so sánh' if ho == 'ho_chinh' else 'bổ trợ'}, tập {TEN[t].lower()}"
    return bang([ten, "Chênh lệch", "CI 95% theo cụm", "p hoán vị", "p sau Holm", "Kết luận"],
                ["---"] + ["---:"] * 4 + ["---"], dong)


GIA_THUYET = {"T2 − T1": "Giả thuyết H2a: BM25 hơn TF-IDF", "T2 − L1": "Giả thuyết H2b: LSA thuần kém BM25",
              "H2 − T2": "Giả thuyết H3: kết hợp tăng R@100 mà không giảm nDCG@10 quá 0,005",
              "H2 − H1": "Đóng góp của BM25 trong cấu hình kết hợp", "CA1 − L1": "Bổ trợ: CA1 hơn LSA gốc",
              "CA2 − T2": "Bổ trợ: BM25 + CA hơn BM25"}


def bang_gia_thuyet(d):
    def o(t, cap):
        x = d["kiem_thu"][t]
        them = ""
        if cap == "H2 − T2":
            them = f"; điều kiện nDCG@10 {'thoả' if x['dieu_kien_H3']['dat'] else 'không thoả'}"
        elif cap == "T2 − L1" and d["tham_so"][t]["L1"] == f"*k* = {K_BIEN}":
            them = f"; chỉ áp dụng cho *k* ≤ {K_BIEN}"
        return f"**{x['cap'][cap]['ket_luan']}**" + them

    return bang(["Giả thuyết", "Cặp"] + [f"Tập {TEN[t].lower()}" for t in TAP], ["---"] * 4,
                [[ten, ten_cap(cap, d["kiem_thu"]["chinh"]["cap"][cap]["chi_so"])] + [o(t, cap) for t in TAP]
                 for cap, ten in GIA_THUYET.items()])


def bang_dieu_kien(d):
    dong = []
    for t in TAP:
        s, dk = d["kiem_thu"][t]["cap"]["H2 − T2"]["so_sanh"]["nDCG@10"], d["kiem_thu"][t]["dieu_kien_H3"]
        dong.append([TEN[t], so_vn(s["chenh"], 4, True), khoang(s["ci"], True), so_vn(dk["nguong"], 4),
                     so_vn(dk["can_duoi_ci_H2_tru_T2_nDCG@10"] - dk["nguong"], 4, True), "thoả" if dk["dat"] else "không thoả"])
    return bang(["Điều kiện của giả thuyết H3", "H2 − T2 (nDCG@10)", "CI 95% theo cụm", "Ngưỡng của cận dưới",
                 "Cận dưới − ngưỡng", "Điều kiện"], ["---"] + ["---:"] * 4 + ["---"], dong)


def bang_mach(d):
    buoc = (("Mốc so sánh", "T2"), ("LSA gốc", "L1"), ("Đổi ma trận trước SVD", "CA1"), ("Kết hợp với TF-IDF", "H1"),
            ("Kết hợp với BM25, tuyến tính", "H2"), ("Kết hợp với BM25, RRF", "H3"), ("Đổi ma trận và kết hợp với BM25", "CA2"))
    dong = []
    for ten, m in buoc:
        o = [ten, ten_pp(m)]
        for t in TAP:
            x = d["kiem_thu"][t]["phuong_phap"]
            for c in HAI:
                v, g = x[m][c]["tb"], x["L1"][c]["tb"]
                o.append(so_vn(v, 4) + ("" if m == "L1" else f" ({so_vn(v - g, 4, True)})"))
        dong.append(o)
    return bang(["Bước", "Phương pháp"] + [f"{TEN[t]}: {c}" for t in TAP for c in HAI], ["---", "---"] + ["---:"] * 4, dong)


def o_ss(s, p=True):
    return f"{so_vn(s['chenh'], 4, True)} {khoang(s['ci'], True)}" + (f"; p = {so_vn(s['p'], 4)}" if p else "")


def bang_kem(d):
    dong = []
    for t in TAP:
        for cap, x in d["kiem_thu"][t]["cap"].items():
            dong.append([TEN[t], cap] + [f"**{o_ss(x['so_sanh'][c])}**" if c == x["chi_so"] else o_ss(x["so_sanh"][c])
                                         for c in ("nDCG@10", "P@10", "R@100")])
    return bang(["Tập", "Cặp", "nDCG@10", "P@10", "R@100"], ["---"] * 2 + ["---:"] * 3, dong)


def bang_t3(d):
    return bang(["T3", "Tham số đã khoá", "nDCG@10", "P@10", "R@100", "CI 95% của nDCG@10"], ["---", "---"] + ["---:"] * 4,
                [[TEN[t], d["tham_so"][t]["T3"]] +
                 [so_vn(d["kiem_thu"][t]["phuong_phap"]["T3"][c]["tb"], 4) for c in ("nDCG@10", "P@10", "R@100")] +
                 [khoang(d["kiem_thu"][t]["phuong_phap"]["T3"]["nDCG@10"]["ci"])] for t in TAP])


def bang_rieng(d):
    return bang(["Báo riêng", "Tập", "nDCG@10", "R@100"], ["---", "---", "---:", "---:"],
                [[cap.replace("H3", "H3 (RRF)"), TEN[t]] + [o_ss(d["kiem_thu"][t]["bao_rieng"][cap][c]) for c in HAI]
                 for cap in ("T3 − T2", "H3 − T2", "L2 − L1") for t in TAP])


def bang_e1(d):
    dong = []
    for t in TAP:
        x = d["kiem_thu"][t]
        for m, ten in (("T2_co_dinh", "T2"), ("L1_chon", "L1, *k* chọn riêng"), ("L1_k100", "L1, *k* = 100"), ("H2_co_dinh", "H2")):
            if m == "L1_chon":
                a, b = x["E1"]["tieu_de"]["L1_k"], x["E1"]["tieu_de_tom_tat"]["L1_k"]
                ten += f" ({a} và {b})" if a != b else f" ({a})"
            for c in HAI:
                dong.append([TEN[t], ten, c, so_vn(x["E1"]["tieu_de"][m][c], 4), so_vn(x["E1"]["tieu_de_tom_tat"][m][c], 4),
                             o_ss(x["bao_rieng"][f"E1 {m}"][c])])
    return bang(["Tập", "E1", "Chỉ số", "Chỉ tiêu đề", "Tiêu đề kèm tóm tắt", "Có tóm tắt − chỉ tiêu đề"],
                ["---"] * 3 + ["---:"] * 3, dong)


def bang_h2c(d):
    """T2 − L1 có dấu ở từng chế độ, và mức LSA cải thiện so với BM25 = (T2 − L1) chỉ tiêu đề − (T2 − L1) kèm tóm tắt."""
    dong = []
    for m, ten in (("L1_chon", "*k* chọn riêng (phương án chính)"), ("L1_k100", "*k* = 100 (độ nhạy)")):
        for t in TAP:
            x = d["kiem_thu"][t]
            for c in HAI:
                a, b = (x["E1"][cd]["T2_co_dinh"][c] - x["E1"][cd][m][c] for cd in ("tieu_de", "tieu_de_tom_tat"))
                dong.append([ten, TEN[t], c, so_vn(a, 4, True), so_vn(b, 4, True), o_ss(x["bao_rieng"][f"E1 H2c {m}"][c])])
    return bang(["L1", "Tập", "Chỉ số", "T2 − L1, chỉ tiêu đề", "T2 − L1, kèm tóm tắt",
                 "Mức LSA cải thiện so với BM25 khi thêm tóm tắt"], ["---"] * 3 + ["---:"] * 3, dong)


def bang_p1(d):
    dong = []
    for t in TAP:
        x = d["kiem_thu"][t]
        for m, ten in (("T1", "T1"), ("T2_co_dinh", "T2"), ("L1_co_dinh", "L1, *k* = 100"), ("H2_co_dinh", "H2")):
            for c in HAI:
                dong.append([TEN[t], ten, c, so_vn(x["P1"][m]["stem"][c], 4), so_vn(x["P1"][m]["khong_stem"][c], 4),
                             o_ss(x["bao_rieng"][f"P1 {m}"][c])])
    return bang(["Tập", "P1", "Chỉ số", "Có stemming", "Không stemming", "Không − có"], ["---"] * 3 + ["---:"] * 3, dong)


def bang_phat_trien(d, t):
    dong = []
    for m in (*MA, "T3"):
        o = [ten_pp(m)]
        for c in HAI:
            a, b = (d[p][t]["phuong_phap"][m][c]["tb"] for p in ("phat_trien", "kiem_thu"))
            o += [so_vn(a, 4), so_vn(b, 4), so_vn(b - a, 4, True)]
        dong.append(o)
    return bang([f"Tập {TEN[t].lower()}"] + [f"{c}{x}" for c in HAI for x in (", phát triển", ", kiểm thử", ": chênh")],
                ["---"] + ["---:"] * 6, dong)


def bang_ket_luan(d):
    dong = []
    for t in TAP:
        for cap in d["kiem_thu"][t]["cap"]:
            o = [TEN[t], ten_cap(cap, d["kiem_thu"][t]["cap"][cap]["chi_so"])]
            for p in ("phat_trien", "kiem_thu"):
                x = d[p][t]["cap"][cap]
                o += [o_ss(x["so_sanh"][x["chi_so"]], p=False), so_vn(x["p_holm"], 4), x["ket_luan"]]
            dong.append(o)
    return bang(["Tập", "Cặp", "Phát triển: chênh, CI 95%", "p sau Holm", "Quy tắc cho ra", "Kiểm thử: chênh, CI 95%",
                 "p sau Holm", "Kết luận"],
                ["---", "---", "---:", "---:", "---", "---:", "---:", "---"], dong)


def mu(x):
    """Số nhỏ dạng khoa học, ví dụ 5,1 × 10⁻⁵."""
    if x == 0:
        return "0"
    a, b = f"{x:.1e}".split("e")
    return f"{a.replace('.', ',')} × 10{str(int(b)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"


def bang_doi_chieu(d):
    return bang(["Nhóm số tính lại từ csv", "Số ô (hai tập)", "Dung sai", "Lệch lớn nhất", "Số ô khác khi làm tròn 4 chữ số",
                 "Kết quả"], ["---"] + ["---:"] * 4 + ["---"],
                [[ten, str(n["so_o"]), mu(n["dung_sai"]) if n["dung_sai"] else "phải trùng", mu(n["lech_lon_nhat"]),
                  "–" if n["so_o_lam_tron_khac"] is None else str(n["so_o_lam_tron_khac"]),
                  "khớp" if n["khop"] else "LỆCH"] for ten, n in d["doi_chieu"]["nhom"].items()])


def moi_bang(d):
    return [bang_doi_chieu(d), *(b for t in TAP for b in (bang_pp(d, t), bang_cap(d, t, "ho_chinh"), bang_cap(d, t, "ho_bo_tro"))),
            bang_gia_thuyet(d), bang_dieu_kien(d), bang_mach(d), bang_kem(d), bang_t3(d), bang_rieng(d), bang_e1(d), bang_h2c(d), bang_p1(d),
            bang_phat_trien(d, "chinh"), bang_phat_trien(d, "mo_rong"), bang_ket_luan(d)]


# --------------------------------------------------------------------------- kiểm báo cáo

BANG_MO_TA = ("| Tên trùng | Giả thuyết | Phương pháp |", "| Bằng chứng | Nơi ghi |")
SO_QUY_TAC = {"0,005"}       # ngưỡng ghi ở đề cương 5.3, không phải số đo
SO_4 = re.compile(r"(?<![\d,.])\d+,\d{3,}(?!\d)")


def bang_trong(van_ban):
    """Các khối dòng liên tiếp bắt đầu bằng ``|``."""
    return [k.strip("\n") for k in re.findall(r"(?:^\|.*(?:\n|\Z))+", van_ban, re.M)]


def kiem(d, van_ban):
    """Danh sách chỗ báo cáo khác số gốc: bảng thiếu hoặc lệch, và số từ 3 chữ số thập phân không có trong bảng nào."""
    can, loi = moi_bang(d), []
    co = [b for b in bang_trong(van_ban) if b.split("\n")[0] not in BANG_MO_TA]
    loi += [f"báo cáo khác số gốc: {b.splitlines()[0]}" for b in co if b not in can]
    loi += [f"thiếu hoặc lệch trong báo cáo: {b.splitlines()[0]}" for b in can if b not in co]
    dong = set("\n".join(can).split("\n"))
    trong_bang = set(SO_4.findall("\n".join(can))) | SO_QUY_TAC
    loi += [f"số trong lời văn không có trong bảng: {x}" for d_ in van_ban.split("\n") if d_ not in dong
            for x in SO_4.findall(d_) if x not in trong_bang]
    return loi


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    D = tong_hop()
    if "--kiem" in sys.argv[1:]:
        LOI = kiem(D, BAO_CAO.read_text(encoding="utf8"))
        # Json tổng hợp đã ghi cũng phải trùng số vừa tính.
        if not RA.exists() or doc_json(RA) != json.loads(json.dumps(D)):
            LOI.append(f"{RA.name} khác số vừa tính lại")
        print("\n".join(LOI) or f"{len(moi_bang(D))} bảng, số trong lời văn và {RA.name}: trùng khớp")
        raise SystemExit(1 if LOI else 0)
    ghi_json(D, RA)
    print("\n\n".join(moi_bang(D)))
    print("\n" + json.dumps({k: D[k] for k in ("bang_chung", "doi_chieu", "doi_seed", "kho_chung")}, ensure_ascii=False, indent=1))
    raise SystemExit(0 if D["doi_chieu"]["tat_ca_khop"] else 1)
