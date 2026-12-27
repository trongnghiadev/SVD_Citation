"""Gom số cho phân tích lỗi và câu trả lời RQ1–RQ4 (ngày 21; đề cương 1.3, 5.7, 5.8). **Không chấm lại gì.**

Chỉ đọc các file đã ghi: csv và json của tập kiểm thử (``results/kiem_thu/``), csv và json của tập phát triển
(``results/l1``, ``results/ca``), các phép đo thuật toán (N1, N2, N4 hướng 2, N5, N9) và hai đầu ra của ngày 21
(``phan_tich_loi.json``, ``chieu_an.json``). Phần tính mới chỉ gồm:

1. chênh theo truy vấn giữa hai *k* trên tập phát triển, CI 95% bootstrap theo cụm tạp chí (``chenh_theo_k``);
2. chênh trên nhóm tiêu đề tiếng Đức và phần còn lại (``tieng_duc``). Nhóm này lập **sau khi** đã đọc danh sách 10 truy
   vấn thắng nhiều nhất, bằng cách đọc tiêu đề (``tieu_de_tieng_duc.csv``), nên chỉ là mô tả;
3. R@100 trung bình của từng phương pháp theo ba nhóm của tỉ lệ bài liên quan không có từ chung, và theo ba nhóm điểm
   của T2 (``theo_nhom``);
4. bộ nhớ của biểu diễn khi chấm, từ kích thước mảng float64.

Chạy: ``python results/phan_tich/_tra_loi_cau_hoi.py`` ghi ``tra_loi_cau_hoi.json`` và in bảng; ``--kiem`` so
report/23 với số gốc, không ghi gì (mã thoát 1 nếu lệch). ``--kiem`` so nguyên khối mọi bảng số; với lời văn chỉ kiểm mỗi số
từ 3 chữ số thập phân có xuất hiện trong một bảng nào đó, không kiểm số có dùng đúng ý hay không. ``--kiem`` cũng báo mọi dẫn "mục x.y" của chương này mà không có đề mục.
"""
import csv
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GOC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _phan_tich_loi as ptl  # noqa: E402

KQ = GOC / "results"
O = KQ / "phan_tich"
RA = O / "tra_loi_cau_hoi.json"
BAO_CAO = GOC / "report/23_phan_tich_va_tra_loi_cau_hoi.md"
TAP, TEN = ptl.TAP, {"chinh": "Chính", "mo_rong": "Mở rộng"}
CAP = [f"{a} − {b}" for a, b in ptl.CAP]
HAI = ("nDCG@10", "R@100")
CAC_K = (100, 200, 300, 500, 800)
TEN_DD = {"so_tu": "Số từ của truy vấn", "so_tu_vang": "Số từ không có trong kho", "idf_tb": "idf trung bình", "idf_max": "idf cao nhất",
          "so_lien_quan": "Số bài liên quan", "tu_chung_tb": "Số từ chung trung bình", "ti_le_khong_chung": "Tỉ lệ không có từ chung"}
SO_LE = {"so_tu": 1, "so_tu_vang": 1, "idf_tb": 2, "idf_max": 2, "so_lien_quan": 1, "tu_chung_tb": 2, "ti_le_khong_chung": 2}
NGUONG_4B = 0.002


def doc_json(f):
    with open(f, encoding="utf8") as g:
        return json.load(g)


# --------------------------------------------------------------------------- phần tính mới

def chenh_theo_k(f, mau, k1, k2, chi_so):
    """Chênh trung bình (cột ở ``k1`` trừ cột ở ``k2``) và CI theo cụm. ``mau``: tên cột, ví dụ ``L1_k{k}_50_{c}``."""
    with open(f, encoding="utf8", newline="") as g:
        dong = list(csv.DictReader(g))
    x, y = (np.array([float(d[mau.format(k=k, c=chi_so)]) for d in dong]) for k in (k1, k2))
    return ptl.tb_ci(x - y, np.array([d["nhan"] for d in dong]))


def tach_nhom(d, nhan, trong):
    """Chênh trung bình của nhóm ``trong`` (không CI: quá ít truy vấn) và của phần còn lại (kèm CI)."""
    trong = np.asarray(trong)
    return {"trong": {"n": int(trong.sum()), "tb": float(d[trong].mean()), "thang": int((d[trong] > 0).sum()), "thua": int((d[trong] < 0).sum())},
            "ngoai": {"n": int((~trong).sum()), **ptl.tb_ci(d[~trong], nhan[~trong])}, "tat_ca": float(d.mean())}


def mat_na(ds, t, doi):
    """Truy vấn nào của tập ``t`` nằm trong danh sách ``ds`` gồm các cặp (tập, DOI)."""
    return np.array([(t, x) in ds for x in doi])


def theo_nhom(x, cs, a="CA1", moc=("L1", "T2")):
    """Ba nhóm theo ``x``: trung bình từng phương pháp của ``cs`` và số lần ``a`` hơn, kém từng mốc."""
    g, bien = ptl.ba_nhom(x)
    ra = []
    for j in range(3):
        i = g == j
        ra.append({"n": int(i.sum()), **{m: float(v[i].mean()) for m, v in cs.items()},
                   "hon_kem": {m: [int((d > 0).sum()), int((d < 0).sum())] for m in moc for d in [ptl.chenh_truy_van(cs[a][i], cs[m][i])]}})
    return {"bien": bien, "nhom": ra}


def ba_luot_ca(t, ca):
    """Thời gian (s) và số bước GKL của SVD *k* = 800 cho LSA và CA ở ba lượt chạy cùng mã: hai lượt của ngày 15 (lượt đầu chỉ
    còn trong report/15) và lượt của ``_chieu_an.py``."""
    van = next((GOC / "report").glob("15_*.md")).read_text(encoding="utf8")
    m = re.search(r"cho (\d+) s / (\d+) s \(chính\) và (\d+) s / (\d+) s \(mở rộng\)", van)
    x = [float(v) for v in m.groups()][:2] if t == "chinh" else [float(v) for v in m.groups()][2:]
    log = [json.loads(v) for v in re.findall(r"^  SVD(?: CA)? (\{.*\})$", (O / "_chieu_an.log").read_text(encoding="utf8"), re.M)]
    log = log[:2] if t == "chinh" else log[2:]
    return [{"luot": "Lượt đầu, chương 15", "s": x, "buoc": None},
            {"luot": "Lượt cuối, chương 15 (`ca_phat_trien.json`)", **{k: [ca[t][v][c] for v in ("svd_lsa", "svd_ca")] for k, c in (("s", "thoi_gian_s"), ("buoc", "so_buoc"))}},
            {"luot": "Lượt của chương này (`_chieu_an.log`)", "s": [v["thoi_gian_s"] for v in log], "buoc": [v["so_buoc"] for v in log]}]


def bo_nho_mib(so_hang, k, byte=8):
    return so_hang * k * byte / 2**20


def tong_hop():
    kt, pl = doc_json(KQ / "kiem_thu/tong_hop_kiem_thu.json"), doc_json(O / "phan_tich_loi.json")
    l1, ca = doc_json(KQ / "l1/l1_phat_trien.json")["ket_qua_that"], doc_json(KQ / "ca/ca_phat_trien.json")["ket_qua"]
    ca_an, n1, n2 = doc_json(O / "chieu_an.json")["tap"], doc_json(KQ / "n1/n1.json"), doc_json(KQ / "n2/n2.json")
    h2, n5, n9 = doc_json(KQ / "n4/huong2.json")["truy_hoi_tap_chinh"], doc_json(KQ / "n5/n5.json"), doc_json(KQ / "n9/n9.json")
    khoa = doc_json(GOC / "configs/khoa.json")
    with open(O / "tieu_de_tieng_duc.csv", encoding="utf8", newline="") as g:
        duc = {(d["tap"], d["doi"]) for d in csv.DictReader(g)}
    ra = {"loi": pl["tap"], "chieu": {}, "tieng_duc": {}, "tieng_duc_tb": {}, "theo_khong_chung": {}, "theo_t2": {}, "ba_luot": {}, "rq1": {}, "chat_luong": {}, "bo_nho": {}, "svd_k800_s": {}}
    for t in TAP:
        diem = ptl.doc_diem(t)
        doi, _, dd = ptl.doc_dac_diem(t)
        trong = mat_na(duc, t, doi)
        if trong.sum() != sum(x[0] == t for x in duc):
            raise SystemExit(f"{t}: có DOI trong tieu_de_tieng_duc.csv không phải truy vấn của tập")
        ra["tieng_duc"][t] = {cs: {f"{a} − {b}": tach_nhom(ptl.chenh_truy_van(diem["cs"][a][cs], diem["cs"][b][cs]), diem["nhan"], trong) for a, b in ptl.CAP} for cs in ptl.CS}
        ra["tieng_duc_tb"][t] = {cs: {m: float(x[cs][trong].mean()) for m, x in diem["cs"].items()} for cs in ptl.CS}
        for cs, y in ra["tieng_duc"][t].items():
            for c, x in y.items():
                ds = pl["tap"][t]["cap"][c][cs]["danh_sach"]
                x["trong_top10"] = {h: sum((t, q["doi"]) in duc for q in ds[h]) for h in ("thang", "thua")}
        r100 = {m: x["R@100"] for m, x in diem["cs"].items()}
        ra["theo_khong_chung"][t] = theo_nhom(dd["ti_le_khong_chung"], r100)
        ra["theo_t2"][t] = theo_nhom(r100["T2"], r100)
        ra["ba_luot"][t] = ba_luot_ca(t, ca)
        ra["chieu"][t] = ca_an[t]["chieu"]
        nl = {d["k"]: d for d in l1[t]["nguong_50"]["svd"]["nang_luong_va_sai_so"]}
        # sai số tính lại từ 800 giá trị kỳ dị của chieu_an.json phải trùng json của L1
        s2 = np.cumsum(np.square(ca_an[t]["sigma"]["L1"])) / ca_an[t]["fro2_tf_idf"]
        for k in CAC_K:
            assert abs(np.sqrt(1 - s2[k - 1]) - nl[k]["sai_so_F_tuong_doi"]) < 1e-9
        f_l1, f_ca = KQ / f"l1/theo_truy_van_{t}_phat_trien.csv", KQ / f"ca/theo_truy_van_{t}_phat_trien.csv"
        ra["rq1"][t] = {"theo_k": [{"k": k, "sai_so_F": nl[k]["sai_so_F_tuong_doi"], "L1": {c: ca[t][f"L1_k{k}"][c] for c in HAI},
                                    "CA1": {c: ca[t][f"CA1_k{k}"][c] for c in HAI}} for k in CAC_K],
                        "chenh": {m: {f"{k} − 800": {c: chenh_theo_k(f, mau, k, 800, c) for c in HAI} for k in (100, 300)}
                                  for m, f, mau in (("L1", f_l1, "L1_k{k}_50_{c}"), ("CA1", f_ca, "CA1_k{k}_{c}"))}}
        ra["chat_luong"][t] = {m: {c: x[c]["tb"] for c in HAI} for m, x in kt["kiem_thu"][t]["phuong_phap"].items()}
        ra["svd_k800_s"][t] = {"L1": ca[t]["svd_lsa"]["thoi_gian_s"], "CA1": ca[t]["svd_ca"]["thoi_gian_s"]}
        n, m = ca[t]["svd_ca"]["kich_thuoc"]
        k = {x: khoa["cau_hinh"][t][x]["k"] for x in ("L1", "H2", "CA1", "CA2")}
        ra["bo_nho"][t] = {"so_tai_lieu": n, "so_tu": m, "k": k, "bm25": n5[t]["khoa"]["bo_nho"]["100"]["W_bm25_csr_MiB"],
                           **{x: [bo_nho_mib(n, k[x]), bo_nho_mib(m, k[x])] for x in k}}
        for kk, x in n5[t]["khoa"]["bo_nho"].items():      # công thức kích thước phải khớp số đã ghi ở N5
            assert abs(bo_nho_mib(n, int(kk)) - x["toa_do_tai_lieu_MiB"]) < 0.006 and abs(bo_nho_mib(m, int(kk)) - x["U_k_MiB"]) < 0.006
    ra["cap"] = {t: {c: {"chi_so": x["chi_so"], "ho": x["ho"], "p_holm": x["p_holm"], "ket_luan": x["ket_luan"], **{y: x["so_sanh"][y] for y in HAI}}
                     for c, x in kt["kiem_thu"][t]["cap"].items()} for t in TAP}
    ra["dieu_kien_H3"] = {t: kt["kiem_thu"][t]["dieu_kien_H3"] for t in TAP}
    ra["e1"] = {t: kt["kiem_thu"][t]["E1"] for t in TAP}
    ra["h2c"] = {t: {m: kt["kiem_thu"][t]["bao_rieng"][f"E1 H2c {m}"] for m in ("L1_chon", "L1_k100")} for t in TAP}
    x0, x1 = n2["seed_0"]["khong"], n2["seed_0"]["co"]
    ra["h4a"] = {ten: {"thoi_gian_s": x["thoi_gian_s"], "mat_truc_giao": x["mat_truc_giao_cuoi"], "vuot_can_eps": x["buoc_vuot_can_eps"], "vuot_0_1": x["buoc_vuot_0_1"],
                       **{f"b{b}": [x[f"ma_tai_{b}"]["sigma_that_tim_duoc"], x[f"ma_tai_{b}"]["ban_sao"]] for b in (400, 1000)}} for ten, x in (("khong", x0), ("co", x1))}
    phu = n2["khong_tai_truc_giao_seed_phu"]
    ra["h4a"]["seed_phu"] = {"seed": [x["seed"] for x in phu], "ban_sao": [x["ma_tai_1000"]["ban_sao"] for x in phu], "dung": [x["ma_tai_1000"]["sigma_that_tim_duoc"] for x in phu]}
    s0 = h2["thuat_toan"]["S0"]
    ra["h4b"] = {"S0_s": s0["thoi_gian_s"]["tung_lan"][0], "thuat_toan": {
        ten: {"s": x["thoi_gian_s"]["trung_vi"], "nhanh": x["nhanh_hon_S0_mot_lan"], "sigma": x["sai_so_sigma_so_voi_S0"]["trung_binh"],
              **{m: {c: [x[m][c][y] - s0[m][c] for y in ("trung_binh", "min", "max")] for c in HAI} for m in ("L1", "H2")},
              "dat": [x["dat_nguong_0_002_L1"], x["dat_nguong_0_002_H2"]]} for ten, x in h2["thuat_toan"].items() if ten != "S0"}}
    c1 = n1["chinh"]
    ra["h4b"]["n1"] = {k: {"S0": c1["S0"]["thoi_gian_s"]["trung_vi"], **{a: c1[k][a]["thoi_gian_s"]["trung_vi"] for a in ("S2_tai_truc_giao", "S4_arpack")}} for k in ("k100", "k300")}
    ra["n5"] = {t: {ten: {"s": x["thoi_gian_svd_s"]["trung_vi"], "dat": [x["dat_nguong_L1_moi_seed"], x["dat_nguong_H2_moi_seed"]],
                          **{c: x["L1"][c]["chenh_min"] for c in HAI if "chenh_min" in x["L1"][c]}} for ten, x in n5[t]["bien_the"].items()} for t in TAP}
    ra["n5_svd_khoa_s"] = {t: n5[t]["khoa"]["thoi_gian_svd_lsa_k800_s"] for t in TAP}
    ra["n5_bo_nho_nen"] = {t: [n5[t]["khoa"]["bo_nho"][k]["toa_do_tai_lieu_MiB"], n5[t]["chi_nen"]["bo_nho"][k]["toa_do_tai_lieu_MiB"]] for t, k in (("chinh", "100"), ("mo_rong", "800"))}
    ra["n5_chenh_nen"] = {t: {c: n5[t]["chi_nen"]["L1"][c]["chenh_min"] for c in HAI} for t in TAP}
    ra["h4c"] = {k: {"du_s": n9[k]["khong_gop"]["thoi_gian_trung_vi_s"], "gop_s": n9[k]["gop"]["thoi_gian_trung_vi_s"], "lech": n9[k]["so_sanh"]["lech_sigma_lon_nhat"],
                     "ti_le": n9[k]["so_sanh"]["ti_le_thoi_gian_du_tren_gop"], "top10": n9[k]["so_sanh"]["top10"]["cung_tap"]} for k in ("k10", "k100")}
    mt = n9["k100"]["ma_tran"]
    ra["h4c"]["ma_tran"] = {k: mt[k] for k in ("dong_khong_gop", "so_hang", "csr_khong_gop_gb", "csr_gop_mb")}
    return json.loads(json.dumps(ra))


# --------------------------------------------------------------------------- bảng

def so_vn(x, n=None, dau=False):
    """``x`` với ``n`` chữ số thập phân, nửa làm tròn ra xa 0, dấu phẩy; ``dau``: ghi cả dấu +."""
    x = Decimal(repr(x))
    if n is not None:
        x = x.quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)
    s = f"{abs(x):f}".replace(".", ",")
    return s if x == 0 else ("+" if dau and x > 0 else "−" if x < 0 else "") + s


def khoang(ci, n=4):
    return f"[{so_vn(ci[0], n, True)}; {so_vn(ci[1], n, True)}]"


def tb_khoang(x, n=4):
    return f"{so_vn(x['tb'] if 'tb' in x else x['chenh'], n, True)} {khoang(x['ci'], n)}"


def mu(x, n=1):
    """Dạng khoa học: 2,9·10⁻¹⁵."""
    a, b = f"{x:.{n}e}".split("e")
    return f"{a.replace('.', ',')}·10{str(int(b)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"


def nguyen(x):
    return f"{int(x):,}".replace(",", ".")


def giay(x):
    return f"{nguyen(round(x))} s" if x >= 100 else f"{so_vn(x, 1 if x >= 10 else 2)} s"


def bang(dau, can, dong):
    return "\n".join(["| " + " | ".join(dau) + " |", "|" + "|".join(can) + "|"] + ["| " + " | ".join(d) + " |" for d in dong])


def rut_gon(x, n):
    x = " ".join(x.split()).replace("|", "/").replace("<", "&lt;")
    return x if len(x) <= n else x[:n].rstrip() + "…"


HO = {"ho_chinh": "cặp chính", "ho_bo_tro": "cặp bổ trợ"}


def muc(cap, c, cs):
    """Mức bằng chứng của chỉ số ``cs`` ở cặp ``c`` trên tập kiểm thử: chỉ chỉ số đã khai báo của cặp mới là kiểm định."""
    x = cap.get(c)
    if x is None or x["chi_so"] != cs:
        return "mô tả"
    return f"kiểm định, {HO[x['ho']]} (m = {sum(y['ho'] == x['ho'] for y in cap.values())})"


def bang_dem(d):
    dong = []
    for c in CAP:
        for cs in ("R@100", "nDCG@10"):
            for t in TAP:
                x = d["loi"][t]["cap"][c][cs]
                e, tc = x["dem"], x["dem"]["tap_chi"]
                dong.append([c, cs, TEN[t], str(e["thang"]), str(e["hoa"]), str(e["thua"]), so_vn(e["tb_khi_thang"], 4, True), so_vn(e["tb_khi_thua"], 4, True),
                             f"{tc['duong']} / {tc['khong']} / {tc['am']}", tb_khoang(x["chenh"])])
    return bang(["Cặp", "Chỉ số", "Tập", "Thắng", "Hoà", "Thua", "TB khi thắng", "TB khi thua", "Tạp chí +/0/−", "Chênh trung bình [CI 95%]"],
                ["---"] * 3 + ["---:"] * 7, dong)


def bang_cuc_tri(d, c, cs="R@100"):
    """Trung vị đặc điểm của 10 ca thắng nhiều nhất, 10 ca thua nhiều nhất và toàn bộ truy vấn."""
    N = [(t, h) for t in TAP for h in ("thang", "thua", "toan_bo")]
    x = {(t, h): d["loi"][t]["cap"][c][cs]["nhom"][h] for t, h in N}
    dong = [[TEN_DD[k], *(so_vn(x[i]["trung_vi"][k], SO_LE[k]) for i in N)] for k in TEN_DD]
    dong.append(["Số tạp chí", *(str(x[i]["so_tap_chi"]) for i in N)])
    pp = [m for m in ("T2", "L1", "H2", "CA1") if m in c.split(" − ") or m in ("T2", "L1")]
    dong += [[f"{cs} trung bình của {m}", *(so_vn(x[i]["chi_so_tb"][m][cs], 4) for i in N)] for m in pp]
    dong.append([f"Chênh {cs} trung bình", *(so_vn(x[i]["chenh_tb"], 4, True) for i in N)])
    return bang([f"{c}, {cs}", *(f"{TEN[t]}: {n}" for t in TAP for n in ("10 thắng", "10 thua", "toàn bộ"))], ["---"] + ["---:"] * 6, dong)


def bang_danh_sach(d, t, c="H2 − T2", cs="R@100"):
    a, b = c.split(" − ")
    dong = [[so_vn(q["chenh"], 4, True), f"{so_vn(q[b], 4)} → {so_vn(q[a], 4)}", so_vn(q["so_tu"], 0), so_vn(q["idf_tb"], 2), so_vn(q["so_lien_quan"], 0),
             so_vn(q["ti_le_khong_chung"], 2), rut_gon(q["tap_chi"], 40), rut_gon(q["tieu_de"], 90)]
            for h in ("thang", "thua") for q in d["loi"][t]["cap"][c][cs]["danh_sach"][h]]
    return bang([f"{TEN[t]}: chênh", f"{b} → {a}", "Số từ", "idf TB", "Bài liên quan", "Không từ chung", "Tạp chí", "Tiêu đề"], ["---:"] * 6 + ["---"] * 2, dong)


def bang_ba_nhom(d, c="H2 − T2", cs="R@100"):
    dong = []
    for k in TEN_DD:
        for t in TAP:
            x = d["loi"][t]["cap"][c][cs]["theo_nhom"][k]
            b = [so_vn(v, SO_LE[k]) for v in x["bien"]]
            dong.append([TEN_DD[k], TEN[t], f"{b[0]}; {b[1]}", *(f"{tb_khoang(g)} (n = {g['n']})" if g["n"] else "–" for g in x["nhom"])])
    return bang([f"{c}, {cs}", "Tập", "Hai biên", "Nhóm thấp", "Nhóm giữa", "Nhóm cao"], ["---"] * 3 + ["---:"] * 3, dong)


def bang_spearman(d, cs="R@100"):
    dong = [[TEN_DD[k], *(f"{so_vn(x['rho'], 2, True)} {khoang(x['ci'], 2)}" for c in CAP for t in TAP for x in [d["loi"][t]["cap"][c][cs]["spearman"][k]])] for k in TEN_DD]
    return bang([f"ρ với chênh {cs}", *(f"{c}, {TEN[t].lower()}" for c in CAP for t in TAP)], ["---"] + ["---:"] * 6, dong)


PP4 = ("T2", "L1", "H2", "CA1")


def ten_nhom(bien, n):
    a, b = (so_vn(v, n) for v in bien)
    return f"≤ {a}", f"{a}–{b}", f"> {b}"


def bang_khong_chung(d):
    dong = [[TEN[t], ten, str(g["n"]), *(so_vn(g[m], 4) for m in PP4), *(so_vn(g[m] / g["T2"], 2) for m in PP4[1:])]
            for t in TAP for x in [d["theo_khong_chung"][t]] for ten, g in zip(ten_nhom(x["bien"], 2), x["nhom"])]
    return bang(["Tập", "Tỉ lệ bài liên quan không có từ chung", "n", *PP4, "L1/T2", "H2/T2", "CA1/T2"], ["---"] * 2 + ["---:"] * 8, dong)


def bang_theo_t2(d):
    dong = [[TEN[t], ten, str(g["n"]), *(so_vn(g[m], 4) for m in PP4), *(" / ".join(map(str, g["hon_kem"][m])) for m in ("L1", "T2"))]
            for t in TAP for x in [d["theo_t2"][t]] for ten, g in zip(ten_nhom(x["bien"], 4), x["nhom"])]
    return bang(["Tập", "R@100 của T2", "n", *PP4, "CA1 hơn / kém L1", "CA1 hơn / kém T2"], ["---"] * 2 + ["---:"] * 7, dong)


def bang_tieng_duc(d, cs="R@100"):
    dong = []
    for c in CAP:
        for t in TAP:
            x = d["tieng_duc"][t][cs][c]
            i, o, v = x["trong"], x["ngoai"], x["trong_top10"]
            dong.append([c, TEN[t], f"{i['n']}", so_vn(i["tb"], 4, True), f"{i['thang']} / {i['thua']}", tb_khoang(o), so_vn(x["tat_ca"], 4, True), f"{v['thang']} / {v['thua']}"])
    return bang([f"Cặp, {cs}", "Tập", "Số tiêu đề tiếng Đức", "Chênh nhóm này", "Thắng / thua", "Chênh phần còn lại [CI 95%]", "Chênh toàn bộ", "Có mặt trong 10 thắng / 10 thua"],
                ["---"] * 2 + ["---:"] * 6, dong)


def bang_tieng_duc_tb(d):
    dong = [[TEN[t], str(d["tieng_duc"][t]["R@100"][CAP[0]]["trong"]["n"]), cs, *(so_vn(d["tieng_duc_tb"][t][cs][m], 4) for m in PP4)] for t in TAP for cs in ptl.CS]
    return bang(["Chỉ các tiêu đề tiếng Đức", "n", "Chỉ số", *PP4], ["---", "---:", "---"] + ["---:"] * 4, dong)


def bang_ba_luot(d):
    dong = [[TEN[t], x["luot"], *(giay(v) for v in x["s"]), *((nguyen(v) for v in x["buoc"]) if x["buoc"] else ("không ghi",) * 2)] for t in TAP for x in d["ba_luot"][t]]
    return bang(["Tập", "Lượt chạy, S2, *k* = 800", "LSA", "CA", "LSA, số bước GKL", "CA, số bước GKL"], ["---"] * 2 + ["---:"] * 4, dong)


def bang_ca_theo_l1(d):
    ten = {"l1_hon_t2": "L1 hơn T2", "bang": "L1 bằng T2", "l1_kem_t2": "L1 kém T2"}
    dong = [[TEN[t], ten[k], str(x["n"]), f"{x['ca1_hon_l1']} / {x['ca1_kem_l1']}", f"{x['ca1_hon_t2']} / {x['ca1_kem_t2']}"]
            for t in TAP for k, x in d["loi"][t]["ca1_theo_ket_qua_l1"].items()]
    return bang(["Tập", "Nhóm truy vấn (R@100)", "n", "CA1 hơn / kém L1", "CA1 hơn / kém T2"], ["---"] * 2 + ["---:"] * 3, dong)


def bang_chieu(d, t, m):
    dong = [[str(x["chieu"]), so_vn(x["sigma"], 3), so_vn(100 * x["tap_trung"], 0) + "%", ", ".join(x["duong"]), ", ".join(x["am"]) or "(không có)"] for x in d["chieu"][t][m]]
    return bang([f"{m}, {TEN[t].lower()}: chiều", "σ", "10 từ lớn nhất", "Đầu dương", "Đầu âm"], ["---:"] * 3 + ["---"] * 2, dong)


def bang_rq1(d):
    dong = [[TEN[t], str(x["k"]), so_vn(x["sai_so_F"], 4), *(so_vn(x[m][c], 4) for m in ("L1", "CA1") for c in HAI)] for t in TAP for x in d["rq1"][t]["theo_k"]]
    return bang(["Tập (truy vấn phát triển)", "*k*", "Sai số Frobenius của tf×idf", "L1 nDCG@10", "L1 R@100", "CA1 nDCG@10", "CA1 R@100"], ["---"] + ["---:"] * 6, dong)


def bang_rq1_chenh(d):
    dong = [[TEN[t], m, k, *(tb_khoang(x[c]) for c in HAI)] for t in TAP for m in ("L1", "CA1") for k, x in d["rq1"][t]["chenh"][m].items()]
    return bang(["Tập (truy vấn phát triển)", "Phương pháp", "Hiệu hai *k*", "nDCG@10 [CI 95%]", "R@100 [CI 95%]"], ["---"] * 3 + ["---:"] * 2, dong)


TEN_SVD = {"S1_eps1e-4": "S1 (lặp không gian con), ε = 10⁻⁴", "S2_tol1e-8": "S2 (GKL có tái trực giao)", "S3_q0": "S3 (ngẫu nhiên), *q* = 0",
           "S3_q2": "S3 (ngẫu nhiên), *q* = 2", "S6_b20_q18": "S6 (Krylov khối), *b* = 20, *q* = 18"}


def bang_h4b(d):
    h = d["h4b"]
    dong = [["S0 (SVD đặc, toàn phổ)", giay(h["S0_s"]), "1", "–", "–", "–", "–"]]
    for k, x in sorted(h["thuat_toan"].items(), key=lambda v: -v[1]["s"]):
        dong.append([TEN_SVD[k], giay(x["s"]), so_vn(x["nhanh"], 0), mu(x["sigma"]), *(so_vn(x["L1"][c][1], 4, True) for c in HAI), " / ".join("đạt" if v else "không" for v in x["dat"])])
    return bang(["Tập chính, *k* = 100", "Thời gian", "Nhanh hơn S0 (lần)", "Sai số σ", "L1 nDCG@10, seed xấu nhất", "L1 R@100, seed xấu nhất", "Không giảm quá 0,002 ở mọi seed (L1 / H2)"],
                ["---"] + ["---:"] * 5 + ["---"], dong)


def bang_h4c(d):
    dong = [[f"*k* = {k[1:]}", giay(x["du_s"]), giay(x["gop_s"]), so_vn(x["ti_le"], 0), mu(x["lech"]), f"{nguyen(x['top10'])} / 1.000"] for k, x in d["h4c"].items() if k != "ma_tran"]
    return bang(["Tiêu đề của toàn bộ 103 GB", "Không gộp", "Gộp có trọng số", "Nhanh hơn (lần)", "Lệch σ tương đối lớn nhất", "Truy vấn trùng tập top 10"], ["---"] + ["---:"] * 5, dong)


def ket_luan_cap(d, c, cs):
    return "; ".join(f"{TEN[t].lower()} {tb_khoang(d['cap'][t][c][cs])}, p Holm {so_vn(d['cap'][t][c]['p_holm'], 4)}" for t in TAP)


def bang_gia_thuyet(d):
    a, b, sp = d["h4a"]["khong"], d["h4a"]["co"], d["h4a"]["seed_phu"]
    q, s2, c = d["rq1"], d["h4b"]["thuat_toan"]["S2_tol1e-8"], d["h4c"]
    F = lambda t: f"{so_vn(q[t]['theo_k'][0]['sai_so_F'], 4)} → {so_vn(q[t]['theo_k'][-1]['sai_so_F'], 4)}"
    PT, SH = "Mô tả, tập phát triển", "Kiểm tra số học"
    KT = lambda ten, cs: "Tập kiểm thử: " + muc(d["cap"]["chinh"], ten, cs)
    K = lambda t, cs: tb_khoang(q[t]["chenh"]["L1"]["100 − 800"][cs])
    e = lambda t, cs, m="L1_chon": tb_khoang(d["h2c"][t][m][cs])
    e1 = lambda che_do: ", ".join(f"{TEN[t].lower()} {so_vn(d['e1'][t][che_do]['T2_co_dinh']['R@100'], 4)} / {so_vn(d['e1'][t][che_do]['L1_chon']['R@100'], 4)}" for t in TAP)
    dong = [
        ["H1", "**Được số liệu phát triển ủng hộ, chưa kiểm trên tập kiểm thử.** Sai số giảm ở mọi *k*. Có phản ví dụ rõ cho ý \"sai số nhỏ nhất thì tìm kiếm tốt nhất\": R@100 của L1 ở tập chính. "
         "Không phải chỉ số và tập nào cũng vậy: nDCG@10 của L1 ở tập mở rộng tốt nhất ở *k* = 800, sai số nhỏ nhất trong lưới",
         f"Sai số khi *k* từ 100 lên 800: chính {F('chinh')}, mở rộng {F('mo_rong')}. L1, *k* = 100 trừ *k* = 800, R@100: chính {K('chinh', 'R@100')}, mở rộng {K('mo_rong', 'R@100')}; "
         f"nDCG@10: chính {K('chinh', 'nDCG@10')}, mở rộng {K('mo_rong', 'nDCG@10')}", PT + "; phần sai số là " + SH.lower(), "Mục 2.2; report/11, 13, 15"],
        ["H2a", "**Được xác nhận** ở cả hai tập", "T2 − T1, nDCG@10: " + ket_luan_cap(d, "T2 − T1", "nDCG@10"), KT("T2 − T1", "nDCG@10"), "Mục 2.3; report/22 mục 3"],
        ["H2b", "**Chỉ được một phần**: đạt ở tập mở rộng (với *k* ≤ 800), chưa đủ bằng chứng ở tập chính", "T2 − L1, nDCG@10: " + ket_luan_cap(d, "T2 − L1", "nDCG@10"), KT("T2 − L1", "nDCG@10"), "Mục 2.3; report/22 mục 3"],
        ["H2c", "**Bổ trợ, không kết luận đạt hay không đạt.** nDCG@10: với *k* chọn riêng cho từng chế độ, khoảng cách hẹp lại ở tập mở rộng, chưa rõ ở tập chính; với *k* = 100 cố định, CI trên 0 ở cả hai tập. "
         "R@100: khi có tóm tắt LSA đứng trên BM25, nên đây là vượt lên, không phải hẹp lại",
         f"Mức giảm của T2 − L1 khi thêm tóm tắt. nDCG@10, *k* chọn: chính {e('chinh', 'nDCG@10')}, mở rộng {e('mo_rong', 'nDCG@10')}; *k* = 100: chính {e('chinh', 'nDCG@10', 'L1_k100')}, mở rộng {e('mo_rong', 'nDCG@10', 'L1_k100')}. "
         f"R@100, *k* chọn: chính {e('chinh', 'R@100')}, mở rộng {e('mo_rong', 'R@100')}. R@100 của T2 / L1 khi chỉ có tiêu đề: {e1('tieu_de')}; khi có tóm tắt: {e1('tieu_de_tom_tat')}",
         "Tập kiểm thử: mô tả", "Mục 2.3; report/22 mục 5.2"],
        ["H3", "**Được xác nhận** ở cả hai tập, so với BM25 riêng. Điều kiện về nDCG@10 ở tập mở rộng chỉ thoả sát", "H2 − T2, R@100: " + ket_luan_cap(d, "H2 − T2", "R@100") + "; cận dưới CI của nDCG@10: " +
         ", ".join(f"{TEN[t].lower()} {so_vn(d['dieu_kien_H3'][t]['can_duoi_ci_H2_tru_T2_nDCG@10'], 4, True)}" for t in TAP) + " (ngưỡng −0,005)", KT("H2 − T2", "R@100"), "Mục 2.4; report/22 mục 3"],
        ["H4a", "**Đúng trong phép đo**, khi lấy thẳng 100 giá trị lớn nhất mà không lọc bản sao", f"Seed 0, 1.000 bước, không tái trực giao: mất trực giao {so_vn(a['mat_truc_giao'], 2)}, đúng {a['b1000'][0]}/100 giá trị, "
         f"{a['b1000'][1]} bản sao; có tái trực giao: {mu(b['mat_truc_giao'])}, {b['b1000'][0]}/100, {b['b1000'][1]} bản sao; thời gian {giay(a['thoi_gian_s'])} so với {giay(b['thoi_gian_s'])}. "
         f"Seed {min(sp['seed'])}–{max(sp['seed'])}, chỉ chạy bản không tái trực giao: {min(sp['ban_sao'])}–{max(sp['ban_sao'])} bản sao", SH + ", một ma trận", "Mục 2.5; report/11 mục N2"],
        ["H4b", "**Đúng** ở tập chính, *k* = 100; không kiểm trực tiếp được ở tập mở rộng", f"S2: {giay(s2['s'])} so với {giay(d['h4b']['S0_s'])} ({so_vn(s2['nhanh'], 0)} lần; N4 hướng 2), chỉ số trùng S0 tới 4 chữ số",
         PT, "Mục 2.5; report/10, 17"],
        ["H4c", "**Đúng**", f"Lệch σ lớn nhất {mu(max(c[k]['lech'] for k in ('k10', 'k100')))} (ngưỡng 10⁻¹⁰); gộp nhanh hơn {so_vn(c['k100']['ti_le'], 0)} lần (*k* = 100) và {so_vn(c['k10']['ti_le'], 0)} lần (*k* = 10)", SH, "Mục 2.5; report/11 mục N9"]]
    return bang(["Giả thuyết", "Trả lời", "Số chính", "Mức bằng chứng", "Nguồn"], ["---"] * 5, dong)


def bang_khong_xac_nhan(d):
    dong = []
    for t, c, cs in (("chinh", "T2 − L1", "nDCG@10"), ("chinh", "H2 − H1", "nDCG@10"), ("mo_rong", "H2 − H1", "nDCG@10")):
        x = d["cap"][t][c]
        dong.append([c, TEN[t], cs, tb_khoang(x[cs]), so_vn(x["p_holm"], 4), x["ket_luan"]])
    return bang(["Cặp", "Tập", "Chỉ số", "Chênh [CI 95%]", "p Holm", "Kết luận"], ["---"] * 3 + ["---:"] * 2 + ["---"], dong)


def bang_tong_hop(d, t):
    k, bn, cl = d["bo_nho"][t]["k"], d["bo_nho"][t], d["chat_luong"][t]
    s = d["svd_k800_s"][t]
    ten = {"T2": "T2 (BM25)", "L1": f"L1 (LSA, *k* = {k['L1']})", "H2": f"H2 (BM25 + LSA, *k* = {k['H2']})", "CA1": f"CA1 (CA, *k* = {k['CA1']})", "CA2": f"CA2 (BM25 + CA, *k* = {k['CA2']})"}
    dong = []
    for m in ten:
        svd = "không cần" if m == "T2" else giay(s["CA1" if m.startswith("CA") else "L1"])
        n = [] if m == "T2" else [f"{so_vn(bn[m][0], 1)} + {so_vn(bn[m][1], 1)}"]
        if m in ("T2", "H2", "CA2"):
            n.append(f"{so_vn(bn['bm25'], 1)} (BM25)")
        dong.append([ten[m], *(f"{so_vn(cl[m][c], 4)} ({'mốc' if m == 'T2' else so_vn(cl[m][c] - cl['T2'][c], 4, True)})" for c in HAI), svd, " + ".join(n)])
    return bang([f"Tập {TEN[t].lower()}", "nDCG@10 (so T2)", "R@100 (so T2)", "SVD *k* = 800, đo ở lượt phát triển", "Bộ nhớ khi chấm, MiB (tài liệu + từ)"], ["---"] + ["---:"] * 4, dong)


def bang_cai_tien(d):
    c = {t: d["cap"][t] for t in TAP}
    hai = lambda ten, cs: "; ".join(f"{TEN[t].lower()} {so_vn(c[t][ten][cs]['chenh'], 4, True)}" for t in TAP)
    a, b, s2, h = d["h4a"]["khong"], d["h4a"]["co"], d["h4b"]["thuat_toan"]["S2_tol1e-8"], d["h4c"]["k100"]
    n5, nen = d["n5"], d["n5_bo_nho_nen"]
    s6 = n5["mo_rong"]["chi_S6_b60_q18"]
    ch = d["n5_chenh_nen"]
    M = lambda ten, cs: muc(c["chinh"], ten, cs)
    buoc = lambda t: "{1} so với {0}".format(*(nguyen(v) for v in d["ba_luot"][t][-1]["buoc"]))
    k100, k300 = (d["h4b"]["n1"][k]["S0"] / d["h4b"]["n1"][k]["S2_tai_truc_giao"] for k in ("k100", "k300"))
    dong = [
        ["Ghép LSA với BM25 (H2)", "R@100 so T2: " + hai("H2 − T2", "R@100"), "R@100 thấp hơn L1 ở tập chính; chưa đủ bằng chứng là hơn ghép với TF-IDF (H1)", f"R@100 so T2: {M('H2 − T2', 'R@100')}; nDCG@10 so H1: {M('H2 − H1', 'nDCG@10')}; so L1: mô tả"],
        ["Thay tf×idf bằng phân tích tương ứng (CA1)", "nDCG@10 so L1: " + hai("CA1 − L1", "nDCG@10") + "; R@100: " + hai("CA1 − L1", "R@100"),
         f"GKL cần nhiều bước hơn để đạt cùng tol (*k* = 800): chính {buoc('chinh')}, mở rộng {buoc('mo_rong')}; số giây dao động theo lượt",
         f"nDCG@10: {M('CA1 − L1', 'nDCG@10')}; R@100 và số bước: mô tả"],
        ["Ghép CA với BM25 (CA2)", "R@100 so T2: " + hai("CA2 − T2", "R@100"), "R@100 thấp hơn CA1 riêng ở cả hai tập", f"R@100 so T2: {M('CA2 − T2', 'R@100')}; so CA1: mô tả"],
        ["Tái trực giao đầy đủ trong GKL", f"Đúng {b['b1000'][0]}/100 giá trị kỳ dị thay vì {a['b1000'][0]}/100 sau 1.000 bước", f"Lâu hơn {so_vn(b['thoi_gian_s'] / a['thoi_gian_s'], 1)} lần cho cùng 1.000 bước (N2) và phải giữ toàn bộ cơ sở", "Kiểm tra số học"],
        ["S2 ở đúng *k* cần dùng, thay SVD đặc", f"Nhanh hơn {so_vn(s2['nhanh'], 0)} lần (N4 hướng 2; chính, *k* = 100), chỉ số không đổi. N5: tính *k* = 800 rồi cắt mất {giay(d['n5_svd_khoa_s']['chinh'])}, tính đúng *k* = 100 mất {giay(n5['chinh']['chi_S2_k_can']['s'])}",
         f"Lợi ích giảm khi *k* tăng: trong cùng lượt N1, {so_vn(k100, 0)} lần ở *k* = 100 và {so_vn(k300, 0)} lần ở *k* = 300", "Mô tả, tập phát triển"],
        ["S6 ở *k* = 800, thay S2 (mở rộng)", f"{giay(s6['s'])} so với {giay(d['n5_svd_khoa_s']['mo_rong'])} (N5; S2 đo một lần)", f"Chỉ số không giảm (seed xấu nhất: nDCG@10 {so_vn(s6['nDCG@10'], 4, True)}, R@100 {so_vn(s6['R@100'], 4, True)}) nhưng σ chỉ gần đúng; ở tập chính, *k* = 100, một seed vượt ngưỡng 0,002", "Mô tả, tập phát triển"],
        ["Lưu toạ độ tài liệu bằng int8", "; ".join(f"{TEN[t].lower()} {so_vn(nen[t][0], 2)} → {so_vn(nen[t][1], 2)} MiB" for t in TAP),
         "L1 đổi rất ít: " + "; ".join(f"{TEN[t].lower()} nDCG@10 {so_vn(ch[t]['nDCG@10'], 5, True)}" for t in TAP) + " (N5)", "Mô tả, tập phát triển"],
        ["Gộp bản sao có trọng số", f"{giay(h['gop_s'])} so với {giay(h['du_s'])}, lệch σ {mu(h['lech'])} (N9, *k* = 100)", "Không mất độ chính xác đo được; chỉ có lợi khi dữ liệu có nhiều hàng trùng", "Kiểm tra số học"]]
    return bang(["Cải tiến", "Được", "Mất hoặc giới hạn", "Mức bằng chứng"], ["---"] * 4, dong)


def moi_bang(d):
    return [bang_dem(d), bang_cuc_tri(d, "H2 − T2"), bang_ba_nhom(d), bang_spearman(d), bang_khong_chung(d), bang_cuc_tri(d, "L1 − T2"), bang_cuc_tri(d, "CA1 − L1"),
            bang_tieng_duc(d), bang_ca_theo_l1(d), *(bang_chieu(d, t, m) for t in TAP for m in ("L1", "CA1")), bang_gia_thuyet(d), bang_rq1(d), bang_rq1_chenh(d),
            bang_khong_xac_nhan(d), bang_h4b(d), bang_h4c(d), *(bang_tong_hop(d, t) for t in TAP), bang_cai_tien(d),
            *(bang_danh_sach(d, t) for t in TAP), bang_cuc_tri(d, "H2 − T2", "nDCG@10"), bang_spearman(d, "nDCG@10"), bang_tieng_duc(d, "nDCG@10"), bang_tieng_duc_tb(d),
            bang_theo_t2(d), bang_ba_luot(d)]


# --------------------------------------------------------------------------- kiểm báo cáo

BANG_MO_TA = ("| Hình đề cương 5.7 dự kiến |", "| Hình | Vấn đề | Xử lý |", "| Mức bằng chứng | Nghĩa |", "| Ký hiệu | Nghĩa |")
SO_QUY_TAC = {"0,005", "0,002"}      # ngưỡng của đề cương, không phải số đo
SO_3 = re.compile(r"(?<![\d,.])\d+,\d{3,}(?!\d)")


def bang_trong(van_ban):
    """Các khối dòng liên tiếp bắt đầu bằng ``|``."""
    return [k.strip("\n") for k in re.findall(r"(?:^\|.*(?:\n|\Z))+", van_ban, re.M)]


def de_muc(van_ban):
    """{số mục: tên} của các đề mục "## 1." và "### 1.2."."""
    return dict(re.findall(r"^#{2,3} (\d+(?:\.\d+)?)\.? (.+)$", van_ban, re.M))


def dan_muc_sai(van_ban):
    """Các dẫn "mục x" hoặc "mục x.y" tới chính chương này mà không có đề mục. Bỏ qua dẫn tới chương khác và đề cương."""
    v = re.sub(r"(?:report/\d+(?:, \d+)*|[Cc]hương \d+|đề cương)[ (,]*(?:[Mm]ục )?(?:N?\d+(?:\.\d+)?(?:, )?)*", "", van_ban)
    return sorted({x for x in re.findall(r"[Mm]ục (\d+(?:\.\d+)?)", v) if x not in de_muc(van_ban)})


def kiem(can, van_ban):
    """Chỗ báo cáo khác các bảng ``can`` dựng từ số gốc; rỗng nếu khớp."""
    co = [b for b in bang_trong(van_ban) if not b.startswith(BANG_MO_TA)]
    loi = [f"báo cáo khác số gốc: {b.splitlines()[0]}" for b in co if b not in can]
    loi += [f"thiếu hoặc lệch trong báo cáo: {b.splitlines()[0]}" for b in can if b not in co]
    dong = set("\n".join(can).split("\n"))
    trong_bang = set(SO_3.findall("\n".join(can))) | SO_QUY_TAC
    loi += [f"dẫn tới mục không có: {x}" for x in dan_muc_sai(van_ban)]
    return loi + [f"số trong lời văn không có trong bảng: {x}" for d_ in van_ban.split("\n") if d_ not in dong for x in SO_3.findall(d_) if x not in trong_bang]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    D = tong_hop()
    B = moi_bang(D)
    if "--kiem" in sys.argv[1:]:
        LOI = kiem(B, BAO_CAO.read_text(encoding="utf8"))
        if not RA.exists() or doc_json(RA) != D:
            LOI.append(f"{RA.name} khác số vừa tính lại")
        print("\n".join(LOI) or f"{len(B)} bảng, số trong lời văn và {RA.name}: trùng khớp")
        raise SystemExit(1 if LOI else 0)
    with open(RA, "w", encoding="utf8", newline="\n") as g:
        json.dump(D, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print("\n\n".join(B))
