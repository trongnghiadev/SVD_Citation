"""Sinh mọi bảng số của báo cáo cuối (``bang/*.tex``) từ json, csv trong ``results/`` và kiểm số trong lời văn.

Không chấm lại, không đo lại: chỉ đọc file đã ghi. Mỗi bảng là một hàm trả về một ``tabular``; tiêu đề và nhãn của bảng nằm
trong file chương (``chuong/*.tex``).

Chạy trong container, từ gốc repo:
    python report/tong_hop/_sinh_bang.py          ghi lại bang/*.tex
    python report/tong_hop/_sinh_bang.py --kiem   không ghi gì; mã thoát 1 nếu lệch
    python report/tong_hop/_sinh_bang.py --ghi-ma-bam   chạy ngay sau khi biên dịch và chép bao_cao.pdf vào đây

``--kiem`` làm sáu việc:
1. sinh lại mọi bảng trong bộ nhớ và so nguyên văn với file trong ``bang/``; báo cả file thừa, file thiếu;
2. mọi bảng đều được một file chương nạp, và file chương không nạp bảng lạ;
3. mọi số thập phân (dấu phẩy) trong lời văn phải có mặt trong **tập số nguồn**: số in trong các bảng đã sinh, cộng các số có
   tên ở ``so_loi_van`` (lấy thẳng từ json) và các hằng số của giao thức ở ``HANG_SO``;
4. mọi số nguyên có dấu chấm phân nhóm (ví dụ 5.496) cũng vậy;
5. số viết kèm dấu + hoặc − (dấu đứng sát số) phải có mặt trong nguồn với đúng dấu đó;
6. ``bao_cao.pdf`` được biên dịch từ đúng các file .tex, bảng và hình hiện tại, theo mã băm ghi trong ``bao_cao.nguon.json``.
Phép kiểm 3 đến 5 chỉ bảo đảm con số có thật trong nguồn, không bảo đảm câu văn dùng đúng ý; phần đó đọc bằng mắt. Số nguyên
nhỏ hơn 1.000 không được kiểm tự động.
"""
import hashlib
import json
import re
import sys
from decimal import ROUND_HALF_UP, ROUND_UP, Decimal
from pathlib import Path

DAY = Path(__file__).resolve().parent
GOC = DAY.parents[1]
KQ = GOC / "results"
TAP, TEN = ("chinh", "mo_rong"), {"chinh": "Chính", "mo_rong": "Mở rộng"}
HAI = ("nDCG@10", "R@100")
MA = ("T1", "T2", "L1", "L2", "CA1", "H1", "H2", "H3", "CA2", "T3")
TEN_PP = {"T1": "T1: TF-IDF", "T2": "T2: BM25", "L1": "L1: LSA gốc", "L2": "L2: LSA trên ma trận BM25", "CA1": "CA1: phân tích tương ứng",
          "H1": "H1: TF-IDF + LSA", "H2": "H2: BM25 + LSA", "H3": "H3: BM25 + LSA, RRF", "CA2": "CA2: BM25 + CA", "T3": "T3: BM25 trên đồ thị"}


def doc(f):
    with open(KQ / f, encoding="utf8") as g:
        return json.load(g)


# ------------------------------------------------------------------- định dạng số

def so(x, n=None, dau=False):
    """``x`` với ``n`` chữ số thập phân, nửa làm tròn ra xa 0, dấu phẩy thập phân; ``dau``: ghi cả dấu +."""
    x = Decimal(repr(x)) if not isinstance(x, Decimal) else x
    if n is not None:
        x = x.quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)
    s = f"{abs(x):f}".replace(".", ",")
    return s if x == 0 else ("+" if dau and x > 0 else "−" if x < 0 else "") + s


def nguyen(x):
    return f"{int(x):,}".replace(",", ".")


def khoang(ci, n=4, dau=True):
    return f"[{so(ci[0], n, dau)}; {so(ci[1], n, dau)}]"


def chenh(s, n=4):
    return f"{so(s['chenh'] if 'chenh' in s else s['tb'], n, True)} {khoang(s['ci'], n)}"


def mu(x, n=1):
    """Dạng khoa học trong chế độ toán: 2,9·10^{-15}."""
    a, b = f"{x:.{n}e}".split("e")
    return f"${a.replace('.', '{,}').replace('-', '-')}\\cdot10^{{{int(b)}}}$"


def giay(x):
    """Thời gian (giây): 3 chữ số có nghĩa, không quá 2 chữ số thập phân."""
    return nguyen(round(x)) if x >= 100 else so(x, 1 if x >= 10 else 2)


def mib(x):
    return so(x / 2**20, 1 if x < 100 * 2**20 else 0) if x < 1000 * 2**20 else nguyen(round(x / 2**20))


def bang(can, dau, dong, ngat=()):
    """``tabular`` kiểu booktabs. ``ngat``: chỉ số các dòng cần một đường kẻ mảnh phía trên."""
    ra = [f"\\begin{{tabular}}{{{can}}}", "\\toprule"]
    ra += [" & ".join(d) + " \\\\" for d in (dau if isinstance(dau[0], (list, tuple)) else [dau])]
    ra.append("\\midrule")
    for i, d in enumerate(dong):
        if i in ngat:
            ra.append("\\midrule")
        ra.append(" & ".join(d) + " \\\\")
    return "\n".join(ra + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def dam(x):
    return f"\\textbf{{{x}}}"


# ------------------------------------------------------------------- dữ liệu

def nguon():
    """Mọi json cần dùng, đọc một lần."""
    return {"kt": doc("kiem_thu/tong_hop_kiem_thu.json"), "tl": doc("phan_tich/tra_loi_cau_hoi.json"), "n1": doc("n1/n1.json"), "n2": doc("n2/n2.json"),
            "n5": doc("n5/n5.json"), "n9": doc("n9/n9.json"), "n10": doc("n10/n10.json"), "h1": {t: doc(f"n4/huong1_{t}.json") for t in TAP},
            "h2": doc("n4/huong2.json"), "h3": doc("n4/huong3.json"), "h4": doc("n4/huong4.json"), "h5": doc("n4/huong5_thoi_gian.json"),
            "h7": doc("n4/huong7_luong.json"), "tach": doc("ca_tach/tach_ca.json"), "l1": doc("l1/l1_phat_trien.json"), "dw": doc("l1/deerwester_folding_in.json"), "quet": doc("ket_hop/quet_phat_trien.json"),
            "td": doc("tap_du_lieu/tap_du_lieu.json"), "phu": doc("du_lieu/do_phu_tom_tat.json"), "gop": doc("du_lieu/extract_doi_chieu.json"), "tx": doc("tien_xu_ly/tien_xu_ly.json"),
            "ct": doc("cham_tay/chi_so_lan1.json"), "kp2": doc("cham_tay/kappa_cham_lai.json"), "kp3": doc("cham_tay/kappa_cham_lai_lan3.json"),
            "demo": doc("demo/do_demo_ngay19.json"), "chon": doc("demo/chon_truy_van.json"), "kho": doc("kiem_thu/kho_chung.json"), "xn": doc("xac_nhan/xac_nhan.json"), "td_nhan": doc("xac_nhan/nhan_trich_dan.json"), "vi_du": doc("xac_nhan/vi_du.json"), "bo_buoc": {t: doc(f"xac_nhan/bo_buoc_{t}.json") for t in TAP}, "tach_mu": {t: doc(f"xac_nhan/tach_mu_{t}.json") for t in TAP}, "tim_lai": {t: doc(f"xac_nhan/tim_lai_{t}.json") for t in TAP}, "mu": {t: doc(f"xac_nhan/mu_idf_{t}.json") for t in TAP},
            "hai_tang": {t: doc(f"xac_nhan/hai_tang_{t}.json") for t in TAP}, "khac_tu": {t: doc(f"xac_nhan/khac_tu_{t}.json") for t in TAP}, "khong_chung": {t: doc(f"xac_nhan/khong_chung_tu_{t}.json") for t in (*TAP, "ba", "tu")}, "them": {t: doc(f"xac_nhan/them_bai_{t}.json") for t in TAP}, "nl_moi": {t: doc(f"xac_nhan/nang_luong_kho_{t}.json") for t in ("ba", "tu")}, "cp_idf": {t: doc(f"xac_nhan/chi_phi_idf_{t}.json") for t in TAP}, "ngan": {t: doc(f"xac_nhan/truy_van_ngan_{t}.json") for t in TAP}, "ba": doc("kho_ba/kho_ba.json"), "ba_kho": doc("kho_ba/kho.json"), "tu": doc("kho_tu/kho_tu.json"), "tu_kho": doc("kho_tu/kho.json"), "khong_nhan": {t: doc(f"xac_nhan/chon_khong_nhan_{t}.json") for t in TAP},
            "khoa": json.loads((GOC / "configs/khoa.json").read_text(encoding="utf8"))}


def b_pheu(d):
    ten = {"DOI khác nhau": "DOI khác nhau trong 55 file CSV", "Bài tạp chí": "Là bài tạp chí", "Có tiêu đề và tên tạp chí": "Có tiêu đề và tên tạp chí",
           "Tiêu đề từ 4 từ": "Tiêu đề có từ 4 từ", "Khử trùng theo tiêu đề": "Khử trùng theo tiêu đề đã chuẩn hoá", "Bỏ nguồn đa ngành": "Bỏ 14 nguồn đa ngành",
           "Có tóm tắt từ 20 từ": "Có tóm tắt từ 20 từ"}
    dong = [[ten[x["buoc"]], nguyen(x["so_bai"]), nguyen(x["so_tap_chi"]) if x["so_tap_chi"] else "–"] for x in d["td"]["pheu"]]
    for t in TAP:
        x = d["td"]["tap"][t]
        dong.append([f"Tập {TEN[t].lower()}: tạp chí còn từ {x['nguong']} bài", nguyen(x["so_bai"]), nguyen(x["so_tap_chi"])])
    return bang("lrr", ["Bước lọc", "Số bài", "Số tạp chí"], dong, ngat=(7,))


def b_tap(d):
    l1, k = d["l1"]["ket_qua_that"], d["kt"]["kiem_thu"]
    o = lambda f: [f(t) for t in TAP]
    dong = [["Số bài", *o(lambda t: nguyen(d["td"]["tap"][t]["so_bai"]))], ["Số tạp chí", *o(lambda t: nguyen(d["td"]["tap"][t]["so_tap_chi"]))],
            ["Số bài mỗi tạp chí (ít nhất, trung vị, nhiều nhất)", *o(lambda t: ", ".join(so(x, 0) for x in d["td"]["tap"][t]["bai_moi_tap_chi"]))],
            ["Độ dài tóm tắt, trung vị (từ)", *o(lambda t: so(d["td"]["tap"][t]["so_tu_tom_tat_trung_vi"], 0))],
            ["Kho tài liệu (không gồm truy vấn)", *o(lambda t: nguyen(d["td"]["tap"][t]["so_kho"]))],
            ["Truy vấn phát triển", *o(lambda t: nguyen(d["td"]["tap"][t]["so_truy_van_moi_phan"]))],
            ["Truy vấn kiểm thử", *o(lambda t: nguyen(k[t]["so_truy_van"]))], ["Tạp chí của truy vấn kiểm thử", *o(lambda t: nguyen(k[t]["so_tap_chi"]))],
            ["Từ vựng sau tiền xử lý", *o(lambda t: nguyen(l1[t]["nguong_50"]["kho"]["so_tu"]))], ["Phần tử khác 0 của ma trận", *o(lambda t: nguyen(l1[t]["nguong_50"]["kho"]["nnz"]))]]
    return bang("lrr", ["", "Tập chính", "Tập mở rộng"], dong)


def b_deerwester(d):
    """BM25 của ví dụ được tính lại tại đây (12 từ × 9 tiêu đề, k1 = 1,2; b = 0,75) vì chỉ là một phép tính tay."""
    tai = {"c1": "human interface computer", "c2": "survey user computer system response time", "c3": "EPS user interface system", "c4": "system human system EPS",
           "c5": "user response time", "m1": "trees", "m2": "graph trees", "m3": "graph minors trees", "m4": "graph minors survey"}
    bm = bm25_nho({k: v.split() for k, v in tai.items()}, ["human", "computer"])
    N = list(tai)
    dong = [["So khớp từ, cosine", *(so(d["dw"]["cosine_tan_so_tho"][x], 2) for x in N)], ["So khớp từ, BM25", *(so(bm[x], 2) for x in N)],
            ["LSA, $k=2$", *(dam(so(d["dw"]["S0"]["cosine_lsa"][x], 2)) if x in ("c3", "c5") else so(d["dw"]["S0"]["cosine_lsa"][x], 2) for x in N)]]
    return bang("l" + "r" * 9, ["", *N], dong)


def bm25_nho(tai_lieu, truy_van, k1=1.2, b=0.75):
    from math import log
    n, tb = len(tai_lieu), sum(map(len, tai_lieu.values())) / len(tai_lieu)
    diem = {}
    for ten, tu in tai_lieu.items():
        s = 0.0
        for q in truy_van:
            tf, df = tu.count(q), sum(q in v for v in tai_lieu.values())
            if tf:
                s += log(1 + (n - df + 0.5) / (df + 0.5)) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(tu) / tb))
        diem[ten] = s
    return diem


def b_theo_k(d):
    dong = [[TEN[t] if i == 0 else "", str(x["k"]), so(x["sai_so_F"], 4), *(so(x[m][c], 4) for m in ("L1", "CA1") for c in HAI)]
            for t in TAP for i, x in enumerate(d["tl"]["rq1"][t]["theo_k"])]
    return bang("lrrrrrr", ["Tập", "$k$", "Sai số Frobenius", "L1: nDCG@10", "L1: R@100", "CA1: nDCG@10", "CA1: R@100"], dong, ngat=(5,))


def b_kiem_thu(d, t):
    x = d["kt"]["kiem_thu"][t]["phuong_phap"]
    tot = {c: max(x, key=lambda m: x[m][c]["tb"]) for c in ("nDCG@10", "P@10", "R@100")}
    o = lambda m, c: dam(so(x[m][c]["tb"], 4)) if tot[c] == m else so(x[m][c]["tb"], 4)
    dong = [[TEN_PP[m], tham_so(d, t, m), o(m, "nDCG@10"), khoang(x[m]["nDCG@10"]["ci"], 4, False), o(m, "P@10"), o(m, "R@100"), khoang(x[m]["R@100"]["ci"], 4, False)] for m in MA]
    return bang("llrrrrr", ["Phương pháp", "Tham số khoá", "nDCG@10", "CI 95\\%", "P@10", "R@100", "CI 95\\%"], dong, ngat=(2, 5, 9))


def tham_so(d, t, m):
    c = d["khoa"]["cau_hinh"][t][m]
    if m == "T1":
        return "–"
    if m == "T2":
        return f"$k_1={so(c['k1']).replace(',', '{,}')}$; $b={so(c['b']).replace(',', '{,}')}$"
    if m == "T3":
        return f"$a={so(c['a']).replace(',', '{,}')}$"
    return f"$k={c['k']}$" + (f"; $\\alpha={so(c['alpha']).replace(',', '{,}')}$" if "alpha" in c else "")


def b_mach(d):
    buoc = (("Mốc so sánh", "T2"), ("LSA gốc", "L1"), ("Đổi ma trận trước SVD", "CA1"), ("Kết hợp với TF-IDF", "H1"), ("Kết hợp với BM25", "H2"), ("Kết hợp với BM25, theo hạng", "H3"),
            ("Đổi ma trận và kết hợp", "CA2"))
    dong = []
    for ten, m in buoc:
        o = [ten, "H3 (RRF)" if m == "H3" else m]
        for t in TAP:
            x = d["kt"]["kiem_thu"][t]["phuong_phap"]
            o += [so(x[m][c]["tb"], 4) + ("" if m == "L1" else f" ({so(x[m][c]['tb'] - x['L1'][c]['tb'], 4, True)})") for c in HAI]
        dong.append(o)
    return bang("llrrrr", ["Bước", "PP", "Chính: nDCG@10", "Chính: R@100", "Mở rộng: nDCG@10", "Mở rộng: R@100"], dong)


def b_cap(d):
    dong = []
    for t in TAP:
        for i, (cap, x) in enumerate(d["kt"]["kiem_thu"][t]["cap"].items()):
            s = x["so_sanh"][x["chi_so"]]
            dong.append([TEN[t] if i == 0 else "", cap, x["chi_so"], "chính" if x["ho"] == "ho_chinh" else "bổ trợ", chenh(s), so(x["p_holm"], 4), dam("đạt") if x["ket_luan"] == "đạt" else x["ket_luan"]])
    return bang("llllrrl", ["Tập", "Cặp", "Chỉ số", "Vai trò", "Chênh [CI 95\\%]", "$p$ Holm", "Kết luận"], dong, ngat=(4, 6, 10))


def b_kem(d):
    """Hai chỉ số của sáu cặp; ô chỉ định trước in đậm."""
    dong = []
    for t in TAP:
        for i, (cap, x) in enumerate(d["kt"]["kiem_thu"][t]["cap"].items()):
            dong.append([TEN[t] if i == 0 else "", cap, *(dam(chenh(x["so_sanh"][c])) if c == x["chi_so"] else chenh(x["so_sanh"][c]) for c in HAI)])
    return bang("llrr", ["Tập", "Cặp", "nDCG@10", "R@100"], dong, ngat=(6,))


def b_rieng(d):
    dong = [[cap.replace("H3", "H3 (RRF)"), TEN[t], *(chenh(d["kt"]["kiem_thu"][t]["bao_rieng"][cap][c]) for c in HAI)] for cap in ("H3 − T2", "L2 − L1", "T3 − T2") for t in TAP]
    return bang("llrr", ["So sánh", "Tập", "nDCG@10", "R@100"], dong, ngat=(2, 4))


def b_e1(d):
    dong = []
    for t in TAP:
        x = d["kt"]["kiem_thu"][t]
        for i, c in enumerate(HAI):
            e = x["E1"]
            dong.append([TEN[t] if i == 0 else "", c, *(so(e[cd][m][c], 4) for cd in ("tieu_de", "tieu_de_tom_tat") for m in ("T2_co_dinh", "L1_chon", "H2_co_dinh")),
                         chenh(x["bao_rieng"]["E1 H2c L1_chon"][c])])
    dau = ["\\multicolumn{2}{l}{} & \\multicolumn{3}{c}{Chỉ tiêu đề} & \\multicolumn{3}{c}{Tiêu đề kèm tóm tắt} & \\\\ \\cmidrule(lr){3-5}\\cmidrule(lr){6-8} Tập", "Chỉ số",
           "T2", "L1", "H2", "T2", "L1", "H2", "Mức giảm của T2 − L1"]
    return bang("llrrrrrrr", dau, dong, ngat=(2,))


def b_p1(d):
    ten = {"T1": "T1", "T2_co_dinh": "T2", "L1_co_dinh": "L1, $k=100$", "H2_co_dinh": "H2"}
    dong = [[TEN[t] if i == 0 else "", ten[m], *(chenh(d["kt"]["kiem_thu"][t]["bao_rieng"][f"P1 {m}"][c]) for c in HAI)] for t in TAP for i, m in enumerate(ten)]
    return bang("llrr", ["Tập", "Phương pháp", "nDCG@10", "R@100"], dong, ngat=(4,))


SVD_N1 = (("S0", "S0: SVD đặc, toàn phổ (LAPACK)"), ("S1_eps0.0001", "S1: lặp không gian con, $\\varepsilon=10^{-4}$"), ("S2_tai_truc_giao", "S2: GKL, tái trực giao đầy đủ"),
          ("S3_q0", "S3: ngẫu nhiên, $q=0$"), ("S3_q2", "S3: ngẫu nhiên, $q=2$"), ("S3_q5", "S3: ngẫu nhiên, $q=5$"), ("S4_arpack", "S4: ARPACK"),
          ("S5_dac", "S5: trị riêng của $A^TA$ đặc"), ("S6", "S6: Krylov khối, $q=18$"))


def b_n1(d):
    dong = []
    for ma, ten in SVD_N1:
        o = [ten]
        for t, k in (("chinh", "k100"), ("chinh", "k300"), ("mo_rong", "k100")):
            if ma == "S0":
                x = d["n1"]["chinh"]["S0"]
                o += [giay(x["thoi_gian_s"]["trung_vi"]), mu(x[k]["sai_so_sigma"])] if t == "chinh" else ["vượt 6 GB", "–"]
            else:
                x = d["n1"][t][k][ma if ma != "S6" else ("S6_b20_q18" if k == "k100" else "S6_b60_q18")]
                o += [giay(x["thoi_gian_s"]["trung_vi"]), mu(x["sai_so_sigma"]["trung_binh"])]
        dong.append(o)
    dau = [" & \\multicolumn{2}{c}{Chính, $k=100$} & \\multicolumn{2}{c}{Chính, $k=300$} & \\multicolumn{2}{c}{Mở rộng, $k=100$} \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7} Thuật toán",
           *["Giây", "Sai số $\\sigma$"] * 3]
    return bang("lrrrrrr", dau, dong)


def b_n2(d):
    a, b = (d["n2"]["seed_0"][x] for x in ("khong", "co"))
    g = lambda x, i: f"{x[f'ma_tai_{i}']['sigma_that_tim_duoc']}/100"
    dong = [["Mất trực giao $\\max|U^TU-I|$ sau 1.000 bước", so(a["mat_truc_giao_cuoi"], 2), mu(b["mat_truc_giao_cuoi"])],
            ["Bước đầu tiên mất trực giao vượt $0{,}1$", str(a["buoc_vuot_0_1"]), "không xảy ra"],
            ["Giá trị kỳ dị đúng trong 100 giá trị đầu, 400 bước", g(a, 400), g(b, 400)], ["Giá trị kỳ dị đúng trong 100 giá trị đầu, 1.000 bước", g(a, 1000), g(b, 1000)],
            ["Bản sao (giá trị “ma”), 1.000 bước", str(a["ma_tai_1000"]["ban_sao"]), str(b["ma_tai_1000"]["ban_sao"])], ["Thời gian 1.000 bước (giây)", giay(a["thoi_gian_s"]), giay(b["thoi_gian_s"])]]
    return bang("lrr", ["", "Không tái trực giao", "Có tái trực giao"], dong)


def b_h4b(d):
    h = d["tl"]["h4b"]
    ten = {"S1_eps1e-4": "S1, $\\varepsilon=10^{-4}$", "S2_tol1e-8": "S2: GKL có tái trực giao", "S3_q0": "S3, $q=0$", "S3_q2": "S3, $q=2$", "S6_b20_q18": "S6, $b=20$, $q=18$"}
    dong = [["S0: SVD đặc", giay(h["S0_s"]), "1", "–", "–", "–", "–", "–"]]
    for k, x in sorted(h["thuat_toan"].items(), key=lambda v: -v[1]["s"]):
        dong.append([ten[k], giay(x["s"]), so(x["nhanh"], 0), mu(x["sigma"]), *(so(x["L1"][c][1], 4, True) for c in HAI), *("đạt" if v else "không" for v in x["dat"])])
    return bang("lrrrrrcc", ["Thuật toán", "Giây", "Nhanh hơn S0 (lần)", "Sai số $\\sigma$", "L1: $\\Delta$nDCG@10", "L1: $\\Delta$R@100", "L1", "H2"], dong)


def b_n9(d):
    dong = []
    for k in ("k10", "k100"):
        x = d["n9"][k]
        s = x["so_sanh"]
        dong.append([f"$k={k[1:]}$", giay(x["khong_gop"]["thoi_gian_trung_vi_s"]), giay(x["gop"]["thoi_gian_trung_vi_s"]), so(s["ti_le_thoi_gian_du_tren_gop"], 0), mu(s["lech_sigma_lon_nhat"]), f"{nguyen(s['top10']['cung_tap'])}/1.000"])
    return bang("lrrrrr", ["", "Không gộp (giây)", "Gộp (giây)", "Nhanh hơn (lần)", "Lệch $\\sigma$ tương đối", "Trùng top 10"], dong)


def b_luu_tru(d):
    o = lambda f: [f(d["h1"][t], t) for t in TAP]
    B = lambda k: o(lambda x, t: mib(x["ma_tran"]["bo_nho_byte"][k]))
    kk = {"chinh": "L1_k100", "mo_rong": "L1_k800"}
    T = lambda k: o(lambda x, t: so(x["kieu_so"]["bo_nho_byte"][kk[t]]["toa_do_tai_lieu"][k] / 2**20, 2))
    dong = [["Ma trận tf×idf, đặc, float64", *B("dac_f64")], ["Ma trận tf×idf, CSR, float64, chỉ số int64", *B("csr_f64_int64")], ["Ma trận tf×idf, CSR, float64, chỉ số int32", *B("csr_f64_int32")],
            ["Ma trận tf×idf, CSR, float32, chỉ số int32", *B("csr_f32_int32")], ["Toạ độ tài liệu của L1, float64", *T("float64")], ["Toạ độ tài liệu của L1, float32", *T("float32")], ["Toạ độ tài liệu của L1, int8 kèm thang", *T("int8_kem_thang")]]
    return bang("lrr", ["Biểu diễn (MiB)", "Tập chính", "Tập mở rộng"], dong, ngat=(4,))


def b_xap_xi(d):
    ten = {"S3_q0": "S3, $q=0$", "S3_q2": "S3, $q=2$", "S3_q4": "S3, $q=4$", "S6": "S6, $q=18$", "JL_d800": "Chiếu JL, 800 chiều", "mau_0.6": "Lấy mẫu 60\\% tài liệu"}
    dong = []
    for m, x in ten.items():
        o = [x]
        for t in TAP:
            v = d["h3"][t]["phuong_phap"][m if m != "S6" else {"chinh": "S6_b20_q18", "mo_rong": "S6_b60_q18"}[t]]
            o += [so(v["nhanh_hon_S2_k_can"], 1), *(so(v["L1"][c]["chenh_min"], 4, True) for c in HAI), " / ".join("đạt" if v[f"dat_nguong_{q}_moi_seed"] else "không" for q in ("L1", "H2"))]
        dong.append(o)
    dau = [" & \\multicolumn{4}{c}{Chính, $k=100$} & \\multicolumn{4}{c}{Mở rộng, $k=800$} \\\\ \\cmidrule(lr){2-5}\\cmidrule(lr){6-9} Cách làm", *["Nhanh hơn S2", "$\\Delta$nDCG@10", "$\\Delta$R@100", "L1 / H2"] * 2]
    return bang("lrrrlrrrl", dau, dong)


def b_phep_toan(d):
    h, h5 = d["h4"], d["h5"]
    ms = lambda x: so(x, 1) if x < 100 else nguyen(round(x))
    dong = []
    for t, k in (("chinh", "k100"), ("mo_rong", "k800"), ("mo_rong", "k100")):
        x = h[t]["truy_van"][k]
        dong.append([f"Chấm {'500' if t == 'chinh' else '1.000'} truy vấn, $k={k[1:]}$ ({TEN[t].lower()})", "từng câu", "cả lô", ms(x["tung_truy_van_ms"]["trung_vi"]), ms(x["theo_lo_ms"]["trung_vi"]), so(x["tung_truy_van_ms"]["trung_vi"] / x["theo_lo_ms"]["trung_vi"], 1)])
    for t in TAP:
        x = h[t]["top_k"]
        a, b = x["sap_xep_day_du_tung_hang_co_hoa_ms"]["trung_vi"], x["argpartition_ca_ma_tran_ms"]["trung_vi"]
        dong.append([f"Lấy top 100 ({TEN[t].lower()})", "sắp xếp đủ", "argpartition", ms(a), ms(b), so(a / b, 1)])
    for t, l in (("chinh", "l120"), ("mo_rong", "l120"), ("mo_rong", "l820")):
        x = h[t]["qr"][l]
        a, b = x["householder_ms"]["trung_vi"], x["cholesky_qr2_co_kiem_truc_giao_ms"]["trung_vi"]
        dong.append([f"QR khối {l[1:]} cột ({TEN[t].lower()})", "Householder", "CholeskyQR2", ms(a), ms(b), so(a / b, 1)])
    for t in TAP:
        x = h5[t]["stemming"]["thoi_gian_s"]
        a, b = 1000 * x["buoc5_tung_token"]["trung_vi"], 1000 * x["buoc5_dem_lanh"]["trung_vi"]
        dong.append([f"Stemming toàn kho ({TEN[t].lower()})", "từng từ", "nhớ đệm", ms(a), ms(b), so(a / b, 1)])
    return bang("lllrrr", ["Phép tính", "Cách thường", "Cách tối ưu", "Thường (ms)", "Tối ưu (ms)", "Lần"], dong, ngat=(3, 5, 8))


def b_n5(d):
    ten = (("S2_k_can", "S2 đúng $k$, nén int8"), ("S4_arpack", "S4 (ARPACK), nén int8"), ("S6", "S6, nén int8"))
    dong = []
    for t in TAP:
        x = d["n5"][t]
        dong.append([TEN[t], "Mã chấm chính thức: S2, $k=800$ rồi cắt", giay(x["khoa"]["svd_cong_cham_s"]["svd_lsa_k800"]), so(x["khoa"]["bo_nho"][str(x["k_L1"])]["toa_do_tai_lieu_MiB"], 2), "mốc", "mốc"])
        for m, nhan in ten:
            v = x["bien_the"]["gop_" + (m if m != "S6" else {"chinh": "S6_b20_q18", "mo_rong": "S6_b60_q18"}[t])]
            dong.append(["", nhan, giay(v["svd_cong_cham_s"]), so(x["chi_nen"]["bo_nho"][str(x["k_L1"])]["toa_do_tai_lieu_MiB"], 2), "đạt" if v["dat_nguong_L1_moi_seed"] else "không", "đạt" if v["dat_nguong_H2_moi_seed"] else "không"])
    return bang("llrrcc", ["Tập", "Cấu hình", "SVD và chấm (giây)", "Toạ độ (MiB)", "L1", "H2"], dong, ngat=(4,))


def b_luong(d):
    dong = []
    for t, m, ten in (("chinh_luot2", "S2", "Chính, S2, $k=100$"), ("chinh_luot2", "S4", "Chính, S4, $k=100$"), ("chinh_luot2", "S6", "Chính, S6, $k=100$"),
                      ("mo_rong_luot2", "S2", "Mở rộng, S2, $k=800$"), ("mo_rong_luot2", "S6", "Mở rộng, S6, $k=800$")):
        x = d["h7"][t]["svd"]["thoi_gian_s"][m]
        dong.append([ten, *(giay(x[p]["trung_vi"]) for p in "1248"), *(so(x[p]["tang_toc"], 2) for p in "48")])
    return bang("lrrrrrr", ["Thời gian SVD (giây)", "1 luồng", "2 luồng", "4 luồng", "8 luồng", "$S_4$", "$S_8$"], dong)


CAP3 = ("H2 − T2", "L1 − T2", "CA1 − L1")


def b_thang_thua(d):
    dong = []
    for c in CAP3:
        for cs in ("R@100", "nDCG@10"):
            for t in TAP:
                e = d["tl"]["loi"][t]["cap"][c][cs]["dem"]
                dong.append([c if (cs, t) == ("R@100", "chinh") else "", cs if t == "chinh" else "", TEN[t], str(e["thang"]), str(e["hoa"]), str(e["thua"]), so(e["tb_khi_thang"], 4, True), so(e["tb_khi_thua"], 4, True)])
    return bang("lllrrrrr", ["Cặp", "Chỉ số", "Tập", "Thắng", "Hoà", "Thua", "TB khi thắng", "TB khi thua"], dong, ngat=(4, 8))


def b_tieng_duc(d):
    dong = []
    for c in CAP3:
        for t in TAP:
            x = nhom_duc(d, t)[c]
            dong.append([c if t == "chinh" else "", TEN[t], str(x["trong"]["n"]), so(x["trong"]["tb"], 4, True), f"{x['trong']['thang']} / {x['trong']['thua']}", chenh(x["ngoai"]), so(x["tat_ca"], 4, True)])
    return bang("llrrrrr", ["Cặp", "Tập", "Số câu", "Chênh nhóm", "Thắng / thua", "Chênh phần còn lại [CI 95\\%]", "Chênh toàn bộ"], dong, ngat=(2, 4))


def nhom_duc(d, t):
    """Nhóm tiêu đề tiếng Đức theo R@100; json của chương 23 có thể thêm một tầng chỉ số."""
    x = d["tl"]["tieng_duc"][t]
    return x.get("R@100", x)


def b_chieu(d):
    dong = []
    for m in ("L1", "CA1"):
        for i, x in enumerate(d["tl"]["chieu"]["chinh"][m][:5]):
            dong.append([m if i == 0 else "", str(x["chieu"]), so(100 * x["tap_trung"], 0) + "\\%", ", ".join(x["duong"][:5]) or "(không có)", ", ".join(x["am"][:5]) or "(không có)"])
    return bang("lrr>{\\raggedright}p{0.36\\linewidth}>{\\raggedright\\arraybackslash}p{0.36\\linewidth}", ["", "Chiều", "10 từ", "Một đầu", "Đầu kia"], dong, ngat=(5,))


CAU = {"Q1": "heart attack treatment", "Q2": "high blood pressure drugs", "Q3": "light-emitting plastic films", "Q4": "superconductivity in copper oxides", "Q5": "catalytic asymmetric hydrogenation", "Q6": "slavery in colonial America"}


def b_cham_tay(d):
    x = d["ct"]
    dong = [[CAU[q], *(so(v[m][c], 3 if c == "nDCG@10" else 1) for c in ("nDCG@10", "P@10") for m in ("T2", "L1", "H2"))] for q, v in x["theo_truy_van"].items()]
    dong.append([dam("Trung bình")] + [so(x["trung_binh"][m][c], 3) for c in ("nDCG@10", "P@10") for m in ("T2", "L1", "H2")])
    dau = [" & \\multicolumn{3}{c}{nDCG@10} & \\multicolumn{3}{c}{P@10} \\\\ \\cmidrule(lr){2-4}\\cmidrule(lr){5-7} Truy vấn", *["T2", "L1", "H2"] * 2]
    return bang("lrrrrrr", dau, dong, ngat=(6,))


def b_kappa(d):
    a, b, c = d["kp2"], d["kp3"]["lan1_lan3"], d["kp3"]["lan2_lan3"]
    dong = [[ten, so(x["kappa_bac_hai"], 3), f"{x['trung_khop']}/30", *(str(x["lech_theo_muc"][i]) for i in "12")] for ten, x in (("Lần 1 và lần 2", a), ("Lần 1 và lần 3", b), ("Lần 2 và lần 3", c))]
    return bang("lrrrr", ["So sánh", "$\\kappa$ trọng số bậc hai", "Trùng nhãn", "Lệch 1 mức", "Lệch 2 mức"], dong)


def b_duoc_mat(d):
    dong = []
    for t in TAP:
        q, n, s = d["tl"]["chat_luong"][t], d["tl"]["bo_nho"][t], d["tl"]["svd_k800_s"][t]
        for i, m in enumerate(("T2", "L1", "H2", "CA1", "CA2")):
            mem = (n["bm25"] if m in ("T2", "H2", "CA2") else 0) + (sum(n[m]) if m != "T2" else 0)
            dong.append([TEN[t] if i == 0 else "", m + ("" if m == "T2" else f" ($k={n['k'][m]}$)"), *(so(q[m][c], 4) + (" (mốc)" if m == "T2" else f" ({so(q[m][c] - q['T2'][c], 4, True)})") for c in HAI),
                         "–" if m == "T2" else giay(s["CA1" if m.startswith("CA") else "L1"]), so(mem, 1)])
    return bang("llrrrr", ["Tập", "Phương pháp", "nDCG@10 (so T2)", "R@100 (so T2)", "SVD (giây)", "Bộ nhớ (MiB)"], dong, ngat=(5,))


def b_gia_thuyet(d):
    c = lambda cap: "; ".join(f"{TEN[t].lower()} {chenh(x['so_sanh'][x['chi_so']])}, $p$ Holm {so(x['p_holm'], 4)}" for t in TAP for x in [d["kt"]["kiem_thu"][t]["cap"][cap]])
    q = d["tl"]["rq1"]
    F = lambda t: f"{so(q[t]['theo_k'][0]['sai_so_F'], 4)} xuống {so(q[t]['theo_k'][-1]['sai_so_F'], 4)}"
    K = lambda t, cs: chenh(q[t]["chenh"]["L1"]["100 − 800"][cs])
    e = lambda t, k: chenh(d["kt"]["kiem_thu"][t]["bao_rieng"][f"E1 H2c L1_{k}"]["nDCG@10"])
    a, b, s2, n9 = d["n2"]["seed_0"]["khong"], d["n2"]["seed_0"]["co"], d["tl"]["h4b"]["thuat_toan"]["S2_tol1e-8"], d["n9"]
    dk = d["kt"]["kiem_thu"]
    can = "; ".join(f"{TEN[t].lower()} {so(dk[t]['cap']['H2 − T2']['so_sanh']['nDCG@10']['ci'][0], 4, True)}" for t in TAP)
    dong = [
        ["GT1", "Được số liệu phát triển ủng hộ, tuỳ chỉ số và tập; chưa kiểm trên tập kiểm thử",
         f"Sai số khi $k$ từ 100 lên 800: chính {F('chinh')}; mở rộng {F('mo_rong')}. L1, $k=100$ trừ $k=800$: R@100 chính {K('chinh', 'R@100')}; nDCG@10 mở rộng {K('mo_rong', 'nDCG@10')}", "Mô tả, phát triển"],
        ["GT2a", dam("Được xác nhận") + " ở cả hai tập", "T2 − T1, nDCG@10: " + c("T2 − T1"), "Kiểm định"],
        ["GT2b", dam("Một phần") + ": đạt ở tập mở rộng (với $k\\le800$), chưa đủ bằng chứng ở tập chính", "T2 − L1, nDCG@10: " + c("T2 − L1"), "Kiểm định"],
        ["GT2c", "Bổ trợ, không kết luận đạt hay không. nDCG@10: hẹp lại ở tập mở rộng; ở tập chính phụ thuộc cách chọn $k$. R@100: LSA vượt lên trên BM25, không phải hẹp lại",
         f"Mức giảm của T2 − L1 về nDCG@10 khi thêm tóm tắt. $k$ đã khoá: chính {e('chinh', 'chon')}; mở rộng {e('mo_rong', 'chon')}. Cố định $k=100$: chính {e('chinh', 'k100')}; mở rộng {e('mo_rong', 'k100')}. Chỉ có tiêu đề thì $k$ đã khoá là 800, biên lưới, ở cả hai tập", "Mô tả, kiểm thử"],
        ["GT3", dam("Được xác nhận") + " ở cả hai tập, so với BM25 riêng", f"H2 − T2, R@100: {c('H2 − T2')}. Cận dưới CI của nDCG@10: {can} (ngưỡng −0,005)", "Kiểm định"],
        ["GT4a", dam("Đúng") + " trong phép đo", f"1.000 bước: không tái trực giao tìm đúng {a['ma_tai_1000']['sigma_that_tim_duoc']}/100 giá trị; có tái trực giao {b['ma_tai_1000']['sigma_that_tim_duoc']}/100", "Kiểm tra số học"],
        ["GT4b", dam("Đúng") + " ở tập chính, $k=100$; ở tập mở rộng không có mốc để kiểm", f"S2 {giay(s2['s'])} giây so với SVD đặc {giay(d['tl']['h4b']['S0_s'])} giây ({so(s2['nhanh'], 0)} lần); chỉ số trùng tới 4 chữ số", "Mô tả, phát triển"],
        ["GT4c", dam("Đúng") + " trong phép đo",
         f"Lệch $\\sigma$ lớn nhất {mu(max(n9[k]['so_sanh']['lech_sigma_lon_nhat'] for k in ('k10', 'k100')))} (ngưỡng $10^{{-10}}$); nhanh hơn {so(n9['k100']['so_sanh']['ti_le_thoi_gian_du_tren_gop'], 0)} lần ($k=100$) và {so(n9['k10']['so_sanh']['ti_le_thoi_gian_du_tren_gop'], 0)} lần ($k=10$)", "Kiểm tra số học"]]
    return bang("l>{\\raggedright}p{0.25\\linewidth}>{\\raggedright}p{0.53\\linewidth}>{\\raggedright\\arraybackslash}p{0.1\\linewidth}", ["", "Trả lời", "Số chính", "Mức bằng chứng"], dong, ngat=(1, 5))


def b_tham_so_khoa(d):
    c, k = d["khoa"]["cau_hinh"], d["khoa"]
    q = {"T1": "không có tham số", "T2": "nDCG@10 cao nhất của riêng BM25", "L1": "nDCG@10 cao nhất của riêng L1", "L2": "nDCG@10 cao nhất của riêng L2", "CA1": "nDCG@10 cao nhất của riêng CA1",
         "H1": "R@100 cao nhất với nDCG@10 không kém T1 quá 0,002", "H2": "R@100 cao nhất với nDCG@10 không kém T2 quá 0,002", "H3": "như H2; hằng số RRF là 60", "CA2": "như H2", "T3": "nDCG@10 cao nhất của riêng T3; 20 láng giềng"}
    assert k["quy_tac_chon"]["buoc_2"].endswith("0,002") and k["cau_hinh"]["chinh"]["H3"]["hang_so_rrf"] == 60 and c["chinh"]["T3"]["so_lang_gieng"] == 20
    return bang("llll", ["Phương pháp", "Tập chính", "Tập mở rộng", "Quy tắc chọn trên truy vấn phát triển"], [[m, *(tham_so(d, t, m) for t in TAP), q[m]] for m in MA])


YEU_TO = {"D": "Số đếm thô thay $1+\\ln tf$", "C": "Cân từ theo tổng cột thay idf", "H": "Cân tài liệu theo tổng hàng thay độ dài", "E": "Trừ kỳ vọng"}


def b_tach_ca(d):
    dong = [[YEU_TO[y] if i == 0 else "", TEN[t], *(chenh(d["tach"]["tap"][t]["tac_dong_chinh"]["k_rieng"][y][c]) for c in HAI)] for y in YEU_TO for i, t in enumerate(TAP)]
    return bang("llrr", ["Thay đổi", "Tập", "nDCG@10", "R@100"], dong, ngat=(2, 4, 6))


def b_tach_bien_the(d):
    x = {t: d["tach"]["tap"][t]["bien_the"] for t in TAP}
    ten = lambda m: {"0": "không (L1)", "DCHE": "cả bốn (CA1)"}.get(m, ", ".join(m))
    ma = sorted(x["chinh"], key=lambda m: (len(m.replace("0", "")), ["DCHE".index(c) for c in m if c != "0"]))
    dong = [[ten(m), *(o for t in TAP for o in (str(x[t][m]["k"]), so(x[t][m][HAI[0]], 4), so(x[t][m][HAI[1]], 4)))] for m in ma]
    return bang("lrrrrrr", [["", "\\multicolumn{3}{c}{Tập chính}", "\\multicolumn{3}{c}{Tập mở rộng}"], ["Yếu tố lấy theo CA1", *(["$k$", *HAI] * 2)]], dong, ngat=(1, 5, 11, 15))


MA_MOI = {"LB": "L3", "HB": "H4", "LC": "L4", "HC": "H5"}              # mã trong results/xac_nhan -> mã trong báo cáo


def ten_cap(cap):
    return " − ".join(MA_MOI.get(x, x) for x in cap.split(" − "))


def b_mu_idf(d):
    dong = []
    for p in d["mu"]["chinh"]["theo_p"]:
        o = [dam(so(float(p), 1)) if p in ("1", "2") else so(float(p), 1)]
        for t in TAP:
            x = d["mu"][t]["theo_p"][p]
            o += [so(100 * x["ti_le_tu_chung_A_k"], 1), *(so(v, 4) for v in x["LSA"]), *(so(v, 4) for v in x["H"])]
        dong.append(o)
    hai = ["từ chung (\\%)", *HAI, *HAI]
    return bang("r" * 11, [["", "\\multicolumn{5}{c}{Tập chính}", "\\multicolumn{5}{c}{Tập mở rộng}"],
                           ["", *(["", "\\multicolumn{2}{c}{LSA}", "\\multicolumn{2}{c}{BM25 + LSA}"] * 2)], ["$p$", *hai, *hai]], dong)


def b_idf_theo_k(d):
    dong = []
    for t in TAP:
        x = d["mu"][t]["theo_k"]
        dong += [[TEN[t] if i == 0 else "", k, *(so(v, 4) for p in ("1", "2") for v in x[p][k]["LSA"]), *(so(v, 4) for p in ("1", "2") for v in x[p][k]["H"])] for i, k in enumerate(x["1"])]
    return bang("lrrrrrrrrr", [["", "", "\\multicolumn{2}{c}{LSA, idf}", "\\multicolumn{2}{c}{LSA, idf²}", "\\multicolumn{2}{c}{BM25 + LSA, idf}", "\\multicolumn{2}{c}{BM25 + LSA, idf²}"],
                               ["Tập", "$k$", *(HAI * 4)]], dong, ngat=(len(dong) // 2,))


def b_vi_du(d):
    x = d["vi_du"]
    tu = list(x["ti_le_trong_so_truy_van"]["1"])
    return bang("lrrrr", [["", "\\multicolumn{2}{c}{Trọng số trong truy vấn (\\%)}", "\\multicolumn{2}{c}{Độ dài trong $U_k$}"], ["Từ gốc", "idf", "idf²", "idf", "idf²"]],
                [[f"\\texttt{{{w}}}", *(so(100 * x["ti_le_trong_so_truy_van"][p][w], 1) for p in ("1", "2")), *(so(x["do_dai_trong_U_k"][p][w], 2) for p in ("1", "2"))] for w in tu])


def b_bo_buoc(d):
    dong = []
    for t in TAP:
        x = d["bo_buoc"][t]["bien_the"]
        for i, (ten, v) in enumerate(list(x.items())[1:]):
            dong.append([TEN[t] if i == 0 else "", ten.replace("%", "\\%"), nguyen(v["so_tu"]), *(chenh(v["chenh"][m]["R@100"], 3) for m in ("LSA 1", "LSA 2", "H 2"))])
    return bang("llrrrr", [["", "", "", "\\multicolumn{3}{c}{Chênh R@100 so với đủ 7 bước}"], ["Tập", "Biến thể", "Số từ", "L1, $k=100$", "L3", "H4"]], dong, ngat=(len(dong) // 2,))


def b_tach_mu(d):
    hang = (("TF-IDF, không SVD", "không SVD, 1", "không SVD, 2", "không SVD: idf² − idf"), ("LSA: đổi cả hai", "1, 1", "2, 2", "LSA: idf² − idf"),
            ("LSA: chỉ đổi không gian con", "1, 1", "2, 1", "chỉ đổi không gian con"), ("LSA: chỉ đổi trọng số khi chiếu", "1, 1", "1, 2", "chỉ đổi trọng số khi chiếu"))
    dong = []
    for t in TAP:
        x = d["tach_mu"][t]
        for i, (ten, a, b, c) in enumerate(hang):
            dong.append([TEN[t] if i == 0 else "", ten, so(x["trung_binh"][a][0], 4), so(x["trung_binh"][b][0], 4), *(chenh(x["chenh"][c][s], 3) for s in HAI)])
    return bang("llrrrr", [["", "", "\\multicolumn{2}{c}{nDCG@10}", "\\multicolumn{2}{c}{Chênh idf² − idf}"], ["Tập", "Phần được đổi", "idf", "idf²", *HAI]], dong, ngat=(4,))


def b_tim_lai(d):
    dong = []
    for t in TAP:
        x = d["tim_lai"][t]["theo_p"]
        for k in ("50", "100"):
            v = [x[p][k]["MRR"] for p in x]
            dong.append([TEN[t] if k == "50" else "", k, *(dam(so(a, 4)) if a == max(v) else so(a, 4) for a in v)])
    cac_p = list(d["tim_lai"]["chinh"]["theo_p"])
    return bang("lr" + "r" * len(cac_p), [["", "", f"\\multicolumn{{{len(cac_p)}}}{{c}}{{số mũ $p$ của idf}}"], ["Tập", "$k$", *(so(float(p), 1) for p in cac_p)]], dong, ngat=(2,))


def b_khong_nhan(d):
    """Với mỗi tập: ma trận được phép đo không nhãn chọn, ma trận của L3, L1, và số cao nhất của từng chỉ số trong lưới."""
    dong = []
    for t in TAP:
        ds = d["khong_nhan"][t]["luoi"]
        mot = lambda p: next(r for r in ds if (r["tf"], r["p"], r["beta"]) == ("1 + ln tf", p, 1.0))  # noqa: E731
        chon = max(ds, key=lambda r: r["MRR"])
        ten = f"{chon['tf'].replace('1 + ln tf', '$1+\\ln tf$')}, $p={chon['p']}$, $\\beta={so(chon['beta'], 1).replace(',', '{,}')}$"
        for i, (vai, x) in enumerate((("$p=1$, $\\beta=1$ (tf×idf thường)", mot(1)), ("$p=2$, $\\beta=1$ (L3)", mot(2)), (f"MRR cao nhất: {ten}", chon))):
            dong.append([TEN[t] if i == 0 else "", vai, so(x["MRR"], 4), *(so(x[m][j], 4) for m in ("LSA", "H") for j in (0, 1))])
        dong.append(["", "Cao nhất từng cột trong lưới", so(chon["MRR"], 4), *(so(max(r[m][j] for r in ds), 4) for m in ("LSA", "H") for j in (0, 1))])
        dong.append(["", "Spearman với MRR", "", *(so(d["khong_nhan"][t]["spearman"][f"{m} {c}"], 2) for m in ("LSA", "H") for c in HAI)])
    return bang("llrrrrr", [["", "", "", "\\multicolumn{2}{c}{LSA}", "\\multicolumn{2}{c}{BM25 + LSA}"], ["Tập", "Ma trận", "MRR", *HAI, *HAI]], dong, ngat=(5,))


def b_xac_nhan(d):
    dong = [[ten_cap(x["cap"]), x["chi_so"], vai, f"{so(x['chenh'], 4, True)} {khoang(x['ci'])}", so(x["p_holm"], 4), dam("đạt") if x["ket_luan"] == "đạt" else x["ket_luan"]]
            for ho, vai in (("chinh", "chính"), ("bo_tro", "bổ trợ")) for x in d["xn"][ho]]
    return bang("lllrrl", ["Cặp", "Chỉ số", "Vai trò", "Chênh [CI 95\\%]", "$p$ Holm", "Kết luận"], dong, ngat=(2,))


def b_chi_phi_idf(d):
    dong = []
    for t in TAP:
        for i, (p, o) in enumerate(d["cp_idf"][t]["theo_p"].items()):
            dong.append([TEN[t] if i == 0 else "", p, so(o["100"]["sigma_1"], 2), so(o["100"]["sigma_k"], 2), so(o["100"]["sigma_1"] / o["100"]["sigma_k"], 1), f"{so(100 * o['100']['nang_luong_giu'], 1)}\\%", *(str(o[k]["so_buoc"]) for k in ("50", "100"))])
    return bang("lrrrrrrr", [["", "", "", "", "", "", "\\multicolumn{2}{c}{Số bước S2}"], ["Tập", "$p$", "$\\sigma_1$", "$\\sigma_{100}$", "$\\sigma_1/\\sigma_{100}$", "Giữ ở $k=100$", "$k=50$", "$k=100$"]], dong, ngat=(3,))


def b_khac_tu(d):
    dong = []
    for t in TAP:
        o = {str(r["p"]): r["H@100"] for r in d["khac_tu"][t]["luoi"] if r["k"] == 100}
        dong.append((TEN[t], d["khac_tu"][t], o))
    dong += [(ten, d["khong_chung"][t], d["khong_chung"][t]["H@100"]) for t, ten in (("ba", "Kho thứ ba"), ("tu", "Kho thứ tư"))]
    pt = lambda v: f"{so(100 * v, 1)}\\%"
    return bang("lrrrrrr", [["", "", "", "", "\\multicolumn{3}{c}{LSA}"], ["Kho", "Số tài liệu", "Ngẫu nhiên", "BM25", "$p=1$", "$p=2$", "$p=3$"]],
                [[ten, nguyen(x["so_tai_lieu"]), pt(x["ngau_nhien"]), pt(0), *(dam(pt(o[p])) if o[p] == max(o.values()) else pt(o[p]) for p in "123")] for ten, x, o in dong])


def b_khong_chung(d):
    dong, pp = [], ("T2", "L1", "L3", "H2", "H4")
    for t in TAP:
        x = d["khong_chung"][t]
        for nhan, ten in (("tap_chi", "cùng tạp chí"), ("trich_dan", "trích dẫn")):
            o = x[nhan]
            dong.append([TEN[t] if nhan == "tap_chi" else "", ten, nguyen(o["cap_lien_quan"]), f"{nguyen(o['cap_khong_chung_tu'])} ({so(100 * o['cap_khong_chung_tu'] / o['cap_lien_quan'], 1)}\\%)", *(nguyen(o["trong_top_100"][m]) for m in pp)])
        dong.append(["", "mọi bài", "–", nguyen(x["moi_bai"]["cap_khong_chung_tu"]), *(nguyen(x["moi_bai"]["trong_top_100"][m]) for m in pp)])
    return bang("llrrrrrrr", [["", "", "Cặp", "Không chung", "\\multicolumn{5}{c}{Không chung từ, trong top 100}"], ["Tập", "Nhãn", "liên quan", "từ gốc nào", "BM25", "L1", "L3", "H2", "H4"]], dong, ngat=(3,))


def b_them_bai(d):
    dong = []
    for t in TAP:
        for i, (cach, theo_f) in enumerate(d["them"][t]["theo_cach"].items()):
            for j, (f, o) in enumerate(theo_f.items()):
                c = [o[f"p=2 {ten} LSA {s}"] for ten in ("gập thêm", "cập nhật") for s in HAI]
                dong.append([TEN[t] if i == j == 0 else "", cach if j == 0 else "", f"{round(100 * (1 - float(f)))}\\%", *(f"{so(x['chenh'], 3, True)} {khoang(x['ci'], 3)}" for x in c)])
    return bang("lllrrrr", [["", "", "", "\\multicolumn{2}{c}{Gập thêm}", "\\multicolumn{2}{c}{Cập nhật SVD}"], ["Tập", "Bài mới", "Phần mới", *HAI * 2]], dong, ngat=(9,))


def b_nang_luong_moi(d):
    dong = []
    for t, ten in (("ba", "Kho thứ ba"), ("tu", "Kho thứ tư")):
        for i, (p, o) in enumerate(d["nl_moi"][t]["theo_p"].items()):
            dong.append([ten if i == 0 else "", p, *(f"{so(100 * o[f'ti_le_tu_chung_{m}'], 1)}\\%" for m in ("A", "A_k")), f"{so(100 * o['df_trung_vi_tu_nang'], 1)}\\%", str(o["so_buoc"]), ", ".join(o["tu_nang_nhat"][:6])])
    return bang("lrrrrrl", [["", "", "\\multicolumn{2}{c}{Phần của từ chung}", "Trung vị", "Số bước", ""], ["Kho", "$p$", "trong $A$", "trong $A_k$", "$df/n$", "S2", "Sáu từ gốc nặng nhất trong $A_k$"]], dong, ngat=(3,))


def b_ngan(d):
    dong = []
    for t in TAP:
        for i, (m, o) in enumerate(d["ngan"][t]["theo_so_tu"].items()):
            c = [o["chenh"][f"H4 − H2 {s}"] for s in HAI]
            dong.append([TEN[t] if i == 0 else "", m, *(so(o["trung_binh"][x][s], 4) for s in HAI for x in ("T2", "H2", "H4")), *(f"{so(x['chenh'], 3, True)} {khoang(x['ci'], 3)}" for x in c)])
    return bang("llrrrrrrrr", [["", "", "\\multicolumn{3}{c}{nDCG@10}", "\\multicolumn{3}{c}{R@100}", "\\multicolumn{2}{c}{H4 − H2}"], ["Tập", "Số từ", *("BM25", "H2", "H4") * 2, *HAI]], dong, ngat=(4,))


def b_alpha(d):
    dong = []
    for t in TAP:
        ds = d["ngan"][t]["theo_alpha"]
        for i, (c, ten) in enumerate((("MRR", "MRR, không dùng nhãn"), ("nDCG@10", "nDCG@10"), ("R@100", "R@100"))):
            cao = max(r[c] for r in ds)
            dong.append([TEN[t] if i == 0 else "", ten, *(dam(so(r[c], 3)) if r[c] == cao else so(r[c], 3) for r in ds)])
    return bang("ll" + "r" * 11, [["", "", "\\multicolumn{11}{c}{$\\alpha$}"], ["Tập", "Thước đo", *(so(r["alpha"], 1) for r in d["ngan"]["chinh"]["theo_alpha"])]], dong, ngat=(3,))


def b_kho_ba(d):
    dong = [[x["cap"], x["chi_so"], vai, f"{so(x['chenh'], 4, True)} {khoang(x['ci'])}", "{} / {}".format(*x["tap_chi_tang_giam"]), so(x["p_holm"], 4), dam("đạt") if x["ket_luan"] == "đạt" else x["ket_luan"]]
            for ho, vai in (("chinh", "chính"), ("bo_tro", "bổ trợ")) for x in d["ba"][ho]]
    return bang("lllrrrl", ["Cặp", "Chỉ số", "Vai trò", "Chênh [CI 95\\%]", "Tăng / giảm", "$p$ Holm", "Kết luận"], dong, ngat=(3,))


def b_kho_tu(d):
    dong = [[x["cap"], x["chi_so"], vai, f"{so(x['chenh'], 4, True)} {khoang(x['ci'])}", "{} / {}".format(*x["truy_van_tang_giam"]), so(x["p_holm"], 4), dam("đạt") if x["ket_luan"] == "đạt" else x["ket_luan"]]
            for ho, vai in (("chinh", "chính"), ("lap_lai", "lặp lại")) for x in d["tu"][ho]]
    return bang("lllrrrl", ["Cặp", "Chỉ số", "Vai trò", "Chênh [CI 95\\%]", "Tăng / giảm", "$p$ Holm", "Kết luận"], dong, ngat=(2,))


def b_kho_tu_tb(d):
    ten = {"T2": TEN_PP["T2"], "L1": "L1: LSA trên tf×idf, $k=100$", "L3": "L3: LSA trên tf×idf²", "H2": TEN_PP["H2"], "H4": "H4: BM25 + L3, $\\alpha=0{,}5$", "H7": "H7: BM25 + L3, $\\alpha=0{,}7$"}
    x = d["tu"]["trung_binh"]
    cao = {c: max(v[c] for v in x.values()) for c in HAI}
    return bang("lrr", ["Phương pháp", *HAI], [[v, *(dam(so(x[m][c], 4)) if x[m][c] == cao[c] else so(x[m][c], 4) for c in HAI)] for m, v in ten.items()], ngat=(1, 3))


def b_kho_ba_tb(d):
    ten = {"T2": TEN_PP["T2"], "L1": "L1: LSA trên tf×idf, $k=100$", "L3": "L3: LSA trên tf×idf²", "L5": "L5: như L3, $\\beta=0{,}5$", "H2": TEN_PP["H2"], "H4": "H4: BM25 + L3", "H6": "H6: BM25 + L5"}
    x = d["ba"]["trung_binh"]
    cao = {c: max(v[c] for v in x.values()) for c in HAI}
    return bang("lrr", ["Phương pháp", *HAI], [[v, *(dam(so(x[m][c], 4)) if x[m][c] == cao[c] else so(x[m][c], 4) for c in HAI)] for m, v in ten.items()], ngat=(1, 4))


def b_xac_nhan_tb(d):
    ten = {"T2": TEN_PP["T2"], "L1": TEN_PP["L1"], "LB": "L3: LSA trên tf×idf²", "LC": "L4: LSA, chia căn tổng cột", "CA1": TEN_PP["CA1"], "H2": TEN_PP["H2"], "HB": "H4: BM25 + L3", "HC": "H5: BM25 + L4", "HC7": "H5 với $\\alpha=0{,}7$", "CA2": TEN_PP["CA2"]}
    dong = [[v, *(so(d["xn"]["tap"][t]["nhan"]["tap_chi"]["trung_binh"][m][c], 4) for t in ("mo_rong", "chinh") for c in HAI)] for m, v in ten.items()]
    return bang("lrrrr", [["", "\\multicolumn{2}{c}{Kho mở rộng}", "\\multicolumn{2}{c}{Kho chính (mô tả)}"], ["Phương pháp", *HAI, *HAI]], dong, ngat=(1, 5))


def b_nhan_trich(d):
    dong = []
    for cap in ("H2 − T2", "L1 − T2", "CA1 − L1", "CA2 − T2", "HB − H2", "HC − H2"):
        for i, t in enumerate(TAP):
            x = d["td_nhan"]["tap"][t]["nhan"]
            dong.append([ten_cap(cap) if i == 0 else "", TEN[t], chenh(x["tap_chi"]["chenh"][cap]["R@100"], 3), *(chenh(x[n]["chenh"][cap]["R@100"], 3) for n in ("trich_1", "trich_1_khac_tap_chi")),
                         chenh(x["trich_1"]["chenh"][cap]["nDCG@10"], 3)])
    return bang("llrrrr", [["", "", "\\multicolumn{3}{c}{R@100}", "nDCG@10"], ["Cặp", "Tập", "nhãn tạp chí", "nhãn trích dẫn", "trích dẫn, khác tạp chí", "nhãn trích dẫn"]], dong, ngat=(2, 4, 6, 8, 10))


def b_k_lon(d):
    dong = []
    for t in TAP:
        x = d["tach"]["tap"][t]["k_lon"]
        dong += [[TEN[t] if i == 0 else "", nguyen(int(k)), so(v[0], 4), so(v[1], 4), chenh(x["T2_tru_L1"][k][HAI[0]])] for i, (k, v) in enumerate(x["L1"].items())]
        dong += [["", "TF-IDF", so(x["T1"][0], 4), so(x["T1"][1], 4), "--"], ["", "BM25", so(x["T2"][0], 4), so(x["T2"][1], 4), "--"]]
    return bang("lrrrr", ["Tập", "$k$ của L1", "nDCG@10", "R@100", "BM25 − L1, nDCG@10"], dong, ngat=(len(dong) // 2,))


BANG = {"tach_ca": b_tach_ca, "tach_bien_the": b_tach_bien_the, "k_lon": b_k_lon, "pheu": b_pheu, "tap": b_tap, "deerwester": b_deerwester, "theo_k": b_theo_k, "kiem_thu_chinh": lambda d: b_kiem_thu(d, "chinh"), "kiem_thu_mo_rong": lambda d: b_kiem_thu(d, "mo_rong"),
        "mach": b_mach, "cap": b_cap, "kem": b_kem, "rieng": b_rieng, "e1": b_e1, "p1": b_p1, "n1": b_n1, "n2": b_n2, "h4b": b_h4b, "n9": b_n9, "luu_tru": b_luu_tru, "xap_xi": b_xap_xi,
        "phep_toan": b_phep_toan, "n5": b_n5, "luong": b_luong, "thang_thua": b_thang_thua, "tieng_duc": b_tieng_duc, "chieu": b_chieu, "cham_tay": b_cham_tay, "kappa": b_kappa,
        "duoc_mat": b_duoc_mat, "gia_thuyet": b_gia_thuyet, "mu_idf": b_mu_idf, "idf_theo_k": b_idf_theo_k, "vi_du": b_vi_du, "bo_buoc": b_bo_buoc, "tach_mu": b_tach_mu, "tim_lai": b_tim_lai, "khong_nhan": b_khong_nhan, "ngan": b_ngan, "nang_luong_moi": b_nang_luong_moi, "them_bai": b_them_bai, "khac_tu": b_khac_tu, "khong_chung": b_khong_chung, "chi_phi_idf": b_chi_phi_idf, "alpha": b_alpha, "kho_ba": b_kho_ba, "kho_tu": b_kho_tu, "kho_tu_tb": b_kho_tu_tb, "kho_ba_tb": b_kho_ba_tb, "xac_nhan": b_xac_nhan, "xac_nhan_tb": b_xac_nhan_tb, "nhan_trich": b_nhan_trich, "tham_so_khoa": b_tham_so_khoa}


# ------------------------------------------------------------------- kiểm số trong lời văn

# Hằng số của giao thức, công thức và số trích từ tài liệu khác. Số đo của đề tài không nằm ở đây mà ở ``so_loi_van``.
HANG_SO = {
    "ngưỡng, tham số, lưới": ("0,002", "−0,002", "0,005", "−0,005", "0,05", "0,5", "0,1", "1,2", "0,75", "10.000", "1.000"),
    "ngưỡng hiển thị trong công thức và hình": ("1,00",),
    "số mũ p của idf; 100·e^(−2p) với p = 1 và 2": ("2,5", "13,5", "1,8"),
    "[deerwester1990] MED, CISI": ("0,51", "0,45", "0,11"),
    "[boyack2011] độ mạch lạc, cỡ dữ liệu": ("0,0980", "0,0815", "0,0758", "2,15"),
    "[grennan2019] số kiểu trích dẫn": ("1.564",),
}


def giay_doc_54_file():
    """Thời gian đọc 54 file CSV: log máy không có trong repo, nên đọc từ bảng của ``report/02_du_lieu.md``."""
    x = re.findall(r"Thời gian, 4 tiến trình \| (\d{1,3}(?:\.\d{3})+) s ", (GOC / "report/02_du_lieu.md").read_text(encoding="utf8"))
    assert len(x) == 1, x
    return x[0]


def so_loi_van(d):
    """Các số chỉ có trong lời văn, mỗi số lấy từ một chỗ có tên trong json."""
    n9, n10, n4, tl = d["n9"], d["n10"], d["h1"], d["tl"]
    q = tl["rq1"]
    ra = {"số dòng CSV": nguyen(d["gop"]["tong"]["so_dong"]), "số dòng có tiêu đề": nguyen(d["gop"]["tong"]["so_dong_co_tieu_de"]), "số hàng Parquet": nguyen(d["gop"]["tong"]["so_hang"]),
          "số bài có tóm tắt": nguyen(d["phu"]["co_tom_tat_tu_20"]), "tỉ lệ có tóm tắt (%)": so(100 * d["phu"]["ti_le_tu_20"], 1), "bài chung của hai kho": nguyen(d["kho"]["so_bai_kho_chung"]),
          "hàng không gộp": nguyen(n9["k100"]["ma_tran"]["dong_khong_gop"]), "hàng gộp": nguyen(n9["k100"]["ma_tran"]["so_hang"]), "CSR không gộp (GB)": so(n9["k100"]["ma_tran"]["csr_khong_gop_gb"], 1),
          "CSR gộp (MB)": so(n9["k100"]["ma_tran"]["csr_gop_mb"], 1), "số từ của ma trận 103 GB": nguyen(n9["k100"]["ma_tran"]["so_tu"]),
          "S3 với Householder (s)": so(n10["svd"]["S3_l120_q2_householder"]["thoi_gian_s"]["trung_vi"], 2), "S3 với CholeskyQR2 (s)": so(n10["svd"]["S3_l120_q2_cholesky_qr2"]["thoi_gian_s"]["trung_vi"], 2),
          "S3: Householder / CholeskyQR2": so(n10["svd"]["S3_l120_q2_householder"]["thoi_gian_s"]["trung_vi"] / n10["svd"]["S3_l120_q2_cholesky_qr2"]["thoi_gian_s"]["trung_vi"], 1),
          "L1 k=100 trừ 800, R@100, chính": chenh(q["chinh"]["chenh"]["L1"]["100 − 800"]["R@100"]),
          "phát triển, H2 − H1, mở rộng": so(d["kt"]["phat_trien"]["mo_rong"]["cap"]["H2 − H1"]["so_sanh"]["nDCG@10"]["chenh"], 4, True),
          "tỉ lệ tiêu đề tiếng Đức (%)": so(100 * nhom_duc(d, "mo_rong")["L1 − T2"]["trong"]["n"] / d["kt"]["kiem_thu"]["mo_rong"]["so_truy_van"], 1),
          "đọc 54 file CSV (s)": giay_doc_54_file(),
          "tài liệu E1": " ".join(nguyen(d["kt"]["kiem_thu"][t]["E1"]["so_tai_lieu_chung"]) for t in TAP)}
    for t in TAP:
        for m in ("H2", "L1"):
            ra[f"tỉ số R@100 {m}/T2 của ba nhóm, từ nhiều đến ít từ chung, {t}"] = " ".join(so(x[m] / x["T2"], 2) for x in tl["theo_khong_chung"][t]["nhom"])
        ra[f"T2 − L1 hẹp lại khi thêm tóm tắt, L1 cố định k = 100, {t}"] = chenh(d["kt"]["kiem_thu"][t]["bao_rieng"]["E1 H2c L1_k100"]["nDCG@10"])
        ra[f"cỡ ma trận N1, {t}"] = " ".join(nguyen(v) for v in d["n1"][t]["ma_tran"]["kich_thuoc"])
    rho = max(abs(x["rho"]) for t in TAP for c in CAP3 for x in tl["loi"][t]["cap"][c]["R@100"]["spearman"].values())
    ra["|ρ| lớn nhất với chênh R@100"] = so(rho, 2)
    int8 = max(abs(v) for t in TAP for m in ("L1", "H2") for c, v in n4[t]["kieu_so"]["bien_the"]["int8"][m]["chenh"].items() if c in HAI)
    ra["int8: chỉ số đổi nhiều nhất, làm tròn lên"] = so(Decimal(repr(int8)).quantize(Decimal("0.0001"), rounding=ROUND_UP))
    ra["S2, k = 800, 4 luồng: tăng tốc ở hai lượt đo"] = " ".join(so(d["h7"][t]["svd"]["thoi_gian_s"]["S2"]["4"]["tang_toc"], 2) for t in ("mo_rong", "mo_rong_luot2"))
    x = d["td_nhan"]["tap"]["mo_rong"]["nhan"]["trich_1_khac_tap_chi"]["chenh"]["H2 − T2"]["nDCG@10"]
    ra["nhãn trích dẫn khác tạp chí, H2 − T2, nDCG@10, mở rộng"] = chenh(x, 3)
    for p in ("1", "2"):
        for t in TAP:
            ra[f"df trung vị của 50 từ nặng nhất, p = {p}, {t} (%)"] = so(100 * d["tach_mu"][t]["tu_nang_nhat"][p]["ti_le_tai_lieu_trung_vi_50_tu"], 1)
        ra[f"năng lượng A_k giữ lại, p = {p}, chính (%)"] = so(100 * d["mu"]["chinh"]["theo_p"][p]["giu_lai"], 1)
    ra["hạng trong ví dụ graphite: BM25, L1, L3, H2, H4"] = " ".join(nguyen(d["vi_du"]["hang"][m]) for m in ("T2", "L1", "L3", "H2", "H4"))
    for c, v in d["vi_du"]["tu_hiem"].items():
        ra[f"độ dài trong U_k của từ hiếm, {c}, idf và idf²"] = " ".join(so(v[p]["do_dai_trong_U_k"], 2) for p in ("1", "2"))
    ra["kho thứ ba: số bài, tạp chí, truy vấn, kho sau tiền xử lý"] = " ".join(nguyen(v) for v in (d["ba_kho"]["so_bai"], d["ba_kho"]["so_tap_chi"], d["ba_kho"]["so_truy_van"], d["ba"]["kho"]["so_tai_lieu"]))
    for x in d["ba"]["mo_ta_cap"]:
        ra[f"kho thứ ba, mô tả: {x['cap']} {x['chi_so']}"] = f"{so(x['chenh'], 4, True)} {khoang(x['ci'])}"
    for t in TAP:
        o = d["khong_chung"][t]["tap_chi"]
        ra[f"không chung từ, {t}: tỉ lệ đúng của L1, L3 và tỉ lệ nền (%)"] = " ".join(so(100 * v, 1) for v in (o["ti_le_dung"]["L1"], o["ti_le_dung"]["L3"], o["ti_le_nen"]))
    for t, x in d["hai_tang"].items():
        ra[f"hai tầng, {t}: R@100 với α sau 0,9; α sau 0,5; một tầng α 0,8; chênh"] = " ".join((*(so(x["theo_sau"][a]["R@100"], 4) for a in ("0.9", "0.5")), so(x["theo_sau"]["0.8"]["mot_tang"]["R@100"], 4), so(x["theo_sau"]["0.9"]["chenh_R@100"], 4, True)))
    for t, x in d["khac_tu"].items():
        ra[f"khác từ, {t}: Spearman với nDCG@10, R@100"] = " ".join(so(v, 2) for v in x["spearman"].values())
    for t, x in d["them"].items():
        for c in HAI:
            cac = [o for theo_f in x["theo_cach"].values() for o in theo_f.values()]
            ra[f"thêm bài, {t} {c}: L3 gập thêm thấp nhất; L1 tính lại; mất nhiều nhất; mất nhiều nhất khi 10% mới"] = " ".join((
                so(min(o[f"p=2 gập thêm LSA {c}"]["tb"] for o in cac), 4), so(x["tinh_lai"]["1"][f"LSA {c}"], 4), so(min(o[f"p=2 gập thêm LSA {c}"]["chenh"] for o in cac), 4, True),
                so(min(theo_f["0.9"][f"p=2 gập thêm LSA {c}"]["chenh"] for theo_f in x["theo_cach"].values()), 4, True)))
    ra["kho thứ tư: số bài, tạp chí, kho"] = " ".join(nguyen(v) for v in (d["tu_kho"]["so_bai"], d["tu_kho"]["so_tap_chi"], d["tu"]["kho"]["so_tai_lieu"]))
    for x in d["tu"]["mo_ta_cap"]:
        ra[f"kho thứ tư, mô tả: {x['cap']} {x['chi_so']}"] = f"{so(x['chenh'], 4, True)} {khoang(x['ci'])}"
    ra["kho thứ ba: Spearman của phép đo không nhãn"] = " ".join(so(v, 2) for v in d["ba"]["khong_nhan"]["spearman"].values())
    demo = d["demo"]["mo_demo_compose"]
    ra["thời gian mở demo (s)"] = " ".join(so(v / 1000, 1) for v in thoi_gian_mo(demo))
    ra["độ dài hàng của 'malaria' trong U"] = so(do_dai_malaria(d), 3)
    return ra


def thoi_gian_mo(demo):
    """Trung vị, nhỏ nhất, lớn nhất của năm lần mở bản cuối (đợt 2, bản mới)."""
    x = sorted(v["tong_ms"] for v in demo["lan"] if v["nhom"] == "ngay_19_dot_2_moi")
    assert len(x) == 5, len(x)
    return x[2], x[0], x[-1]


def do_dai_malaria(d):
    """Độ dài hàng của từ "malaria" trong U_800, từ câu "malaria vaccine" của demo."""
    ca = [v for v in tim_cau(d["chon"], "malaria vaccine") if "malaria" in v.get("tu", {})]
    return ca[0]["tu"]["malaria"]["do_dai_u_L1"]


def tim_cau(x, cau):
    if isinstance(x, dict):
        if x.get("cau") == cau:
            yield x
        x = list(x.values())
    if isinstance(x, list):
        for v in x:
            yield from tim_cau(v, cau)


SO_THAP_PHAN = re.compile(r"(?<![\d.,])\d+(?:\.\d{3})*,\d+(?!\d)")
SO_NGHIN = re.compile(r"(?<![\d.,/])\d{1,3}(?:\.\d{3})+(?![\d,])")
SO_CO_DAU = re.compile(r"(?<![\w\-−+)}])([+−-])(\d+(?:\.\d{3})*,\d+)(?!\d)")    # "BM25 − 0,002" có khoảng trắng là phép trừ, không tính


def loi_van(s):
    """Phần chữ của một file .tex: bỏ chú thích, nhãn, hình, liên kết, mã nguồn; ``{,}`` đổi thành dấu phẩy."""
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = re.sub(r"\\begin\{(verbatim|tikzpicture)\}.*?\\end\{\1\}", " ", s, flags=re.S)
    s = re.sub(r"\\(?:hinh(?:ve)?|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\(?:url|label|ref|cite|vspace|input|bangso|texttt)\*?\{[^}]*\}", " ", s)
    return s.replace("{,}", ",")


def cac_so(s):
    s = loi_van(s)
    return set(SO_THAP_PHAN.findall(s)) | set(SO_NGHIN.findall(s))


def cac_so_co_dau(s):
    """Các số viết sát dấu + hoặc −; dấu trừ của bàn phím đổi thành −."""
    return {("−" if dau == "-" else dau) + x for dau, x in SO_CO_DAU.findall(loi_van(s))}


def tap_nguon(d, bang_sinh):
    ra = set()
    for s in (*bang_sinh.values(), *so_loi_van(d).values()):
        ra |= cac_so(s) | cac_so_co_dau(s)
    for v in HANG_SO.values():
        ra |= set(v)
    return ra


def kiem(d, bang_sinh):
    """Danh sách lỗi; rỗng là đạt."""
    loi = []
    co = {p.stem for p in (DAY / "bang").glob("*.tex")}
    loi += [f"thiếu file bang/{k}.tex" for k in bang_sinh.keys() - co] + [f"file thừa bang/{k}.tex" for k in co - bang_sinh.keys()]
    loi += [f"bang/{k}.tex khác bản sinh từ json" for k in bang_sinh.keys() & co if (DAY / "bang" / f"{k}.tex").read_text(encoding="utf8") != bang_sinh[k]]
    chuong = {p.name: p.read_text(encoding="utf8") for p in sorted((DAY / "chuong").glob("*.tex"))}
    nap = [k for s in chuong.values() for k in re.findall(r"\\bangso\{([^}]*)\}", s)]
    loi += [f"bảng {k} không được nạp" for k in bang_sinh.keys() - set(nap)] + [f"nạp bảng lạ {k}" for k in set(nap) - bang_sinh.keys()] + [f"bảng {k} nạp hai lần" for k in set(nap) if nap.count(k) > 1]
    nguon_so = tap_nguon(d, bang_sinh)
    for ten, s in chuong.items():
        if ten != "90_tai_lieu.tex":
            la = cac_so(s) - nguon_so
            loi += [f"{ten}: số {x} không có trong nguồn" for x in sorted(la)]
            loi += [f"{ten}: {x} không có trong nguồn với dấu này" for x in sorted(cac_so_co_dau(s) - nguon_so) if x[1:] not in la]
    trich = [k.strip() for s in chuong.values() for g in re.findall(r"\\cite\{([^}]*)\}", s) for k in g.split(",")]
    muc = re.findall(r"\\bibitem\{([^}]*)\}", chuong["90_tai_lieu.tex"])
    if list(dict.fromkeys(trich)) != muc:
        loi.append(f"danh mục tài liệu không theo thứ tự trích dẫn đầu tiên hoặc thừa, thiếu mục: {set(trich) ^ set(muc)}")
    return loi


def ma_bam_nguon():
    """Mã băm (16 ký tự đầu của SHA-256) của mọi file tạo nên bao_cao.pdf. File chữ quy về xuống dòng LF, vì git có thể đổi."""
    tex = [DAY / "bao_cao.tex", *sorted((DAY / "chuong").glob("*.tex")), *sorted((DAY / "bang").glob("*.tex"))]
    chu = "\n".join(p.read_text(encoding="utf8") for p in tex)
    hinh = [KQ / x for x in re.findall(r"\\hinh(?:\[[^\]]*\])?\{([^}#]*)\}", chu)] + [DAY / "hinh" / x for x in re.findall(r"\\hinhve(?:\[[^\]]*\])?\{([^}#]*)\}", chu)]
    bam = lambda b: hashlib.sha256(b).hexdigest()[:16]
    ra = {p.relative_to(DAY).as_posix(): bam(p.read_bytes().replace(b"\r\n", b"\n")) for p in tex}
    return ra | {("hinh/" if p.parent == DAY / "hinh" else "results/") + (p.name if p.parent == DAY / "hinh" else p.relative_to(KQ).as_posix()): bam(p.read_bytes()) for p in sorted(set(hinh))}


def kiem_pdf():
    """Danh sách lỗi: PDF không phải bản biên dịch từ nguồn hiện tại."""
    f, pdf = DAY / "bao_cao.nguon.json", DAY / "bao_cao.pdf"
    if not f.exists() or not pdf.exists():
        return ["thiếu bao_cao.pdf hoặc bao_cao.nguon.json"]
    cu, moi = json.loads(f.read_text(encoding="utf8")), ma_bam_nguon()
    loi = [f"bao_cao.pdf cũ hơn nguồn: {k} đã đổi, thêm hoặc bỏ" for k in sorted(moi.keys() | cu["nguon"].keys()) if moi.get(k) != cu["nguon"].get(k)]
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != cu["pdf_sha256"]:
        loi.append("bao_cao.pdf không phải bản đã ghi mã băm")
    return loi


def main():
    if "--ghi-ma-bam" in sys.argv[1:]:
        x = {"nguon": ma_bam_nguon(), "pdf_sha256": hashlib.sha256((DAY / "bao_cao.pdf").read_bytes()).hexdigest()}
        (DAY / "bao_cao.nguon.json").write_text(json.dumps(x, ensure_ascii=False, indent=1) + "\n", encoding="utf8", newline="\n")
        print(f"đã ghi mã băm của {len(x['nguon'])} file nguồn")
        return 0
    d = nguon()
    b = {k: f(d) for k, f in BANG.items()}
    if "--kiem" in sys.argv[1:]:
        loi = kiem(d, b) + kiem_pdf()
        print("\n".join(loi) if loi else f"{len(b)} bảng trùng json; mọi số thập phân và số có phân nhóm trong lời văn đều có trong nguồn, đúng dấu; tài liệu tham khảo khớp; PDF đúng với nguồn")
        return 1 if loi else 0
    (DAY / "bang").mkdir(exist_ok=True)
    for k, s in b.items():
        (DAY / "bang" / f"{k}.tex").write_text(s, encoding="utf8", newline="\n")
    print(f"đã ghi {len(b)} bảng vào {DAY.relative_to(GOC) / 'bang'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
