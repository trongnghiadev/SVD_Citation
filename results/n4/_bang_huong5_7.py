"""Sinh mọi bảng số của ``report/21_toi_uu_huong5_7.md`` từ json đã ghi, và kiểm báo cáo có đúng các bảng đó không.

Không đo lại. Mỗi ô tính từ số thô trong json bằng số thập phân (``Decimal``) và chỉ làm tròn **một lần** lúc in, nửa
làm tròn ra xa 0. Không dùng các trường đã làm tròn sẵn của json (``chenh_tb``, ``tang_toc``...), vì làm tròn hai lần có
thể lệch một đơn vị ở chữ số cuối.

Chạy: ``python results/n4/_bang_huong5_7.py`` in các bảng; thêm ``--kiem`` để so với báo cáo (mã thoát 1 nếu lệch).
"""
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from statistics import median

BAO_CAO = "report/21_toi_uu_huong5_7.md"
MA, TAP = ("T1", "T2", "L1", "H2"), ("chinh", "mo_rong")
TEN = {"chinh": "Chính", "mo_rong": "Mở rộng"}
P = ("1", "2", "4", "8")
SEEDS = tuple("01234")
NGUONG = Decimal("0.002")
# Bảng không có số đo: chỉ mô tả các bản đem so.
BANG_MO_TA = ("| Bản | Từ được giữ | Va chạm | Dùng để |",)


def doc(ten):
    with open(f"results/n4/{ten}.json", encoding="utf8") as f:
        return json.load(f, parse_float=Decimal)


CL, TG, LU, BS = (doc(x) for x in ("huong5_chat_luong", "huong5_thoi_gian", "huong7_luong", "huong7_bo_sung"))


# --------------------------------------------------------------------------- định dạng

def so(x, n, dau=False):
    """``x`` với ``n`` chữ số thập phân, dấu phẩy thập phân, dấu chấm hàng nghìn; ``dau``: luôn ghi dấu, 0 không dấu."""
    x = Decimal(x).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)
    s = f"{abs(x):,.{n}f}".replace(",", "#").replace(".", ",").replace("#", ".")
    if x == 0:
        return s
    return ("+" if dau and x > 0 else "−" if x < 0 else "") + s


def bang(dau, can, dong):
    return "\n".join(["| " + " | ".join(dau) + " |", "|" + "|".join(can) + "|"] +
                     ["| " + " | ".join(d) + " |" for d in dong])


def tv(lan):
    """Trung vị (min–max) từ các lần đo."""
    return median(lan), min(lan), max(lan)


def tv_so(lan, n):
    a, b, c = tv(lan)
    return f"{so(a, n)} ({so(b, n)}–{so(c, n)})"


# --------------------------------------------------------------------------- hướng 5

def stemming():
    s = {t: TG[t]["stemming"] for t in TAP}
    b = {t: s[t]["bo_nho_MiB"] for t in TAP}
    b1 = bang(["", "Tập chính", "Tập mở rộng"], ["---", "---:", "---:"], [
        ["Số token vào bước 5"] + [so(s[t]["so_token"], 0) for t in TAP],
        ["Số từ khác nhau (số lần thật sự gọi Snowball)"] + [so(s[t]["so_tu_khac_nhau"], 0) for t in TAP],
        ["Tỉ lệ trúng đệm"] + [so(100 * Decimal(s[t]["trung_dem"]) / s[t]["so_token"], 1) + "%" for t in TAP],
        ["Số gốc từ khác nhau"] + [so(s[t]["so_goc_khac_nhau"], 0) for t in TAP],
        ["Bộ nhớ của bộ đệm"] + [f"{so(b[t]['bo_dem'], 2)} MiB ({b[t]['byte_moi_muc']} byte mỗi mục)" for t in TAP],
        ["Danh sách từ kết quả: không đệm → có đệm"] +
        [f"{so(b[t]['danh_sach_ket_qua_tung_token'], 2)} → {so(b[t]['danh_sach_ket_qua_co_dem'], 2)} MiB" for t in TAP]])
    dong = []
    for k, ten in (("buoc5", "Riêng bước 5"), ("buoc1_5", "Bước 1–5"), ("buoc1_7", "Cả bảy bước")):
        for t in TAP:
            a, c = (s[t]["thoi_gian_s"][f"{k}_{x}"]["cac_lan"] for x in ("tung_token", "dem_lanh"))
            r = [x / y for x, y in zip(a, c)]
            dong.append([ten if t == "chinh" else "", TEN[t], tv_so(a, 2), tv_so(c, 2),
                         f"**{so(median(a) / median(c), 1)} lần**", tv_so(r, 2)])
    b2 = bang(["Phần đo", "Tập", "Từng token", "Có đệm (trống lúc đầu)", "Tỉ số hai trung vị",
               "Tỉ số trong từng vòng: trung vị (min–max)"], ["---", "---"] + ["---:"] * 4, dong)
    return b1, b2


def va_cham():
    cot = [(t, v, CL[t]["tu_vung"][f"so_tu_{v}"]) for t in TAP for v in ("loc", "het")]
    dong = []
    for b in range(12, 21, 2):
        o = []
        for t, v, m in cot:
            ky = 1 - (1 - Decimal(1) / 2 ** b) ** (m - 1)
            o.append(f"{so(100 * CL[t]['va_cham'][f'tu_vung_{v}_2^{b}']['ti_le_tu_va_cham'], 1)}% ({so(100 * ky, 1)}%)")
        dong.append([f"$2^{{{b}}}$"] + o)
    return bang(["Số ô"] + [f"{TEN[t]}, {so(m, 0)} từ{' đã lọc' if v == 'loc' else ''}" for t, v, m in cot],
                ["---"] + ["---:"] * 4, dong)


def cs(t, k, m, c):
    """Chỉ số ``c`` của phương pháp ``m`` ở từng seed của bản ``k``; ``None`` nếu không đo."""
    o = CL[t]["theo_seed"].get(k)
    return None if o is None or m not in o["0"]["chi_so"] else [o[s]["chi_so"][m][c] for s in SEEDS]


def chenh(t, k, m, c, goc="tu_dien"):
    """(trung bình qua seed của chỉ số, chênh trung bình, chênh của seed kém nhất)."""
    x, g = cs(t, k, m, c), CL[t][goc]["chi_so"][m][c]
    tb = sum(x) / len(x)
    return tb, tb - g, min(x) - g


def o_chenh(t, k, m, c):
    if cs(t, k, m, c) is None:
        return "–"
    _, a, b = chenh(t, k, m, c)
    return f"{so(a, 4, True)} ({so(b, 4, True)})"


def dat(t, k):
    ds = [m for m in MA if cs(t, k, m, "R@100") is not None and
          all(chenh(t, k, m, c)[2] >= -NGUONG for c in ("nDCG@10", "R@100"))]
    return ", ".join(ds) or "Không"


def hieu(t, m, c):
    return CL[t]["tu_dien_khong_loc"]["chi_so"][m][c] - CL[t]["tu_dien"]["chi_so"][m][c]


def chat_luong(t):
    cap = [(m, c) for m in MA for c in ("nDCG@10", "R@100")]
    kl = ", ".join(m for m in MA if all(hieu(t, m, c) >= -NGUONG for c in ("nDCG@10", "R@100")))
    dong = [["*Bản khoá (trị số)*"] + [so(CL[t]["tu_dien"]["chi_so"][m][c], 4) for m, c in cap] + ["–"],
            ["*Từ điển, không lọc*"] + [so(hieu(t, m, c), 4, True) for m, c in cap] + [kl]]
    for b in range(10, 21):
        k = f"khong_loc_2^{b}"
        dong.append([f"$2^{{{b}}}$"] + [o_chenh(t, k, m, c) for m, c in cap] + [dat(t, k)])
    return bang(["Số ô"] + [f"{m} {c}" for m, c in cap] + ["Đạt ngưỡng"],
                ["---"] + ["---:"] * 8 + ["---"], dong)


def p10():
    dong = [["*Bản khoá*"] + [so(CL[t]["tu_dien"]["chi_so"][m]["P@10"], 4) for t in TAP for m in MA]]
    for b in (12, 14, 16, 18):
        o = []
        for t in TAP:
            for m in MA:
                tb, d, _ = chenh(t, f"khong_loc_2^{b}", m, "P@10")
                o.append(f"{so(tb, 4)} ({so(d, 4, True)})")
        dong.append([f"$2^{{{b}}}$"] + o)
    return bang(["Số ô"] + [f"{TEN[t]}: {m}" if m == "T1" else m for t in TAP for m in MA], ["---"] + ["---:"] * 8, dong)


def hai_ban():
    dong = []
    for t in TAP:
        for v, ten in (("loc_o", "Lọc theo ô"), ("loc_tu", "Từ đã lọc")):
            for b in range(12, 21, 2):
                k = f"{v}_2^{b}"
                dong.append([TEN[t], ten, f"$2^{{{b}}}$"] + [o_chenh(t, k, m, "nDCG@10") for m in MA] + [dat(t, k)])
    return bang(["Tập", "Bản", "Số ô"] + list(MA) + ["Đạt"], ["---"] * 3 + ["---:"] * 4 + ["---"], dong)


def tach():
    c = "nDCG@10"
    cot = [(t, m) for t in TAP for m in MA]
    return bang(["So sánh"] + [f"{TEN[t]}: {m}" if m == "T1" else m for t, m in cot], ["---"] + ["---:"] * 8, [
        ["Chỉ bỏ lọc (từ điển không lọc − bản khoá)"] + [so(hieu(t, m, c), 4, True) for t, m in cot],
        ["Chỉ va chạm, từ đã lọc"] + [so(chenh(t, "loc_tu_2^18", m, c)[1], 4, True) for t, m in cot],
        ["Va chạm, mọi từ, kể cả từ truy vấn ngoài kho (băm − từ điển không lọc)"] +
        [so(chenh(t, "khong_loc_2^18", m, c, "tu_dien_khong_loc")[1], 4, True) for t, m in cot],
        ["Cả hai (băm không lọc − bản khoá)"] + [so(chenh(t, "khong_loc_2^18", m, c)[1], 4, True) for t, m in cot]])


def dung_ma_tran():
    ten = [("Từ điển (bản khoá)", "tu_dien"), ("Từ điển, không lọc", "tu_dien_khong_loc")]
    ten += [(f"Băm không lọc, $2^{{{b}}}$", f"bam_khong_loc_2^{b}") for b in (12, 14, 16, 18)]
    ten += [("Băm lọc theo ô, $2^{18}$", "bam_loc_o_2^18"),
            ("scikit-learn, chỉ đếm tf: `CountVectorizer`", "sklearn_CountVectorizer_loc"),
            ("scikit-learn, chỉ đếm tf: `FeatureHasher` $2^{18}$", "sklearn_FeatureHasher_2^18")]
    return bang(["Cách", "Tập chính", "Tập mở rộng"], ["---", "---:", "---:"],
                [[a] + [tv_so(TG[t]["dung_ma_tran"]["thoi_gian_s"][k]["cac_lan"], 3) for t in TAP] for a, k in ten])


def bo_nho():
    ban = ["tu_dien"] + [f"bam_khong_loc_2^{b}" for b in (14, 16, 18)]
    cot = [(t, k, {"chinh": 100, "mo_rong": 800}[t]) for t in TAP for k in ban]
    x = {(t, k): TG[t]["dung_ma_tran"]["bo_nho"][k] for t, k, _ in cot}
    mib = Decimal(2 ** 20)
    return bang(["Thành phần"] + [f"{TEN[t]}: từ điển" if k == "tu_dien" else f"$2^{{{k[-2:]}}}$" for t, k, _ in cot],
                ["---"] + ["---:"] * 8, [
        ["Bảng `{từ: hàng}`"] + [so(x[t, k]["tu_dien_MiB"], 2) if k == "tu_dien" else "0" for t, k, _ in cot],
        ["Ma trận tf×idf (CSR)"] + [so(x[t, k]["ma_tran_A_csr_MiB"], 2) for t, k, _ in cot],
        ["Mảng idf"] + [so(8 * x[t, k]["so_hang"] / mib, 2) for t, k, _ in cot],
        ["$U_k$ của LSA, đủ mọi ô (*k* = 100 / 800)"] + [so(8 * x[t, k]["so_hang"] * h / mib, 1) for t, k, h in cot],
        ["$U_k$ sau khi bỏ hàng của ô trống"] + [so(8 * x[t, k]["so_hang_khac_0"] * h / mib, 1) for t, k, h in cot]])


def svd_bam():
    ten = [("Từ điển (bản khoá)", "tu_dien"), ("Từ điển, không lọc", "tu_dien_khong_loc")]
    ten += [(f"Băm không lọc, $2^{{{b}}}$", f"bam_khong_loc_2^{b}") for b in (12, 14, 16, 18)]
    ten += [(f"Băm lọc theo ô, $2^{{{b}}}$", f"bam_loc_o_2^{b}") for b in (16, 18)]
    dong = []
    for a, k in ten:
        o = [a]
        for t in TAP:
            o += [so(TG[t]["dung_ma_tran"]["bo_nho"][k]["so_hang_khac_0"], 0), tv_so(lan_svd(t, k), 2)]
        dong.append(o)
    return bang(["Ma trận", "Chính: số hàng khác 0", "Thời gian", "Mở rộng: số hàng khác 0", "Thời gian"],
                ["---"] + ["---:"] * 4, dong)


def lan_svd(t, k):
    return TG[t]["svd"]["thoi_gian_s"][k]["cac_lan"]


# --------------------------------------------------------------------------- hướng 7

LUOT = ("chinh", "chinh_luot2", "mo_rong", "mo_rong_luot2")
CHINH = ("chinh_luot2", "mo_rong_luot2")


def lan7(t, n, k, p):
    return LU[t][n]["thoi_gian_s"][k][p]["cac_lan"]


def s_p(t, n, k, p):
    """Hệ số tăng tốc từ trung vị của cùng lượt."""
    return median(lan7(t, n, k, "1")) / median(lan7(t, n, k, p))


NHAN = {"Ax_thua_va_Aty_thua_x100": ("$Ax$ và $A^Ty$ thưa, 100 lần", "Thưa"),
        "AX_thua_100_cot_x10": ("$AX$ thưa, 100 cột, 10 lần", "Thưa"),
        "gemv_tai_truc_giao_400_cot_x50": ("$y-U(U^Ty)$, 400 cột, 50 lần", "BLAS-2"),
        "gemm_UtY_400x100_x10": ("$U^TY$, 400 × 100, 10 lần", "BLAS-3"),
        "qr_householder_100_cot_x3": ("QR Householder, 100 cột, 3 lần", "LAPACK"),
        "qr_chon_tru_100_cot_x3": ("QR chọn trụ, 100 cột, 3 lần", "LAPACK")}


def hai_luot():
    hang = [("Nhân thưa $AX$ (một luồng)", "nhan", "AX_thua_100_cot_x10"),
            ("BM25 (một luồng)", "cham", "bm25"), ("Kết hợp (một luồng)", "cham", "ket_hop"),
            ("$y-U(U^Ty)$, BLAS-2", "nhan", "gemv_tai_truc_giao_400_cot_x50"),
            ("$U^TY$, BLAS-3", "nhan", "gemm_UtY_400x100_x10"), ("QR Householder", "nhan", "qr_householder_100_cot_x3"),
            ("QR chọn trụ", "nhan", "qr_chon_tru_100_cot_x3"), ("SVD S2", "svd", "S2"), ("SVD S4", "svd", "S4"),
            ("SVD S6", "svd", "S6"), ("Chấm LSA", "cham", "lsa"), ("Chấm toàn bộ", "cham", "toan_bo")]
    dong = [[a] + [so(s_p(t, n, k, p), 2) if k in LU[t][n]["thoi_gian_s"] else "–"
                   for p in ("4", "8") for t in LUOT] for a, n, k in hang]
    dau = [f"$S_{p}$ {TEN[t.split('_luot')[0]].lower()}, lượt {2 if 'luot2' in t else 1}" for p in ("4", "8") for t in LUOT]
    return bang(["Phần đo"] + dau, ["---"] + ["---:"] * 8, dong)


def ms(lan):
    v = 1000 * median(lan)
    return so(v, 1 if v < 100 else 0)


def nhan():
    return bang(["Phép", "Loại"] + [f"{TEN[t[:-6]]}: 1" if p == "1" else p + (" luồng" if p == "8" else "")
                                    for t in CHINH for p in P], ["---", "---"] + ["---:"] * 8,
                [[a, b] + [ms(lan7(t, "nhan", k, p)) for t in CHINH for p in P] for k, (a, b) in NHAN.items()])


def bo_sung():
    x = BS["thoi_gian_ms"]
    return bang(["Phép"] + [str(p) for p in range(1, 9)], ["---"] + ["---:"] * 8,
                [[a] + [so(x[k][str(p)]["trung_vi"], 0) for p in range(1, 9)] for a, k in
                 (("$y-U(U^Ty)$", "gemv_400_cot_x50"), ("$U^TY$", "gemm_UtY_x10"),
                  ("QR Householder", "qr_householder_100_cot_x3"))])


def svd(t):
    dong = []
    for a in LU[t]["svd"]["thoi_gian_s"]:
        n = 1 if median(lan7(t, "svd", a, "1")) >= 30 else 2
        dong.append([a] + [tv_so(lan7(t, "svd", a, p), n) for p in P] +
                    [f"{so(s_p(t, 'svd', a, p), 2)} ({so(100 * s_p(t, 'svd', a, p) / int(p), 0)}%)" for p in P[1:]])
    return bang(["Thuật toán", "1 luồng", "2 luồng", "4 luồng (bản khoá)", "8 luồng"] + [f"$S_{p}$ ($E_{p}$)" for p in P[1:]],
                ["---"] + ["---:"] * 7, dong)


def mot_luong(t, a):
    """(phần nhân thưa, phần ước lượng phần dư) của thời gian một luồng; phần sau chỉ có ở S2."""
    x = LU[t]["svd"]["thoi_gian_s"][a]["1"]
    T = median(x["cac_lan"])
    return x["phan_s"]["nhan_thua"] / T, x["phan_s"].get("uoc_luong_phan_du", Decimal(0)) / T


def can_amdahl(t, a, p=4):
    s = sum(mot_luong(t, a))
    return 1 / (s + (1 - s) / p)


def amdahl():
    dong = []
    for t in LUOT:
        for a in LU[t]["svd"]["thoi_gian_s"]:
            n, u = mot_luong(t, a)
            x = LU[t]["svd"]["thoi_gian_s"][a]["4"]
            dong.append([f"{TEN[t.split('_luot')[0]]}, {a}", "2" if "luot2" in t else "1", so(100 * n, 1) + "%",
                         so(100 * u, 1) + "%" if a == "S2" else "–", so(can_amdahl(t, a), 2),
                         so(s_p(t, "svd", a, "4"), 2), so(x["cpu_tren_dong_ho"], 1)])
    return bang(["Tập, thuật toán", "Lượt", "Nhân thưa, 1 luồng", "Ước lượng phần dư, 1 luồng", "Cận Amdahl ở 4 luồng",
                 "Đo được ở 4 luồng", "CPU/đồng hồ ở 4 luồng"], ["---", "---:"] + ["---:"] * 5, dong)


def cham():
    ten = (("BM25 (nhân thưa)", "bm25"), ("LSA ($\\hat Z\\hat D^T$, `gemm`)", "lsa"),
           ("Kết hợp (chuẩn hoá, cộng điểm)", "ket_hop"), ("Lấy top 100", "top_k"), ("**Toàn bộ**", "toan_bo"))
    dau = {"chinh_luot2": "Chính (500 truy vấn, *k* = 100): 1", "mo_rong_luot2": "Mở rộng (1.000 truy vấn, *k* = 800): 1"}
    return bang(["Phần"] + [dau[t] if p == "1" else p + (" luồng" if p == "8" else "") for t in CHINH for p in P],
                ["---"] + ["---:"] * 8, [[a] + [ms(lan7(t, "cham", k, p)) for t in CHINH for p in P] for a, k in ten])


# --------------------------------------------------------------------------- đối chiếu số thăm dò

def khoang(gt, n=2):
    return f"{so(min(gt), n)}–{so(max(gt), n)}"


def doi_chieu():
    st = {t: {k: TG[t]["stemming"]["thoi_gian_s"][k]["cac_lan"] for k in TG[t]["stemming"]["thoi_gian_s"]
              if k != "buoc5_dem_day"} for t in TAP}
    ts = {(t, k): median(st[t][f"{k}_tung_token"]) / median(st[t][f"{k}_dem_lanh"]) for t in TAP for k in ("buoc5", "buoc1_7")}
    p = [chenh("chinh", f"khong_loc_2^{b}", "T1", "P@10")[0] for b in (14, 16)] + [CL["chinh"]["tu_dien"]["chi_so"]["T1"]["P@10"]]
    dm = TG["chinh"]["dung_ma_tran"]["thoi_gian_s"]
    svd4 = {l: [s_p(t, "svd", a, "4") for t in LUOT if ("luot2" in t) == (l == 2) for a in LU[t]["svd"]["thoi_gian_s"]]
            for l in (1, 2)}
    g = {(q, l): [s_p(t, "cham", "lsa", q) for t in LUOT if ("luot2" in t) == (l == 2)] for q in ("4", "8") for l in (1, 2)}
    tb = {l: max(s_p(t, "cham", "toan_bo", q) for t in LUOT if ("luot2" in t) == (l == 2) for q in P) for l in (1, 2)}
    ax = {t: [1000 * median(lan7(t, "nhan", "AX_thua_100_cot_x10", q)) for q in P] for t in LUOT}
    va = " và ".join
    return bang(["🔢 (thăm dò)", "Đo được", "Kết luận"], ["---"] * 3, [
        ["Nhớ đệm stemming nhanh hơn 2,6 lần (0,37 → 0,14 s; 70.841 token, 17.627 từ khác nhau)",
         f"Riêng bước 5: {va(so(ts[t, 'buoc5'], 1) for t in TAP)} lần; cả bảy bước: {va(so(ts[t, 'buoc1_7'], 1) for t in TAP)} lần",
         "Cùng chiều. Hệ số của riêng bước 5 cao hơn vì từ lặp lại nhiều hơn khi có tóm tắt (trúng đệm 93–94%, thăm dò khoảng 75%)"],
        ["Băm, P@10 của T1: 0,150 ($2^{14}$), 0,163 ($2^{16}$), từ điển 0,168",
         "; ".join(so(x, 3) for x in p) + " (tập chính, không lọc)", "Khớp xu hướng và độ lớn"],
        ["Băm 0,08–0,09 s so với 0,10 s",
         f"scikit-learn: {so(median(dm['sklearn_FeatureHasher_2^18']['cac_lan']), 3)} so với "
         f"{so(median(dm['sklearn_CountVectorizer_loc']['cac_lan']), 3)} s (chỉ đếm tf); cả ma trận: không nhanh hơn đáng kể",
         "Khớp với phép đếm; lợi ích mất đi khi tính cả tf×idf"],
        ["Tăng luồng hầu như không giúp SVD ngẫu nhiên (1,81; 1,67; 1,59; 1,82 s với 1; 2; 4; 8 luồng)",
         f"S2, S4, S6 với 4 luồng: {khoang(svd4[1])} lần (lượt 1), {khoang(svd4[2])} lần (lượt 2); 8 luồng chậm hơn 4 ở cả hai lượt",
         "Cùng hướng (thuật toán khác: thăm dò đo S3). Số cao nhất của lượt 1 là S2 ở *k* = 800, không lặp lại ở lượt 2"],
        ["BLAS 8 luồng cho truy vấn: 64 → 36 ms, 1,8 lần",
         f"Phần chấm LSA, 8 luồng: {va(so(x, 2) for x in g['8', 1])} lần (lượt 1), {va(so(x, 2) for x in g['8', 2])} lần (lượt 2); "
         f"4 luồng: {va(so(x, 2) for x in g['4', 1])}, {va(so(x, 2) for x in g['4', 2])}; "
         f"cả quy trình tối đa {so(tb[1], 2)} và {so(tb[2], 2)} lần",
         "**Không khớp ở 8 luồng.** Thăm dò dùng float32, *k* = 300 và chỉ đo phép nhân"],
        ["$AX$ thưa không đổi theo số luồng (22,2–23,5 ms)",
         f"Lượt 2: {khoang(ax['chinh_luot2'], 0)} và {khoang(ax['mo_rong_luot2'], 0)} ms; "
         f"lượt 1: {khoang(ax['chinh'], 0)} và {khoang(ax['mo_rong'], 0)} ms",
         "Khớp; chênh lệch ở lượt 1 là dao động, vì phép này luôn chạy một luồng"]])


def moi_bang():
    return [*stemming(), va_cham(), chat_luong("chinh"), chat_luong("mo_rong"), p10(), hai_ban(), tach(), dung_ma_tran(),
            bo_nho(), svd_bam(), hai_luot(), nhan(), bo_sung(), svd("chinh_luot2"), svd("mo_rong_luot2"), amdahl(),
            cham(), doi_chieu()]


def bang_trong(van_ban):
    """Các khối dòng liên tiếp bắt đầu bằng ``|``."""
    ra, khoi = [], []
    for d in van_ban.split("\n") + [""]:
        if d.startswith("|"):
            khoi.append(d)
        elif khoi:
            ra.append("\n".join(khoi))
            khoi = []
    return ra


def kiem():
    with open(BAO_CAO, encoding="utf8") as f:
        co = [b for b in bang_trong(f.read()) if b.split("\n")[0] not in BANG_MO_TA]
    can = moi_bang()
    for b in co:
        if b not in can:
            print("báo cáo khác json:", b.split("\n")[0])
    for b in can:
        if b not in co:
            print("thiếu hoặc lệch trong báo cáo:", b.split("\n")[0])
    dung = sorted(co) == sorted(can)
    print(f"{len(co)} bảng số trong báo cáo, {len(can)} bảng tính từ json:", "trùng khớp" if dung else "LỆCH")
    return dung


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    if "--kiem" in sys.argv[1:]:
        raise SystemExit(0 if kiem() else 1)
    print("\n\n".join(moi_bang()))
