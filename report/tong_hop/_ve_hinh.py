"""Vẽ lại tám hình và vẽ thêm hai hình (``mu_idf``, ``khong_nhan``) cho báo cáo cuối ở đúng cỡ in (rộng 16 cm), từ các json đã lưu. Không tính lại số liệu nào.

Hình gốc trong ``results/`` vẽ ở khổ lớn hơn nên khi thu vào trang A4 thì chữ quá nhỏ, và vài hình dùng dấu chấm
thập phân. Bản ở đây dùng cùng dữ liệu, chữ 7–9 pt khi in, dấu phẩy thập phân, ghi vào ``report/tong_hop/hinh/``.

Chạy: ``docker compose run --rm lab python report/tong_hop/_ve_hinh.py``; thêm ``--kiem`` để không ghi file mà so
(1) dữ liệu của từng hình với dữ liệu mà script vẽ hình gốc đưa lên trục, (2) mã băm dữ liệu ghi trong png.
"""
import contextlib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, NullFormatter  # noqa: E402

DAY = Path(__file__).resolve().parent
GOC = DAY.parents[1]
sys.path.insert(0, str(GOC))
from src.hinh import so  # noqa: E402

RONG = 6.3                                   # inch, bằng bề rộng dòng chữ của báo cáo
CHU, LUOI = "#444444", "#e5e5e5"
XAM, LSA, KET_HOP, CA, CAP_CHINH = "#777777", "#d98c00", "#d6478a", "#257de0", "#00806a"
MAU = {"T1": XAM, "T2": XAM, "T3": XAM, "L1": LSA, "L2": LSA, "H1": KET_HOP, "H2": KET_HOP, "H3": KET_HOP, "CA1": CA, "CA2": CA}
NHOM = ((XAM, "không dùng SVD"), (LSA, "LSA"), (KET_HOP, "kết hợp với LSA"), (CA, "phân tích tương ứng"))
TEN = {"chinh": "Tập chính", "mo_rong": "Tập mở rộng"}
CS = ("nDCG@10", "R@100")
CAC_K = (100, 200, 300, 500, 800)
KIEU = {"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": CHU, "text.color": "#222222", "axes.labelcolor": "#222222", "xtick.color": CHU, "ytick.color": CHU}


def doc(f):
    return json.loads((GOC / "results" / f).read_text(encoding="utf8"))


def don(ax, luoi="both"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis=luoi, color=LUOI, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2)


def hai_so(x, _=None):
    return so(x, n=2)


def truc_y(ax, n):
    """Vạch chia trục tung cách đều 1, 2 hoặc 5, cùng ``n`` chữ số thập phân."""
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: so(x, n=n)))


def luoi_phuong_phap(cao=5.0):
    fig, axs = plt.subplots(2, 2, figsize=(RONG, cao), sharey=True)
    for i, c in enumerate(CS):
        for j, t in enumerate(TEN):
            a = axs[i, j]
            don(a, "x")
            a.xaxis.set_major_locator(MultipleLocator(0.04 if j == 0 else 0.02))
            a.xaxis.set_major_formatter(FuncFormatter(hai_so))
            a.set_title(f"{TEN[t]}: {c}")
    axs[0, 0].set_yticks(range(len(MAU)), ["H3 (RRF)" if m == "H3" else m for m in MAU])
    axs[0, 0].invert_yaxis()
    return fig, axs


def chu_giai(fig, muc, cot, day=0.05):
    fig.legend(handles=muc, ncols=cot, loc="lower center", frameon=False, handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, day, 1, 1), h_pad=1.2)


def muc_mau():
    return [Line2D([], [], color=m, marker="o", ms=5, lw=1.6, label=t) for m, t in NHOM]


def chi_so():
    d = doc("kiem_thu/tong_hop_kiem_thu.json")["kiem_thu"]
    fig, axs = luoi_phuong_phap()
    for i, c in enumerate(CS):
        for j, t in enumerate(TEN):
            for y, (m, mau) in enumerate(MAU.items()):
                x = d[t]["phuong_phap"][m][c]
                axs[i, j].plot(x["ci"], [y, y], color=mau, lw=1.6)
                axs[i, j].plot(x["tb"], y, "o", color=mau, ms=5)
    chu_giai(fig, muc_mau(), 4)
    return fig


def so_phat_trien():
    d = doc("kiem_thu/tong_hop_kiem_thu.json")
    fig, axs = luoi_phuong_phap(4.4)
    for i, c in enumerate(CS):
        for j, t in enumerate(TEN):
            for y, (m, mau) in enumerate(MAU.items()):
                a, b = (d[p][t]["phuong_phap"][m][c]["tb"] for p in ("phat_trien", "kiem_thu"))
                axs[i, j].plot([a, b], [y, y], color=mau, lw=1.2, zorder=1)
                axs[i, j].plot(a, y, "o", ms=6, color=mau, mfc="white", mew=1.3)
                axs[i, j].plot(b, y, "o", ms=4.5, color=mau)
    them = [Line2D([], [], color=CHU, marker="o", ms=6, mfc="white", mew=1.3, lw=0, label="phát triển"), Line2D([], [], color=CHU, marker="o", ms=4.5, lw=0, label="kiểm thử")]
    chu_giai(fig, muc_mau() + them, 3, 0.085)
    return fig


def chenh_cap():
    d = doc("kiem_thu/tong_hop_kiem_thu.json")["kiem_thu"]
    fig, axs = plt.subplots(1, 2, figsize=(RONG, 2.9), sharey=True, sharex=True)
    for ax, t in zip(axs, TEN):
        don(ax, "x")
        ax.axvline(0, color=CHU, lw=0.8)
        nhan = []
        for y, (cap, x) in enumerate(d[t]["cap"].items()):
            s, mau = x["so_sanh"][x["chi_so"]], CAP_CHINH if x["ho"] == "ho_chinh" else CA
            ax.plot(s["ci"], [y, y], color=mau, lw=1.8)
            ax.plot(s["chenh"], y, "o", ms=6, color=mau, mfc=mau if x["ket_luan"] == "đạt" else "white", mew=1.4)
            nhan.append(f"{cap}, {x['chi_so']}")
        y, s, ng = len(nhan), d[t]["cap"]["H2 − T2"]["so_sanh"]["nDCG@10"], d[t]["dieu_kien_H3"]["nguong"]
        ax.plot(s["ci"], [y, y], color=XAM, lw=1.8)
        ax.plot(s["chenh"], y, "s", ms=5, color=XAM)
        ax.plot([ng, ng], [y - 0.35, y + 0.35], color="black", lw=1.4)
        ax.set_yticks(range(y + 1), nhan + ["Điều kiện: H2 − T2, nDCG@10"])
        ax.xaxis.set_major_locator(MultipleLocator(0.04))
        ax.xaxis.set_major_formatter(FuncFormatter(hai_so))
        ax.set_title(TEN[t])
        ax.set_xlabel("chênh A − B")
    axs[0].invert_yaxis()
    fig.tight_layout()
    return fig


def luoi_k_alpha(cao):
    fig, axs = plt.subplots(2, 2, figsize=(RONG, cao))
    for i, t in enumerate(TEN):
        for j, c in enumerate(CS):
            don(axs[i, j])
            axs[i, j].set_title(f"{TEN[t]}: {c}")
            axs[i, j].margins(y=0.12)
            truc_y(axs[i, j], 3)
    return fig, axs


def ca_theo_k():
    d = doc("ca/ca_phat_trien.json")["ket_qua"]
    fig, axs = luoi_k_alpha(4.3)
    for i, t in enumerate(TEN):
        for j, c in enumerate(CS):
            a, r = axs[i, j], d[t]
            for ma, mau, nhan in (("CA1", "#f47230", "CA1"), ("L1", CA, "L1 (LSA)")):
                a.plot(CAC_K, [r[f"{ma}_k{k}"][c] for k in CAC_K], marker="o", ms=4, lw=1.8, color=mau, label=nhan)
                kc = r["chon"][ma]["k"]
                a.plot([kc], [r[f"{ma}_k{kc}"][c]], marker="o", ms=10, mfc="none", mec=mau, mew=1.8)
            a.axhline(r["T2"][c], color="#191919", ls=":", lw=1.4, label="BM25 đã chọn")
            a.set_xscale("log")
            a.set_xticks(CAC_K, [str(k) for k in CAC_K])
            a.minorticks_off()
            if i == 1:
                a.set_xlabel("số chiều k")
    chu_giai(fig, axs[0, 0].get_legend_handles_labels()[0], 3, 0.055)
    return fig


def h2_theo_alpha():
    d = doc("ket_hop/quet_phat_trien.json")["ket_qua"]
    mau_k = {100: "#9dc8f7", 200: "#6aabf1", 300: "#338ced", 500: "#2370cd", 800: "#0f4a96"}
    fig, axs = luoi_k_alpha(4.15)
    for i, t in enumerate(TEN):
        for j, c in enumerate(CS):
            a, r = axs[i, j], d[t]
            for k in CAC_K:
                p = sorted((x["alpha"], x[c]) for x in r["luoi_H2"] if x["k"] == k)
                a.plot([u[0] for u in p], [u[1] for u in p], marker="o", ms=4, lw=1.8, color=mau_k[k], label=f"k = {k}")
            a.axhline(r["T2"][c], color="#191919", ls=":", lw=1.4, label="BM25 đã chọn")
            if c == "nDCG@10":
                a.axhline(r["T2"][c] - 0.002, color="#666666", ls="--", lw=1, label="BM25 − 0,002")
            h = r["chon"]["H2"]
            a.plot([h["alpha"]], [h[c]], marker="o", ms=10, mfc="none", mec="#f47230", mew=1.8, lw=0, label="cấu hình chọn")
            if i == 1:
                a.set_xlabel("α (trọng số của LSA)")
            a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: so(x, n=1)))
    chu_giai(fig, axs[0, 0].get_legend_handles_labels()[0], 4, 0.095)
    return fig


N1_MAU = {"S0": "#7a7a7a", "S1": "#257de0", "S2": "#f47230", "S3": "#00b894", "S4": "#f2a600", "S5": "#ee7fac", "S6": "#008a17"}
N1_DAU = {"S0": "s", "S1": "o", "S2": "D", "S3": "^", "S4": "v", "S5": "P", "S6": "X"}


def n1():
    """Cùng quy ước với hình gốc: sai số dưới 1e-16 vẽ ở 1e-16; cột phải không có S0 và S5 đặc."""
    d = doc("n1/n1.json")["chinh"]
    fig, axs = plt.subplots(2, 2, figsize=(RONG, 5.2), sharey=True)
    for h, k in enumerate((100, 300)):
        s0 = d["S0"][f"k{k}"]["sai_so_sigma"]
        dong = {"S0": {"thoi_gian_s": d["S0"]["thoi_gian_s"], "sai_so_sigma": {"trung_binh": s0, "min": s0, "max": s0}}} | d[f"k{k}"]
        for c, ax in enumerate(axs[h]):
            for ten, v in dong.items():
                if "bo_qua" in v or (c == 1 and (not isinstance(v.get("cot_A"), dict) or ten == "S5_dac")):
                    continue
                y, lo, hi = (max(v["sai_so_sigma"][u], 1e-16) for u in ("trung_binh", "min", "max"))
                if c == 0:
                    x, xlo, xhi = (v["thoi_gian_s"][u] for u in ("trung_vi", "min", "max"))
                else:
                    x, xlo, xhi = (v["cot_A"][u] + v["cot_At"][u] for u in ("trung_binh", "min", "max"))
                g = ten[:2]
                ax.errorbar([x], [y], xerr=[[max(x - xlo, 0)], [max(xhi - x, 0)]], yerr=[[max(y - lo, 0)], [max(hi - y, 0)]], fmt=N1_DAU[g],
                            color=N1_MAU[g], ms=6.5, mec="white", mew=0.7, elinewidth=1)
                chu, dx, dy, ha = n1_nhan(ten, k, c)
                if chu:
                    ax.annotate(chu, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, ha=ha, va="center")
            don(ax)
            ax.set(xscale="log", yscale="log", ylim=(1e-17, 1e2), title=f"k = {k}")
            ax.margins(x=0.16)
            ax.yaxis.set_minor_formatter(NullFormatter())
            if h == 1:
                ax.set_xlabel("thời gian (giây)" if c == 0 else "số cột đã nhân với A và Aᵀ")
        axs[h, 0].set_ylabel("sai số lớn nhất của σ")
    chu_giai(fig, [Line2D([], [], ls="", marker=N1_DAU[g], color=N1_MAU[g], ms=6.5, label=g) for g in N1_MAU], 7, 0.045)
    return fig


def n1_nhan(ten, k, cot):
    """Nhãn và độ lệch nhãn (điểm in); chuỗi rỗng là không ghi."""
    if ten.startswith("S3"):
        q = ten.rsplit("_q", 1)[1]
        return {"0": ("q = 0", 0, 10, "center"), "2": ("q = 2", 4, 10, "center"), "5": ("q = 5", 8, 1, "left")}.get(q, ("", 0, 0, "left"))
    if ten.startswith("S1"):
        return ("ε = 10⁻⁴", 7, 3, "left") if "0.0001" in ten else ("ε = 10⁻⁶", 0, -11, "center")
    if ten.startswith("S5"):
        return ("đặc", 0, -11 if k == 300 else 11, "center") if "dac" in ten else ("toán tử", 0, 11, "center")
    return ("", 0, 0, "left")


H3_MAU = {"S3": "#f2a600", "S6": "#d6478a", "JL": "#257de0", "mau": "#00a383"}
H3_TEN = {"S3": "S3, SVD ngẫu nhiên", "S6": "S6, Krylov khối", "JL": "chiếu JL", "mau": "lấy mẫu tài liệu"}


def huong3():
    d = doc("n4/huong3.json")
    fig, axs = plt.subplots(2, 2, figsize=(RONG, 5.0))
    for j, t in enumerate(TEN):
        x = d[t]
        for i, c in enumerate(CS):
            ax = axs[i, j]
            don(ax)
            for ma, v in x["phuong_phap"].items():
                g, s = ma.split("_")[0], v["L1"][c]
                goc, tg = x["chinh_xac"]["L1"][c], v["thoi_gian_s"]["trung_vi"]
                y, lo, hi = s["trung_binh"] - goc, s["min"] - goc, s["max"] - goc
                ax.errorbar(tg, y, yerr=[[y - lo], [hi - y]], fmt="o", color=H3_MAU[g], ms=4.5, capsize=2)
                if g == "JL" or ma == "S3_q0":
                    ax.annotate(ma.split("_")[1].replace("d", "d = ").replace("q", "q = "), (tg, y), xytext=(6, -1) if g == "JL" else (-6, 0), textcoords="offset points", fontsize=7.5, va="center",
                                ha="left" if g == "JL" else "right")
            ax.axhspan(-0.002, 0.002, color="#bbbbbb", alpha=0.45, lw=0)
            ax.axvline(x["chinh_xac"]["thoi_gian_S2_k_can_s"]["trung_vi"], color=CHU, lw=1, ls="--")
            ax.set_xscale("log")
            ax.margins(x=0.08)
            ax.set_title(f"{TEN[t]}, k = {x['k_can']}: {c}")
            truc_y(ax, 2)
            if i == 1:
                ax.set_xlabel("thời gian (giây)")
            if j == 0:
                ax.set_ylabel("chênh so với bản khoá")
    chu_giai(fig, [Line2D([], [], ls="", marker="o", ms=5, color=H3_MAU[g], label=H3_TEN[g]) for g in H3_MAU] + [Line2D([], [], color=CHU, lw=1, ls="--", label="S2")], 5, 0.05)
    return fig


NHOM_MAU = {"H2 − T2": KET_HOP, "L1 − T2": LSA, "CA1 − L1": CA}
NHOM_TEN = {"ti_le_khong_chung": "Tỉ lệ bài liên quan\nkhông có từ chung", "idf_tb": "Độ hiếm trung bình\n(idf) của từ", "so_tu": "Số từ\ncủa truy vấn"}


def nhom_truy_van():
    d = doc("phan_tich/phan_tich_loi.json")["tap"]
    fig, axs = plt.subplots(2, 3, figsize=(RONG, 4.1), sharey=True)
    for i, t in enumerate(TEN):
        for j, (k, ten) in enumerate(NHOM_TEN.items()):
            a = axs[i, j]
            don(a, "y")
            a.axhline(0, color="#888888", lw=1)
            for u, (cap, mau) in enumerate(NHOM_MAU.items()):
                x = d[t]["cap"][cap]["R@100"]["theo_nhom"][k]
                tb, ci = np.array([g["tb"] for g in x["nhom"]]), np.array([g["ci"] for g in x["nhom"]]).T
                a.errorbar(np.arange(3) + (u - 1) * 0.2, tb, yerr=[tb - ci[0], ci[1] - tb], fmt="o", ms=5, color=mau, lw=1.8, mew=0, label=cap)
            le = 0 if k == "so_tu" else 2
            b = [so(y, n=le) for y in x["bien"]]
            a.set_xticks(range(3), [f"≤ {b[0]}", f"{b[0] if le else int(x['bien'][0]) + 1}–{b[1]}", f"> {b[1]}"], fontsize=7)
            a.set_xlim(-0.5, 2.5)
            truc_y(a, 2)
            if i == 0:
                a.set_title(ten)
        axs[i, 0].set_ylabel(f"{TEN[t]}\nchênh R@100")
    chu_giai(fig, axs[0, 0].get_legend_handles_labels()[0], 3, 0.055)
    return fig


def mu_idf():
    """LSA và BM25 + LSA theo số mũ p của idf; đường chấm là BM25."""
    bm = doc("kiem_thu/tong_hop_kiem_thu.json")["phat_trien"]
    fig, axs = luoi_k_alpha(4.15)
    for i, t in enumerate(TEN):
        d = doc(f"xac_nhan/mu_idf_{t}.json")["theo_p"]
        p = [float(x) for x in d]
        for j, c in enumerate(CS):
            a = axs[i, j]
            for m, mau, nhan in (("LSA", LSA, "LSA"), ("H", KET_HOP, "BM25 + LSA")):
                a.plot(p, [x[m][j] for x in d.values()], marker="o", ms=4, lw=1.8, color=mau, label=nhan)
                a.plot([2], [d["2"][m][j]], marker="o", ms=10, mfc="none", mec=mau, mew=1.8)
            a.axhline(bm[t]["phuong_phap"]["T2"][c]["tb"], color="#191919", ls=":", lw=1.4, label="BM25")
            a.axvline(1, color="#bbbbbb", lw=1)
            a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: so(x, n=0)))
            a.xaxis.set_major_locator(MultipleLocator(1))
            if i == 1:
                a.set_xlabel("số mũ p của idf")
    chu_giai(fig, axs[0, 0].get_legend_handles_labels()[0], 3, 0.055)
    return fig


def khong_nhan():
    """Mỗi điểm một cách lập ma trận: MRR không dùng nhãn (ngang) và nDCG@10 thật của LSA (dọc)."""
    mau = {1: "#9ec5f4", 2: LSA, 3: "#8a8a8a"}
    fig, axs = plt.subplots(1, 2, figsize=(RONG, 2.75))
    for a, t in zip(axs, TEN):
        don(a, "both")
        ds = doc(f"xac_nhan/chon_khong_nhan_{t}.json")["luoi"]
        for p, m in mau.items():
            v = [(r["MRR"], r["LSA"][0]) for r in ds if r["p"] == p]
            a.plot(*zip(*v), ls="", marker="o", ms=6, color=m, label=f"p = {p}")
        r = max(ds, key=lambda r: r["MRR"])
        a.plot([r["MRR"]], [r["LSA"][0]], ls="", marker="o", ms=12, mfc="none", mec=CA, mew=1.8, label="MRR cao nhất")
        a.set_title(TEN[t])
        a.set_xlabel("MRR, không dùng nhãn")
        truc_y(a, 2)
        a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: so(x, n=2)))
    axs[0].set_ylabel("nDCG@10 của LSA")
    chu_giai(fig, axs[0].get_legend_handles_labels()[0], 4, 0.08)
    return fig


# tên file mới: (hàm vẽ, hình gốc, cách gọi script gốc)
HINH = {"chi_so": (chi_so, "kiem_thu/_ve_kiem_thu.py", lambda m: m.hinh_chi_so(doc("kiem_thu/tong_hop_kiem_thu.json"))),
        "chenh_cap": (chenh_cap, "kiem_thu/_ve_kiem_thu.py", lambda m: m.hinh_chenh(doc("kiem_thu/tong_hop_kiem_thu.json"))),
        "so_phat_trien": (so_phat_trien, "kiem_thu/_ve_kiem_thu.py", lambda m: m.hinh_phat_trien(doc("kiem_thu/tong_hop_kiem_thu.json"))),
        "ca_theo_k": (ca_theo_k, "ca/_ca.py", lambda m: m.ve(doc("ca/ca_phat_trien.json")["ket_qua"], "phat_trien")),
        "h2_theo_alpha": (h2_theo_alpha, "ket_hop/_ket_hop.py", lambda m: m.ve_quet(doc("ket_hop/quet_phat_trien.json")["ket_qua"], "phat_trien")),
        "n1": (n1, "n1/_do_n1.py", lambda m: m.ve("chinh")),
        "huong3": (huong3, "n4/_ve_ngay17.py", lambda m: m.hinh_huong3()),
        "nhom_truy_van": (nhom_truy_van, "phan_tich/_ve_phan_tich.py", lambda m: m.ve_nhom(doc("phan_tich/phan_tich_loi.json"), "x.png")),
        "khong_nhan": (khong_nhan, None, None),
        "mu_idf": (mu_idf, None, None)}           # chỉ có trong báo cáo, không có hình gốc để so


def du_lieu(fig):
    """Dữ liệu trên từng khung: mọi đường (gồm điểm) và mọi thanh sai số, làm tròn 9 chữ số có nghĩa, không kể thứ tự vẽ."""
    lam = lambda a: tuple(f"{v:.9g}" for v in np.asarray(a, float).ravel())
    ra = []
    for ax in fig.axes:
        x = [lam(ln.get_xydata()) for ln in ax.lines]
        x += [lam(s) for c in ax.collections if hasattr(c, "get_segments") for s in c.get_segments()]
        ra.append(sorted(v for v in x if v))
    return ra


def ma_bam(fig):
    return hashlib.sha256(json.dumps(du_lieu(fig)).encode()).hexdigest()


@contextlib.contextmanager
def chan_ghi(thu):
    """Trong khối này ``savefig`` không ghi file, chỉ đưa dữ liệu của hình vào ``thu``; hình trong ``results/`` không đổi."""
    goc = Figure.savefig
    Figure.savefig = lambda self, *a, **k: thu.append(du_lieu(self))
    try:
        yield
    finally:
        Figure.savefig = goc


def nap(f):
    spec = importlib.util.spec_from_file_location("ve_goc_" + Path(f).stem, GOC / "results" / f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def kiem():
    """Danh sách lỗi: hình mới khác dữ liệu hình gốc, hoặc file png được vẽ từ dữ liệu khác hiện tại."""
    from PIL import Image

    loi, mo_dun = [], {}
    for ten, (ve, f, goi) in HINH.items():
        fig, thu = ve(), []
        if f:
            m = mo_dun.setdefault(f, None) or nap(f)
            mo_dun[f] = m
            with chan_ghi(thu):
                goi(m)
        if f and du_lieu(fig) != thu[0]:
            loi.append(f"{ten}: dữ liệu khác hình gốc của results/{f}")
        p = DAY / "hinh" / f"{ten}.png"
        if not p.exists() or Image.open(p).info.get("du_lieu") != ma_bam(fig):
            loi.append(f"hinh/{ten}.png chưa vẽ lại theo dữ liệu hiện tại")
        plt.close("all")
    return loi


def main():
    if "--kiem" in sys.argv[1:]:
        with plt.rc_context(KIEU):
            loi = kiem()
        print("\n".join(loi) if loi else f"{len(HINH)} hình: dữ liệu trùng hình gốc trong results/")
        return 1 if loi else 0
    (DAY / "hinh").mkdir(exist_ok=True)
    with plt.rc_context(KIEU):
        for ten, (ve, *_) in HINH.items():
            fig = ve()
            fig.savefig(DAY / "hinh" / f"{ten}.png", dpi=220, metadata={"Software": None, "du_lieu": ma_bam(fig)})
            plt.close(fig)
    print(f"đã vẽ {len(HINH)} hình")
    return 0


if __name__ == "__main__":
    sys.exit(main())
