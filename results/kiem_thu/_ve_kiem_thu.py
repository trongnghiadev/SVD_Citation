"""Hình kết quả tập kiểm thử, vẽ từ ``results/kiem_thu/tong_hop_kiem_thu.json`` (không tính lại gì).

- ``kiem_thu_chi_so.png``: nDCG@10 và R@100 của từng phương pháp, vạch là CI 95% bootstrap theo cụm tạp chí.
- ``kiem_thu_chenh_cap.png``: chênh của bốn cặp chính và hai cặp bổ trợ, kèm CI; thêm điều kiện nDCG@10 của H2 − T2.
- ``kiem_thu_so_phat_trien.png``: truy vấn phát triển (rỗng) và kiểm thử (đặc) của cùng cấu hình khoá.

Chạy: ``docker compose run --rm lab python results/kiem_thu/_ve_kiem_thu.py``.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

O = Path(__file__).resolve().parent
CHU, LUOI = "#666666", "#e5e5e5"
XAM, LSA, KET_HOP, CA = "#777777", "#d98c00", "#d6478a", "#257de0"
CAP_CHINH = "#00806a"       # hình 2: cặp chính, khác mọi màu của hình 1
NHOM = ((XAM, "không dùng SVD"), (LSA, "LSA"), (KET_HOP, "kết hợp với LSA"), (CA, "phân tích tương ứng"))
# Thứ tự theo mạch của đề tài: mốc so sánh, LSA, kết hợp, phân tích tương ứng.
MAU = {"T1": XAM, "T2": XAM, "T3": XAM, "L1": LSA, "L2": LSA, "H1": KET_HOP, "H2": KET_HOP, "H3": KET_HOP, "CA1": CA, "CA2": CA}
TEN = {"chinh": "Tập chính", "mo_rong": "Tập mở rộng"}
CS = ("nDCG@10", "R@100")


def ten(m):
    return "H3 (RRF)" if m == "H3" else m


def truc(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(CHU)
    ax.tick_params(colors=CHU, labelsize=8, length=0)
    ax.grid(True, axis="x", color=LUOI, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ",").replace("-", "−")))


def chu_giai(fig, them=(), chu=""):
    """Chú giải màu và một dòng ghi chú ở đáy hình."""
    muc = [Line2D([], [], color=m, marker="o", ms=5.5, lw=1.6, label=t) for m, t in NHOM] + list(them)
    fig.legend(handles=muc, ncols=len(muc), loc="lower center", bbox_to_anchor=(0.5, 0.025), fontsize=8, frameon=False)
    fig.text(0.5, 0.01, chu, ha="center", fontsize=8, color=CHU)
    fig.tight_layout(rect=(0, 0.06, 1, 1))


def luoi_hinh(d, ghi_chu):
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.6), sharey=True)
    for j, t in enumerate(TEN):
        axs[0, j].set_title(f"{TEN[t]} ({d['kiem_thu'][t]['so_truy_van']:,} truy vấn {ghi_chu})".replace(",", "."), fontsize=10)
        for i, c in enumerate(CS):
            truc(axs[i, j])
            axs[i, j].xaxis.set_major_locator(MultipleLocator(0.02))
            axs[i, j].set_xlabel(c, fontsize=9, color=CHU)
    axs[0, 0].set_yticks(range(len(MAU)), [ten(m) for m in MAU])
    axs[0, 0].invert_yaxis()
    return fig, axs


def hinh_chi_so(d):
    fig, axs = luoi_hinh(d, "kiểm thử")
    for j, t in enumerate(TEN):
        for i, c in enumerate(CS):
            for y, (m, mau) in enumerate(MAU.items()):
                x = d["kiem_thu"][t]["phuong_phap"][m][c]
                axs[i, j].plot(x["ci"], [y, y], color=mau, lw=1.6)
                axs[i, j].plot(x["tb"], y, "o", color=mau, ms=5.5)
                axs[i, j].annotate(f"{x['tb']:.4f}".replace(".", ","), (x["tb"], y), xytext=(0, 5),
                                   textcoords="offset points", ha="center", fontsize=7, color=CHU)
    chu_giai(fig, chu="Vạch: CI 95% của từng phương pháp, không dùng để so hai phương pháp. Trục không bắt đầu từ 0.")
    fig.savefig(O / "kiem_thu_chi_so.png", dpi=150)


def hinh_chenh(d):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True, sharex=True)
    for ax, t in zip(axs, TEN):
        truc(ax)
        ax.axvline(0, color=CHU, lw=0.8)
        nhan = []
        dong = [(cap, x["chi_so"], x["so_sanh"][x["chi_so"]], x["ho"], x["ket_luan"]) for cap, x in d["kiem_thu"][t]["cap"].items()]
        for y, (cap, c, s, ho, kl) in enumerate(dong):
            mau = CAP_CHINH if ho == "ho_chinh" else CA
            ax.plot(s["ci"], [y, y], color=mau, lw=1.6)
            ax.plot(s["chenh"], y, "o", ms=6, color=mau, mfc=mau if kl == "đạt" else "white", mew=1.4)
            nhan.append(f"{cap} ({c})" + ("" if ho == "ho_chinh" else ", bổ trợ"))
        y, s = len(dong), d["kiem_thu"][t]["cap"]["H2 − T2"]["so_sanh"]["nDCG@10"]
        nguong = d["kiem_thu"][t]["dieu_kien_H3"]["nguong"]
        ax.plot(s["ci"], [y, y], color=XAM, lw=1.6)
        ax.plot(s["chenh"], y, "s", ms=5, color=XAM)
        ax.plot([nguong, nguong], [y - 0.35, y + 0.35], color="black", lw=1.2)
        nhan.append("điều kiện: H2 − T2 (nDCG@10)")
        ax.set_yticks(range(len(nhan)), nhan)
        ax.set_title(TEN[t], fontsize=10)
        ax.set_xlabel("chênh A − B, CI 95% theo cụm tạp chí", fontsize=9, color=CHU)
    axs[0].invert_yaxis()
    fig.text(0.5, 0.015, "Xanh lá: cặp chính. Xanh dương: cặp bổ trợ. Chấm đặc: đạt (p sau Holm ≤ 0,05). Chấm rỗng: chưa đủ bằng "
             "chứng.\nÔ vuông xám: điều kiện nDCG@10, vạch đen là ngưỡng −0,005 của cận dưới. CI chưa hiệu chỉnh.",
             ha="center", fontsize=8, color=CHU)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(O / "kiem_thu_chenh_cap.png", dpi=150)


def hinh_phat_trien(d):
    fig, axs = luoi_hinh(d, "mỗi phần")
    for j, t in enumerate(TEN):
        for i, c in enumerate(CS):
            for y, (m, mau) in enumerate(MAU.items()):
                a, b = (d[p][t]["phuong_phap"][m][c]["tb"] for p in ("phat_trien", "kiem_thu"))
                axs[i, j].plot([a, b], [y, y], color=mau, lw=1.2, zorder=1)
                axs[i, j].plot(a, y, "o", ms=6.5, color=mau, mfc="white", mew=1.4)
                axs[i, j].plot(b, y, "o", ms=5, color=mau)
    chu_giai(fig, [Line2D([], [], color=CHU, marker="o", ms=6.5, mfc="white", mew=1.4, lw=0, label="phát triển"),
                   Line2D([], [], color=CHU, marker="o", ms=5, lw=0, label="kiểm thử")],
             "Số trung bình, không có CI. Trục không bắt đầu từ 0.")
    fig.savefig(O / "kiem_thu_so_phat_trien.png", dpi=150)


if __name__ == "__main__":
    with open(O / "tong_hop_kiem_thu.json", encoding="utf8") as f:
        D = json.load(f)
    hinh_chi_so(D)
    hinh_chenh(D)
    hinh_phat_trien(D)
