"""Vẽ hai hình của ngày 21 từ json đã ghi; không tính lại gì.

- ``chenh_theo_nhom.png`` (Hình 1 của chương 23): chênh R@100 trung bình và CI 95% theo cụm tạp chí ở ba nhóm truy vấn (phan_tich_loi.json).
- ``pho_gia_tri_ky_di.png`` (Hình 2): 800 giá trị kỳ dị đầu của LSA và của CA, và sai số Frobenius theo *k* (chieu_an.json).

Chạy: ``docker compose run --rm lab python results/phan_tich/_ve_phan_tich.py``.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

O = Path(__file__).resolve().parent
CHU, LUOI = "#666666", "#e5e5e5"
MAU = {"H2 − T2": "#d6478a", "L1 − T2": "#d98c00", "CA1 − L1": "#257de0"}
LSA, CA = "#d98c00", "#257de0"
TEN = {"chinh": "Tập chính", "mo_rong": "Tập mở rộng"}
DD = {"ti_le_khong_chung": "Tỉ lệ bài liên quan\nkhông có từ chung", "idf_tb": "idf trung bình của truy vấn", "so_tu": "Số từ của truy vấn"}


def so(x, _=None):
    return f"{x:g}".replace(".", ",").replace("-", "−")


def don(ax):
    for c in ("top", "right", "left"):
        ax.spines[c].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=CHU, length=0, labelsize=9)
    ax.grid(axis="y", color=LUOI, lw=0.8)
    ax.set_axisbelow(True)


def ve_nhom(d, ra):
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.6), sharey=True)
    for i, t in enumerate(TEN):
        for j, (k, ten) in enumerate(DD.items()):
            a = ax[i, j]
            don(a)
            a.axhline(0, color="#999999", lw=1)
            for u, (c, mau) in enumerate(MAU.items()):
                x = d["tap"][t]["cap"][c]["R@100"]["theo_nhom"][k]
                v = np.arange(3) + (u - 1) * 0.2
                tb = np.array([g["tb"] for g in x["nhom"]])
                ci = np.array([g["ci"] for g in x["nhom"]]).T
                a.errorbar(v, tb, yerr=[tb - ci[0], ci[1] - tb], fmt="o", ms=7, color=mau, lw=2, mew=0, label=c)
            le = 0 if k == "so_tu" else 2
            b = [f"{y:.{le}f}".replace(".", ",") for y in x["bien"]]
            duoi = b[0] if le else int(x["bien"][0]) + 1      # đại lượng nguyên: nhóm giữa bắt đầu từ biên + 1
            a.set_xticks(range(3), [f"≤ {b[0]}", f"{duoi}–{b[1]}", f"> {b[1]}"])
            a.set_xlim(-0.5, 2.5)
            a.yaxis.set_major_formatter(FuncFormatter(so))
            if i == 0:
                a.set_title(ten, fontsize=10, color="#333333")
            if j == 0:
                a.set_ylabel(f"{TEN[t]}\nchênh R@100", fontsize=10, color=CHU)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Chênh R@100 theo ba nhóm truy vấn (tập kiểm thử, trung bình và CI 95% theo cụm tạp chí)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(ra, dpi=150)
    plt.close(fig)


def ve_pho(d, ra):
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.5))
    kieu = {"chinh": "-", "mo_rong": "--"}
    for a, m, mau, ten in ((ax[0], "L1", LSA, "LSA: tf×idf, mỗi tài liệu\ncó chuẩn bằng 1"), (ax[1], "CA1", CA, "CA: số đếm trừ kỳ vọng, chia cho căn\ncủa tổng hàng và tổng cột")):
        don(a)
        for t in TEN:
            s = d["tap"][t]["sigma"][m]
            a.loglog(range(1, len(s) + 1), s, color=mau, ls=kieu[t], lw=2, label=TEN[t])
        a.set_title(ten, fontsize=10, color="#333333")
        a.set_xlabel("thứ tự i (thang log)", fontsize=9, color=CHU)
        a.set_ylabel("giá trị kỳ dị σᵢ (thang log)", fontsize=9, color=CHU)
        a.set_xticks([1, 10, 100, 800])
        a.set_yticks([2, 5, 10] if m == "L1" else [0.4, 0.6, 0.8])
        for truc in (a.xaxis, a.yaxis):
            truc.set_major_formatter(FuncFormatter(so))
            truc.set_minor_formatter(NullFormatter())
        a.legend(frameon=False, fontsize=9, loc="lower left")
    a = ax[2]
    don(a)
    for t in TEN:
        x = d["tap"][t]
        e = np.sqrt(1 - np.cumsum(np.square(x["sigma"]["L1"])) / x["fro2_tf_idf"])
        a.plot(range(1, len(e) + 1), e, color=LSA, ls=kieu[t], lw=2, label=TEN[t])
    a.set_ylim(0, 1)
    a.set_xticks([1, 100, 200, 300, 500, 800])
    a.yaxis.set_major_formatter(FuncFormatter(so))
    a.set_title("LSA: sai số Frobenius tương đối\ntheo số chiều giữ lại", fontsize=10, color="#333333")
    a.set_xlabel("số chiều k", fontsize=9, color=CHU)
    a.set_ylabel("‖A − Aₖ‖ / ‖A‖", fontsize=9, color=CHU)
    a.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(ra, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    doc = lambda f: json.loads((O / f).read_text(encoding="utf8"))
    ve_nhom(doc("phan_tich_loi.json"), O / "chenh_theo_nhom.png")
    ve_pho(doc("chieu_an.json"), O / "pho_gia_tri_ky_di.png")
