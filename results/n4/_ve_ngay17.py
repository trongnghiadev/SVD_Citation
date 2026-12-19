"""Hình của ngày 17 từ json đã ghi (không tính lại).

- ``results/n4/n4_huong3_danh_doi.png``: thời gian trung vị (so với S2 ở đúng *k*) và chênh nDCG@10, R@100 của
  L1 so với bản khoá (trung bình qua 5 seed, vạch là min–max), hai tập.
- ``results/n10/n10_qr_dieu_kien.png``: mất trực giao của CholeskyQR một lần, CholeskyQR2 và CholeskyQR2 có quay
  về theo số điều kiện của khối 157.173 × 120.

Chạy: ``docker compose run --rm lab python results/n4/_ve_ngay17.py``.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

CHU2, LUOI = "#666666", "#e5e5e5"
MAU = {"S3": "#f2a600", "S6": "#ee7fac", "JL": "#257de0", "mau": "#00b894"}


def doc(f):
    with open(f, encoding="utf8") as g:
        return json.load(g)


def truc(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(CHU2)
    ax.tick_params(colors=CHU2, labelsize=8)
    ax.grid(True, color=LUOI, linewidth=0.6)
    ax.set_axisbelow(True)


def hinh_huong3():
    d = doc("results/n4/huong3.json")
    taps = [t for t in ("chinh", "mo_rong") if t in d]
    fig, axs = plt.subplots(2, len(taps), figsize=(5 * len(taps), 6.4), squeeze=False)
    for j, tap in enumerate(taps):
        x = d[tap]
        tref = x["chinh_xac"]["thoi_gian_S2_k_can_s"]["trung_vi"]
        for i, cs in enumerate(("nDCG@10", "R@100")):
            ax = axs[i, j]
            truc(ax)
            for ma, v in x["phuong_phap"].items():
                nhom = ma.split("_")[0]
                t = v["thoi_gian_s"]["trung_vi"]
                c = v["L1"][cs]
                goc = x["chinh_xac"]["L1"][cs]
                y, lo, hi = c["trung_binh"] - goc, c["min"] - goc, c["max"] - goc
                ax.errorbar(t, y, yerr=[[y - lo], [hi - y]], fmt="o", color=MAU[nhom], ms=4, capsize=2)
                ax.annotate(ma.replace("_", " "), (t, y), fontsize=6, color=CHU2, xytext=(3, 2),
                            textcoords="offset points")
            ax.axhspan(-0.002, 0.002, color="#cccccc", alpha=0.4, lw=0)
            ax.axvline(tref, color=CHU2, lw=0.8, ls="--")
            ax.set_xscale("log")
            ax.set_xlabel("thời gian SVD/chiếu (s, trung vị); nét đứt: S2 ở k cần", fontsize=8, color=CHU2)
            ax.set_ylabel(f"chênh {cs} của L1 so với bản khoá", fontsize=8, color=CHU2)
            ax.set_title(f"{'Tập chính' if tap == 'chinh' else 'Tập mở rộng'}, k = {x['k_can']}", fontsize=9)
    fig.tight_layout()
    fig.savefig("results/n4/n4_huong3_danh_doi.png", dpi=150)
    plt.close(fig)


def hinh_qr():
    if not os.path.exists("results/n10/n10.json"):
        return
    d = doc("results/n10/n10.json")["dieu_kien"]
    k = [x["so_dieu_kien_do"] for x in d]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    truc(ax)
    for ten, nhan, mau in (("cholesky_qr_mot_lan", "CholeskyQR một lần", "#f2a600"),
                           ("cholesky_qr2_khong_quay_ve", "CholeskyQR2 không quay về", "#ee7fac")):
        xs = [kk for kk, x in zip(k, d) if not isinstance(x[ten], str)]
        ys = [x[ten] for x in d if not isinstance(x[ten], str)]
        ax.plot(xs, ys, "o-", color=mau, label=nhan, ms=4)
        hong = [kk for kk, x in zip(k, d) if isinstance(x[ten], str)]
        if hong:
            ax.plot(hong, [1e-1] * len(hong), "x", color=mau, ms=7)
    ax.plot(k, [x["co_quay_ve"]["mat_truc_giao"] for x in d], "s--", color="#00b894", ms=4,
            label="CholeskyQR2 có quay về Householder")
    ax.axhline(1e-12, color=CHU2, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("số điều kiện của Y (đo)", fontsize=8, color=CHU2)
    ax.set_ylabel("‖QᵀQ − I‖_max (dấu × : Cholesky thất bại)", fontsize=8, color=CHU2)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig("results/n10/n10_qr_dieu_kien.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    np.seterr(all="ignore")
    hinh_huong3()
    hinh_qr()
