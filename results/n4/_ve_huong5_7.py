"""Hình của hướng 5 và hướng 7 từ json đã ghi (không tính lại).

- ``results/n4/n4_huong5_bam.png``: chênh nDCG@10 và R@100 so với từ điển đầy đủ theo số ô :math:`2^b`, bản băm
  không lọc; đường là trung bình 5 seed của hàm băm, vạch là min–max.
- ``results/n4/n4_huong7_tang_toc.png``: hệ số tăng tốc theo số luồng BLAS (trung vị, lượt 2), hai tập và các phép nền.

Chạy: ``docker compose run --rm lab python results/n4/_ve_huong5_7.py``.
"""
import json
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from src.hinh import dau_phay  # noqa: E402

CHU, LUOI = "#666666", "#e5e5e5"
MAU = {"T1": "#257de0", "T2": "#00a37a", "L1": "#d98c00", "H2": "#d6478a"}
DAU = {"T1": "o", "T2": "s", "L1": "^", "H2": "D"}
TEN = {"chinh": "Tập chính", "mo_rong": "Tập mở rộng"}


def doc(f):
    with open(f, encoding="utf8") as g:
        return json.load(g)


def truc(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(CHU)
    ax.tick_params(colors=CHU, labelsize=8)
    ax.grid(True, color=LUOI, linewidth=0.6)
    ax.set_axisbelow(True)


def hinh_bam():
    d = doc("results/n4/huong5_chat_luong.json")
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, sharey="row")
    for j, tap in enumerate(("chinh", "mo_rong")):
        th = d[tap]["tong_hop"]
        for i, cs in enumerate(("nDCG@10", "R@100")):
            ax = axs[i, j]
            truc(ax)
            ax.axhspan(-0.002, 0.002, color="#cccccc", alpha=0.5, lw=0)
            for l, ma in enumerate(MAU):
                diem = sorted((int(k.split("^")[1]), v["so_voi_tu_dien"][ma][cs]) for k, v in th.items()
                              if k.startswith("khong_loc_") and ma in v["so_voi_tu_dien"])
                x = [b + (l - 1.5) * 0.08 for b, _ in diem]
                y = [v["chenh_tb"] for _, v in diem]
                ax.errorbar(x, y, yerr=[[v["chenh_tb"] - v["chenh_min"] for _, v in diem],
                                        [v["chenh_max"] - v["chenh_tb"] for _, v in diem]],
                            color=MAU[ma], marker=DAU[ma], ms=4, lw=1.3, capsize=2, label=ma)
            ax.set_xticks(range(10, 21), [f"$2^{{{b}}}$" for b in range(10, 21)])
            if j == 0:
                ax.set_ylabel(f"chênh {cs} so với từ điển", fontsize=9, color=CHU)
            if i == 0:
                ax.set_title(f"{TEN[tap]} ({d[tap]['tu_vung']['so_tu_het']:,} từ trước khi lọc)".replace(",", "."),
                             fontsize=10)
            else:
                ax.set_xlabel("số ô (băm mọi từ, không lọc); vùng xám: ±0,002", fontsize=9, color=CHU)
    axs[0, 0].legend(fontsize=8, frameon=False, loc="lower right")
    dau_phay(fig)
    fig.tight_layout()
    fig.savefig("results/n4/n4_huong5_bam.png", dpi=150)


def hinh_luong():
    d = doc("results/n4/huong7_luong.json")
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.2), sharey=True)
    kieu = {"S2": ("#257de0", "o"), "S4": ("#d98c00", "^"), "S6": ("#d6478a", "D"), "chấm LSA": ("#00a37a", "s"),
            "chấm toàn": ("#7a5cc9", "v"), "nhân": ("#257de0", "o"), "gemv": ("#d98c00", "^"), "gemm": ("#d6478a", "D"),
            "QR House": ("#00a37a", "s"), "QR có": ("#7a5cc9", "v")}

    def ve(ax, duong, ten):
        truc(ax)
        ps = [1, 2, 4, 8]
        ax.plot(ps, ps, color=CHU, lw=0.8, ls="--")
        ax.annotate("lý tưởng", (3.0, 2.8), fontsize=8, color=CHU)
        ax.axhline(1, color=CHU, lw=0.6)
        for nhan, x in duong:
            c, m = next(v for t, v in kieu.items() if nhan.startswith(t))
            ax.plot(ps, [x[str(p)]["tang_toc"] for p in ps], color=c, marker=m, ms=5, lw=1.4, label=nhan)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ps, [str(p) for p in ps])
        ax.set_ylim(0, 3.2)
        ax.set_xlabel("số luồng BLAS (máy 4 nhân, 8 luồng)", fontsize=9, color=CHU)
        ax.set_title(ten, fontsize=10)
        ax.legend(fontsize=8, frameon=False, loc="upper left")

    for ax, tap in zip(axs, ("chinh", "mo_rong")):
        s, c = d[tap + "_luot2"]["svd"], d[tap + "_luot2"]["cham"]["thoi_gian_s"]
        ve(ax, [(f"{v}, k = {s['k']}", x) for v, x in s["thoi_gian_s"].items()] +
           [("chấm LSA (gemm)", c["lsa"]), ("chấm toàn bộ", c["toan_bo"])], TEN[tap])
    n = d["mo_rong_luot2"]["nhan"]["thoi_gian_s"]
    ve(axs[2], [("nhân thưa $AX$", n["AX_thua_100_cot_x10"]), ("gemv (tái trực giao)", n["gemv_tai_truc_giao_400_cot_x50"]),
                ("gemm", n["gemm_UtY_400x100_x10"]), ("QR Householder", n["qr_householder_100_cot_x3"]),
                ("QR có chọn trụ", n["qr_chon_tru_100_cot_x3"])], "Phép nền, tập mở rộng")
    axs[0].set_ylabel("hệ số tăng tốc $T_1/T_p$", fontsize=9, color=CHU)
    dau_phay(fig)
    fig.tight_layout()
    fig.savefig("results/n4/n4_huong7_tang_toc.png", dpi=150)


if __name__ == "__main__":
    hinh_bam()
    hinh_luong()
