"""Hình và bảng CSV của N4 hướng 1–2 từ json đã ghi (không tính lại).

- ``n4_huong1_bo_nho.png``: bộ nhớ ma trận tf×idf theo biểu diễn, hai tập (thang log).
- ``n4_huong2_thoi_gian_sai_so.png``: thời gian trung vị và sai số σ so với S0 (N1, tập chính), *k* = 100 và 300.
- ``huong1_tom_tat.csv``: một dòng mỗi (tập, phép đo).

Chạy: ``docker compose run --rm lab python results/n4/_ve_n4.py``.
"""
import csv
import json

import matplotlib.pyplot as plt

TM = "results/n4"
CHU, CHU2, LUOI = "#191919", "#666666", "#e5e5e5"
MAU = {"S0": "#257de0", "S1": "#f47230", "S2": "#00b894", "S3": "#f2a600", "S6": "#ee7fac"}
DAU = {"S0": "s", "S1": "^", "S2": "o", "S3": "D", "S6": "v"}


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


def hinh_bo_nho(h):
    ten = [("dac_f64", "đặc float64"), ("dac_f32", "đặc float32"), ("csr_f64_int64", "CSR float64, chỉ số int64"),
           ("csr_f64_int32_ca_A_va_At", "CSR float64 int32, A và Aᵀ"), ("csr_f64_int32", "CSR float64, chỉ số int32"),
           ("csr_f32_int32", "CSR float32, chỉ số int32")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, tap, nhan in zip(axs, ("chinh", "mo_rong"), ("Tập chính", "Tập mở rộng")):
        b = h[tap]["ma_tran"]["bo_nho_byte"]
        mb = [b[k] / 2 ** 20 for k, _ in ten]
        y = range(len(ten))
        ax.barh(y, mb, height=0.55, color="#257de0")
        ax.set_xscale("log")
        for i, v in zip(y, mb):
            ax.text(v * 1.15, i, f"{v:,.1f}".translate(str.maketrans(",.", ".,")) + " MiB", va="center", fontsize=8, color=CHU)
        m, n = h[tap]["ma_tran"]["kich_thuoc"]
        ax.set_title(f"{nhan}: {m:,} × {n:,}; nnz {h[tap]['ma_tran']['nnz']:,}".replace(",", "."), fontsize=9,
                     color=CHU, loc="left")
        ax.set_xlim(1, 2e4)
        ax.set_xlabel("MiB (thang log)", fontsize=8, color=CHU2)
        truc(ax)
        ax.grid(False, axis="y")
    axs[0].set_yticks(range(len(ten)), [t for _, t in ten], fontsize=8, color=CHU)
    fig.tight_layout()
    fig.savefig(f"{TM}/n4_huong1_bo_nho.png", dpi=150)
    plt.close(fig)


def hinh_huong2(h2):
    b = h2["tu_n1"]["bang"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, k in zip(axs, ("k100", "k300")):
        for ma, x in b[k].items():
            ho = ma[:2]
            ss = max(x["sai_so_sigma"], 1e-16)
            ax.scatter(x["thoi_gian_s_trung_vi"], ss, s=40, color=MAU[ho], marker=DAU[ho], edgecolors="white",
                       linewidths=1.0, zorder=3, label=ho)
            if ma in ("S3_q1", "S3_q2", "S3_q4"):
                continue                       # nhãn chọn lọc: tránh chồng chữ, điểm vẫn vẽ
            nhan = ma.replace("_tai_truc_giao", "").replace("_eps0.0001", ", ε = 10⁻⁴").replace("_eps1e-06", ", ε = 10⁻⁶")
            nhan = nhan.replace("_q", ", q = ").replace("_b", ", b = ")
            ax.annotate(nhan, (x["thoi_gian_s_trung_vi"], ss), xytext=(4, 3), textcoords="offset points", fontsize=7,
                        color=CHU2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"k = {k[1:]}", fontsize=9, color=CHU, loc="left")
        ax.set_xlabel("thời gian trung vị (s, thang log)", fontsize=8, color=CHU2)
        truc(ax)
    axs[0].set_ylabel("sai số σ so với S0 (thang log)", fontsize=8, color=CHU2)
    hd, nh = axs[0].get_legend_handles_labels()
    duy = dict(zip(nh, hd))
    fig.legend(duy.values(), duy.keys(), loc="upper right", fontsize=8, frameon=False, ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{TM}/n4_huong2_thoi_gian_sai_so.png", dpi=150)
    plt.close(fig)


def csv_huong1(h):
    hang = []
    for tap in ("chinh", "mo_rong"):
        x = h[tap]
        for k, v in x["ma_tran"]["bo_nho_byte"].items():
            hang.append([tap, "bo_nho_byte", k, v])
        for k, v in x["ma_tran"]["thoi_gian_nhan_ms"].items():
            hang.append([tap, "nhan_ms_trung_vi", k, v["trung_vi"]])
        for k, v in x["svd_theo_bieu_dien"]["bien_the"].items():
            hang.append([tap, "S2_k100_s_trung_vi", k, v["thoi_gian_s"]["trung_vi"]])
        for bt, d in x["kieu_so"]["bien_the"].items():
            for ma, y in d.items():
                for c in ("nDCG@10", "R@100"):
                    hang.append([tap, f"chenh_{c}", f"{bt}_{ma}", y["chenh"][c]])
                hang.append([tap, "chong_lan_top10", f"{bt}_{ma}", y["chong_lan_top10_tb"]])
                hang.append([tap, "lech_diem_max", f"{bt}_{ma}", y["lech_diem_max"]])
    with open(f"{TM}/huong1_tom_tat.csv", "w", encoding="utf8", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["tap", "do", "bien_the", "gia_tri"])
        w.writerows(hang)


def main():
    h = {t: doc(f"{TM}/huong1_{t}.json") for t in ("chinh", "mo_rong")}
    hinh_bo_nho(h)
    csv_huong1(h)
    hinh_huong2(doc(f"{TM}/huong2.json"))
    print("xong")


if __name__ == "__main__":
    main()
