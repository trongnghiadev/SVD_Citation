"""Khám phá dữ liệu (checklist ngày 5, đề cương mục 3.3) trên **kho** của hai tập chính thức.

Kho = tập trừ mọi truy vấn (phát triển và kiểm thử), nên không có thống kê nào dùng tới truy vấn kiểm thử.
Tiền xử lý chính thức của ``src/preprocess.py``. Không dùng nhãn để tính điểm; tên tạp chí chỉ được đếm.

Hình (matplotlib, Agg), lưu ở ``results/kham_pha/``:

1. ``do_dai.png``: số từ của tiêu đề và tóm tắt, trước tiền xử lý (tách theo khoảng trắng trên văn bản
   gốc) và sau bước 1–5 (đếm cả từ lặp).
2. ``zipf.png``: log hạng – log tần số của từ (tổng số lần xuất hiện trong kho, sau bước 1–5), hai chế độ.
   Hệ số Zipf s ước lượng bằng bình phương tối thiểu trên log f = c − s·log r, hạng 10–1.000 (bỏ đầu
   danh sách và đuôi tần số thấp); thêm ước lượng trên mọi hạng có f ≥ 2 để so.
3. ``tap_chi.png``: 20 tạp chí nhiều bài nhất và phân bố số bài mỗi tạp chí.
4. ``nam.png``: số bài theo năm.

Chạy: ``docker compose run --rm lab python results/kham_pha/_kham_pha.py``.
Ghi ``results/kham_pha/kham_pha.json`` (chỉ số đếm; không chép tiêu đề hay tóm tắt).
"""
import json
import statistics
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402

THU_MUC = "results/kham_pha/"
TEN_TAP = {"chinh": "Tập chính", "mo_rong": "Tập mở rộng"}
MAU = {"truoc": "#257de0", "sau": "#f47230"}      # hai màu phân loại đầu của bảng màu tham chiếu
CHU, CHU_PHU, LUOI = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": CHU_PHU, "axes.labelcolor": CHU, "xtick.color": CHU_PHU,
                     "ytick.color": CHU_PHU, "axes.grid": True, "grid.color": LUOI, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150})


def tom_tat_so(x):
    x = np.asarray(x)
    return {"tb": round(float(x.mean()), 2), "trung_vi": float(np.median(x)), "nho_nhat": int(x.min()),
            "lon_nhat": int(x.max()), "p95": float(np.percentile(x, 95)), "so_bang_0": int((x == 0).sum())}


def uoc_luong_zipf(f, r0, r1):
    """Bình phương tối thiểu trên log f = c − s log r với hạng r0..r1 (đếm từ 1); trả s, c, R²."""
    r = np.arange(1, len(f) + 1)
    k = (r >= r0) & (r <= r1)
    x, y = np.log(r[k]), np.log(f[k])
    a, c = np.polyfit(x, y, 1)
    r2 = 1 - ((y - (a * x + c)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"s": round(float(-a), 3), "c": round(float(c), 3), "r2": round(float(r2), 4), "hang": [int(r0), int(r1)]}


def main():
    docs = dt.doc_ban_ghi(dt.DOCS)
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, {b["doi"]: b["so_tu"] for b in bg})
    hai = dt.tao_hai_tap(co)
    ra, kho = {}, {}
    for t in TEN_TAP:
        q = dt.doc_truy_van_csv(f"configs/truy_van_{t}_v2.csv")
        kho[t] = sorted((b for b in hai[t]["bai"] if b.doi not in q["phat_trien"] | q["kiem_thu"]), key=lambda b: b.doi)

    # 1. Độ dài
    do_dai = {}
    for t, ds in kho.items():
        d = {"tieu_de_truoc": [len(b.tieu_de.split()) for b in ds],
             "tieu_de_sau": [len(pp.tien_xu_ly(b.tieu_de)) for b in ds],
             "tom_tat_truoc": [len(tt[b.doi].split()) for b in ds],
             "tom_tat_sau": [len(pp.tien_xu_ly(tt[b.doi])) for b in ds]}
        do_dai[t] = d
        ra[t] = {"so_tai_lieu_kho": len(ds), "do_dai": {k: tom_tat_so(v) for k, v in d.items()}}
    fig, ax = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    for c, t in enumerate(TEN_TAP):
        for h, (phan, ten, tran) in enumerate((("tieu_de", "tiêu đề", 40), ("tom_tat", "tóm tắt", 600))):
            a = ax[h, c]
            bins = np.arange(0, tran + 2, 1 if h == 0 else 10)
            for k, nhan in (("truoc", "trước tiền xử lý"), ("sau", "sau bước 1–5")):
                v = np.minimum(do_dai[t][f"{phan}_{k}"], tran)
                a.hist(v, bins=bins, histtype="step", linewidth=2, color=MAU[k],
                       label=f"{nhan} (trung vị {statistics.median(do_dai[t][f'{phan}_{k}']):g})")
            a.set_title(f"{TEN_TAP[t]}: {ten} (n = {len(kho[t]):,})".replace(",", "."), fontsize=9, color=CHU, loc="left")
            a.set_xlabel(f"số từ của {ten} (giá trị > {tran} gộp vào cột cuối)")
            a.set_ylabel("số tài liệu")
            a.legend(fontsize=8)
    fig.savefig(THU_MUC + "do_dai.png")
    plt.close(fig)

    # 2. Zipf
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True, sharey=True)
    for c, t in enumerate(TEN_TAP):
        ra[t]["zipf"] = {}
        for che_do, mau, nhan in (("tieu_de_tom_tat", MAU["truoc"], "tiêu đề kèm tóm tắt"),
                                  ("tieu_de", MAU["sau"], "chỉ tiêu đề")):
            cf, df = Counter(), Counter()
            for b in kho[t]:
                x = pp.tien_xu_ly_tai_lieu(b.tieu_de, tt[b.doi], che_do)
                cf.update(x)
                df.update(set(x))
            f = np.array(sorted(cf.values(), reverse=True), dtype=float)
            z = uoc_luong_zipf(f, 10, 1000)
            z_du = uoc_luong_zipf(f, 1, int((f >= 2).sum()))
            ra[t]["zipf"][che_do] = {"so_tu_khac_nhau": len(f), "tong_so_tu": int(f.sum()),
                                     "ti_le_tu_xuat_hien_1_lan": round(float((f == 1).mean()), 4),
                                     "ti_le_tu_df_1": round(sum(v == 1 for v in df.values()) / len(df), 4),
                                     "top_10_chiem_ti_le": round(float(f[:10].sum() / f.sum()), 4),
                                     "uoc_luong_hang_10_1000": z, "uoc_luong_moi_hang_f_ge_2": z_du}
            r = np.arange(1, len(f) + 1)
            ax[c].loglog(r, f, color=mau, linewidth=2, label=f"{nhan}: s ≈ {z['s']:.2f}".replace(".", ","))
            rr = np.array([10, 1000])
            ax[c].loglog(rr, np.exp(z["c"]) * rr ** (-z["s"]), color=CHU, linewidth=1, linestyle="--")
        ax[c].set_title(f"{TEN_TAP[t]} (đường đứt: đường thẳng khớp ở hạng 10–1.000)", fontsize=9, color=CHU, loc="left")
        ax[c].set_xlabel("hạng của từ (log)")
        ax[c].legend(fontsize=8)
    ax[0].set_ylabel("tần số trong kho (log)")
    fig.savefig(THU_MUC + "zipf.png")
    plt.close(fig)

    # 3. Tạp chí
    fig, ax = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for c, t in enumerate(TEN_TAP):
        dem = Counter(b.tap_chi for b in kho[t])
        v = np.array(sorted(dem.values(), reverse=True))
        top = dem.most_common(20)
        ra[t]["tap_chi"] = {"so_tap_chi": len(dem), **{k: x for k, x in tom_tat_so(v).items() if k != "so_bang_0"},
                            "top_20": top, "ti_le_top_20": round(sum(x for _, x in top) / v.sum(), 4),
                            "gini": round(float(1 - 2 * np.cumsum(np.sort(v)).sum() / (len(v) * v.sum()) + 1 / len(v)), 4)}
        ten = [(x if len(x) <= 42 else x[:40] + "…") for x, _ in top][::-1]
        ax[0, c].barh(ten, [x for _, x in top][::-1], color=MAU["truoc"], height=0.7)
        ax[0, c].tick_params(axis="y", labelsize=7)
        ax[0, c].grid(axis="y", visible=False)
        ax[0, c].set_title(f"{TEN_TAP[t]} ({len(dem)} tạp chí):\n20 tạp chí nhiều bài nhất trong kho", fontsize=9,
                           color=CHU, loc="left")
        ax[0, c].set_xlabel("số bài")
        ax[1, c].hist(v, bins=30, color=MAU["truoc"], edgecolor="white", linewidth=1)
        ax[1, c].set_title(f"Phân bố số bài mỗi tạp chí (trung vị {np.median(v):g})", fontsize=9, color=CHU, loc="left")
        ax[1, c].set_xlabel("số bài của một tạp chí")
        ax[1, c].set_ylabel("số tạp chí")
    fig.savefig(THU_MUC + "tap_chi.png")
    plt.close(fig)

    # 4. Năm
    fig, ax = plt.subplots(1, 1, figsize=(9, 3.6), constrained_layout=True)
    for t, mau in (("mo_rong", MAU["truoc"]), ("chinh", MAU["sau"])):
        nam = [int(b.nam) for b in kho[t] if str(b.nam).isdigit()]
        dem = Counter(nam)
        x = np.arange(min(dem), max(dem) + 1)
        ax.step(x, [dem.get(i, 0) for i in x], where="mid", color=mau, linewidth=2, label=TEN_TAP[t])
        thap_ky = Counter(10 * (y // 10) for y in nam)
        ra[t]["nam"] = {"co_nam": len(nam), "khong_co_nam": len(kho[t]) - len(nam), "nho_nhat": min(nam),
                        "lon_nhat": max(nam), "trung_vi": float(np.median(nam)),
                        "ti_le_tu_2000": round(sum(y >= 2000 for y in nam) / len(nam), 4),
                        "theo_thap_ky": dict(sorted(thap_ky.items())),
                        "theo_nam_tu_2000": {y: dem.get(y, 0) for y in range(2000, max(dem) + 1)}}
    ax.set_xlabel("năm xuất bản")
    ax.set_ylabel("số bài trong kho")
    ax.set_title("Số bài theo năm", fontsize=9, color=CHU, loc="left")
    ax.legend(fontsize=8)
    fig.savefig(THU_MUC + "nam.png")
    plt.close(fig)

    with open(THU_MUC + "kham_pha.json", "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print(json.dumps(ra, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
