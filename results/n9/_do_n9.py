"""N9 – SVD trên tiêu đề của toàn bộ 103 GB: D-đủ (không gộp) so với D-gộp có trọng số (checklist ngày 10;
đề cương 3.7, 5.1 dòng N9, 5.5, 5.6i).

Ma trận dựng bằng ``src/ma_tran_103gb.py`` từ Parquet ``/data/day_du``. Cả hai cách dùng
``svd_ngau_nhien_gram`` (p = 10, q = 2, seed 1 – như bản thăm dò ``19_ma_tran_103gb.py``) với cùng ma trận khởi
tạo; D-gộp nhân :math:`W^T(WQ)`, D-đủ bung từng khối dòng và cộng dồn :math:`\\sum_b A_b^T(A_bQ)`.

Không dùng file truy vấn, không xem nhãn, không tính chỉ số truy hồi: "top 10" là so danh sách của hai cách tính
SVD trên 1.000 hàng ngẫu nhiên của chính ma trận (``default_rng(6)``), sau khi lọc trùng theo DOI.

Phần chạy:

- ``thu3``: 3 file Parquet đầu (theo tên), k = 100, khối 1 triệu dòng. D-gộp: 1 lần khởi động + 5 lần đo;
  D-đủ: 1 lần.
- ``k100``: đủ 55 file, k = 100, khối 1 triệu dòng. D-gộp: 1 lần khởi động + 5 lần đo; D-đủ: 2 lần đo
  (không có lần khởi động riêng; xem nhật ký ngày 10).
- ``k10``: đủ 55 file, k = 10, khối 2 triệu dòng (như thăm dò). D-gộp: 1 + 5; D-đủ: 1 lần.

Luồng BLAS: 4 (``OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=4``), kiểm bằng ``threadpoolctl``; phép
nhân thưa của SciPy chạy một luồng.

Chạy (trong ``SVD_Citation/``): ``sh results/n9/_chay_n9.sh "<ghi chú máy>" thu3 k100 k10``; ``--chi-ve`` chỉ
vẽ lại hình. Ghi ``results/n9/n9.json`` (phần đã có được bỏ qua), ``results/n9/_do_n9.log``,
``results/n9/n9_lech_sigma.png``.
"""
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "results/n1")
sys.path.insert(0, "results/svd")
from _do_n1 import thong_tin_day_du  # noqa: E402
from src.hinh import dau_phay, so  # noqa: E402
from src.ma_tran_103gb import (chon_truy_van, cos_goc_nho_nhat, doc_parquet, dung_ma_tran, gram_gop,  # noqa: E402
                               gram_khong_gop, lech_sigma, ma_tran_khoi_tao, so_top10, svd_ngau_nhien_gram,
                               top10_loc_trung_doi)

THU_MUC = "results/n9"
LOG = f"{THU_MUC}/_do_n9.log"
JSON = f"{THU_MUC}/n9.json"
P, Q_VONG, SEED, SEED_TRUY_VAN, SO_TRUY_VAN = 10, 2, 1, 6, 1000
SO_LAN_GOP = 5
PHAN = {
    "thu3": {"so_file": 3, "k": 100, "khoi": 1_000_000, "lan_khong_gop": 1},
    "k100": {"so_file": None, "k": 100, "khoi": 1_000_000, "lan_khong_gop": 2},
    "k10": {"so_file": None, "k": 10, "khoi": 2_000_000, "lan_khong_gop": 1},
}
# 🔢 đề cương 5.6i (thăm dò, một lần đo, máy còn chạy việc khác)
SO_THAM_DO = {
    "ma_tran": {"so_hang": 157173, "so_tu": 39339, "nnz": 1062415, "dong_khong_gop": 232005846,
                "nnz_khong_gop": 1554668159, "csr_khong_gop_gb": 20.5, "csr_gop_mb": 13.4},
    "k10": {"thoi_gian_khong_gop_s": 157, "thoi_gian_gop_s": 0.67, "lech_sigma": 1.8e-14, "cung_tap_top10": 999,
            "so_khoi": 117},
    "k100": {"thoi_gian_khong_gop_s": 654, "thoi_gian_gop_s": 11.3, "lech_sigma": 1.0e-14, "cung_tap_top10": 1000,
             "so_khoi": 233},
}
SHA_NGAY_8 = "9042f5a3045c861882e22d64d94c55c950e78cec070a51a4831b7f8d2dbc0a4f"


def ghi_log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


def doc_json():
    if os.path.exists(JSON):
        with open(JSON, encoding="utf8") as f:
            return json.load(f)
    return {}


def luu(ra):
    tam = JSON + ".tam"
    with open(tam, "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(tam, JSON)


def ram_dinh_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def sha_W(W):
    import hashlib
    return hashlib.sha256(W.indptr.tobytes() + W.indices.tobytes() + W.data.tobytes()).hexdigest()


def sigma_s2_ngay8():
    """σ tham chiếu S2 (tái trực giao, tol 1e-10, k = 100) của ngày 8 trên cùng ma trận (SHA trùng)."""
    try:
        with open("results/svd/s3_s6.json", encoding="utf8") as f:
            return np.array(json.load(f)["tham_do_103gb"]["tham_chieu"]["sigma"])
    except Exception:  # pragma: no cover
        return None


def chay_phan(ten, ra):
    cfg = PHAN[ten]
    k, khoi = cfg["k"], cfg["khoi"]
    ghi_log(f"== {ten}: bat dau, cau hinh {cfg}")
    t = time.perf_counter()
    d = doc_parquet("/data/day_du", cfg["so_file"])
    t_doc = time.perf_counter() - t
    t = time.perf_counter()
    M = dung_ma_tran(d)
    t_dung = time.perf_counter() - t
    W = M.W
    tk = dict(M.thong_ke, giay_doc_parquet=round(t_doc, 2), giay_dung_ma_tran=round(t_dung, 2), sha256_csr_W=sha_W(W),
              frobenius_binh_phuong_W=float(W.data @ W.data))
    if cfg["so_file"] is None:
        tk["sha_trung_ngay_8"] = tk["sha256_csr_W"] == SHA_NGAY_8
    ghi_log(f"  ma tran: {tk}")
    n = M.A.shape[1]
    Q0 = ma_tran_khoi_tao(n, k + P, SEED)

    # D-gộp
    g = gram_gop(W)
    svd_ngau_nhien_gram(g, n, k, p=P, q=Q_VONG, Q0=Q0)          # khởi động, không tính giờ
    ts = []
    for i in range(SO_LAN_GOP):
        t = time.perf_counter()
        r1 = svd_ngau_nhien_gram(g, n, k, p=P, q=Q_VONG, Q0=Q0)
        ts.append(time.perf_counter() - t)
    ghi_log(f"  D-gop k={k}: {[round(x, 3) for x in ts]} s; sigma 1, k: {r1.s[0]:.4f} {r1.s[-1]:.4f}")
    gop = {"thoi_gian_s": [round(x, 4) for x in ts], "thoi_gian_trung_vi_s": round(float(np.median(ts)), 4),
           "khoi_dong": True, "so_lan_gram": r1.so_lan_gram, "ram_dinh_tien_trinh_mb": ram_dinh_mb()}

    # D-đủ
    lan = []
    r2 = None
    for i in range(cfg["lan_khong_gop"]):
        luot, t_luot = [], [time.perf_counter()]

        def gram_du(Q):
            def theo_doi(b, dong):
                if b % 50 == 0:
                    ghi_log(f"    luot {len(luot) + 1}: {b} khoi, {dong:,} dong, {time.perf_counter() - t_luot[0]:.0f} s")
            t0 = time.perf_counter()
            t_luot[0] = t0
            R = gram_khong_gop(M.A, M.c, Q, khoi, theo_doi)
            luot.append(time.perf_counter() - t0)
            ghi_log(f"    luot {len(luot)} xong: {luot[-1]:.1f} s")
            return R

        t = time.perf_counter()
        r2 = svd_ngau_nhien_gram(gram_du, n, k, p=P, q=Q_VONG, Q0=Q0)
        tg = time.perf_counter() - t
        lan.append({"thoi_gian_s": round(tg, 2), "thoi_gian_moi_luot_s": [round(x, 2) for x in luot],
                    "lech_sigma_so_gop": lech_sigma(r2.s, r1.s)})
        ghi_log(f"  D-du k={k} lan {i + 1}: {tg:.1f} s, cac luot {[round(x, 1) for x in luot]}, "
                f"lech sigma {lan[-1]['lech_sigma_so_gop']:.2e}")
    from src.ma_tran_103gb import cac_khoi
    so_khoi = sum(1 for _ in cac_khoi(M.c, khoi))
    tgs = [x["thoi_gian_s"] for x in lan]
    du = {"lan": lan, "thoi_gian_trung_vi_s": round(float(np.median(tgs)), 2), "khoi_dong": False,
          "so_dong_moi_khoi": khoi, "so_khoi": so_khoi, "so_lan_gram": r2.so_lan_gram,
          "ram_dinh_tien_trinh_mb": ram_dinh_mb()}

    # So sánh
    q = chon_truy_van(M.A.shape[0], min(SO_TRUY_VAN, M.A.shape[0]), SEED_TRUY_VAN)
    t = time.perf_counter()
    a = top10_loc_trung_doi(M.A, r1.V, M.doi, q)
    b = top10_loc_trung_doi(M.A, r2.V, M.doi, q)
    t_top = time.perf_counter() - t
    ss = {"lech_sigma_lon_nhat": lech_sigma(r2.s, r1.s),
          "lech_sigma_tung": (np.abs(r2.s / r1.s - 1)).tolist(),
          "cos_goc_nho_nhat_khong_gian_tu": cos_goc_nho_nhat(r1.V, r2.V),
          "top10": so_top10(a, b), "giay_tinh_top10": round(t_top, 1),
          "ti_le_thoi_gian_du_tren_gop": round(du["thoi_gian_trung_vi_s"] / gop["thoi_gian_trung_vi_s"], 1)}
    s_ref = sigma_s2_ngay8()
    if s_ref is not None and cfg["so_file"] is None:
        ss["sai_so_sigma_gop_so_S2_ngay8"] = float(np.max(np.abs(r1.s - s_ref[:k]) / s_ref[:k]))
    ghi_log(f"  so sanh: lech sigma {ss['lech_sigma_lon_nhat']:.2e}, cos {ss['cos_goc_nho_nhat_khong_gian_tu']:.15f}, "
            f"top10 {ss['top10']}, du/gop {ss['ti_le_thoi_gian_du_tren_gop']}")
    ra[ten] = {"cau_hinh": {**cfg, "p": P, "q": Q_VONG, "seed": SEED, "seed_truy_van": SEED_TRUY_VAN,
                            "so_lan_do_gop": SO_LAN_GOP},
               "ma_tran": tk, "gop": gop, "khong_gop": du, "so_sanh": ss,
               "sigma_gop": r1.s.tolist(), "sigma_khong_gop": r2.s.tolist()}
    return ra


def ve(ra):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for ten, nhan, mau in (("thu3", "3 file, k = 100", "C2"), ("k100", "55 file, k = 100", "C0"),
                           ("k10", "55 file, k = 10", "C1")):
        if ten not in ra:
            continue
        x = np.array(ra[ten]["so_sanh"]["lech_sigma_tung"])
        ax[0].semilogy(np.arange(1, len(x) + 1), np.maximum(x, 1e-17), ".", ms=4, color=mau, label=nhan)
    ax[0].axhline(1e-10, color="r", ls="--", lw=1, label="ngưỡng 10⁻¹⁰")
    ax[0].axhline(np.finfo(float).eps, color="gray", ls=":", lw=1, label="ε máy")
    ax[0].set_xlabel("chỉ số i")
    ax[0].set_ylabel("|σᵢ(D-đủ)/σᵢ(D-gộp) − 1|")
    ax[0].set_title("Lệch tương đối của giá trị kỳ dị")
    ax[0].legend(fontsize=8)
    nhan, gop, du = [], [], []
    for ten, ten_hien in (("thu3", "3 file\nk = 100"), ("k10", "55 file\nk = 10"), ("k100", "55 file\nk = 100")):
        if ten in ra:
            nhan.append(ten_hien)
            gop.append(ra[ten]["gop"]["thoi_gian_trung_vi_s"])
            du.append(ra[ten]["khong_gop"]["thoi_gian_trung_vi_s"])
    x = np.arange(len(nhan))
    ax[1].bar(x - 0.2, gop, 0.4, label="D-gộp", color="C0")
    ax[1].bar(x + 0.2, du, 0.4, label="D-đủ (không gộp)", color="C3")
    for i in range(len(x)):
        ax[1].text(x[i] - 0.2, gop[i], so(float(f"{gop[i]:.2g}")), ha="center", va="bottom", fontsize=8)
        ax[1].text(x[i] + 0.2, du[i], f"{du[i]:.0f}", ha="center", va="bottom", fontsize=8)
    ax[1].set_yscale("log")
    ax[1].set_xticks(x, nhan)
    ax[1].set_ylabel("thời gian SVD (s, thang log)")
    ax[1].set_title("Thời gian SVD ngẫu nhiên (q = 2)")
    ax[1].legend(fontsize=8)
    dau_phay(fig)
    fig.tight_layout()
    fig.savefig(f"{THU_MUC}/n9_lech_sigma.png", dpi=130)


def main(argv):
    os.makedirs(THU_MUC, exist_ok=True)
    ra = doc_json()
    if "--chi-ve" in argv:
        ve(ra)
        return 0
    ghi_chu, phan = argv[0], argv[1:] or list(PHAN)
    ra.setdefault("may", {})[time.strftime("%Y-%m-%d %H:%M:%S")] = thong_tin_day_du(ghi_chu)
    ra["so_tham_do"] = SO_THAM_DO
    luu(ra)
    for ten in phan:
        if ten in ra:
            ghi_log(f"== {ten}: da co, bo qua")
            continue
        chay_phan(ten, ra)
        luu(ra)
        ve(ra)
    ghi_log("XONG")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
