"""N2 – ổn định số của GKL (S2) và bảng năng lượng (checklist ngày 10; đề cương 4.4, 5.1 dòng N2, 5.2, H4a).

Ma trận: tf×idf của **kho** tập chính, tiêu đề kèm tóm tắt (11.155 × 5.496), dựng như ngày 5–9
(``results/svd/_do_s2.py::ma_tran_chinh_thuc``). Không biến đổi truy vấn nào, không tính chỉ số truy hồi.

1. **Mất trực giao theo số bước**: GKL 1.000 bước cố định (``tol = 0``), seed 0, có và không có tái trực giao;
   sau **từng** bước j: :math:`\\|I-U_j^TU_j\\|_{\\max}`, :math:`\\|I-V_j^TV_j\\|_{\\max}` (định nghĩa đề cương 5.2) và
   chuẩn Frobenius của cùng ma trận. Cứ 10 bước: phổ của :math:`B_j`, đếm σ "ma" trong 100 giá trị đầu so với S0
   (như ngày 7), và sai số của :math:`\\theta_1`. Không tái trực giao: thêm seed 1–4 (chỉ các mốc chính).
2. **Năng lượng và sai số Frobenius** tại k = 100, 200, 300, 500, 800 từ phổ S0 đầy đủ
   (``results/svd/s0_sigma.npy``, ngày 6; kiểm :math:`\\sum\\sigma_i^2=\\|A\\|_F^2` trước khi dùng). Đối chiếu:
   S2 có tái trực giao, k = 800, tol 1e-8: sai số σ so với S0 và sai số chiếu
   :math:`\\|A-U_kU_k^TA\\|_F/\\|A\\|_F` của k vector đầu.

Chạy: ``docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 lab python
results/n2/_do_n2.py "<ghi chú máy>"``; ``--chi-ve`` chỉ vẽ lại. Ghi ``results/n2/n2.json``,
``results/n2/_do_n2.log``, ``results/n2/n2_mat_truc_giao.png``, ``results/n2/n2_nang_luong.png``.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
sys.path.insert(0, "results/n1")
from _do_n1 import thong_tin_day_du  # noqa: E402
from _do_s2 import ma_tran_chinh_thuc  # noqa: E402
from src.svd import (frobenius_binh_phuong, golub_kahan_lanczos, hai_duong_cheo, mat_truc_giao_tung_buoc,  # noqa: E402
                     nang_luong_va_sai_so, phan_tich_sigma_ma)

THU_MUC = "results/n2"
LOG = f"{THU_MUC}/_do_n2.log"
JSON = f"{THU_MUC}/n2.json"
SO_BUOC = 1000
MOI = 10
K_MA = 100
CAC_K = (100, 200, 300, 500, 800)
SEED_PHU = (1, 2, 3, 4)
EPS = float(np.finfo(np.float64).eps)


def ghi_log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


def luu(ra):
    tam = JSON + ".tam"
    with open(tam, "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(tam, JSON)


def buoc_dau_vuot(x, nguong):
    """Bước (đếm từ 1) đầu tiên có x > nguong, hoặc None."""
    i = np.flatnonzero(np.asarray(x) > nguong)
    return int(i[0]) + 1 if i.size else None


def theo_doi(A, s0, tai, seed, day_du=True):
    t = time.perf_counter()
    r = golub_kahan_lanczos(A, K_MA, so_buoc_toi_da=SO_BUOC, tol=0, tai_truc_giao=tai, seed=seed, giu_co_so=True)
    tg = time.perf_counter() - t
    mu, fu = mat_truc_giao_tung_buoc(r.co_so_U)
    mv, fv = mat_truc_giao_tung_buoc(r.co_so_V[:, :SO_BUOC])
    m = np.maximum(mu, mv)
    moc, ma, theta1 = [], [], []
    for j in range(MOI, SO_BUOC + 1, MOI):
        th = np.linalg.svd(hai_duong_cheo(r.alpha[:j], r.beta[:j]), compute_uv=False)
        moc.append(j)
        ma.append(phan_tich_sigma_ma(th, K_MA, s0))
    th_dau = [float(np.linalg.svd(hai_duong_cheo(r.alpha[:j], r.beta[:j]), compute_uv=False)[0]) for j in range(1, 61)]
    sai_theta1 = [abs(x - s0[0]) / s0[0] for x in th_dau]
    tom = {"seed": seed, "tai_truc_giao": tai, "so_buoc": r.so_buoc, "thoi_gian_s": round(tg, 2),
           "mat_truc_giao_cuoi": float(m[-1]), "mat_truc_giao_U_cuoi": float(mu[-1]),
           "mat_truc_giao_V_cuoi": float(mv[-1]),
           "buoc_vuot_can_eps": buoc_dau_vuot(m, np.sqrt(EPS)), "buoc_vuot_0_1": buoc_dau_vuot(m, 0.1),
           "buoc_theta1_hoi_tu_1e-8": buoc_dau_vuot(-np.array(sai_theta1), -1e-8),
           "buoc_ban_sao_dau_tien": next((j for j, x in zip(moc, ma) if x["ban_sao"] > 0), None),
           "ma_tai_400": next(x for j, x in zip(moc, ma) if j == 400),
           "ma_tai_1000": ma[-1]}
    if day_du:
        tom.update(mat_truc_giao_U_max=mu.tolist(), mat_truc_giao_V_max=mv.tolist(),
                   mat_truc_giao_U_F=fu.tolist(), mat_truc_giao_V_F=fv.tolist(),
                   moc=moc, sigma_ma_theo_moc=ma, sai_so_theta1_60_buoc_dau=sai_theta1)
    ghi_log(f"  {'co' if tai else 'khong'} tai truc giao seed {seed}: {tg:.1f} s; mat truc giao cuoi {m[-1]:.2e}; "
            f"vuot sqrt(eps) o buoc {tom['buoc_vuot_can_eps']}, vuot 0,1 o buoc {tom['buoc_vuot_0_1']}; "
            f"ban sao dau tien (moc 10) {tom['buoc_ban_sao_dau_tien']}; ma 400 {tom['ma_tai_400']}")
    return tom


def doi_chieu_s2(A, s0, fro2):
    k = max(CAC_K)
    t = time.perf_counter()
    r = golub_kahan_lanczos(A, k, so_buoc_toi_da=2500, tol=1e-8, seed=0)
    tg = time.perf_counter() - t
    AtU = A.T.tocsr() @ r.U
    ra = {"k": k, "so_buoc": r.so_buoc, "ly_do_dung": r.ly_do_dung, "thoi_gian_s": round(tg, 1),
          "mat_truc_giao_U": float(np.abs(r.U.T @ r.U - np.eye(k)).max()), "theo_k": []}
    for kk in CAC_K:
        chieu2 = float(np.sum(AtU[:, :kk] ** 2))
        e = np.sqrt(max(fro2 - chieu2, 0.0))
        o = np.sqrt(max(fro2 - float(np.dot(s0[:kk], s0[:kk])), 0.0))
        ra["theo_k"].append({"k": kk, "sai_so_sigma_so_S0": float(np.max(np.abs(r.s[:kk] - s0[:kk]) / s0[:kk])),
                             "nang_luong_S2": float(np.dot(r.s[:kk], r.s[:kk]) / fro2),
                             "sai_so_chieu_F_tuong_doi": float(e / np.sqrt(fro2)),
                             "vuot_toi_uu_chieu": float((fro2 - chieu2 - o * o) / (o * (e + o)))})
    ghi_log(f"  S2 k={k}: {r.so_buoc} buoc, {tg:.1f} s, {ra['theo_k']}")
    return ra


def ve(ra):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.hinh import dau_phay, so
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.4))
    j = np.arange(1, SO_BUOC + 1)
    for tai, mau, nhan in ((False, "C3", "không tái trực giao"), (True, "C0", "có tái trực giao (CGS hai lần)")):
        d = ra["seed_0"]["co" if tai else "khong"]
        ax[0].semilogy(j, d["mat_truc_giao_V_max"], color=mau, lw=1.4, label=f"V, {nhan}")
        ax[0].semilogy(j, d["mat_truc_giao_U_max"], color=mau, lw=1, ls="--", label=f"U, {nhan}")
    th1 = ra["seed_0"]["khong"]["sai_so_theta1_60_buoc_dau"]
    ax[0].semilogy(np.arange(1, len(th1) + 1), np.maximum(th1, 1e-17), color="k", lw=1, ls="-.",
                   label="|θ₁ − σ₁|/σ₁ (không tái trực giao)")
    ax[0].set_xscale("log")
    ax[0].axhline(np.sqrt(EPS), color="gray", ls=":", lw=1)
    ax[0].text(1.01, np.sqrt(EPS), "√ε", va="center", fontsize=9, color="gray", transform=ax[0].get_yaxis_transform())
    ax[0].axhline(EPS, color="gray", ls=":", lw=1)
    ax[0].text(1.01, EPS, "ε", va="center", fontsize=9, color="gray", transform=ax[0].get_yaxis_transform())
    ax[0].set_xlabel("số bước j (thang log)")
    ax[0].set_ylabel("mất trực giao: phần tử lớn nhất của |I − QⱼᵀQⱼ|")
    ax[0].set_title("Mất trực giao của cơ sở Lanczos (tập chính, seed 0)")
    ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    for tai, mau, nhan in ((False, "C3", "không tái trực giao"), (True, "C0", "có tái trực giao")):
        d = ra["seed_0"]["co" if tai else "khong"]
        moc = d["moc"]
        ax[1].plot(moc, [x["sigma_that_tim_duoc"] for x in d["sigma_ma_theo_moc"]], color=mau, lw=1.4,
                   label=f"σ thật khác nhau, {nhan}")
        ax[1].plot(moc, [x["ban_sao"] for x in d["sigma_ma_theo_moc"]], color=mau, ls="--", lw=1,
                   label=f"bản sao (\"ma\"), {nhan}")
    ax[1].set_xlabel("số bước j")
    ax[1].set_ylabel("số giá trị trong 100 θ lớn nhất của Bⱼ")
    ax[1].set_title("σ thật và σ \"ma\" (so với S0, ngưỡng 10⁻⁸σ₁)")
    ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    dau_phay(fig)
    fig.tight_layout()
    fig.savefig(f"{THU_MUC}/n2_mat_truc_giao.png", dpi=130)

    s0 = np.load("results/svd/s0_sigma.npy")
    fro2 = ra["ma_tran"]["frobenius_binh_phuong"]
    k = np.arange(1, s0.size + 1)
    e = np.cumsum(s0 ** 2) / fro2
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(k, e, color="C0", label="năng lượng giữ lại: tổng σᵢ² của k chiều đầu / ‖A‖²")
    ax.plot(k, np.sqrt(np.maximum(1 - e, 0)), color="C3", label="sai số Frobenius tương đối ‖A − Aₖ‖ / ‖A‖")
    for d in ra["nang_luong"]:
        ax.plot([d["k"]] * 2, [d["nang_luong"], d["sai_so_F_tuong_doi"]], "k.", ms=5)
        ax.annotate(f"k = {d['k']}: {so(100 * d['nang_luong'], n=1)}%", (d["k"], d["nang_luong"]), fontsize=7,
                    textcoords="offset points", xytext=(-5, 3), ha="right")
    ax.set_xscale("log")
    ax.set_xlabel("k (thang log)")
    ax.set_ylim(0, 1)
    ax.set_ylabel("tỉ lệ so với toàn ma trận")
    ax.set_title("Năng lượng giữ lại và sai số Frobenius (S0, tập chính)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.86), frameon=False)
    dau_phay(fig)
    fig.tight_layout()
    fig.savefig(f"{THU_MUC}/n2_nang_luong.png", dpi=130)


def main(argv):
    os.makedirs(THU_MUC, exist_ok=True)
    if "--chi-ve" in argv:
        with open(JSON, encoding="utf8") as f:
            ve(json.load(f))
        return 0
    ra = {"may": thong_tin_day_du(argv[0] if argv else "")}
    ghi_log("== N2: bat dau")
    t = time.perf_counter()
    A = ma_tran_chinh_thuc("chinh")
    fro2 = frobenius_binh_phuong(A)
    s0 = np.load("results/svd/s0_sigma.npy")
    lech = abs(float(np.dot(s0, s0)) - fro2) / fro2
    ra["ma_tran"] = {"kich_thuoc": list(A.shape), "nnz": int(A.nnz), "frobenius_binh_phuong": fro2,
                     "s0": "results/svd/s0_sigma.npy (ngay 6)", "so_gia_tri_s0": int(s0.size),
                     "lech_tong_sigma2_so_frobenius2": lech, "giay_dung": round(time.perf_counter() - t, 1)}
    ghi_log(f"  ma tran {A.shape}, nnz {A.nnz}, |sum s0^2 - ||A||_F^2|/||A||_F^2 = {lech:.1e}")
    if s0.size != min(A.shape) or lech > 1e-12:
        raise SystemExit("s0_sigma.npy khong khop ma tran: phai tinh lai S0")
    ra["nang_luong"] = nang_luong_va_sai_so(s0, fro2, CAC_K)
    ghi_log(f"  nang luong: {ra['nang_luong']}")
    luu(ra)
    ra["seed_0"] = {"khong": theo_doi(A, s0, False, 0), "co": theo_doi(A, s0, True, 0)}
    luu(ra)
    ra["khong_tai_truc_giao_seed_phu"] = [theo_doi(A, s0, False, sd, day_du=False) for sd in SEED_PHU]
    luu(ra)
    ra["doi_chieu_s2"] = doi_chieu_s2(A, s0, fro2)
    luu(ra)
    ve(ra)
    ghi_log("XONG")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
