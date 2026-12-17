"""Đo S1 (lặp không gian con) so với S0 trên ma trận tf×idf chính thức (checklist ngày 6).

Ma trận: tập chính, chế độ tiêu đề kèm tóm tắt, **chỉ kho** (bỏ mọi DOI truy vấn phát triển và kiểm thử của
``configs/truy_van_chinh_v2.csv``), dựng như ``results/tf_idf/_do_tf_idf.py`` (ngày 5: 11.155 × 5.496).
Không biến đổi truy vấn, không tính chỉ số truy hồi.

- S0: ``scipy.linalg.svd`` đặc (``gesdd``), toàn bộ phổ, đo 3 lần.
- S1: k ∈ {100, 300}, p = 20, ε ∈ {1e-4, 1e-6}, tối đa 300 vòng. Seed 0 đo 3 lần (thời gian trung vị);
  seed 1–4 chạy 1 lần mỗi seed để thấy độ phân tán của sai số và số vòng (đề cương 5.2: ít nhất 5 seed).
- Chỉ số: ``src.svd.do_chat_luong``.

Chạy: ``docker compose run --rm lab python results/svd/_do_s1.py "<ghi chú máy>"``; chỉ vẽ lại hình và
tính lại tốc độ hội tụ từ ``s1.json`` đã có: ``... _do_s1.py --chi-ve``.
Ghi ``results/svd/s1.json``, ``results/svd/s0_sigma.npy`` (phổ đầy đủ của S0) và ``results/svd/s1_hoi_tu.png``.
Tiến độ ghi ra ``results/svd/_do_s1.log``.
"""
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402
from src.svd import do_chat_luong, frobenius_binh_phuong, lap_khong_gian_con, s0_tham_chieu  # noqa: E402
from src.weighting import TfIdf  # noqa: E402

THU_MUC = "results/svd"
LOG = f"{THU_MUC}/_do_s1.log"
CAC_K = (100, 300)
CAC_TOL = (1e-4, 1e-6)
VONG_TOI_DA = 300
SO_LAN_DO = 3
SEED_PHU = (1, 2, 3, 4)


def ghi_log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


def dung_ma_tran():
    """Ma trận tf×idf của kho tập chính, chế độ tiêu đề kèm tóm tắt."""
    docs = dt.doc_ban_ghi(dt.DOCS)
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, {b["doi"]: b["so_tu"] for b in bg})
    hai = dt.tao_hai_tap(co)
    q = dt.doc_truy_van_csv("configs/truy_van_chinh_v2.csv")
    bai = {b.doi: b for b in hai["chinh"]["bai"]}
    kho = sorted(set(bai) - q["phat_trien"] - q["kiem_thu"])
    p = pp.TienXuLy("tieu_de_tom_tat").hoc([bai[d].tieu_de for d in kho], [tt[d] for d in kho])
    return TfIdf.tu_tien_xu_ly(p).A


def thong_tin_may():
    try:
        from threadpoolctl import threadpool_info
        blas = [{"thu_vien": x.get("internal_api"), "so_luong": x.get("num_threads"), "phien_ban": x.get("version")}
                for x in threadpool_info()]
    except Exception as e:  # pragma: no cover
        blas = repr(e)
    return {"python": platform.python_version(), "numpy": np.__version__, "cpu_container": os.cpu_count(),
            "bo_xu_ly": platform.processor() or platform.machine(), "blas": blas}


def gon(q):
    """Bỏ mảng từng σ khỏi dict chỉ số, thêm vài phân vị của nó."""
    r = {k: v for k, v in q.items() if k != "sai_so_sigma_tung"}
    t = q.get("sai_so_sigma_tung")
    if t is not None:
        r["sai_so_sigma_trung_vi"] = float(np.median(t))
        r["sai_so_sigma_tai_k"] = float(t[-1])
        r["chi_so_sigma_sai_nhat"] = int(np.argmax(t)) + 1
    return r


def bo_sung_toc_do_va_ve(ra):
    """Thêm tốc độ hội tụ thực nghiệm/lý thuyết vào ``ra`` và vẽ ``s1_hoi_tu.png`` từ lịch sử đã lưu.

    Sai số σ_k giảm như ρ^t với ρ = (σ_{l+1}/σ_k)^4: mỗi vòng nhân với AA^T, góc của vector giảm theo
    (σ_{l+1}/σ_k)^2, còn sai số giá trị kỳ dị bậc hai theo góc. ρ thực nghiệm lấy bằng trung bình nhân của
    tỉ số sai số giữa hai vòng liên tiếp trên nửa sau lịch sử (khi đã vào chế độ tuyến tính).
    """
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for ten, v in ra["S1"].items():
        s = v["seed_0"]
        sai = np.array(s["lich_su_sai_so_sigma"])
        h = len(sai) // 2
        v["toc_do_hoi_tu"] = {
            "ly_thuyet_rho": ra["S0"]["ti_so_hoi_tu"][f"k{v['k']}"] ** 2,
            "thuc_nghiem_rho": float(np.exp(np.mean(np.diff(np.log(sai[h:]))))),
            "ghi_chu": "rho = (sigma_{l+1}/sigma_k)^4; thuc nghiem tren nua sau lich su seed 0"}
        if v["tol"] != min(x["tol"] for x in ra["S1"].values()):
            continue                                   # đường ε lớn trùng phần đầu của đường ε nhỏ
        thay = np.array([np.nan if x is None else x for x in s["lich_su_thay_doi"]])
        x = np.arange(1, len(sai) + 1)
        nhan = f"k = {v['k']}"
        ax[0].semilogy(x, sai, label=nhan)
        ax[1].semilogy(x, thay, label=nhan)
    for v in ra["S1"].values():
        if v["tol"] == max(x["tol"] for x in ra["S1"].values()):
            t = v["seed_0"]["so_vong"]
            for a in ax:
                a.axvline(t, color="grey", ls=":", lw=1)
            ax[0].text(t + 1, 2e-5, f"k = {v['k']} dừng ở ε = {v['tol']:g} ({t} vòng)", rotation=90, fontsize=7,
                       va="bottom", color="grey")
    ax[0].set(xlabel="Vòng lặp t", ylabel=r"max$_{i\leq k}|\tilde\sigma_i^{(t)}-\sigma_i|/\sigma_i$",
              title="Sai số giá trị kỳ dị so với S0")
    ax[1].set(xlabel="Vòng lặp t", ylabel="Thay đổi tương đối lớn nhất giữa hai vòng", title="Đại lượng dùng để dừng")
    for a in ax:
        a.grid(True, which="both", alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle("S1 trên ma trận tf×idf tập chính (tiêu đề kèm tóm tắt), p = 20, seed 0", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{THU_MUC}/s1_hoi_tu.png", dpi=130)


def ve_lai():
    """``--chi-ve``: đọc ``s1.json``, tính lại tốc độ hội tụ, vẽ lại hình; không chạy lại phép đo."""
    with open(f"{THU_MUC}/s1.json", encoding="utf8") as f:
        ra = json.load(f)
    bo_sung_toc_do_va_ve(ra)
    with open(f"{THU_MUC}/s1.json", "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    for ten, v in ra["S1"].items():
        print(ten, v["toc_do_hoi_tu"])


def main():
    ghi_chu = sys.argv[1] if len(sys.argv) > 1 else ""
    os.makedirs(THU_MUC, exist_ok=True)
    open(LOG, "w").close()
    t0 = time.time()
    A = dung_ma_tran()
    fro2 = frobenius_binh_phuong(A)
    ghi_log("ma tran", A.shape, "nnz", A.nnz, "fro2", round(fro2, 6), f"{time.time() - t0:.1f}s")
    ra = {"ma_tran": {"tap": "chinh", "che_do": "tieu_de_tom_tat", "chi_kho": True, "kich_thuoc": list(A.shape),
                      "nnz": int(A.nnz), "mat_do": A.nnz / (A.shape[0] * A.shape[1]), "frobenius_binh_phuong": fro2},
          "may": {**thong_tin_may(), "ghi_chu": ghi_chu}}

    # ---- S0
    ts = []
    for i in range(SO_LAN_DO):
        t = time.perf_counter()
        U0, s0, Vt0 = s0_tham_chieu(A)
        ts.append(time.perf_counter() - t)
        ghi_log(f"S0 lan {i + 1}: {ts[-1]:.1f}s")
    np.save(f"{THU_MUC}/s0_sigma.npy", s0)
    q0 = {k: gon(do_chat_luong(A, U0[:, :k], s0[:k], Vt0[:k], s0, fro2)) for k in CAC_K}
    hang = int((s0 > s0[0] * max(A.shape) * np.finfo(float).eps).sum())
    ra["S0"] = {"thuat_toan": "scipy.linalg.svd, lapack_driver=gesdd, ma tran dac, toan bo pho",
                "thoi_gian_s": [round(x, 2) for x in ts], "thoi_gian_trung_vi_s": round(float(np.median(ts)), 2),
                "sigma": {f"sigma_{i}": float(s0[i - 1]) for i in (1, 2, 100, 101, 120, 300, 301, 320, 321)},
                "sigma_nho_nhat": float(s0[-1]), "hang_so": hang,
                "ti_so_hoi_tu": {f"k{k}": float((s0[k + 20] / s0[k - 1]) ** 2) for k in CAC_K},
                "chat_luong_tu_kiem": q0}
    del U0, Vt0

    # ---- S1
    ra["S1"] = {}
    for k in CAC_K:
        for tol in CAC_TOL:
            ten = f"k{k}_tol{tol:.0e}"
            ts, r = [], None
            for i in range(SO_LAN_DO):
                t = time.perf_counter()
                r = lap_khong_gian_con(A, k, tol=tol, so_vong_toi_da=VONG_TOI_DA, seed=0)
                ts.append(time.perf_counter() - t)
                ghi_log(f"S1 {ten} seed 0 lan {i + 1}: {ts[-1]:.2f}s, {r.so_vong} vong")
            q = gon(do_chat_luong(A, r.U, r.s, r.Vt, s0, fro2))
            sai_ls = np.max(np.abs(r.lich_su_sigma - s0[:k]) / s0[:k], axis=1)
            phu = []
            for sd in SEED_PHU:
                t = time.perf_counter()
                rs = lap_khong_gian_con(A, k, tol=tol, so_vong_toi_da=VONG_TOI_DA, seed=sd)
                tt = time.perf_counter() - t
                qs = do_chat_luong(A, rs.U, rs.s, rs.Vt, s0, fro2)
                phu.append({"seed": sd, "so_vong": rs.so_vong, "hoi_tu": rs.hoi_tu, "thoi_gian_s": round(tt, 2),
                            **{x: qs[x] for x in ("sai_so_sigma", "phan_du", "mat_truc_giao", "do_vuot_toi_uu")}})
                ghi_log(f"S1 {ten} seed {sd}: {tt:.2f}s, {rs.so_vong} vong, sai so sigma {qs['sai_so_sigma']:.2e}")
            tat_ca = [{"seed": 0, "so_vong": r.so_vong, **{x: q[x] for x in ("sai_so_sigma", "phan_du", "mat_truc_giao",
                                                                             "do_vuot_toi_uu")}}] + phu
            ra["S1"][ten] = {
                "k": k, "p": 20, "l": r.l, "tol": tol, "so_vong_toi_da": VONG_TOI_DA,
                "seed_0": {"so_vong": r.so_vong, "hoi_tu": r.hoi_tu, "so_lan_nhan_khoi": r.so_lan_nhan,
                           "thoi_gian_s": [round(x, 2) for x in ts], "thoi_gian_trung_vi_s": round(float(np.median(ts)), 2),
                           **q,
                           "lich_su_sai_so_sigma": [float(x) for x in sai_ls],
                           "lich_su_thay_doi": [None if np.isnan(x) else float(x) for x in r.lich_su_thay_doi]},
                "seed_1_4": phu,
                "khoang_5_seed": {x: [min(d[x] for d in tat_ca), max(d[x] for d in tat_ca)]
                                  for x in ("so_vong", "sai_so_sigma", "phan_du", "mat_truc_giao", "do_vuot_toi_uu")}}

    bo_sung_toc_do_va_ve(ra)

    ra["thoi_gian_tong_s"] = round(time.time() - t0, 1)
    with open(f"{THU_MUC}/s1.json", "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    ghi_log("xong", ra["thoi_gian_tong_s"], "s")


if __name__ == "__main__":
    ve_lai() if sys.argv[1:] == ["--chi-ve"] else main()
