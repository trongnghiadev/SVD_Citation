"""Đo S2 (Golub–Kahan–Lanczos) trên ma trận tf×idf chính thức và đối chiếu số 🔢 σ "ma" (checklist ngày 7).

Ba ma trận, không biến đổi truy vấn nào, không tính chỉ số truy hồi:

1. **Chính thức – tập chính** kèm tóm tắt, chỉ kho (11.155 × 5.496, như ngày 5–6), có S0
   (``results/svd/s0_sigma.npy`` của ngày 6, không chạy lại):
   - σ "ma": 400 bước **không** tái trực giao, seed 0–4; so với 400 bước có tái trực giao; đếm theo số bước
     (25, 50, ..., 400) và mất trực giao của cơ sở Lanczos.
   - S2 có tái trực giao, k ∈ {100, 300}, tol 1e-8 (mặc định): seed 0 đo 3 lần (trung vị), seed 1–4 một lần.
2. **Thăm dò – tiêu đề của toàn bộ 103 GB đã gộp** (157.173 × 39.339), nơi sinh ra 🔢 90/100: dựng lại bằng
   chính mã thăm dò ``/data/tham_do/ma/19_ma_tran_103gb.py`` (phần trước SVD) từ Parquet ``/data/day_du``,
   để đối chiếu, không phải kết quả chính thức. Không có S0 (ma trận đặc 49 GB); tham chiếu là S2 có tái
   trực giao với tol 1e-10, kiểm chứng bằng phần dư.
3. **Chính thức – tập mở rộng** kèm tóm tắt, chỉ kho (20.553 × 11.677): S2 có tái trực giao k ∈ {100, 300}
   không có S0; tự nhất quán giữa seed và giữa tol 1e-8/1e-10; bộ nhớ đỉnh (tracemalloc) – để đánh giá S2
   làm tham chiếu cho tập này.

Chạy: ``docker compose run --rm lab python results/svd/_do_s2.py "<ghi chú máy>" [phan ...]`` với ``phan`` trong
``chinh``, ``chi_tiet`` (cần ``chinh`` đã có trong JSON), ``bo_sung`` (cần ``chinh``, ``mo_rong``), ``tham_do``, ``mo_rong`` (mặc định cả bốn); ``--chi-ve`` chỉ vẽ lại hình từ ``s2.json``.
Ghi ``results/svd/s2.json``, ``results/svd/s2_sigma_ma.png``; tiến độ ở ``results/svd/_do_s2.log``.
"""
import json
import os
import sys
import time
import tracemalloc

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
from _do_s1 import gon, thong_tin_may  # noqa: E402
from src import data as dt  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402
from src.hinh import dau_phay  # noqa: E402
from src.svd import do_chat_luong, frobenius_binh_phuong, golub_kahan_lanczos, phan_tich_sigma_ma  # noqa: E402
from src.weighting import TfIdf  # noqa: E402

THU_MUC = "results/svd"
LOG = f"{THU_MUC}/_do_s2.log"
JSON = f"{THU_MUC}/s2.json"
SO_LAN_DO = 3
SEED_PHU = (1, 2, 3, 4)
BUOC_MA = 400                       # 🔢 90/100 ở 400 bước
K_MA = 100
MOC = tuple(range(25, BUOC_MA + 1, 25))
TRAN = {100: 1000, 300: 2000}       # trần số bước (cấp phát trước U, V)
CHI_SO = ("sai_so_sigma", "phan_du", "mat_truc_giao", "do_vuot_toi_uu")


def ghi_log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


def ma_tran_chinh_thuc(tap):
    """tf×idf của kho tập ``tap`` (chinh | mo_rong), chế độ tiêu đề kèm tóm tắt (như ngày 5–6)."""
    docs = dt.doc_ban_ghi(dt.DOCS)
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, {b["doi"]: b["so_tu"] for b in bg})
    hai = dt.tao_hai_tap(co)
    q = dt.doc_truy_van_csv(f"configs/truy_van_{tap}_v2.csv")
    bai = {b.doi: b for b in hai[tap]["bai"]}
    kho = sorted(set(bai) - q["phat_trien"] - q["kiem_thu"])
    p = pp.TienXuLy("tieu_de_tom_tat").hoc([bai[d].tieu_de for d in kho], [tt[d] for d in kho])
    return TfIdf.tu_tien_xu_ly(p).A


def ma_tran_tham_do():
    """W = C^{1/2}A của bản thăm dò (tài liệu × từ), dựng bằng phần đầu của 19_ma_tran_103gb.py."""
    ma = open("/data/tham_do/ma/19_ma_tran_103gb.py", encoding="utf8").read()
    argv = sys.argv
    sys.argv = [argv[0], "/data/day_du"]
    ns = {"__name__": "tham_do"}
    try:
        exec(ma[:ma.index("t = time.perf_counter(); s100")], ns)
    finally:
        sys.argv = argv
    return ns["W"]


def mat_truc_giao_theo_buoc(Q, moc):
    """max|Q_jᵀQ_j − I| với Q_j là j cột đầu, tại các mốc j."""
    G = np.abs(Q.T @ Q - np.eye(Q.shape[1]))
    return [float(G[:j, :j].max()) for j in moc]


def theo_doi_ma(A, s_ref, seed=0):
    """400 bước không/có tái trực giao; σ "ma" và mất trực giao theo số bước."""
    ra = {}
    for tai in (False, True):
        t = time.perf_counter()
        r = golub_kahan_lanczos(A, K_MA, so_buoc_toi_da=BUOC_MA, tol=0, tai_truc_giao=tai, seed=seed, giu_co_so=True)
        tg = time.perf_counter() - t
        theo_buoc = []
        for j in MOC:
            th = np.linalg.svd(np.diag(r.alpha[:j]) + np.diag(r.beta[:j - 1], 1), compute_uv=False)
            theo_buoc.append({"j": j, **phan_tich_sigma_ma(th, K_MA, s_ref)})
        ra["co_tai_truc_giao" if tai else "khong_tai_truc_giao"] = {
            "so_buoc": r.so_buoc, "thoi_gian_s": round(tg, 2), "ket_qua_400": phan_tich_sigma_ma(r.theta, K_MA, s_ref),
            "theta_10_dau": [float(x) for x in r.theta[:10]],
            "theo_buoc": theo_buoc,
            "mat_truc_giao_U_theo_buoc": mat_truc_giao_theo_buoc(r.co_so_U, MOC),
            "mat_truc_giao_V_theo_buoc": mat_truc_giao_theo_buoc(r.co_so_V[:, :BUOC_MA], MOC)}
        ghi_log(f"  {'co' if tai else 'khong'} tai truc giao seed {seed}: {tg:.1f}s",
                ra["co_tai_truc_giao" if tai else "khong_tai_truc_giao"]["ket_qua_400"])
        del r
    return ra


def do_s2(A, k, s_ref, fro2, tol=1e-8, lan=SO_LAN_DO, seed_phu=SEED_PHU):
    ts, r = [], None
    for i in range(lan):
        t = time.perf_counter()
        r = golub_kahan_lanczos(A, k, so_buoc_toi_da=TRAN[k], tol=tol, seed=0)
        ts.append(time.perf_counter() - t)
        ghi_log(f"  S2 k{k} tol{tol:g} seed 0 lan {i + 1}: {ts[-1]:.2f}s, {r.so_buoc} buoc, {r.ly_do_dung}")
    q = gon(do_chat_luong(A, r.U, r.s, r.Vt, s_ref, fro2))
    phu = []
    for sd in seed_phu:
        t = time.perf_counter()
        rs = golub_kahan_lanczos(A, k, so_buoc_toi_da=TRAN[k], tol=tol, seed=sd)
        tt = time.perf_counter() - t
        qs = do_chat_luong(A, rs.U, rs.s, rs.Vt, s_ref, fro2)
        phu.append({"seed": sd, "so_buoc": rs.so_buoc, "ly_do_dung": rs.ly_do_dung, "hoi_tu": rs.hoi_tu,
                    "thoi_gian_s": round(tt, 2),
                    **{x: qs[x] for x in CHI_SO if x in qs},
                    "lech_sigma_so_seed_0": float(np.max(np.abs(rs.s - r.s) / r.s))})
        ghi_log(f"  S2 k{k} seed {sd}: {tt:.2f}s, {rs.so_buoc} buoc, phan du {qs['phan_du']:.1e}")
    tat_ca = [{"so_buoc": r.so_buoc, **{x: q[x] for x in CHI_SO if x in q}}] + phu
    return {"k": k, "tol": tol, "so_buoc_toi_da": TRAN[k],
            "seed_0": {"so_buoc": r.so_buoc, "ly_do_dung": r.ly_do_dung, "hoi_tu": r.hoi_tu,
                       "so_lan_nhan_vector": r.so_lan_nhan,
                       "thoi_gian_s": [round(x, 2) for x in ts], "thoi_gian_trung_vi_s": round(float(np.median(ts)), 2),
                       "phan_du_uoc_luong_max_tuong_doi": float(r.phan_du_uoc_luong.max() / r.s[0]),
                       **q, "lich_su_buoc": r.lich_su_buoc.tolist(), "lich_su_phan_du": r.lich_su_phan_du.tolist(),
                       "lich_su_chi_so_max": r.lich_su_chi_so_max.tolist()},
            "seed_1_4": phu,
            "khoang_5_seed": {x: [min(d[x] for d in tat_ca), max(d[x] for d in tat_ca)]
                              for x in ("so_buoc",) + CHI_SO if all(x in d for d in tat_ca)}}, r


def phan_chinh(ra):
    ghi_log("== tap chinh")
    A = ma_tran_chinh_thuc("chinh")
    s0 = np.load(f"{THU_MUC}/s0_sigma.npy")
    fro2 = frobenius_binh_phuong(A)
    assert A.shape == (11155, 5496) and s0.size == 5496, "ma tran khac ngay 6"
    ghi_log("ma tran", A.shape, "nnz", A.nnz)
    out = {"ma_tran": {"tap": "chinh", "che_do": "tieu_de_tom_tat", "chi_kho": True, "kich_thuoc": list(A.shape),
                       "nnz": int(A.nnz)},
           "tham_chieu": "S0 ngay 6 (results/svd/s0_sigma.npy)",
           "sigma_ma": {"seed_0": theo_doi_ma(A, s0, 0)}}
    out["sigma_ma"]["seed_1_4_khong_tai_truc_giao"] = []
    for sd in SEED_PHU:
        r = golub_kahan_lanczos(A, K_MA, so_buoc_toi_da=BUOC_MA, tol=0, tai_truc_giao=False, seed=sd)
        out["sigma_ma"]["seed_1_4_khong_tai_truc_giao"].append({"seed": sd, **phan_tich_sigma_ma(r.theta, K_MA, s0)})
        ghi_log(f"  khong tai truc giao seed {sd}:", out["sigma_ma"]["seed_1_4_khong_tai_truc_giao"][-1])
    # thời gian 400 bước không / có tái trực giao (3 lần)
    tg = {}
    for tai in (False, True):
        ts = []
        for _ in range(SO_LAN_DO):
            t = time.perf_counter()
            golub_kahan_lanczos(A, K_MA, so_buoc_toi_da=BUOC_MA, tol=0, tai_truc_giao=tai)
            ts.append(time.perf_counter() - t)
        tg["co" if tai else "khong"] = {"thoi_gian_s": [round(x, 2) for x in ts], "trung_vi_s": round(float(np.median(ts)), 2)}
    out["sigma_ma"]["thoi_gian_400_buoc"] = tg
    ghi_log("  thoi gian 400 buoc", tg)
    out["S2"] = {}
    for k in (100, 300):
        out["S2"][f"k{k}"], _ = do_s2(A, k, s0, fro2)
    ra["chinh"] = out


def phan_chi_tiet(ra):
    """Tập chính, seed 0, không tái trực giao: mất trực giao và số σ "ma" ở **từng** bước j = 1..400.

    Hai đường này cho thấy thứ tự nhân quả của Paige: cơ sở mất trực giao trước (khi θ₁ hội tụ), bản sao
    của θ₁ xuất hiện sau đó. Ma trận tập chính dựng tất định nên chạy lại cho đúng các số ở ``sigma_ma``."""
    ghi_log("== chi tiet tung buoc (tap chinh)")
    A = ma_tran_chinh_thuc("chinh")
    s0 = np.load(f"{THU_MUC}/s0_sigma.npy")
    r = golub_kahan_lanczos(A, K_MA, so_buoc_toi_da=BUOC_MA, tol=0, tai_truc_giao=False, giu_co_so=True)
    J = list(range(1, BUOC_MA + 1))
    GU = np.abs(r.co_so_U.T @ r.co_so_U - np.eye(BUOC_MA))
    mat = np.maximum.accumulate(np.triu(GU).max(axis=0))  # cột j: max_{i≤j}; tích luỹ ra max|U_jᵀU_j − I|
    ma, sai = [], []
    for j in J:
        th = np.linalg.svd(np.diag(r.alpha[:j]) + np.diag(r.beta[:j - 1], 1), compute_uv=False)
        p = phan_tich_sigma_ma(th, K_MA, s0)
        ma.append(p["cap_trung_ke_nhau"])
        sai.append(abs(th[0] - s0[0]) / s0[0])
    nguong = np.sqrt(np.finfo(float).eps)
    ra["chinh"]["sigma_ma"]["tung_buoc"] = {
        "j": J, "mat_truc_giao_U": [float(x) for x in mat], "cap_trung_ke_nhau": ma,
        "sai_so_theta1": [float(x) for x in sai],
        "buoc_theta1_hoi_tu_1e-8": int(np.argmax(np.array(sai) < 1e-8)) + 1,
        "buoc_mat_truc_giao_vuot_sqrt_eps": int(np.argmax(mat > nguong)) + 1,
        "buoc_mat_truc_giao_vuot_0.1": int(np.argmax(mat > 0.1)) + 1,
        "buoc_ban_sao_dau_tien": int(np.argmax(np.array(ma) > 0)) + 1,
        "giong_seed_0_o_400": ma[-1] == ra["chinh"]["sigma_ma"]["seed_0"]["khong_tai_truc_giao"]["ket_qua_400"]["cap_trung_ke_nhau"]}
    ghi_log("  ", {x: v for x, v in ra["chinh"]["sigma_ma"]["tung_buoc"].items() if not isinstance(v, list)})


def phan_bo_sung(ra):
    """Chạy lại một lần (không đo thời gian) mọi cấu hình S2 đã đo ở ``chinh`` và ``mo_rong`` để ghi
    ``ly_do_dung``, ``hoi_tu`` và chỉ số i đạt phần dư lớn nhất ở mỗi lần kiểm tra (``lich_su_chi_so_max``) –
    các trường mà lần đo đầu chưa lưu. Ma trận chính thức dựng tất định nên số bước phải trùng số đã lưu
    (``khop_so_buoc_da_luu``); số đo thời gian và chất lượng giữ nguyên."""
    ghi_log("== bo sung ly do dung / hoi tu / chi so max")
    for tap in ("chinh", "mo_rong"):
        if tap not in ra:
            continue
        A = ma_tran_chinh_thuc(tap)
        for ten, o in ra[tap]["S2"].items():
            k = o["k"]
            cau_hinh = [(0, 1e-8, o["seed_0"])] + [(d["seed"], 1e-8, d) for d in o["seed_1_4"]]
            if "tol_1e-10" in o:
                cau_hinh.append((0, 1e-10, o["tol_1e-10"]))
            for sd, tol, dich in cau_hinh:
                r = golub_kahan_lanczos(A, k, so_buoc_toi_da=TRAN[k], tol=tol, seed=sd)
                dich.update(ly_do_dung=r.ly_do_dung, hoi_tu=r.hoi_tu, khop_so_buoc_da_luu=r.so_buoc == dich["so_buoc"])
                if sd == 0 and tol == 1e-8:
                    dich.update(lich_su_chi_so_max=r.lich_su_chi_so_max.tolist(),
                                khop_lich_su_da_luu=bool(np.allclose(r.lich_su_phan_du, dich["lich_su_phan_du"],
                                                                     rtol=1e-6)))
                    if "bo_nho" in o:
                        o["bo_nho"].update(so_buoc=r.so_buoc, hoi_tu=r.hoi_tu)
                ghi_log(f"  {tap} {ten} seed {sd} tol {tol:g}: {r.so_buoc} buoc, {r.ly_do_dung}, khop {r.so_buoc == dich['so_buoc']}")


def phan_tham_do(ra):
    ghi_log("== ma tran tham do 103 GB")
    t = time.perf_counter()
    W = ma_tran_tham_do()
    ghi_log("ma tran", W.shape, "nnz", W.nnz, f"{time.perf_counter() - t:.1f}s")
    t = time.perf_counter()
    ref = golub_kahan_lanczos(W, K_MA, so_buoc_toi_da=1000, tol=1e-10)
    t_ref = time.perf_counter() - t
    q = do_chat_luong(W, ref.U, ref.s, ref.Vt)
    ghi_log(f"  tham chieu S2 tol 1e-10: {t_ref:.1f}s, {ref.so_buoc} buoc, phan du {q['phan_du']:.1e}")
    out = {"ma_tran": {"nguon": "/data/tham_do/ma/19_ma_tran_103gb.py tren /data/day_du (W = C^1/2 A, tai lieu x tu)",
                       "kich_thuoc": list(W.shape), "nnz": int(W.nnz)},
           "tham_chieu": {"thuat_toan": "S2 co tai truc giao, tol 1e-10", "so_buoc": ref.so_buoc,
                          "ly_do_dung": ref.ly_do_dung, "thoi_gian_s": round(t_ref, 2),
                          "phan_du": q["phan_du"], "mat_truc_giao": q["mat_truc_giao"],
                          "sigma_1": float(ref.s[0]), "sigma_100": float(ref.s[-1]),
                          "sigma100_tren_sigma1": float(ref.s[-1] / ref.s[0])},
           "sigma_ma": {"seed_0": theo_doi_ma(W, ref.s, 0)}}
    ra["tham_do_103gb"] = out


def phan_mo_rong(ra):
    ghi_log("== tap mo rong")
    A = ma_tran_chinh_thuc("mo_rong")
    fro2 = frobenius_binh_phuong(A)
    ghi_log("ma tran", A.shape, "nnz", A.nnz)
    out = {"ma_tran": {"tap": "mo_rong", "che_do": "tieu_de_tom_tat", "chi_kho": True, "kich_thuoc": list(A.shape),
                       "nnz": int(A.nnz), "frobenius_binh_phuong": fro2},
           "tham_chieu": "khong co S0 (ma tran dac 1,9 GB, gesdd vuot 6 GB); chi so khong can S0", "S2": {}}
    for k in (100, 300):
        o, r = do_s2(A, k, None, fro2, seed_phu=(1,))
        # tự nhất quán: chạy chặt hơn (tol 1e-10)
        t = time.perf_counter()
        r10 = golub_kahan_lanczos(A, k, so_buoc_toi_da=TRAN[k], tol=1e-10)
        o["tol_1e-10"] = {"so_buoc": r10.so_buoc, "ly_do_dung": r10.ly_do_dung, "hoi_tu": r10.hoi_tu,
                          "thoi_gian_s": round(time.perf_counter() - t, 2),
                          "lech_sigma_so_tol_1e-8": float(np.max(np.abs(r.s - r10.s) / r10.s)),
                          **{x: v for x, v in do_chat_luong(A, r10.U, r10.s, r10.Vt, None, fro2).items()
                             if x in ("phan_du", "mat_truc_giao")}}
        # bộ nhớ đỉnh do numpy cấp phát trong một lần gọi (tracemalloc), và cỡ lý thuyết của U, V
        tracemalloc.start()
        rm = golub_kahan_lanczos(A, k, so_buoc_toi_da=TRAN[k], tol=1e-8)
        _, dinh = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        o["bo_nho"] = {"so_buoc": rm.so_buoc, "hoi_tu": rm.hoi_tu, "dinh_tracemalloc_MB": round(dinh / 2**20, 1),
                       "U_V_cap_phat_truoc_MB": round(8 * (A.shape[0] * TRAN[k] + A.shape[1] * (TRAN[k] + 1)) / 2**20, 1),
                       "U_V_thuc_dung_MB": round(8 * (A.shape[0] + A.shape[1]) * r.so_buoc / 2**20, 1)}
        o["sigma"] = {"sigma_1": float(r.s[0]), f"sigma_{k}": float(r.s[-1]),
                      "nang_luong_giu_lai": float(np.dot(r.s, r.s) / fro2)}
        ghi_log(f"  k{k}: tol1e-10 {o['tol_1e-10']}, bo nho {o['bo_nho']}")
        out["S2"][f"k{k}"] = o
    ra["mo_rong"] = out


def ve(ra):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for ten, nhan, mau in (("chinh", "tập chính (chính thức)", "C0"), ("tham_do_103gb", "103 GB gộp (thăm dò)", "C1")):
        if ten not in ra:
            continue
        sm = ra[ten]["sigma_ma"]["seed_0"]
        for kieu, ls in (("khong_tai_truc_giao", "-"), ("co_tai_truc_giao", ":")):
            tb = sm[kieu]["theo_buoc"]
            ax[0].plot([x["j"] for x in tb], [x["cap_trung_ke_nhau"] for x in tb], ls, color=mau, marker="o", ms=3,
                       label=f"{nhan}, {'không' if kieu.startswith('khong') else 'có'} tái trực giao")
    ax[0].axhline(90, color="grey", lw=0.8, ls="--")
    ax[0].text(30, 91.5, "thăm dò: 90/100 ở 400 bước", fontsize=7, color="grey")
    ax[0].set(xlabel="Số bước j", ylabel="Số cặp kề nhau trùng (lệch < 10⁻⁸·θ₁)\ntrong 100 giá trị θ đầu",
              title='Giá trị kỳ dị "ma" trong phổ của Bⱼ')
    tb = ra.get("chinh", {}).get("sigma_ma", {}).get("tung_buoc")
    if tb:
        j = np.array(tb["j"])
        ax[1].semilogy(j, np.maximum(tb["mat_truc_giao_U"], 1e-17), color="C0", label=r"max$|U_j^TU_j-I|$ (không TTG)")
        ax[1].semilogy(j, np.maximum(tb["sai_so_theta1"], 1e-17), color="C2", label=r"$|\theta_1-\sigma_1|/\sigma_1$")
        b = tb["buoc_ban_sao_dau_tien"]
        ax[1].axvline(b, color="grey", ls=":", lw=1)
        ax[1].text(b + 2, 1e-12, f"bản sao đầu tiên của θ₁: bước {b}", rotation=90, fontsize=7, color="grey")
        co = ra["chinh"]["sigma_ma"]["seed_0"]["co_tai_truc_giao"]["mat_truc_giao_U_theo_buoc"]
        ax[1].semilogy([x["j"] for x in ra["chinh"]["sigma_ma"]["seed_0"]["co_tai_truc_giao"]["theo_buoc"]],
                       np.maximum(co, 1e-17), ":", color="C0", label=r"max$|U_j^TU_j-I|$ (có TTG)")
        ax[1].set_xlim(0, 120)
    ax[1].set(xlabel="Số bước j", title="Tập chính, không tái trực giao: 120 bước đầu")
    for a in ax:
        a.grid(True, which="both", alpha=0.3)
    ax[0].legend(fontsize=7, loc="lower right", bbox_to_anchor=(1, 0.06))
    ax[1].legend(fontsize=7)
    dau_phay(fig)
    fig.tight_layout()
    fig.savefig(f"{THU_MUC}/s2_sigma_ma.png", dpi=130)


def main():
    if sys.argv[1:] == ["--chi-ve"]:
        with open(JSON, encoding="utf8") as f:
            ve(json.load(f))
        return
    ghi_chu = sys.argv[1] if len(sys.argv) > 1 else ""
    phan = sys.argv[2:] or ["chinh", "chi_tiet", "tham_do", "mo_rong"]
    if sys.argv[2:]:
        with open(LOG, "a", encoding="utf8") as f:   # chạy bổ sung một phần: giữ log cũ
            f.write(f"# --- chay bo sung: {' '.join(phan)}\n")
    else:
        open(LOG, "w").close()
    ra = {}
    if os.path.exists(JSON):
        with open(JSON, encoding="utf8") as f:
            ra = json.load(f)
    if not sys.argv[2:] or "may" not in ra:          # thông tin máy của lần đo thời gian, không ghi đè khi bổ sung
        ra["may"] = {**thong_tin_may(), "ghi_chu": ghi_chu}
    t0 = time.time()
    for p in phan:
        {"chinh": phan_chinh, "chi_tiet": phan_chi_tiet, "bo_sung": phan_bo_sung, "tham_do": phan_tham_do, "mo_rong": phan_mo_rong}[p](ra)
        with open(JSON, "w", encoding="utf8", newline="\n") as g:
            json.dump(ra, g, ensure_ascii=False, indent=1)
            g.write("\n")
    ve(ra)
    ghi_log("xong", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
