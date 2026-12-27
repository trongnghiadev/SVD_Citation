"""N1 – so sánh thuật toán SVD S0–S6 tại k = 100 và 300 (checklist ngày 9; đề cương 4.4, bảng 5.1 dòng N1).

Không biến đổi truy vấn nào, không tính chỉ số truy hồi. Ma trận tf×idf **chỉ kho**, chế độ tiêu đề kèm tóm tắt,
dựng như ngày 5–8 (``results/svd/_do_s2.py::ma_tran_chinh_thuc``):

- ``chinh`` (bảng chính): tập chính, 11.155 × 5.496. Tham chiếu S0 = ``results/svd/s0_sigma.npy`` (ngày 6); S0
  cũng được đo lại 5 lần ở đây (thời gian, và lệch so với phổ đã lưu).
- ``mo_rong`` (bảng phụ): tập mở rộng, 20.553 × 11.677. **Không có S0** (ma trận đặc 1,9 GB, ``gesdd`` vượt
  giới hạn 6 GB của container). Tham chiếu là **S2 có tái trực giao**, k = 300, tol 1e-10, hai seed (0, 1):
  lưu phần dư của từng seed và độ lệch σ giữa hai seed. Mọi "sai số σ" của bảng phụ là so với tham chiếu này.

Cấu hình (mỗi k): S0 (chỉ ``chinh``; toàn bộ phổ, đo một lần cho cả hai k); S1 với ε = 1e-4 và 1e-6 (p = 20,
tối đa 300 vòng); S2 có tái trực giao (tol 1e-8, trần 1.000/2.000 bước như ngày 7); S3 Gauss q = 0, 1, 2, 4, 5
(p = 20); S4 ``svds`` ARPACK (tol = 0, tức độ chính xác máy); S5 dạng đặc (``eigh`` trên AᵀA) và dạng toán tử
(``eigsh`` trên x ↦ Aᵀ(Ax)); S6 Block Krylov (k = 100: b = 20, q = 18; k = 300: b = 60, q = 18).

Đo: (từ sau lần đo đầu) một lần khởi động không tính giờ, rồi mỗi cấu hình 5 lần, lần i dùng seed i (0–4); thuật toán tất định (S0, S5 đặc) lặp 5 lần cùng đầu vào.
Thời gian (chỉ lời gọi thuật toán, không gồm chấm chất lượng) báo trung vị, min, max. Chỉ số chất lượng báo
trung bình, min, max qua 5 seed. Số cột nhân với A và Aᵀ đếm bằng ``src.svd.dem_phep_nhan`` (Aᵀ CSR dựng một
lần ngoài phần đo giờ, trừ S5 đặc, tự dựng bên trong). Bộ nhớ đỉnh: một lần chạy thêm (seed 0, không tính
giờ) dưới ``tracemalloc`` – chỉ tính các mảng numpy cấp phát trong lời gọi, không gồm ma trận A đã có sẵn.

Luồng BLAS: chạy với ``OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=4``; script dừng nếu
``threadpoolctl`` thấy một thư viện BLAS nào không đúng 4 luồng (image có hai bản OpenBLAS: của numpy và của
scipy).

Chạy (trong ``SVD_Citation/``)::

    docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \\
        lab python results/n1/_do_n1.py chinh "<ghi chú máy>"
    ... _do_n1.py mo_rong "<ghi chú máy>"
    ... _do_n1.py --chi-ve
    ... _do_n1.py chinh "<ghi chú>" --khong-khoi-dong     # giao thức của n1.json hiện tại (không khởi động)

Ghi ``results/n1/n1.json`` (cấu hình đã có được bỏ qua: chạy lại được sau khi ngắt), ``results/n1/_do_n1.log`` và
``results/n1/n1_danh_doi_<tap>.png``.
"""
import hashlib
import json
import os
import platform
import sys
import time
import tracemalloc

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
from _do_s1 import thong_tin_may  # noqa: E402
from _do_s2 import ma_tran_chinh_thuc  # noqa: E402
from src.svd import (block_krylov, dem_phep_nhan, do_chat_luong, frobenius_binh_phuong,  # noqa: E402
                     golub_kahan_lanczos, lap_khong_gian_con, s0_tham_chieu, s4_arpack, s5_tri_rieng_gram,
                     svd_ngau_nhien)

THU_MUC = "results/n1"
LOG = f"{THU_MUC}/_do_n1.log"
JSON = f"{THU_MUC}/n1.json"
SEEDS = (0, 1, 2, 3, 4)
CAC_K = (100, 300)
P = 20
TRAN_S2 = {100: 1000, 300: 2000}
S6_CAU_HINH = {100: (20, 18), 300: (60, 18)}
SO_LUONG = 4
# Mỗi cấu hình chạy một lần khởi động (seed 0, không tính giờ) trước 5 lần đo; tắt bằng --khong-khoi-dong.
# Tuỳ chọn này thêm SAU lần đo ngày 18/12/2026: n1.json hiện tại đo KHÔNG có khởi động (cờ giao_thuc.*.khoi_dong).
KHOI_DONG = [True]
CHI_SO = ("sai_so_sigma", "sai_so_sigma_trung_binh", "phan_du", "mat_truc_giao", "do_vuot_toi_uu")
KICH_THUOC = {"chinh": (11155, 5496), "mo_rong": (20553, 11677)}
# 🔢 bảng 5.6c của đề cương (thăm dò: k = 300, ma trận khác – truy vấn còn trong ma trận)
SO_THAM_DO_56C = {
    "S1 eps=1e-4 (36 vong)": {"thoi_gian_s": 29.0, "sai_so_sigma": 1.4e-3, "mat_truc_giao": 3.1e-15,
                              "do_vuot_toi_uu": 1.1e-5},
    "S2 GKL tai truc giao 900 buoc": {"thoi_gian_s": 15.0, "sai_so_sigma": 1.6e-15, "mat_truc_giao": 2.8e-15},
    "S3 q=0": {"thoi_gian_s": 0.8, "sai_so_sigma": 0.39, "do_vuot_toi_uu": 0.11},
    "S3 q=2": {"thoi_gian_s": 1.7, "sai_so_sigma": 0.11, "do_vuot_toi_uu": 0.014},
    "S3 q=5": {"thoi_gian_s": 4.1, "sai_so_sigma": 0.044, "do_vuot_toi_uu": 0.0027},
    "S4 ARPACK": {"thoi_gian_s": 7.4, "sai_so_sigma": 5.2e-15, "mat_truc_giao": 4.0e-15},
    "S5 tri rieng AAt": {"thoi_gian_s": 24.0, "sai_so_sigma": 1.8e-15, "mat_truc_giao": 1.6e-15},
    "S0 toan bo pho": {"thoi_gian_s": 211.0},
}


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


# --------------------------------------------------------------------------- máy và luồng

def kiem_tra_luong():
    """Thông tin luồng thật của mọi thư viện BLAS/OpenMP đã nạp; dừng nếu một BLAS không đúng SO_LUONG."""
    from threadpoolctl import threadpool_info
    info = [{"thu_vien": x.get("internal_api"), "so_luong": x.get("num_threads"), "phien_ban": x.get("version"),
             "tep": os.path.basename(x.get("filepath", ""))} for x in threadpool_info()]
    sai = [x for x in info if x["thu_vien"] in ("openblas", "mkl", "blis") and x["so_luong"] != SO_LUONG]
    if sai:
        raise SystemExit(f"so luong BLAS khong dung {SO_LUONG}: {sai}")
    return info


def thong_tin_day_du(ghi_chu):
    may = thong_tin_may()
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:  # pragma: no cover
        cpu = platform.processor()
    try:
        mem = next(l.split(":", 1)[1].strip() for l in open("/proc/meminfo") if l.startswith("MemTotal"))
    except Exception:  # pragma: no cover
        mem = None
    import scipy
    import threadpoolctl
    may.update(cpu_model=cpu, bo_nho_vm=mem, scipy=scipy.__version__, threadpoolctl=threadpoolctl.__version__,
               bien_moi_truong={x: os.environ.get(x) for x in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                                "MKL_NUM_THREADS")},
               luong_thuc_te=kiem_tra_luong(), ghi_chu=ghi_chu)
    may.pop("blas", None)
    return may


# --------------------------------------------------------------------------- một lần chạy

def cau_hinh(k, tap):
    """(tên, hàm(A, op, seed) -> kết quả, có dùng seed). Hàm nhận cả ma trận A và toán tử đếm op."""
    ds = []
    for eps in (1e-4, 1e-6):
        ds.append((f"S1_eps{eps:g}", lambda A, op, sd, eps=eps: lap_khong_gian_con(
            op, k, p=P, so_vong_toi_da=300, tol=eps, seed=sd)))
    ds.append(("S2_tai_truc_giao", lambda A, op, sd: golub_kahan_lanczos(op, k, so_buoc_toi_da=TRAN_S2[k],
                                                                         tol=1e-8, seed=sd)))
    for q in (0, 1, 2, 4, 5):
        ds.append((f"S3_q{q}", lambda A, op, sd, q=q: svd_ngau_nhien(op, k, p=P, q=q, seed=sd)))
    ds.append(("S4_arpack", lambda A, op, sd: s4_arpack(op, k, tol=0.0, seed=sd)))
    ds.append(("S5_dac", lambda A, op, sd: s5_tri_rieng_gram(A, k, cach="dac")))
    ds.append(("S5_toan_tu", lambda A, op, sd: s5_tri_rieng_gram(op, k, cach="toan_tu", seed=sd)))
    b, q = S6_CAU_HINH[k]
    ds.append((f"S6_b{b}_q{q}", lambda A, op, sd, b=b, q=q: block_krylov(op, k, b=b, q=q, seed=sd)))
    return ds


def mo_ta_ket_qua(r):
    """so_vong/so_buoc, ly_do_dung, hoi_tu theo loại kết quả."""
    ten = type(r).__name__
    if ten == "KetQuaSVD":        # S1
        return {"so_vong": r.so_vong, "l": r.l, "hoi_tu": r.hoi_tu,
                "ly_do_dung": "tol" if r.hoi_tu else "so_vong_toi_da"}
    if ten == "KetQuaGKL":        # S2
        return {"so_buoc": r.so_buoc, "hoi_tu": r.hoi_tu, "ly_do_dung": r.ly_do_dung}
    if ten == "KetQuaNgauNhien":  # S3, S6
        return {"so_vong": r.so_vong, "l": r.l, "hoi_tu": None, "ly_do_dung": r.ly_do_dung}
    return {"so_buoc": r.so_buoc, "hoi_tu": True, "ly_do_dung": r.ly_do_dung, "phia": r.phia,
            "dung_gram": r.dung_gram}   # S4, S5


def cham(A, r_U, r_s, r_Vt, s_ref, fro2):
    q = do_chat_luong(A, r_U, r_s, r_Vt, s_ref, fro2)
    t = q["sai_so_sigma_tung"]
    return {"sai_so_sigma": q["sai_so_sigma"], "sai_so_sigma_trung_binh": float(np.mean(t)),
            "chi_so_sigma_sai_nhat": int(np.argmax(t)) + 1, "phan_du": q["phan_du"],
            "mat_truc_giao": q["mat_truc_giao"], "do_vuot_toi_uu": q["do_vuot_toi_uu"],
            "so_bo_ba": int(r_s.size)}


def tong_hop(ls):
    o = {"so_lan": len(ls)}
    for x in CHI_SO:
        v = np.array([d[x] for d in ls], dtype=float)
        o[x] = {"trung_binh": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
    t = np.array([d["thoi_gian_s"] for d in ls])
    o["thoi_gian_s"] = {"trung_vi": float(np.median(t)), "min": float(t.min()), "max": float(t.max())}
    for x in ("cot_A", "cot_At"):
        v = np.array([d[x] for d in ls], dtype=float) if all(d[x] is not None for d in ls) else None
        o[x] = None if v is None else {"trung_binh": float(v.mean()), "min": int(v.min()), "max": int(v.max())}
    for x in ("so_vong", "so_buoc", "l", "ly_do_dung", "hoi_tu", "phia", "dung_gram"):
        gt = sorted({str(d[x]) for d in ls if x in d})
        if gt:
            o[x] = gt
    return o


def do_cau_hinh(ten, ham, A, op, dem, k, s_ref, fro2):
    ls = []
    if KHOI_DONG[0]:
        t = time.perf_counter()
        ham(A, op, SEEDS[0])               # lần khởi động: không tính vào thống kê
        ghi_log(f"  k={k} {ten} khoi dong: {time.perf_counter() - t:.2f}s (khong tinh)")
    for sd in SEEDS:
        dem.dat_lai()
        t = time.perf_counter()
        r = ham(A, op, sd)
        tg = time.perf_counter() - t
        if hasattr(r, "so_cot_A"):      # S4, S5: đếm trong hàm (S5 đặc không đi qua op)
            ca, cat = r.so_cot_A, r.so_cot_At
        else:
            ca, cat = dem.cot_A, dem.cot_At
        o = {"seed": sd, "thoi_gian_s": round(tg, 4), "cot_A": ca, "cot_At": cat, **mo_ta_ket_qua(r),
             **cham(A, r.U, r.s, r.Vt, s_ref, fro2)}
        ls.append(o)
        ghi_log(f"  k={k} {ten} seed {sd}: {tg:.2f}s sai so sigma {o['sai_so_sigma']:.2e} "
                f"vuot {o['do_vuot_toi_uu']:.2e} cot A/At {ca}/{cat} {o.get('ly_do_dung')}")
        del r
    tracemalloc.start()
    ham(A, op, SEEDS[0])
    _, dinh = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    o = tong_hop(ls)
    o["bo_nho_dinh_tracemalloc_MB"] = round(dinh / 2 ** 20, 1)
    o["tung_lan"] = ls
    return o


# --------------------------------------------------------------------------- tham chiếu

def tham_chieu_chinh(A, fro2, ra):
    """S0: 5 lần đo + một lần tracemalloc. Phổ tham chiếu: s0_sigma.npy (ngày 6)."""
    s_ref = np.load("results/svd/s0_sigma.npy")
    if "S0" in ra:
        return s_ref
    ts, ket = [], None
    if KHOI_DONG[0]:
        t = time.perf_counter()
        s0_tham_chieu(A)                   # lần khởi động: không tính vào thống kê
        ghi_log(f"  S0 khoi dong: {time.perf_counter() - t:.1f}s (khong tinh)")
    for i in range(5):
        t = time.perf_counter()
        U, s, Vt = s0_tham_chieu(A)
        ts.append(time.perf_counter() - t)
        ghi_log(f"  S0 lan {i + 1}: {ts[-1]:.1f}s")
        if i == 0:
            ket = {"lech_pho_so_s0_ngay6_max_tuong_doi": float(np.max(np.abs(s - s_ref) / s_ref)),
                   "hang_so": int(s.size)}
            for k in CAC_K:
                ket[f"k{k}"] = cham(A, U[:, :k], s[:k], Vt[:k], s_ref, fro2)
        del U, s, Vt
    tracemalloc.start()
    r = s0_tham_chieu(A)
    _, dinh = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del r
    t = np.array(ts)
    ra["S0"] = {"thuat_toan": "scipy.linalg.svd gesdd, ma tran dac float64, toan bo pho (dung chung cho k=100, 300)",
                "thoi_gian_s": {"trung_vi": float(np.median(t)), "min": float(t.min()), "max": float(t.max()),
                                "tung_lan": [round(x, 2) for x in ts]},
                "cot_A": "khong ap dung (dung ma tran dac)", "cot_At": "khong ap dung (dung ma tran dac)",
                "bo_nho_dinh_tracemalloc_MB": round(dinh / 2 ** 20, 1), **ket}
    return s_ref


def tham_chieu_mo_rong(A, op, fro2, ra):
    """S2 tái trực giao, k = 300, tol 1e-10, seed 0 và 1."""
    if "tham_chieu" in ra:
        return np.array(ra["tham_chieu"]["sigma"])
    kq = []
    for sd in (0, 1):
        t = time.perf_counter()
        r = golub_kahan_lanczos(op, 300, so_buoc_toi_da=TRAN_S2[300], tol=1e-10, seed=sd)
        tg = time.perf_counter() - t
        q = do_chat_luong(A, r.U, r.s, r.Vt, None, fro2)
        kq.append((r, q, tg))
        ghi_log(f"  tham chieu S2 seed {sd}: {tg:.1f}s {r.so_buoc} buoc {r.ly_do_dung} phan du {q['phan_du']:.1e}")
    s0, s1 = kq[0][0].s, kq[1][0].s
    ra["tham_chieu"] = {
        "mo_ta": "S2 co tai truc giao, k=300, tol 1e-10, seed 0 va 1; KHONG phai S0 (ma tran dac 1,9 GB vuot 6 GB)",
        "sigma": s0.tolist(),
        "seed": [{"seed": sd, "so_buoc": r.so_buoc, "ly_do_dung": r.ly_do_dung, "hoi_tu": r.hoi_tu,
                  "phan_du": q["phan_du"], "mat_truc_giao": q["mat_truc_giao"], "thoi_gian_s": round(tg, 2)}
                 for sd, (r, q, tg) in zip((0, 1), kq)],
        "lech_sigma_hai_seed_max_tuong_doi": float(np.max(np.abs(s0 - s1) / s0)),
        "sigma_1": float(s0[0]), "sigma_100": float(s0[99]), "sigma_300": float(s0[299]),
    }
    return s0


def chay(tap, ghi_chu):
    ra = doc_json()
    ra.setdefault("may", {})[tap] = thong_tin_day_du(ghi_chu)
    ra.setdefault("so_tham_do_de_cuong_5_6c", SO_THAM_DO_56C)
    ra.setdefault("giao_thuc", {})[tap] = {"khoi_dong": KHOI_DONG[0], "so_lan_do": len(SEEDS),
                                           "mui_gio_log": "dong cua script: UTC (gio container); dong docker ps: gio may"}
    ghi_log(f"== {tap}: bat dau; luong {ra['may'][tap]['luong_thuc_te']}")
    t0 = time.perf_counter()
    A = ma_tran_chinh_thuc(tap)
    ghi_log(f"ma tran {A.shape} nnz {A.nnz} dung trong {time.perf_counter() - t0:.1f}s")
    assert A.shape == KICH_THUOC[tap], A.shape
    A.sort_indices()
    fro2 = frobenius_binh_phuong(A)
    sha = hashlib.sha256(A.indptr.tobytes() + A.indices.tobytes() + A.data.tobytes()).hexdigest()
    t = time.perf_counter()
    op, dem = dem_phep_nhan(A)
    t_op = time.perf_counter() - t
    o = ra.setdefault(tap, {})
    o["ma_tran"] = {"tap": tap, "che_do": "tieu_de_tom_tat", "chi_kho": True, "kich_thuoc": list(A.shape),
                    "nnz": int(A.nnz), "frobenius_binh_phuong": fro2, "sha256_csr": sha,
                    "thoi_gian_dung_At_csr_s": round(t_op, 4)}
    luu(ra)
    if tap == "chinh":
        s_ref = tham_chieu_chinh(A, fro2, o)
        o["tham_chieu"] = "S0 ngay 6 (results/svd/s0_sigma.npy)"
    else:
        s_ref = tham_chieu_mo_rong(A, op, fro2, o)
    luu(ra)
    for k in CAC_K:
        ok = o.setdefault(f"k{k}", {})
        for ten, ham in cau_hinh(k, tap):
            if ten in ok:
                continue
            if tap == "mo_rong" and ten == "S5_dac" and os.environ.get("N1_BO_S5_DAC"):
                ok[ten] = {"bo_qua": "N1_BO_S5_DAC"}
                continue
            ghi_log(f"-- {tap} k={k} {ten}")
            ok[ten] = do_cau_hinh(ten, ham, A, op, dem, k, s_ref, fro2)
            luu(ra)
    ra["may"][tap]["luong_cuoi"] = kiem_tra_luong()
    luu(ra)
    ghi_log(f"== {tap}: xong")


# --------------------------------------------------------------------------- hình

MAU = {"S0": "#7a7a7a", "S1": "#257de0", "S2": "#f47230", "S3": "#00b894", "S4": "#f2a600", "S5": "#ee7fac",
       "S6": "#008a17"}
DAU = {"S0": "s", "S1": "o", "S2": "D", "S3": "^", "S4": "v", "S5": "P", "S6": "X"}
SAN = 1e-16    # sai số dưới mức này vẽ ở sàn
# vị trí nhãn (điểm in) của cụm nghiệm chính xác (sai số σ ~1e-15) để nhãn không chồng nhau
LECH_NHAN = {"S0": (0, 10, "center"), "S2": (2, -17, "right"), "S4": (-2, -17, "left"), "S5_dac": (0, 10, "center"),
             "S5_toan_tu": (0, 10, "center")}


def ten_hien(ten):
    """Nhãn trên hình của một cấu hình, ví dụ ``S6_b20_q18`` thành ``S6, b = 20, q = 18``."""
    co_dinh = {"S2_tai_truc_giao": "S2", "S4_arpack": "S4", "S5_dac": "S5 đặc", "S5_toan_tu": "S5 toán tử",
               "S1_eps0.0001": "S1, ε = 10⁻⁴", "S1_eps1e-06": "S1, ε = 10⁻⁶"}
    if ten in co_dinh:
        return co_dinh[ten]
    return ", ".join([ten.split("_")[0]] + [f"{x[0]} = {x[1:]}" for x in ten.split("_")[1:]])


def ve(tap):
    import matplotlib.pyplot as plt
    ra = doc_json()
    o = ra[tap]
    fig, axs = plt.subplots(2, 2, figsize=(12, 9), sharey="row")
    for h, k in enumerate(CAC_K):
        dong = dict(o[f"k{k}"])
        if tap == "chinh" and "S0" in o:
            dong = {"S0": {"thoi_gian_s": o["S0"]["thoi_gian_s"],
                           "sai_so_sigma": {"trung_binh": o["S0"][f"k{k}"]["sai_so_sigma"]} | {
                               "min": o["S0"][f"k{k}"]["sai_so_sigma"], "max": o["S0"][f"k{k}"]["sai_so_sigma"]},
                           "cot_A": None}} | dong
        for c, truc_x in enumerate(("thoi_gian", "so_cot")):
            ax = axs[h, c]
            for ten, d in dong.items():
                if "bo_qua" in d:
                    continue
                nhom = ten[:2]
                y = max(d["sai_so_sigma"]["trung_binh"], SAN)
                ylo, yhi = max(d["sai_so_sigma"]["min"], SAN), max(d["sai_so_sigma"]["max"], SAN)
                if truc_x == "thoi_gian":
                    x = d["thoi_gian_s"]["trung_vi"]
                    xlo, xhi = d["thoi_gian_s"]["min"], d["thoi_gian_s"]["max"]
                else:
                    if not isinstance(d.get("cot_A"), dict) or ten == "S5_dac":
                        continue      # S0 dựng đặc; S5 đặc dựng Gram bằng tích thưa (không đếm theo cột)
                    x = d["cot_A"]["trung_binh"] + d["cot_At"]["trung_binh"]
                    xlo = d["cot_A"]["min"] + d["cot_At"]["min"]
                    xhi = d["cot_A"]["max"] + d["cot_At"]["max"]
                ax.errorbar([x], [y], xerr=[[max(x - xlo, 0)], [max(xhi - x, 0)]],
                            yerr=[[max(y - ylo, 0)], [max(yhi - y, 0)]], fmt=DAU[nhom],
                            color=MAU[nhom], ms=8, mec="white", mew=1, elinewidth=1, capsize=0)
                if nhom == "S3":          # các điểm sát nhau: chỉ ghi q; q = 5 đặt dưới vì gần trùng q = 4
                    q = ten.rsplit("_q", 1)[1]
                    kieu = ({"xytext": (15, -6), "va": "center"} if q == "5" else
                            {"xytext": (-2, 7), "va": "bottom", "rotation": 60})
                    ax.annotate(f"q = {q}", (x, y), textcoords="offset points", fontsize=8, color="#191919", ha="left",
                                **kieu)
                    continue
                dx, dy, ha = LECH_NHAN[ten if ten.startswith("S5") else nhom] if y < 1e-10 else (0, -17, "center")
                ax.annotate(ten_hien(ten), (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=8,
                            color="#191919", ha=ha)
            ax.margins(x=0.12)
            ax.set_ylim(1e-17, 1e3)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_xlabel("thời gian (s), trung vị 5 lần; thanh: min–max" if truc_x == "thoi_gian"
                          else "số cột đã nhân với A và Aᵀ (tổng), trung bình 5 seed")
            if c == 0:
                ax.set_ylabel(f"k = {k}: sai số σ lớn nhất (tương đối)\ntrung bình 5 seed; thanh: min–max")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], ls="", marker=DAU[g], color=MAU[g], ms=8) for g in MAU if g != "S0" or tap == "chinh"],
               [g for g in MAU if g != "S0" or tap == "chinh"], loc="upper center", ncol=7, frameon=False,
               bbox_to_anchor=(0.5, 0.965))
    tieu_de = ("Tập chính 11.155 × 5.496, tham chiếu S0" if tap == "chinh"
               else "Tập mở rộng 20.553 × 11.677, tham chiếu S2 tái trực giao, tol 10⁻¹⁰ (không phải S0)")
    fig.suptitle(f"N1 – đánh đổi thời gian/số phép nhân và sai số σ. {tieu_de}. Sai số dưới 10⁻¹⁶ vẽ ở 10⁻¹⁶.\n"
                 "Cột phải: không có S0 (dựng đặc) và S5 đặc (Gram dựng bằng tích ma trận thưa, không đi qua phép nhân theo cột).",
                 fontsize=10, y=0.995)
    fig.tight_layout()
    fig.subplots_adjust(top=0.905)
    fig.savefig(f"{THU_MUC}/n1_danh_doi_{tap}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(THU_MUC, exist_ok=True)
    if "--khong-khoi-dong" in sys.argv:
        sys.argv.remove("--khong-khoi-dong")
        KHOI_DONG[0] = False
    if sys.argv[1:2] == ["--chi-ve"]:
        for tp in ("chinh", "mo_rong"):
            if tp in doc_json() and "k100" in doc_json()[tp]:
                ve(tp)
    else:
        tap = sys.argv[1]
        assert tap in KICH_THUOC
        chay(tap, sys.argv[2] if len(sys.argv) > 2 else "")
        ve(tap)
