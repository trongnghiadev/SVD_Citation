"""N10 – các hướng tối ưu bổ sung trên ma trận tiêu đề của toàn bộ 103 GB đã gộp (đề cương 4.12, 5.1 dòng N10,
5.6j; checklist ngày 17).

Ma trận :math:`W=C^{1/2}A` (157.173 × 39.339, hàng là bộ (DOI, loại, tiêu đề), cột là từ) dựng bằng
``src.ma_tran_103gb`` từ Parquet ``/data/day_du`` như N9; kiểm SHA-256 trùng ngày 8. Đây cũng là ma trận của bản
thăm dò ``20_do_huong_toi_uu.py`` (số 🔢 ở đề cương 5.6j). Không dùng truy vấn hay nhãn.

Phần chạy (mặc định tất cả):

- ``spmm``: :math:`WQ` với :math:`Q` (39.339 × 120, trực chuẩn, seed 3): từng cột (``Q`` Fortran-order), một khối
  (SpMM) float64, một khối float32, chia hàng 2/4/8 luồng. Trung vị 7 lần sau 2 lần khởi động. Kiểm kết quả trùng.
- ``qr``: QR của :math:`Y=WG` (157.173 × 120, :math:`G` Gauss seed 9) và :math:`Y_x` có số điều kiện nhân thêm
  :math:`10^{10}` (như thăm dò): Householder (``scipy.linalg.qr``; thêm ``numpy.linalg.qr`` như thăm dò),
  CholeskyQR2 không quay về, CholeskyQR2 có quay về, TSQR 8 khối (BLAS 4 luồng, như thăm dò) và TSQR 4 khối với
  BLAS 1 luồng mỗi khối. Trung vị 7 lần sau 1 lần khởi động; mất trực giao :math:`\\|Q^TQ-I\\|_{\\max}`.
- ``dieu_kien``: quét :math:`\\kappa\\in\\{1,10^2,\\dots,10^{12}\\}`: CholeskyQR một lần, CholeskyQR2 không quay về
  (thất bại hay mất trực giao), CholeskyQR2 có quay về (đường đi và mất trực giao cuối).
- ``svd``: *k* = 100. Tham chiếu ARPACK (``src.svd.s4_arpack``, tol 0, một lần); S3 *l* = 120 (*p* = 20), *q* = 2
  với QR Householder và CholeskyQR2 (``src.toi_uu.svd_ngau_nhien_qr``), S6 *b* = 20, *q* = 18: seed 0–4, trung vị;
  Frequent Directions *l* = 120 và 400 (khối = *l* hàng, một lượt) kèm một lượt Rayleigh–Ritz, một lần (seed
  không áp dụng: FD tất định). Sai số: vượt tối ưu và lệch σ lớn nhất so với ARPACK; với FD thêm lệch σ lấy
  thẳng từ phác thảo.
  Lưu ý: với FD, khoá ``vuot_toi_uu`` (ở ``svd`` và ``fd_khoi2000``) là sai số **chiếu** lên :math:`U_k`, không phải
  sai số của xấp xỉ Rayleigh–Ritz mà FD trả về; ``SO_THAM_DO["svd"]["FD_*"]["vuot"]`` là sai số Rayleigh–Ritz. Số so
  được với thăm dò là ``vuot_rr`` của phần ``fd_lai``.
- ``spmm_lan2`` (chạy riêng, không mặc định): lặp lại phần ``spmm`` trong một lượt khác để xem dao động giữa lượt.
- ``fd_khoi2000`` (chạy riêng, không mặc định): FD *l* = 120, 400 với khối 2.000 hàng như bản thăm dò.
- ``fd_lai`` (chạy riêng): đo lại FD (khối = *l* và 2.000) với cả sai số của xấp xỉ Rayleigh–Ritz (``vuot_rr``,
  cách đo của thăm dò) và sai số chiếu lên U_k; ghi tổng δ và tham chiếu ARPACK trong cùng lượt.

Chạy: ``sh results/n4/_chay_ngay17.sh n10 "<ghi chú máy>" results/n10/_do_n10.py``. Ghi ``results/n10/n10.json``,
``_do_n10.log``.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, ".")
from src import luu_tru as lt  # noqa: E402
from src import svd as sv  # noqa: E402
from src import toi_uu as tu  # noqa: E402
from src.ma_tran_103gb import doc_parquet, dung_ma_tran  # noqa: E402

THU_MUC = "results/n10"
JSON = f"{THU_MUC}/n10.json"
LOG = f"{THU_MUC}/_do_n10.log"
SHA_NGAY_8 = "9042f5a3045c861882e22d64d94c55c950e78cec070a51a4831b7f8d2dbc0a4f"
SEEDS = (0, 1, 2, 3, 4)
L = 120
K = 100
MIB = 2 ** 20
# 🔢 đề cương 5.6j (thăm dò; trung vị 3 lần với QR, 7 lần với SpMM; máy còn chạy container khác)
SO_THAM_DO = {"spmm_ms": {"tung_cot": 676, "mot_khoi": 105, "mot_khoi_f32": 62, "chia_2": 124, "chia_4": 103,
                          "chia_8": 107},
              "qr_s": {"householder": 5.46, "householder_xau": 5.36, "cholesky_qr2": 0.55, "cholesky_qr2_xau": "thất bại",
                       "tsqr8": 5.79, "tsqr8_xau": 6.23},
              "svd": {"arpack_s": 22.3, "S3_q2": {"s": 17.5, "vuot": 0.0042, "lech_sigma": 0.100},
                      "S6_b20_q18": {"s": 6.7, "vuot": 5e-6, "lech_sigma": 0.0012},
                      "FD_l120": {"s": 192.75, "vuot": 0.01173, "lech_sigma": 0.309, "lech_sigma_phac_thao": 0.964},
                      "FD_l400": {"s": 431.22, "vuot": 0.000986, "lech_sigma": 0.0593, "lech_sigma_phac_thao": 0.844}}}


def _nap(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ghi_log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


def _bo_nan(x):
    """NaN → None để file là JSON chuẩn."""
    if isinstance(x, dict):
        return {k: _bo_nan(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_bo_nan(v) for v in x]
    return None if isinstance(x, float) and x != x else x


def luu(ra):
    with open(JSON + ".tam", "w", encoding="utf8", newline="\n") as f:
        json.dump(_bo_nan(ra), f, ensure_ascii=False, indent=1, allow_nan=False)
        f.write("\n")
    os.replace(JSON + ".tam", JSON)


def r4(x):
    return round(float(x), 4)


def e3(x):
    return float(f"{float(x):.3e}")


def ms(t):
    return {k: (round(v * 1e3, 2) if k != "so_lan" else v) for k, v in t.items()}


def sha_W(W):
    h = hashlib.sha256()
    for x in (W.indptr, W.indices, W.data):
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def phan_spmm(W):
    m = W.shape[1]
    Q = np.linalg.qr(np.random.default_rng(3).standard_normal((m, L)))[0]
    QF = np.asfortranarray(Q)
    W32, Q32 = W.astype(np.float32), Q.astype(np.float32)
    ref = W @ Q
    ra = {"tung_cot": ms(lt.do_thoi_gian(lambda: tu.nhan_tung_cot(W, QF), 7, 2)),
          "mot_khoi": ms(lt.do_thoi_gian(lambda: W @ Q, 7, 2)),
          "mot_khoi_f32": ms(lt.do_thoi_gian(lambda: W32 @ Q32, 7, 2))}
    kiem = {"tung_cot": e3(np.abs(tu.nhan_tung_cot(W, QF) - ref).max()),
            "f32_tuong_doi": e3(np.abs(W32 @ Q32 - ref).max() / np.abs(ref).max())}
    for p in (2, 4, 8):
        khoi = tu.chia_hang(W, p)
        with ThreadPoolExecutor(p) as ex:
            ra[f"chia_{p}"] = ms(lt.do_thoi_gian(lambda: tu.nhan_chia_luong(khoi, Q, ex), 7, 2))
            kiem[f"chia_{p}"] = e3(np.abs(tu.nhan_chia_luong(khoi, Q, ex) - ref).max())
    ra["kiem_tra_ket_qua"] = kiem
    ra["he_so"] = {"mot_khoi_so_voi_tung_cot": r4(ra["tung_cot"]["trung_vi"] / ra["mot_khoi"]["trung_vi"]),
                   "f32_so_voi_f64": r4(ra["mot_khoi"]["trung_vi"] / ra["mot_khoi_f32"]["trung_vi"])}
    ra["ghi_chu"] = "trung vị 7 lần sau 2 lần khởi động; Q trực chuẩn 39.339 × 120 (seed 3)"
    ghi_log("  SpMM", {x: ra[x]["trung_vi"] for x in ra if isinstance(ra[x], dict) and "trung_vi" in ra[x]},
            ra["he_so"], kiem)
    return ra


def _do_qr(f, X, so_lan=7):
    try:
        Q = f(X)
        t = lt.do_thoi_gian(lambda: f(X), so_lan, 1)
        return {"thoi_gian_s": {k: (r4(v) if k != "so_lan" else v) for k, v in t.items()},
                "mat_truc_giao": e3(tu.mat_truc_giao(Q)), "that_bai": False}
    except np.linalg.LinAlgError as e:
        return {"that_bai": True, "loi": str(e)}


def _cqr2_khong_quay_ve(X):
    r = tu.cholesky_qr2(X, quay_ve=False, kiem_truc_giao=False)
    return r.Q


def _cqr2_quay_ve(X):
    return tu.cholesky_qr2(X).Q


def _tsqr_blas1(X):
    with threadpool_limits(1, user_api="blas"):
        return tu.tsqr(X, so_khoi=4)[0]


CAC_QR = (("householder_scipy", lambda X: tu.qr_householder(X)[0]),
          ("householder_numpy", lambda X: np.linalg.qr(X)[0]),
          ("cholesky_qr2_khong_quay_ve", _cqr2_khong_quay_ve),
          ("cholesky_qr2_co_quay_ve", _cqr2_quay_ve),
          ("tsqr_8_khoi_blas4", lambda X: tu.tsqr(X, so_khoi=8)[0]),
          ("tsqr_4_khoi_blas1", _tsqr_blas1))


def _so_dieu_kien(X):
    s = np.linalg.svd(tu.qr_householder(X)[1], compute_uv=False)
    return e3(s[0] / s[-1])


def phan_qr(W):
    Y = np.asarray(W @ np.random.default_rng(9).standard_normal((W.shape[1], L)))
    Yx = tu.ma_tran_so_dieu_kien(Y, 1e10, seed=1)
    ra = {"kich_thuoc": list(Y.shape), "so_dieu_kien": {"binh_thuong": _so_dieu_kien(Y), "xau": _so_dieu_kien(Yx)}}
    for nhan, X in (("binh_thuong", Y), ("xau_1e10", Yx)):
        ra[nhan] = {}
        for ten, f in CAC_QR:
            ra[nhan][ten] = _do_qr(f, X)
            ghi_log("  QR", nhan, ten, ra[nhan][ten])
        r = tu.cholesky_qr2(X)
        ra[nhan]["cholesky_qr2_co_quay_ve"]["duong_di"] = {"cach": r.cach, "ly_do": r.ly_do,
                                                           "mat_truc_giao_cqr2": e3(r.mat_truc_giao_cqr2)}
    h, c = ra["binh_thuong"]["householder_scipy"], ra["binh_thuong"]["cholesky_qr2_co_quay_ve"]
    ra["he_so_householder_tren_cqr2"] = r4(h["thoi_gian_s"]["trung_vi"] / c["thoi_gian_s"]["trung_vi"])
    ra["ghi_chu"] = "trung vị 7 lần sau 1 lần khởi động; Yx = Y P1 diag(logspace(0, -10, 120)) P2 (seed 1, 2)"
    return ra


def phan_dieu_kien(W):
    Y = np.asarray(W @ np.random.default_rng(9).standard_normal((W.shape[1], L)))
    ra = []
    for e in (0, 2, 4, 6, 7, 8, 9, 10, 12):
        X = tu.ma_tran_so_dieu_kien(Y, 10.0 ** e, seed=1)
        x = {"kappa_dat": f"1e{e}", "so_dieu_kien_do": _so_dieu_kien(X)}
        try:
            Q1, _ = tu._cholesky_qr_mot_lan(X)
            x["cholesky_qr_mot_lan"] = e3(tu.mat_truc_giao(Q1))
        except np.linalg.LinAlgError:
            x["cholesky_qr_mot_lan"] = "thất bại"
        try:
            r = tu.cholesky_qr2(X, quay_ve=False, kiem_truc_giao=False)
            x["cholesky_qr2_khong_quay_ve"] = e3(tu.mat_truc_giao(r.Q))
        except np.linalg.LinAlgError:
            x["cholesky_qr2_khong_quay_ve"] = "thất bại"
        r = tu.cholesky_qr2(X)
        x["co_quay_ve"] = {"cach": r.cach, "ly_do": r.ly_do, "mat_truc_giao": e3(tu.mat_truc_giao(r.Q))}
        ra.append(x)
        ghi_log("  κ", x)
    return ra


def phan_svd(W, fro2):
    ra = {"k": K}
    t0 = time.perf_counter()
    r0 = sv.s4_arpack(W, K, tol=0.0, seed=0)
    ra["arpack"] = {"thoi_gian_s": r4(time.perf_counter() - t0), "so_lan": 1}
    s0 = r0.s[:K]
    ra["arpack"].update(nang_luong_k100=r4(np.sum(s0 ** 2) / fro2), sigma100_tren_sigma1=r4(s0[-1] / s0[0]))
    ghi_log("  ARPACK", ra["arpack"])

    def sai_so(U, s):
        # S3, S6: sai số chiếu = sai số xấp xỉ trả về; FD: chỉ là sai số chiếu lên U_k (xem fd_lai)
        return {"vuot_toi_uu": e3(tu.do_vuot_toi_uu_chieu(fro2, tu.nang_luong_chieu(W, U), s0)),
                "lech_sigma_max": e3(np.max(np.abs(s[:K] - s0) / s0))}

    # U (157.173 × k) là cơ sở phía hàng của W, nên ‖W − UUᵀW‖² = ‖W‖² − ‖WᵀU‖² (nang_luong_chieu(W, U)).
    for ten, f in (("S3_l120_q2_householder", lambda sd: tu.svd_ngau_nhien_qr(W, K, p=L - K, q=2, seed=sd)[0]),
                   ("S3_l120_q2_cholesky_qr2", lambda sd: tu.svd_ngau_nhien_qr(W, K, p=L - K, q=2, seed=sd,
                                                                                qr="cholesky_qr2")[0]),
                   ("S6_b20_q18", lambda sd: sv.block_krylov(W, K, b=20, q=18, seed=sd))):
        ts, ss = [], []
        for sd in SEEDS:
            t0 = time.perf_counter()
            r = f(sd)
            ts.append(time.perf_counter() - t0)
            ss.append(sai_so(r.U[:, :K], r.s))
        ra[ten] = {"thoi_gian_s": {"trung_vi": r4(np.median(ts)), "min": r4(min(ts)), "max": r4(max(ts)),
                                   "so_lan": len(ts)},
                   "vuot_toi_uu_tb": e3(np.mean([x["vuot_toi_uu"] for x in ss])),
                   "lech_sigma_max_tb": e3(np.mean([x["lech_sigma_max"] for x in ss])),
                   "so_cot_nhan": int(r.so_cot_nhan)}
        ghi_log("  ", ten, ra[ten])
    for l in (120, 400):
        t0 = time.perf_counter()
        fd = tu.frequent_directions(W, l)
        t_fd = time.perf_counter() - t0
        t0 = time.perf_counter()
        U, s, Vt = tu.rayleigh_ritz_hang(W, fd.B, K)
        t_rr = time.perf_counter() - t0
        s_pt = np.sqrt(np.sort(np.sum(fd.B ** 2, axis=1))[::-1][:K])
        ra[f"FD_l{l}"] = {"thoi_gian_s": {"phac_thao": r4(t_fd), "rayleigh_ritz": r4(t_rr), "tong": r4(t_fd + t_rr),
                                          "so_lan": 1},
                          **sai_so(U, s), "lech_sigma_phac_thao_max": e3(np.max(np.abs(s_pt - s0) / s0)),
                          "so_lan_co": fd.so_lan_co, "so_cot_nhan": l,
                          "bo_nho_phac_thao_MiB": round(fd.B.nbytes / MIB, 1)}
        ghi_log("  ", f"FD_l{l}", ra[f"FD_l{l}"])
    return ra


def phan_fd_khoi(W, fro2, khoi):
    """FD với khối ``khoi`` hàng mỗi lần co (bản thăm dò dùng 2.000), *l* = 120 và 400, một lần mỗi *l*; tham chiếu
    ARPACK tính lại trong lượt này."""
    t0 = time.perf_counter()
    s0 = sv.s4_arpack(W, K, tol=0.0, seed=0).s[:K]
    ra = {"khoi": khoi, "arpack_s": r4(time.perf_counter() - t0)}
    for l in (120, 400):
        t0 = time.perf_counter()
        fd = tu.frequent_directions(W, l, khoi=khoi)
        t_fd = time.perf_counter() - t0
        t0 = time.perf_counter()
        U, s, Vt = tu.rayleigh_ritz_hang(W, fd.B, K)
        t_rr = time.perf_counter() - t0
        s_pt = np.sqrt(np.sort(np.sum(fd.B ** 2, axis=1))[::-1][:K])
        ra[f"FD_l{l}"] = {"thoi_gian_s": {"phac_thao": r4(t_fd), "rayleigh_ritz": r4(t_rr), "tong": r4(t_fd + t_rr),
                                          "so_lan": 1},
                          # sai số CHIẾU lên U_k (không phải sai số Rayleigh–Ritz; xem phần fd_lai)
                          "vuot_toi_uu": e3(tu.do_vuot_toi_uu_chieu(fro2, tu.nang_luong_chieu(W, U), s0)),
                          "lech_sigma_max": e3(np.max(np.abs(s - s0) / s0)),
                          "lech_sigma_phac_thao_max": e3(np.max(np.abs(s_pt - s0) / s0)),
                          "so_lan_co": fd.so_lan_co, "tong_delta_tren_fro2": e3(fd.tong_delta / fro2)}
        ghi_log("  ", f"FD_l{l}_khoi{khoi}", ra[f"FD_l{l}"])
    return ra


def phan_fd_lai(W, fro2):
    """Đo lại FD (*l* = 120, 400; khối = *l* và khối 2.000) với **hai** độ đo sai số, cùng một tham chiếu ARPACK:

    - ``vuot_chieu_Uk``: sai số của phép chiếu :math:`U_kU_k^TW` (cách đo cũ của chương);
    - ``vuot_rr``: sai số của chính xấp xỉ Rayleigh–Ritz trả về :math:`U_k\\Sigma_k(PW_k)^T=U_kU_k^TWPP^T`. Vì
      :math:`\\langle W, X\\rangle=\\|X\\|_F^2` với xấp xỉ này, :math:`\\|W-X\\|_F^2=\\|W\\|_F^2-\\sum_{i\\le k}\\tilde\\sigma_i^2`;
      đây cũng là cách bản thăm dò tính (``fro - (s**2).sum()`` với ``s`` từ Rayleigh–Ritz).
    Mỗi cấu hình một lần; ghi cả :math:`\\sum\\delta/\\|W\\|_F^2`."""
    t0 = time.perf_counter()
    s0 = sv.s4_arpack(W, K, tol=0.0, seed=0).s[:K]
    ra = {"arpack_s": r4(time.perf_counter() - t0)}
    ghi_log("  ARPACK", ra["arpack_s"])
    for khoi in (None, 2000):
        for l in (120, 400):
            t0 = time.perf_counter()
            fd = tu.frequent_directions(W, l, khoi=khoi)
            t_fd = time.perf_counter() - t0
            t0 = time.perf_counter()
            U, s, Vt = tu.rayleigh_ritz_hang(W, fd.B, K)
            t_rr = time.perf_counter() - t0
            s_pt = np.sqrt(np.sort(np.sum(fd.B ** 2, axis=1))[::-1][:K])
            ten = f"FD_l{l}_khoi{khoi or l}"
            ra[ten] = {"thoi_gian_s": {"phac_thao": r4(t_fd), "rayleigh_ritz": r4(t_rr), "tong": r4(t_fd + t_rr),
                                       "so_lan": 1},
                       "vuot_rr": e3(tu.do_vuot_toi_uu_chieu(fro2, float(np.sum(s[:K] ** 2)), s0)),
                       "vuot_chieu_Uk": e3(tu.do_vuot_toi_uu_chieu(fro2, tu.nang_luong_chieu(W, U), s0)),
                       "lech_sigma_max": e3(np.max(np.abs(s[:K] - s0) / s0)),
                       "lech_sigma_phac_thao_max": e3(np.max(np.abs(s_pt - s0) / s0)),
                       "so_lan_co": fd.so_lan_co, "tong_delta_tren_fro2": e3(fd.tong_delta / fro2),
                       "nhanh_hon_arpack": r4(ra["arpack_s"] / (t_fd + t_rr))}
            ghi_log("  ", ten, ra[ten])
    return ra


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phan", nargs="+", default=["spmm", "qr", "dieu_kien", "svd"])
    ap.add_argument("ghi_chu", nargs="?", default="")
    a = ap.parse_args()
    # Runner nối ghi chú máy vào cuối dòng lệnh; nargs="+" của --phan nuốt luôn nó, nên tách ra ở đây.
    PHAN_HOP_LE = {"spmm", "spmm_lan2", "qr", "dieu_kien", "svd", "fd_khoi2000", "fd_lai"}
    thua = [x for x in a.phan if x not in PHAN_HOP_LE]
    a.phan = [x for x in a.phan if x in PHAN_HOP_LE]
    if thua:
        a.ghi_chu = " ".join(thua + ([a.ghi_chu] if a.ghi_chu else []))
    os.makedirs(THU_MUC, exist_ok=True)
    n1m = _nap("n1", "results/n1/_do_n1.py")
    ra = json.load(open(JSON, encoding="utf8")) if os.path.exists(JSON) else {}
    ra.setdefault("may", {})[time.strftime("%Y-%m-%d %H:%M:%S")] = n1m.thong_tin_day_du(a.ghi_chu)
    ra["so_tham_do"] = SO_THAM_DO
    t0 = time.time()
    M = dung_ma_tran(doc_parquet("/data/day_du", None))
    W = M.W
    fro2 = float(W.data @ W.data)
    ra["ma_tran"] = {"kich_thuoc": list(W.shape), "nnz": int(W.nnz), "sha256_trung_ngay_8": sha_W(W) == SHA_NGAY_8,
                     "fro2": r4(fro2), "csr_MiB": round(lt.bo_nho_csr(W) / MIB, 2),
                     "giay_dung": round(time.time() - t0, 1)}
    ghi_log("ma trận", ra["ma_tran"])
    if not ra["ma_tran"]["sha256_trung_ngay_8"]:
        raise SystemExit("ma trận khác ngày 8")
    W.sort_indices()
    for p in a.phan:
        t1 = time.time()
        if p == "svd":
            ra[p] = phan_svd(W, fro2)
        elif p == "fd_lai":
            ra[p] = phan_fd_lai(W, fro2)
        elif p == "fd_khoi2000":
            ra[p] = phan_fd_khoi(W, fro2, 2000)
        else:
            ra[p] = {"spmm": phan_spmm, "spmm_lan2": phan_spmm, "qr": phan_qr, "dieu_kien": phan_dieu_kien}[p](W)
        ra.setdefault("thoi_gian_chay_s", {})[p] = round(time.time() - t1, 1)
        luu(ra)
    ghi_log("xong", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
