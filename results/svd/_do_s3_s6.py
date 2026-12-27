"""Đo S3 (SVD ngẫu nhiên, Gauss và CountSketch) và S6 (Block Krylov) – checklist ngày 8.

Không biến đổi truy vấn nào, không tính chỉ số truy hồi. Hai ma trận:

1. **Thăm dò – tiêu đề của toàn bộ 103 GB đã gộp**, nơi sinh ra các số 🔢 của ngày 8 (đề cương 5.6j). Dựng bằng
   phần đầu của mã thăm dò ``/data/tham_do/ma/19_ma_tran_103gb.py`` trên Parquet ``/data/day_du``. Mã thăm dò
   cho thứ tự hàng/cột khác nhau giữa các tiến trình (ngày 7: SHA-256 của CSR đổi mỗi lần chạy), nên ở đây
   **cố định thứ tự**: hàng sắp theo khoá (DOI, loại, tiêu đề), cột sắp theo từ gốc; rồi tính lại trọng số
   bằng đúng công thức của mã thăm dò trên ma trận đếm đã sắp (để cả thứ tự cộng dồn cũng cố định). Kiểm tra:
   lệch lớn nhất so với ma trận thăm dò hoán vị tương ứng, SHA-256 của CSR. Theo quy ước của ``src/`` (hàng là
   từ, cột là tài liệu) ma trận dùng là :math:`A = W^T` (39.339 × 157.173, **ngang**), nên phác thảo
   :math:`A\\Omega = W^T\\Omega` trùng với bản thăm dò. Không có S0 (ma trận đặc 49 GB): tham chiếu là **S2 có
   tái trực giao**, tol 1e-10, chạy hai seed (0, 1), lưu phần dư và độ lệch σ giữa hai seed.
2. **Chính thức – tập chính** kèm tóm tắt, chỉ kho (11.155 × 5.496, như ngày 5–7); tham chiếu S0 là
   ``results/svd/s0_sigma.npy`` (ngày 6, không chạy lại). k = 100 và 300.

Mỗi cấu hình chạy 5 seed (0–4), mỗi seed một lần; thời gian báo trung vị và min–max qua 5 lần chạy đó.

Chạy: ``docker compose run --rm lab python results/svd/_do_s3_s6.py "<ghi chú máy>" [tham_do] [chinh]``
(mặc định cả hai); ``--chi-ve`` chỉ vẽ lại hình từ JSON; ``--bo-sung-trung-vi`` thêm trung vị seed 0–2 vào JSON
(không đo lại). Ghi ``results/svd/s3_s6.json``,
``results/svd/s3_s6_vuot_theo_q.png``; tiến độ ở ``results/svd/_do_s3_s6.log``.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
from _do_s1 import thong_tin_may  # noqa: E402
from _do_s2 import ma_tran_chinh_thuc  # noqa: E402
from src.hinh import dau_phay, so  # noqa: E402
from src.svd import (block_krylov, do_chat_luong, frobenius_binh_phuong, golub_kahan_lanczos,  # noqa: E402
                     svd_ngau_nhien)

THU_MUC = "results/svd"
LOG = f"{THU_MUC}/_do_s3_s6.log"
JSON = f"{THU_MUC}/s3_s6.json"
HINH = f"{THU_MUC}/s3_s6_vuot_theo_q.png"
SEEDS = (0, 1, 2, 3, 4)
P = 20
CAC_Q = (0, 1, 2, 4, 5)        # checklist: 0, 1, 2, 4; đề cương 4.4 có thêm 5
SO_THAM_DO = {"S3_q0": 4.26, "S3_q1": 1.07, "S3_q2": 0.42, "S3_q4": 0.11, "S6_b20_q18": 0.0005,
              "CS_l120_q0": 4.26}   # 🔢 độ vượt tối ưu (%) của bản thăm dò
CHI_SO = ("sai_so_sigma", "phan_du", "mat_truc_giao", "do_vuot_toi_uu")


def ghi_log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


def luu(ra):
    with open(JSON, "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")


# --------------------------------------------------------------------------- ma trận thăm dò, thứ tự cố định

def ma_tran_tham_do_co_dinh():
    """Trả (A = Wᵀ CSR, thông tin). W = C^{1/2}·(tf×idf chuẩn hoá theo hàng), như 19_ma_tran_103gb.py."""
    ma = open("/data/tham_do/ma/19_ma_tran_103gb.py", encoding="utf8").read()
    argv = sys.argv
    sys.argv = [argv[0], "/data/day_du"]
    ns = {"__name__": "tham_do"}
    try:
        exec(ma[:ma.index("t = time.perf_counter(); s100")], ns)
    finally:
        sys.argv = argv
    ok, giu = ns["ok"], ns["giu"]
    loai = np.array([str(x) for x in ns["T"]["loai"].to_pylist()], dtype=object)
    doi = np.array([str(x) for x in ns["doi"]], dtype=object)
    tieu_de = np.array(ns["title"], dtype=object)
    khoa = list(zip(doi[ok], loai[ok], tieu_de[ok]))
    thu_tu_hang = np.array(sorted(range(len(khoa)), key=khoa.__getitem__))
    tu = np.array(list(ns["tu"].keys()), dtype=object)        # thứ tự chèn = chỉ số cột
    assert all(ns["tu"][w] == i for i, w in enumerate(tu[:50]))
    tu = tu[giu]
    thu_tu_cot = np.argsort(tu.astype(str), kind="stable")
    # Tính lại trọng số trên ma trận đếm đã sắp, đúng công thức của mã thăm dò (dòng dfr, A.data, chuẩn hoá, W).
    N = ns["N"][thu_tu_hang][:, thu_tu_cot].tocsr()
    N.sort_indices()
    c = ns["c"][thu_tu_hang]
    dfr = np.asarray(((N > 0).astype(float).T @ c)).ravel()
    A = N.copy()
    A.data = (1 + np.log(A.data)) * np.log(c.sum() / dfr)[A.indices]
    A = (sp.diags(1 / np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel())) @ A).tocsr()
    W = (sp.diags(np.sqrt(c)) @ A).tocsr()
    W.sort_indices()
    W_cu = ns["W"][thu_tu_hang][:, thu_tu_cot].tocsr()
    W_cu.sort_indices()
    lech = abs(W - W_cu)
    sha = hashlib.sha256(W.indptr.tobytes() + W.indices.tobytes() + W.data.tobytes()).hexdigest()
    info = {"nguon": "/data/tham_do/ma/19_ma_tran_103gb.py (phan truoc SVD) tren /data/day_du; hang sap theo "
                     "(doi, loai, tieu de), cot sap theo tu goc; trong so tinh lai cung cong thuc tren ma tran dem "
                     "da sap",
            "W_kich_thuoc": list(W.shape), "A_bang_W_chuyen_vi": [W.shape[1], W.shape[0]], "nnz": int(W.nnz),
            "sha256_csr_W": sha, "frobenius_binh_phuong": float(np.dot(W.data, W.data)),
            "lech_lon_nhat_so_ma_tham_do_hoan_vi": float(lech.max()) if lech.nnz else 0.0,
            "lech_tuong_doi_frobenius": float(np.sqrt(lech.multiply(lech).sum()) / np.sqrt(np.dot(W.data, W.data)))}
    del ns, W_cu, lech, N
    return W.T.tocsr(), info


# --------------------------------------------------------------------------- đo

def mot_lan(ham, A, k, s_ref, fro2, **kw):
    t = time.perf_counter()
    r = ham(A, k, **kw)
    tg = time.perf_counter() - t
    q = do_chat_luong(A, r.U, r.s, r.Vt, s_ref, fro2)
    o = {x: q[x] for x in CHI_SO}
    o["chi_so_sigma_sai_nhat"] = int(np.argmax(q["sai_so_sigma_tung"])) + 1
    o["sigma_lech_nhieu_nhat_kieu_tham_do"] = float(np.max(1 - r.s / s_ref[:k]))   # max(1 - σ̃/σ), như 5.6j
    o.update(thoi_gian_s=round(tg, 3), so_lan_nhan=r.so_lan_nhan, so_cot_nhan=r.so_cot_nhan, l=r.l,
             so_vong=r.so_vong, ly_do_dung=r.ly_do_dung, so_bo_ba=int(r.s.size))
    return o


def tong_hop(ls):
    """Trung bình, min, max qua seed của mỗi chỉ số; thời gian: trung vị, min, max."""
    o = {"so_seed": len(ls)}
    for x in CHI_SO + ("sigma_lech_nhieu_nhat_kieu_tham_do",):
        v = np.array([d[x] for d in ls])
        o[x] = {"trung_binh": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
    t = np.array([d["thoi_gian_s"] for d in ls])
    o["thoi_gian_s"] = {"trung_vi": float(np.median(t)), "min": float(t.min()), "max": float(t.max())}
    for x in ("so_lan_nhan", "so_cot_nhan", "l", "so_vong"):
        o[x] = sorted({d[x] for d in ls})
    o["ly_do_dung"] = sorted({d["ly_do_dung"] for d in ls})
    return o


def cau_hinh(k):
    """Danh sách (tên, hàm, tham số). S6 với k = 300 (b = 60, q = 18, cơ sở 1.140 = 3,8k cột như b = 20, q = 18 ở
    k = 100) là lựa chọn tạm để có số cho N1, chưa có trong đề cương."""
    ds = [(f"S3_gauss_q{q}", svd_ngau_nhien, dict(p=P, q=q)) for q in CAC_Q]
    b = 20 if k == 100 else 60
    ds.append((f"S6_b{b}_q18", block_krylov, dict(b=b, q=18)))
    ds.append(("CS_q0", svd_ngau_nhien, dict(p=P, q=0, kieu="countsketch")))
    ds.append(("CS_q2", svd_ngau_nhien, dict(p=P, q=2, kieu="countsketch")))
    return ds


def do_bo(A, k, s_ref, fro2, nhan):
    out = {}
    for ten, ham, kw in cau_hinh(k):
        ls = []
        for sd in SEEDS:
            o = mot_lan(ham, A, k, s_ref, fro2, seed=sd, **kw)
            ls.append({"seed": sd, **o})
            ghi_log(f"  {nhan} k={k} {ten} seed {sd}: {o['thoi_gian_s']:.2f}s vuot {100 * o['do_vuot_toi_uu']:.4f}% "
                    f"sigma lech {100 * o['sai_so_sigma']:.3f}% cot {o['so_cot_nhan']}")
        out[ten] = {"tham_so": {**kw, "k": k}, "tong_hop": tong_hop(ls), "tung_seed": ls}
    return out


def phan_tham_do(ra):
    ghi_log("== ma tran tham do 103 GB (thu tu co dinh)")
    t = time.perf_counter()
    A, info = ma_tran_tham_do_co_dinh()
    info["thoi_gian_dung_s"] = round(time.perf_counter() - t, 1)
    ghi_log("ma tran", A.shape, "nnz", A.nnz, info["sha256_csr_W"][:16], "lech", info["lech_lon_nhat_so_ma_tham_do_hoan_vi"])
    fro2 = frobenius_binh_phuong(A)
    k = 100
    tc = {}
    for sd in (0, 1):
        t = time.perf_counter()
        r = golub_kahan_lanczos(A, k, so_buoc_toi_da=1000, tol=1e-10, seed=sd)
        tg = time.perf_counter() - t
        q = do_chat_luong(A, r.U, r.s, r.Vt, None, fro2)
        tc[sd] = r.s
        ra_sd = {"so_buoc": r.so_buoc, "ly_do_dung": r.ly_do_dung, "hoi_tu": r.hoi_tu, "thoi_gian_s": round(tg, 2),
                 "phan_du": q["phan_du"], "mat_truc_giao": q["mat_truc_giao"]}
        tc[f"seed_{sd}"] = ra_sd
        ghi_log(f"  tham chieu S2 seed {sd}: {tg:.1f}s {r.so_buoc} buoc {r.ly_do_dung} phan du {q['phan_du']:.1e}")
    s_ref = tc[0]
    tham_chieu = {"thuat_toan": "S2 (GKL) co tai truc giao, tol 1e-10, tran 1000 buoc; KHONG phai S0",
                  "seed_0": tc["seed_0"], "seed_1": tc["seed_1"],
                  "lech_sigma_hai_seed": float(np.max(np.abs(tc[0] - tc[1]) / tc[0])),
                  "sigma": [float(x) for x in s_ref],
                  "nang_luong_giu_lai_k100": float(np.dot(s_ref, s_ref) / fro2),
                  "sigma100_tren_sigma1": float(s_ref[-1] / s_ref[0]),
                  "chan_eckart_young_F": float(np.sqrt(fro2 - np.dot(s_ref, s_ref)))}
    ra["tham_do_103gb"] = {"ma_tran": info, "tham_chieu": tham_chieu, "k": k, "so_tham_do_phan_tram": SO_THAM_DO}
    luu(ra)
    ra["tham_do_103gb"]["ket_qua"] = do_bo(A, k, s_ref, fro2, "tham do")
    luu(ra)


def phan_chinh(ra):
    ghi_log("== tap chinh (chinh thuc)")
    A = ma_tran_chinh_thuc("chinh")
    s0 = np.load(f"{THU_MUC}/s0_sigma.npy")
    assert s0.size == min(A.shape), (s0.size, A.shape)
    fro2 = frobenius_binh_phuong(A)
    ghi_log("ma tran", A.shape, "nnz", A.nnz)
    out = {"ma_tran": {"tap": "chinh", "che_do": "tieu_de_tom_tat", "chi_kho": True, "kich_thuoc": list(A.shape),
                       "nnz": int(A.nnz), "frobenius_binh_phuong": fro2,
                       "kiem_tra_s0": float(abs(np.dot(s0, s0) / fro2 - 1))},
           "tham_chieu": "S0 (results/svd/s0_sigma.npy, ngay 6)", "ket_qua": {}}
    ra["chinh"] = out
    for k in (100, 300):
        out["ket_qua"][f"k{k}"] = do_bo(A, k, s0, fro2, "chinh")
        luu(ra)


# --------------------------------------------------------------------------- hình

def ve(ra):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mau = {"tham_do": "#257de0", "k100": "#f47230", "k300": "#00b894"}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bo = []
    if "ket_qua" in ra.get("tham_do_103gb", {}):
        bo.append(("tham_do", "103 GB gộp (thăm dò), k = 100", ra["tham_do_103gb"]["ket_qua"]))
    for k in (100, 300):
        kq = ra.get("chinh", {}).get("ket_qua", {}).get(f"k{k}")
        if kq:
            bo.append((f"k{k}", f"tập chính (chính thức), k = {k}", kq))
    for ma, nhan, kq in bo:
        y, lo, hi = [], [], []
        for q in CAC_Q:
            th = kq[f"S3_gauss_q{q}"]["tong_hop"]["do_vuot_toi_uu"]
            y.append(100 * th["trung_binh"]); lo.append(100 * th["min"]); hi.append(100 * th["max"])
        y, lo, hi = map(np.array, (y, lo, hi))
        ax.errorbar(CAC_Q, y, yerr=[y - lo, hi - y], color=mau[ma], marker="o", ms=6, lw=2, capsize=3,
                    label=f"S3 Gauss, {nhan}")
        s6 = [v for t, v in kq.items() if t.startswith("S6")][0]["tong_hop"]["do_vuot_toi_uu"]
        ax.axhline(100 * s6["trung_binh"], color=mau[ma], lw=1, ls=":")
        duoi = ma == "tham_do"                 # nhãn đặt dưới đường để không đè nhãn k = 300
        ax.text(CAC_Q[-1], 100 * s6["trung_binh"] * (0.88 if duoi else 1.12), f"S6: {so(100 * s6['trung_binh'], n=4)}%",
                fontsize=7, color="#666666", ha="right", va="top" if duoi else "bottom")
    if bo and bo[0][0] == "tham_do":
        ax.plot([0, 1, 2, 4], [4.26, 1.07, 0.42, 0.11], ls="none", marker="x", ms=8, color="#191919",
                label="số thăm dò (đề cương 5.6j)")
    ax.set_yscale("log")
    ax.set_xlabel("số vòng luỹ thừa q")
    ax.set_ylabel("độ vượt tối ưu (%), thang log")
    ax.set_xticks(CAC_Q)
    ax.grid(True, which="major", color="#e5e5e5", lw=0.6)
    ax.set_title("S3: độ vượt tối ưu theo q (trung bình, khoảng min–max qua 5 seed);\n"
                 "đường chấm: S6 cùng ma trận (b = 20, q = 18; k = 300: b = 60)", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    dau_phay(fig)
    fig.tight_layout()
    fig.savefig(HINH, dpi=130)
    ghi_log("da ve", HINH)


def bo_sung_trung_vi(ra):
    """Không đo lại: thêm vào mỗi cấu hình trung vị của seed 0, 1, 2 (đúng thống kê của bản thăm dò, vốn in
    ``np.median`` của 3 lần chạy với ``default_rng(0..2)`` cho từng chỉ số riêng rẽ) từ ``tung_seed`` đã lưu."""
    bo = [ra["tham_do_103gb"]["ket_qua"]] + list(ra.get("chinh", {}).get("ket_qua", {}).values())
    for kq in bo:
        for v in kq.values():
            ls = [d for d in v["tung_seed"] if d["seed"] in (0, 1, 2)]
            v["tong_hop"]["trung_vi_seed_0_2"] = {
                x: float(np.median([d[x] for d in ls]))
                for x in ("do_vuot_toi_uu", "sai_so_sigma", "sigma_lech_nhieu_nhat_kieu_tham_do")}
    ghi_log("da them trung vi seed 0-2 (khong do lai)")


def main():
    if "--bo-sung-trung-vi" in sys.argv:
        with open(JSON, encoding="utf8") as f:
            ra = json.load(f)
        bo_sung_trung_vi(ra)
        luu(ra)
        return
    if "--chi-ve" in sys.argv:
        with open(JSON, encoding="utf8") as f:
            ve(json.load(f))
        return
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ghi_chu = args[0] if args else ""
    phan = args[1:] or ["tham_do", "chinh"]
    ra = {}
    if os.path.exists(JSON):
        with open(JSON, encoding="utf8") as f:
            ra = json.load(f)
    ra["may"] = {**thong_tin_may(), "ghi_chu": ghi_chu, "thoi_diem": time.strftime("%Y-%m-%d %H:%M:%S")}
    ra["mo_ta"] = __doc__.split("\n\n")[0]
    ghi_log("bat dau", phan, ghi_chu)
    if "tham_do" in phan:
        phan_tham_do(ra)
    if "chinh" in phan:
        phan_chinh(ra)
    luu(ra)
    ve(ra)
    ghi_log("xong")


if __name__ == "__main__":
    main()
