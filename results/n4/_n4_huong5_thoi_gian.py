"""N4, hướng 5 – thời gian và bộ nhớ: nhớ đệm stemming; feature hashing so với từ điển (đề cương 4.7, 5.6d).

Chỉ đo thời gian, bộ nhớ trên **kho** của cấu hình khoá (tiêu đề kèm tóm tắt); không tính chỉ số truy hồi.

1. ``stemming``. Đầu vào của bước 5 là mọi token còn lại sau bước 4. So: gọi Snowball từng token
   (``goc_tung_token``), nhớ đệm bắt đầu trống (``goc_co_dem``, xoá đệm trước mỗi lần đo: cách của mã khoá khi chạy
   lần đầu) và nhớ đệm đã đầy (chạy lại trong cùng tiến trình). Đo cả bước 1–5 (``tien_xu_ly_tai_lieu``) và cả bảy
   bước (``TienXuLy.hoc``), có và không đệm. Kiểm hai cách cho cùng danh sách từ.
   Bộ nhớ của bộ đệm: ``tracemalloc`` khi nạp mọi token vào đệm trống, mỗi token là một chuỗi mới (nên khoá của
   bảng cũng được tính). Bộ nhớ của danh sách kết quả: danh sách cộng các đối tượng chuỗi **khác nhau** trong đó;
   có đệm thì các lần lặp dùng chung một chuỗi.
2. ``dung_ma_tran``. Từ danh sách từ sau bước 5 đến ma trận tf×idf:

   - ``tu_dien``: đếm df, chọn từ vựng, lập bảng, đếm tf, trọng số (bản khoá);
   - ``bam_*``: băm từng token, đếm tf, trọng số (``TfIdfBam.hoc``), không lọc và lọc theo ô;
   - cặp của scikit-learn, chỉ đếm tf: ``CountVectorizer`` và ``FeatureHasher`` (vòng lặp Cython).

3. ``bo_nho``: từ điển (bảng ``{từ: hàng}`` cùng chuỗi; bảng đếm df tạm thời), ma trận CSR, mảng idf, :math:`U_k`.
4. ``svd``: S2 (thuật toán khoá) ở *k* = 100 trên các ma trận đó sau khi bỏ hàng 0, hàm băm seed 0.

Mỗi vòng chạy mọi việc một lần theo thứ tự xáo riêng (``src.do_luong.thu_tu_xao``); trung vị, min, max trên
``SO_VONG`` vòng sau một vòng khởi động bỏ đi. 4 luồng BLAS.

Chạy: ``sh results/n4/_chay_ngay17.sh n4 "<ghi chú máy>" results/n4/_n4_huong5_thoi_gian.py chinh`` (rồi
``mo_rong``). Ghi ``results/n4/huong5_thoi_gian.json``, ``_n4_huong5_thoi_gian.log``.
"""
import argparse
import gc
import importlib.util
import json
import os
import sys
import time
import tracemalloc
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "results/svd")
from sklearn.feature_extraction import FeatureHasher  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402

from src import bam_tu as bt  # noqa: E402
from src import do_luong as dl  # noqa: E402
from src import luu_tru as lt  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src import svd as sv  # noqa: E402
from src.weighting import TfIdf  # noqa: E402

THU_MUC = "results/n4"
JSON = f"{THU_MUC}/huong5_thoi_gian.json"
LOG = f"{THU_MUC}/_n4_huong5_thoi_gian.log"
SO_VONG = 7
SO_VONG_SVD = 5
CAC_B = (12, 14, 16, 18)
MIB = 2 ** 20
LOC = (pp.DF_TOI_THIEU, pp.TI_LE_DF_TOI_DA_TOM_TAT)

_spec = importlib.util.spec_from_file_location("n4h5", "results/n4/_n4_huong5_chat_luong.py")
h5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h5)
h3, r4 = h5.h3, h5.r4


def ghi_log(*a):
    h5.ghi_log(*a, log=LOG)


def giu_nguyen(x):
    return x


def do_xen_ke(viec, so_vong, ten_nhom):
    """``viec``: ``{tên: hàm}``. Một vòng khởi động, rồi ``so_vong`` vòng xáo thứ tự; trả trung vị, min, max (giây)."""
    t = defaultdict(list)
    for i, vong in enumerate(dl.thu_tu_xao(list(viec), so_vong + 1, seed=0)):
        for ten in vong:
            gc.collect()
            dl.cho_lang()
            x, _, kq = dl.do_mot_lan(viec[ten])
            del kq
            if i:
                t[ten].append(x)
        ghi_log("  ", ten_nhom, "vòng", i, "/", so_vong)
    ra = {ten: h3.thoi_gian(t[ten]) for ten in viec}
    for ten in viec:
        ra[ten]["cac_lan"] = [r4(x) for x in t[ten]]
        ghi_log("    ", ten, {x: v for x, v in ra[ten].items() if x != "cac_lan"})
    return ra


def bo_nho_giu_lai(f):
    """(byte còn giữ sau ``f()``, byte đỉnh) theo ``tracemalloc``, kết quả của ``f`` được giữ đến khi đọc số."""
    gc.collect()
    tracemalloc.start()
    try:
        kq = f()
        gc.collect()
        con, dinh = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    del kq
    return con, dinh


def kich_thuoc_ds(ds):
    """Byte của danh sách và của các đối tượng chuỗi khác nhau (theo ``id``) nó trỏ tới."""
    return sys.getsizeof(ds) + sum(sys.getsizeof(x) for x in {id(x): x for x in ds}.values())


# --------------------------------------------------------------------------- 1. stemming

def phan_stemming(kho):
    token = [w for a, b in zip(kho.tieu_de, kho.tom_tat) for s in (a, b)
             for w in pp.tach_tu(pp.lam_sach(s)) if w not in pp.TU_DUNG]
    khac = len(set(token))
    a, b = bt.goc_tung_token(token), bt.goc_co_dem(token)
    tt = pp.goc_tu.cache_info()
    ra = {"so_token": len(token), "so_tu_khac_nhau": khac, "so_goc_khac_nhau": len(set(a)),
          "cung_chuoi": a == b == [w for x in kho.tu_kho for w in x], "trung_dem": tt.hits, "truot_dem": tt.misses,
          "ti_le_trung": round(tt.hits / len(token), 5)}
    if not ra["cung_chuoi"] or tt.misses != khac:
        raise SystemExit("hai cách stemming cho kết quả khác nhau")
    del a, b

    def buoc_1_5():
        return [pp.tien_xu_ly_tai_lieu(x, y, "tieu_de_tom_tat") for x, y in zip(kho.tieu_de, kho.tom_tat)]

    def bay_buoc():
        return pp.TienXuLy("tieu_de_tom_tat", ti_le_df_toi_da=pp.TI_LE_DF_TOI_DA_TOM_TAT).hoc(kho.tieu_de, kho.tom_tat)

    def khong(f):
        def g():
            with bt.khong_dem():
                return f()
        return g

    def lanh(f):
        def g():
            pp.goc_tu.cache_clear()
            return f()
        return g

    with bt.khong_dem():
        x = bay_buoc()
    y = bay_buoc()
    ra["bay_buoc_cung_ket_qua"] = x.tu_kho == y.tu_kho == [[w for w in z if w in y.chi_so] for z in kho.tu_kho] and \
        x.tu_vung == y.tu_vung == kho.tu_vung
    if not ra["bay_buoc_cung_ket_qua"]:
        raise SystemExit("bảy bước cho kết quả khác nhau")
    del x, y

    def dem_nong():
        return bt.goc_co_dem(token, xoa_dem=False)

    ra["thoi_gian_s"] = do_xen_ke({
        "buoc5_tung_token": lambda: bt.goc_tung_token(token),
        "buoc5_dem_lanh": lambda: bt.goc_co_dem(token),
        "buoc1_5_tung_token": khong(buoc_1_5), "buoc1_5_dem_lanh": lanh(buoc_1_5),
        "buoc1_7_tung_token": khong(bay_buoc), "buoc1_7_dem_lanh": lanh(bay_buoc)}, SO_VONG, "stemming")
    # Đệm đã đầy: đo riêng, ngay sau khi nạp (không xen kẽ được vì các việc khác xoá đệm).
    bt.goc_co_dem(token)
    ra["thoi_gian_s"]["buoc5_dem_day"] = {**h3.thoi_gian([dl.do_mot_lan(dem_nong)[0] for _ in range(SO_VONG)]),
                                          "ghi_chu": "đo riêng sau các vòng xen kẽ"}
    t = {x: v["trung_vi"] for x, v in ra["thoi_gian_s"].items()}
    ra["nhanh_hon"] = {x: r4(t[f"{x}_tung_token"] / t[f"{x}_dem_lanh"]) for x in ("buoc5", "buoc1_5", "buoc1_7")}
    ra["phan_stemming_trong_buoc1_7_khong_dem"] = r4(t["buoc5_tung_token"] / t["buoc1_7_tung_token"])

    def nap_dem():
        pp.goc_tu.cache_clear()
        for w in token:
            pp.goc_tu(w.encode().decode())       # chuỗi mới: chỉ bộ đệm giữ nó

    dem, _ = bo_nho_giu_lai(nap_dem)
    khong_d, co_d = kich_thuoc_ds(bt.goc_tung_token(token)), kich_thuoc_ds(bt.goc_co_dem(token))
    ra["bo_nho_MiB"] = {"bo_dem": round(dem / MIB, 2), "byte_moi_muc": round(dem / khac),
                        "danh_sach_ket_qua_tung_token": round(khong_d / MIB, 2),
                        "danh_sach_ket_qua_co_dem": round(co_d / MIB, 2)}
    ghi_log("  stemming", {x: ra[x] for x in ra if x != "thoi_gian_s"})
    return ra


# --------------------------------------------------------------------------- 2–3. dựng ma trận, bộ nhớ

def phan_ma_tran(kho):
    tu, n = kho.tu_kho, kho.n

    def tu_dien(loc=True):
        df = pp.dem_df(tu)
        tv = pp.chon_tu_vung(df, n, *LOC) if loc else sorted(df)
        return TfIdf().hoc(tu, tv)

    viec = {"tu_dien": tu_dien, "tu_dien_khong_loc": lambda: tu_dien(False)}
    for b in CAC_B:
        viec[f"bam_khong_loc_2^{b}"] = lambda b=b: bt.TfIdfBam().hoc(tu, 2 ** b, 0)
        viec[f"bam_loc_o_2^{b}"] = lambda b=b: bt.TfIdfBam().hoc(tu, 2 ** b, 0, LOC)
    viec["sklearn_CountVectorizer_loc"] = lambda: CountVectorizer(
        analyzer=giu_nguyen, min_df=LOC[0], max_df=LOC[1], dtype=np.float64).fit_transform(tu)
    for b in (14, 18):
        viec[f"sklearn_FeatureHasher_2^{b}"] = lambda b=b: FeatureHasher(
            n_features=2 ** b, input_type="string", alternate_sign=False).transform(tu)
    ra = {"thoi_gian_s": do_xen_ke(viec, SO_VONG, "dựng ma trận")}
    t = {x: v["trung_vi"] for x, v in ra["thoi_gian_s"].items()}
    ra["he_so_so_voi_tu_dien"] = {x: r4(t["tu_dien"] / t[x]) for x in t if not x.startswith("sklearn")}
    ra["he_so_sklearn"] = {x: r4(t["sklearn_CountVectorizer_loc"] / t[x]) for x in t if "FeatureHasher" in x}

    # Bộ nhớ: từ điển cần giữ khi phục vụ truy vấn, bảng đếm df chỉ cần khi dựng.
    def bang(tv):
        return lambda: {w.encode().decode(): i for i, w in enumerate(tv)}

    def dem():
        c = {}
        for x in tu:
            for w in set(x):
                c[w] = c.get(w, 0) + 1
        return {w.encode().decode(): v for w, v in c.items()}

    m0, m1 = tu_dien(), tu_dien(False)
    k = max(kho.kL1, kho.kH2)

    def dong(m, so_hang, tu_dien_byte):
        return {"so_hang": so_hang, "so_hang_khac_0": int((m.df > 0).sum()), "nnz": int(m.A.nnz),
                "tu_dien_MiB": round(tu_dien_byte / MIB, 3), "ma_tran_A_csr_MiB": round(lt.bo_nho_csr(m.A) / MIB, 3),
                "idf_MiB": round(8 * so_hang / MIB, 3), f"U_k{k}_MiB": round(8 * so_hang * k / MIB, 1),
                f"U_k{k}_bo_hang_0_MiB": round(8 * int((m.df > 0).sum()) * k / MIB, 1)}

    ra["bo_nho"] = {"tu_dien": dong(m0, len(m0.tu_vung), bo_nho_giu_lai(bang(m0.tu_vung))[0]),
                    "tu_dien_khong_loc": dong(m1, len(m1.tu_vung), bo_nho_giu_lai(bang(m1.tu_vung))[0]),
                    "bang_dem_df_tam_MiB": round(bo_nho_giu_lai(dem)[0] / MIB, 3)}
    for b in CAC_B:
        for ten, ld in (("bam_khong_loc", None), ("bam_loc_o", LOC)):
            ra["bo_nho"][f"{ten}_2^{b}"] = dong(bt.TfIdfBam().hoc(tu, 2 ** b, 0, ld), 2 ** b, 0)
    for x, v in ra["bo_nho"].items():
        ghi_log("  bộ nhớ", x, v)
    return ra


# --------------------------------------------------------------------------- 4. SVD

def phan_svd(kho, k=100):
    tu, n = kho.tu_kho, kho.n
    mh = {"tu_dien": TfIdf().hoc(tu, kho.tu_vung).A, "tu_dien_khong_loc": TfIdf().hoc(tu, sorted(kho.df)).A}
    for b in CAC_B:
        mh[f"bam_khong_loc_2^{b}"] = bt.TfIdfBam().hoc(tu, 2 ** b, 0).A
        mh[f"bam_loc_o_2^{b}"] = bt.TfIdfBam().hoc(tu, 2 ** b, 0, LOC).A
    mh = {x: A[bt.hang_khac_0(A)] for x, A in mh.items()}
    buoc = {}

    def s2(ten):
        def f():
            A = mh[ten]
            r = sv.golub_kahan_lanczos(A, k, so_buoc_toi_da=min(min(A.shape), 3200), tol=1e-8, seed=0, kiem_tra_moi=50)
            buoc[ten] = int(r.so_buoc)
            return r
        return f

    t = do_xen_ke({x: s2(x) for x in mh}, SO_VONG_SVD, f"S2 k={k}")
    return {"k": k, "thuat_toan": "S2, tol 1e-8, seed 0, bỏ hàng 0", "thoi_gian_s": t, "so_buoc": buoc,
            "kich_thuoc": {x: list(A.shape) for x, A in mh.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tap", choices=("chinh", "mo_rong"))
    ap.add_argument("ghi_chu", nargs="?", default="")
    a = ap.parse_args()
    t0 = time.time()
    n1m = h5._nap("n1", "results/n1/_do_n1.py")
    kho = h5.nap_kho(a.tap)
    ghi_log("====", a.tap)
    ra = {"may": n1m.thong_tin_day_du(a.ghi_chu), "so_vong": SO_VONG, "so_vong_svd": SO_VONG_SVD}
    ra["stemming"] = phan_stemming(kho)
    ra["dung_ma_tran"] = phan_ma_tran(kho)
    ra["svd"] = phan_svd(kho)
    ra["thoi_gian_chay_s"] = round(time.time() - t0, 1)
    tong = json.load(open(JSON, encoding="utf8")) if os.path.exists(JSON) else {}
    tong["ghi_chu"] = "chỉ kho tài liệu; không dùng truy vấn hay nhãn"
    tong[a.tap] = ra
    h3.luu(tong, JSON)
    ghi_log("xong", a.tap, ra["thoi_gian_chay_s"], "s")


if __name__ == "__main__":
    main()
