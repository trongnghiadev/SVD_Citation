"""Biểu diễn và lưu trữ ma trận (đề cương mục 4.7, hướng 1; thí nghiệm N4).

Bốn kỹ thuật, mỗi kỹ thuật so với ma trận đặc float64:

**CSR và chỉ số int32.** Ma trận thưa :math:`m\\times n` có nnz phần tử khác 0 lưu ba mảng: ``data`` (nnz giá
trị), ``indices`` (nnz chỉ số cột), ``indptr`` (:math:`m+1` vị trí đầu hàng). Với giá trị float64 và chỉ số
int32 cần :math:`8\\,\\mathrm{nnz}+4\\,\\mathrm{nnz}+4(m+1)=12\\,\\mathrm{nnz}+4(m+1)` byte (``uoc_luong_csr``),
thay vì :math:`8mn` byte của ma trận đặc. Chỉ số int64 tốn thêm :math:`4\\,\\mathrm{nnz}+4(m+1)` byte; int32
đủ khi nnz và số cột nhỏ hơn :math:`2^{31}`. ``doi_chi_so`` đổi kiểu chỉ số để đo.

**Lưu sẵn** :math:`A` **và** :math:`A^T`. ``A.T`` của một ma trận CSR là ma trận CSC (không chép); nhân
:math:`A^Ty` bằng CSC phải cộng dồn rải rác vào vector kết quả, còn CSR của :math:`A^T` (dựng một lần) đọc
liên tục từng hàng. ``src.svd.toan_tu`` đã dựng sẵn :math:`A^T` dạng CSR; N4 đo lợi ích của việc này.

**float32.** Nửa bộ nhớ, BLAS nhanh hơn; sai số làm tròn đơn vị :math:`2^{-24}\\approx6\\times10^{-8}` so với
:math:`2^{-53}\\approx1{,}1\\times10^{-16}`. ``diem_lsa_kieu`` tính điểm LSA (như ``retrieval.LSA.diem``) trong
một kiểu số cho trước, để tách ảnh hưởng của kiểu số khi lưu và chấm khỏi ảnh hưởng của kiểu số khi tính SVD.

**Nén vector tài liệu xuống int8** (``nen_int8``). Toạ độ tài liệu là các hàng :math:`d_j` (độ dài 1) của
:math:`V_k\\Sigma_k` đã chuẩn hoá. Mỗi hàng được lượng tử hoá theo thang riêng (đề cương 4.7):

.. math::

    z_j=\\operatorname{round}\\!\\Big(127\\,\\frac{d_j}{\\max_i|d_{ji}|}\\Big)\\in\\{-127,\\dots,127\\}^k,
    \\qquad c_j=\\frac{\\max_i|d_{ji}|}{127},\\qquad d_j\\approx c_jz_j .

Lưu :math:`z_j` (k byte) và :math:`c_j` (float32, 4 byte) thay cho :math:`8k` byte. Mỗi thành phần lệch tối
đa :math:`c_j/2`, nên với truy vấn :math:`\\hat q` độ dài 1, điểm lệch tối đa
:math:`|\\hat q^T(d_j-c_jz_j)|\\le\\|d_j-c_jz_j\\|\\le\\sqrt k\\,c_j/2` (``can_sai_so_int8``). Điểm nén tính bằng
:math:`c_j(\\hat q^Tz_j)` (``diem_int8``), đổi :math:`z` sang float32 theo từng khối tài liệu để không tạo bản
float đầy đủ.
"""
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import scipy.sparse as sp

NGUONG_RONG = 1e-12      # như retrieval.NGUONG_RONG_LSA
KHOI_INT8 = 4096         # số tài liệu mỗi khối khi chấm điểm int8


# --------------------------------------------------------------------------- bộ nhớ

def bo_nho_csr(A: sp.csr_matrix) -> int:
    """Số byte thật của ba mảng ``data``, ``indices``, ``indptr``."""
    return int(A.data.nbytes + A.indices.nbytes + A.indptr.nbytes)


def uoc_luong_csr(nnz: int, m: int, byte_gia_tri: int = 8, byte_chi_so: int = 4) -> int:
    """Công thức :math:`(b_v+b_i)\\,\\mathrm{nnz}+b_i(m+1)`; mặc định :math:`12\\,\\mathrm{nnz}+4(m+1)`."""
    return int((byte_gia_tri + byte_chi_so) * nnz + byte_chi_so * (m + 1))


def bo_nho_dac(m: int, n: int, byte_gia_tri: int = 8) -> int:
    """Ma trận đặc :math:`m\\times n`: :math:`b_v mn` byte."""
    return int(byte_gia_tri) * int(m) * int(n)


def doi_chi_so(A, kieu) -> sp.csr_matrix:
    """Bản CSR của ``A`` với ``indices`` và ``indptr`` kiểu ``kieu`` (``np.int32`` hoặc ``np.int64``).

    Gán thẳng hai mảng sau khi dựng, vì hàm dựng của SciPy có thể tự thu về int32 khi giá trị đủ nhỏ.
    """
    kieu = np.dtype(kieu)
    if kieu not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise ValueError("kiểu chỉ số phải là int32 hoặc int64")
    B = sp.csr_matrix(A, copy=True)
    if kieu == np.int32 and (B.nnz >= 2 ** 31 or max(B.shape) >= 2 ** 31):
        raise ValueError("ma trận quá lớn cho chỉ số int32")
    B.indices = B.indices.astype(kieu)
    B.indptr = B.indptr.astype(kieu)
    return B


# --------------------------------------------------------------------------- điểm LSA theo kiểu số

def toa_do_tai_lieu(V: np.ndarray, s: np.ndarray, kieu=np.float64) -> np.ndarray:
    """Hàng :math:`j`: :math:`\\Sigma_kv_j/\\|\\Sigma_kv_j\\|` (hàng 0 giữ 0), tính trong ``kieu``."""
    D = np.asarray(V, dtype=kieu) * np.asarray(s, dtype=kieu)
    nd = np.linalg.norm(D, axis=1, keepdims=True)
    return D / np.where(nd > 0, nd, 1).astype(kieu)


def truy_van_chuan_hoa(U: np.ndarray, Aq, kieu=np.float64) -> tuple[np.ndarray, np.ndarray]:
    """:math:`U_k^Tq/\\|U_k^Tq\\|` cho mỗi cột của ``Aq`` (từ × truy vấn), tính trong ``kieu``; và mảng bool
    truy vấn rỗng (:math:`\\|U_k^Tq\\|\\le10^{-12}\\|q\\|`, như ``retrieval.LSA.truy_van_rong``)."""
    U = np.asarray(U, dtype=kieu)
    if sp.issparse(Aq):
        Q = sp.csr_matrix(Aq.T).astype(kieu)
        Z = np.asarray(Q @ U)
        nq = np.sqrt(np.asarray(Q.multiply(Q).sum(axis=1)).ravel())
    else:
        Q = np.asarray(Aq, dtype=kieu).T
        Z = Q @ U
        nq = np.linalg.norm(Q, axis=1)
    nz = np.linalg.norm(Z, axis=1)
    rong = nz <= NGUONG_RONG * nq
    Z = np.where(rong[:, None], 0, Z / np.where(nz > 0, nz, 1)[:, None]).astype(kieu, copy=False)
    return Z, rong


def diem_lsa_kieu(U: np.ndarray, s: np.ndarray, V: np.ndarray, Aq, kieu=np.float64) -> tuple[np.ndarray, np.ndarray]:
    """Điểm cosine LSA (``số truy vấn × số tài liệu``) và truy vấn rỗng, mọi phép tính trong ``kieu``.

    Với ``kieu=np.float64`` cho cùng kết quả với ``retrieval.LSA(U, s, V).diem(Aq)`` (tới sai số làm tròn).
    """
    Z, rong = truy_van_chuan_hoa(U, Aq, kieu)
    return Z @ toa_do_tai_lieu(V, s, kieu).T, rong


# --------------------------------------------------------------------------- nén int8

def nen_int8(D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lượng tử hoá từng hàng: ``z = round(127·d/max|d|)`` (int8) và thang ``c = max|d|/127`` (float32).

    Hàng toàn 0 cho ``z = 0``, ``c = 0``.
    """
    D = np.asarray(D, dtype=np.float64)
    M = np.abs(D).max(axis=1)
    c = M / 127.0
    Z = np.rint(D / np.where(M > 0, c, 1.0)[:, None])
    return np.clip(Z, -127, 127).astype(np.int8), c.astype(np.float32)


def giai_nen_int8(Z: np.ndarray, c: np.ndarray) -> np.ndarray:
    """:math:`c_jz_j` (float32)."""
    return Z.astype(np.float32) * np.asarray(c, dtype=np.float32)[:, None]


def can_sai_so_int8(c: np.ndarray, k: int) -> np.ndarray:
    """Cận trên lý thuyết của độ lệch điểm cosine do nén, cho từng tài liệu: :math:`\\sqrt k\\,c_j/2`
    (cộng thêm phần làm tròn float32 của thang, không đáng kể)."""
    return np.sqrt(k) * np.asarray(c, dtype=np.float64) / 2.0


def diem_int8(Qn: np.ndarray, Z: np.ndarray, c: np.ndarray, khoi: int = KHOI_INT8) -> np.ndarray:
    """Điểm :math:`c_j(\\hat q^Tz_j)` cho truy vấn đã chuẩn hoá ``Qn`` (truy vấn × k), tính float32 theo khối
    ``khoi`` tài liệu; trả ``số truy vấn × số tài liệu`` (float32)."""
    Qn = np.asarray(Qn, dtype=np.float32)
    n = Z.shape[0]
    S = np.empty((Qn.shape[0], n), dtype=np.float32)
    c = np.asarray(c, dtype=np.float32)
    for a in range(0, n, khoi):
        b = min(n, a + khoi)
        S[:, a:b] = (Qn @ Z[a:b].astype(np.float32).T) * c[a:b]
    return S


def bo_nho_vector_tai_lieu(n: int, k: int) -> dict:
    """Số byte của toạ độ tài liệu :math:`n\\times k` ở float64, float32 và int8 (kèm thang float32)."""
    return {"float64": 8 * n * k, "float32": 4 * n * k, "int8_kem_thang": n * k + 4 * n}


# --------------------------------------------------------------------------- đo thời gian

def do_thoi_gian(f: Callable[[], object], so_lan: int = 21, khoi_dong: int = 2) -> dict:
    """Chạy ``f`` ``khoi_dong`` lần không tính, rồi ``so_lan`` lần; trả trung vị, min, max (giây)."""
    for _ in range(khoi_dong):
        f()
    t = []
    for _ in range(so_lan):
        t0 = time.perf_counter()
        f()
        t.append(time.perf_counter() - t0)
    a = np.asarray(t)
    return {"trung_vi": float(np.median(a)), "min": float(a.min()), "max": float(a.max()), "so_lan": so_lan}


def chong_lan(X: np.ndarray, Y: np.ndarray, k: int) -> np.ndarray:
    """Tỉ lệ chung của top ``k`` hai bảng xếp hạng (mỗi hàng một truy vấn, ``-1`` là chỗ trống): :math:`|X_k\\cap Y_k|/k`."""
    ra = np.empty(X.shape[0])
    for i in range(X.shape[0]):
        a, b = set(X[i, :k][X[i, :k] >= 0]), set(Y[i, :k][Y[i, :k] >= 0])
        ra[i] = len(a & b) / k
    return ra
