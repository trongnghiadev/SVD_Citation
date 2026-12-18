"""Phân tích tương ứng (correspondence analysis, CA) thay cho LSA: CA1 (một mình) và CA2 (kết hợp BM25)
(đề cương mục 4.11, 5.1; checklist ngày 14).

**Ma trận.** Theo đề cương, :math:`F` là ma trận **tài liệu × từ** không âm (ở đây là số đếm thô, như thăm dò
mục 5.6h), :math:`P=F/\\sum F`, :math:`r=P\\mathbf 1` (tổng hàng, khối lượng của tài liệu) và
:math:`c=P^T\\mathbf 1` (tổng cột, khối lượng của từ). Ma trận cần phân tích là

.. math::

    S=D_r^{-1/2}\\,(P-rc^T)\\,D_c^{-1/2}\\approx U_k\\Sigma_kV_k^T .

:math:`S` **đặc** (mọi phần tử của :math:`rc^T` khác 0) nhưng phần bị trừ có hạng 1. Đặt
:math:`T=D_r^{-1/2}PD_c^{-1/2}` (thưa, cùng mẫu phần tử khác 0 với :math:`F`). Vì
:math:`D_r^{-1/2}rc^TD_c^{-1/2}=\\sqrt r\\sqrt c^{\\,T}`:

.. math::

    Sx=Tx-\\sqrt r\\,(\\sqrt c^{\\,T}x),\\qquad S^Ty=T^Ty-\\sqrt c\\,(\\sqrt r^{\\,T}y),

mỗi phép nhân tốn :math:`O(\\mathrm{nnz}(F)+m+n)` thay vì :math:`O(mn)`, và không bao giờ dựng :math:`S`
(``toan_tu_ca``). S2 (``svd.golub_kahan_lanczos``) chỉ cần hai phép nhân này, nên nhận thẳng toán tử
(``svd.ToanTu``, tham số hàm nhân ma trận chuẩn bị ở ngày 7).

**Nghiệm tầm thường.** :math:`T` có giá trị kỳ dị lớn nhất bằng 1 với cặp vector :math:`(\\sqrt r,\\sqrt c)`:
:math:`T\\sqrt c=D_r^{-1/2}P\\mathbf 1=D_r^{-1/2}r=\\sqrt r` và tương tự :math:`T^T\\sqrt r=\\sqrt c`. Cặp này
chỉ phản ánh khối lượng (độ dài tài liệu, độ phổ biến của từ), không mang thông tin chủ đề. :math:`S=T-\\sqrt
r\\sqrt c^{\\,T}` là :math:`T` đã trừ **đúng** thành phần đó (giảm phổ, deflation); các cặp kỳ dị còn lại của
:math:`T` vẫn là của :math:`S` và trực giao với :math:`\\sqrt r,\\sqrt c`.

**Toạ độ tài liệu** (toạ độ chính, principal coordinates): :math:`D_r^{-1/2}U_k\\Sigma_k`.

**Truy vấn** :math:`q` (vector đếm trên từ vựng của kho) là một *hàng bổ sung*: hồ sơ hàng
:math:`\\tilde q=q/\\sum_jq_j` chiếu lên toạ độ chuẩn của từ :math:`D_c^{-1/2}V_k`:

.. math::

    f_q=\\frac{q}{\\sum_jq_j}\\,D_c^{-1/2}V_k .

Đây là công thức chuyển (transition formula) của CA: áp cho chính hồ sơ của tài liệu :math:`i` của kho thì cho
lại đúng toạ độ chính của nó, vì
:math:`(P_{i\\cdot}/r_i)D_c^{-1/2}V_k=r_i^{-1/2}(S_{i\\cdot}V_k)+\\sqrt c^{\\,T}V_k=r_i^{-1/2}U_{ik}\\Sigma_k`
(số hạng :math:`\\sqrt c^{\\,T}V_k=0` do trực giao). Vì vậy truy vấn và tài liệu nằm trong cùng hệ toạ độ,
**không** cần căn giữa :math:`\\tilde q` và không nhân thêm :math:`\\Sigma_k` cho truy vấn (khác LSA ở mục 4.5:
ở đó toạ độ tài liệu :math:`\\Sigma_kv_j` và truy vấn :math:`U_k^Tq` cũng là một cặp nhất quán). Độ tương tự là
**cosine** giữa :math:`f_q` và toạ độ tài liệu, như LSA (đề cương mục 4.11).

**Truy vấn rỗng**: :math:`\\sum q=0` (không có từ nào trong từ vựng) hoặc
:math:`\\|f_q\\|\\le` ``NGUONG_RONG_CA``:math:`\\cdot\\|\\tilde qD_c^{-1/2}\\|`. Điểm bằng 0 ở mọi tài liệu.

**Hàng hoặc cột 0.** :math:`r_i=0` (tài liệu không còn từ nào) hay :math:`c_j=0` (từ không có trong kho) làm
:math:`D^{-1/2}` không xác định; quy ước :math:`D^{-1/2}` bằng 0 ở đó, tức hàng hoặc cột tương ứng của
:math:`S` bằng 0. Kho thật sau bước 7 không có hàng 0 (mỗi tài liệu còn ít nhất 2 từ) và mọi từ của từ vựng
có :math:`df\\ge2`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from src import svd as sv

SEED_CA = 0              # seed vector khởi đầu của S2, như LSA
NGUONG_RONG_CA = 1e-12


def _can_nghich(x: np.ndarray) -> np.ndarray:
    """:math:`x^{-1/2}` từng phần tử, quy ước 0 khi :math:`x=0`."""
    x = np.asarray(x, dtype=np.float64)
    ra = np.zeros_like(x)
    d = x > 0
    ra[d] = 1.0 / np.sqrt(x[d])
    return ra


@dataclass(frozen=True)
class ThanhPhanCA:
    """Các đại lượng của CA tính một lần từ :math:`F` (tài liệu × từ).

    ``T`` = :math:`D_r^{-1/2}PD_c^{-1/2}` (CSR, :math:`n\\times m`), ``Tt`` = :math:`T^T` (CSR), ``r``, ``c``
    (tổng hàng, tổng cột của :math:`P`), ``sr`` = :math:`\\sqrt r`, ``sc`` = :math:`\\sqrt c`, ``ir`` =
    :math:`r^{-1/2}`, ``ic`` = :math:`c^{-1/2}` (0 ở chỗ khối lượng bằng 0), ``tong`` = :math:`\\sum F`.
    """
    T: sp.csr_matrix
    Tt: sp.csr_matrix
    r: np.ndarray
    c: np.ndarray
    sr: np.ndarray
    sc: np.ndarray
    ir: np.ndarray
    ic: np.ndarray
    tong: float


def thanh_phan_ca(F) -> ThanhPhanCA:
    """Tính :math:`P, r, c` và :math:`T=D_r^{-1/2}PD_c^{-1/2}` dạng thưa từ ma trận đếm ``F`` (tài liệu × từ).

    ``F`` phải không âm và có tổng dương. Không tạo ma trận đặc nào cỡ :math:`n\\times m`.
    """
    F = sp.csr_matrix(F, dtype=np.float64)
    if F.nnz and F.data.min() < 0:
        raise ValueError("F phải không âm")
    tong = float(F.sum())
    if not tong > 0:
        raise ValueError("F phải có tổng dương")
    P = F / tong
    r = np.asarray(P.sum(axis=1)).ravel()
    c = np.asarray(P.sum(axis=0)).ravel()
    ir, ic = _can_nghich(r), _can_nghich(c)
    T = (sp.diags(ir) @ P @ sp.diags(ic)).tocsr()
    T.sort_indices()
    return ThanhPhanCA(T=T, Tt=T.T.tocsr(), r=r, c=c, sr=np.sqrt(r), sc=np.sqrt(c), ir=ir, ic=ic, tong=tong)


def toan_tu_ca(tp: ThanhPhanCA) -> sv.ToanTu:
    """Toán tử :math:`S` (:math:`n\\times m`) chỉ qua phép nhân, không dựng :math:`S`.

    ``matvec``: :math:`Sx=Tx-\\sqrt r(\\sqrt c^{\\,T}x)`; ``rmatvec``: :math:`S^Ty=T^Ty-\\sqrt c(\\sqrt r^{\\,T}y)`;
    ``matmat``/``rmatmat``: cùng công thức cho khối nhiều cột (số hạng hạng 1 là tích ngoài
    :math:`\\sqrt r\\,(\\sqrt c^{\\,T}X)`).
    """
    T, Tt, sr, sc = tp.T, tp.Tt, tp.sr, tp.sc

    def mv(x):
        x = np.asarray(x, dtype=np.float64).ravel()
        return T @ x - sr * (sc @ x)

    def rmv(y):
        y = np.asarray(y, dtype=np.float64).ravel()
        return Tt @ y - sc * (sr @ y)

    def mm(X):
        X = np.asarray(X, dtype=np.float64)
        return T @ X - np.outer(sr, sc @ X)

    def rmm(Y):
        Y = np.asarray(Y, dtype=np.float64)
        return Tt @ Y - np.outer(sc, sr @ Y)

    return sv.ToanTu(tuple(T.shape), mv, rmv, np.dtype(np.float64), mm, rmm)


def ma_tran_ca_dac(F) -> np.ndarray:
    """:math:`S` dạng **đặc**, tính thẳng từ định nghĩa :math:`D_r^{-1/2}(P-rc^T)D_c^{-1/2}` (chỉ để kiểm tra
    trên ma trận nhỏ; ở tập mở rộng ma trận này cần vài GB)."""
    Fd = F.toarray() if sp.issparse(F) else np.asarray(F, dtype=np.float64)
    P = Fd / Fd.sum()
    r, c = P.sum(axis=1), P.sum(axis=0)
    return _can_nghich(r)[:, None] * (P - np.outer(r, c)) * _can_nghich(c)[None, :]


@dataclass
class CA:
    """Không gian CA *k* chiều của một kho: :math:`S\\approx U_k\\Sigma_kV_k^T` (đề cương mục 4.11).

    ``U`` (:math:`n\\times k`, một hàng mỗi tài liệu), ``s`` (giảm dần), ``V`` (:math:`m\\times k`, một hàng
    mỗi từ), ``ic`` = :math:`c^{-1/2}` và ``ir`` = :math:`r^{-1/2}` của kho, ``thong_tin`` để ghi log.
    Xem docstring của module cho công thức toạ độ, truy vấn và độ tương tự.
    """
    U: np.ndarray
    s: np.ndarray
    V: np.ndarray
    ir: np.ndarray
    ic: np.ndarray
    thong_tin: dict = field(default_factory=dict)

    def __post_init__(self):
        self.U = np.ascontiguousarray(self.U, dtype=np.float64)
        self.s = np.asarray(self.s, dtype=np.float64).ravel()
        self.V = np.ascontiguousarray(self.V, dtype=np.float64)
        k = self.s.size
        if self.U.shape[1] != k or self.V.shape[1] != k:
            raise ValueError("U, s, V phải có cùng số chiều k")
        if self.U.shape[0] != self.ir.size or self.V.shape[0] != self.ic.size:
            raise ValueError("ir phải có một giá trị mỗi tài liệu, ic một giá trị mỗi từ")
        if k and (np.any(self.s <= 0) or np.any(np.diff(self.s) > 0)):
            raise ValueError("s phải dương và giảm dần")
        D = self.toa_do_tai_lieu()
        nd = np.linalg.norm(D, axis=1, keepdims=True)
        self._D = D / np.where(nd > 0, nd, 1.0)
        self._G = self.ic[:, None] * self.V          # toạ độ chuẩn của từ D_c^{-1/2} V_k

    @property
    def k(self) -> int:
        return int(self.s.size)

    @classmethod
    def hoc(cls, F, k: int, seed: int = SEED_CA, tol: float = sv.TOL_S2_MAC_DINH,
            so_buoc_toi_da: int | None = None, kiem_tra_moi: int = sv.KIEM_TRA_MOI,
            thuat_toan: str = "S2") -> "CA":
        """SVD rút gọn hạng ``k`` của :math:`S` cho ma trận đếm ``F`` (**tài liệu × từ, chỉ kho**).

        ``thuat_toan="S2"``: Golub–Kahan–Lanczos trên ``toan_tu_ca`` (không dựng :math:`S`), cùng tiêu chí
        dừng như LSA. ``"S0"``: SVD đặc của ``ma_tran_ca_dac`` (chỉ cho ma trận nhỏ, để kiểm tra).
        """
        tp = thanh_phan_ca(F)
        tt = {"thuat_toan": thuat_toan, "seed": seed, "k": k, "kich_thuoc": list(tp.T.shape),
              "nnz": int(tp.T.nnz), "tong_F": tp.tong}
        if thuat_toan == "S2":
            r = sv.golub_kahan_lanczos(toan_tu_ca(tp), k, so_buoc_toi_da=so_buoc_toi_da, tol=tol, seed=seed,
                                       kiem_tra_moi=kiem_tra_moi)
            tt.update(tol=tol, kiem_tra_moi=kiem_tra_moi, so_buoc=r.so_buoc, hoi_tu=r.hoi_tu,
                      ly_do_dung=r.ly_do_dung, phan_du_max_tuong_doi=float(r.phan_du_uoc_luong.max() / r.s[0]))
            U, s, Vt = r.U, r.s, r.Vt
        elif thuat_toan == "S0":
            U, s, Vt = sv.s0_tham_chieu(ma_tran_ca_dac(F))
            U, s, Vt = U[:, :k], s[:k], Vt[:k]
        else:
            raise ValueError(f"thuật toán không hỗ trợ: {thuat_toan!r}")
        if s.size < k:
            raise RuntimeError(f"chỉ tính được {s.size} < k = {k} bộ ba")
        return cls(U, s, Vt.T, tp.ir, tp.ic, tt)

    def cat(self, k: int) -> "CA":
        """Không gian của ``k`` bộ ba đầu."""
        if not 1 <= k <= self.k:
            raise ValueError(f"k phải nằm trong [1, {self.k}]")
        return CA(self.U[:, :k], self.s[:k], self.V[:, :k], self.ir, self.ic,
                  {**self.thong_tin, "cat_tu_k": self.k, "k": k})

    def toa_do_tai_lieu(self) -> np.ndarray:
        """Toạ độ chính của tài liệu :math:`D_r^{-1/2}U_k\\Sigma_k` (:math:`n\\times k`)."""
        return self.ir[:, None] * self.U * self.s

    def _ho_so(self, Fq) -> tuple[np.ndarray | sp.csr_matrix, np.ndarray]:
        """Hồ sơ :math:`q/\\sum q` của từng truy vấn (``Fq``: số truy vấn × số từ) và tổng :math:`\\sum q`."""
        if Fq.shape[1] != self.V.shape[0]:
            raise ValueError("số cột của Fq phải bằng số từ của kho")
        tong = np.asarray(Fq.sum(axis=1)).ravel().astype(np.float64)
        he = np.where(tong > 0, 1.0 / np.where(tong > 0, tong, 1.0), 0.0)
        if sp.issparse(Fq):
            return sp.diags(he) @ sp.csr_matrix(Fq, dtype=np.float64), tong
        return np.asarray(Fq, dtype=np.float64) * he[:, None], tong

    def chieu_truy_van(self, Fq) -> np.ndarray:
        """:math:`f_q=\\dfrac{q}{\\sum q}D_c^{-1/2}V_k` cho mỗi hàng của ``Fq`` (số truy vấn × số từ, số đếm)."""
        H, _ = self._ho_so(Fq)
        return np.asarray(H @ self._G)

    def truy_van_rong(self, Fq) -> np.ndarray:
        """Mảng bool: :math:`\\sum q=0` hoặc :math:`\\|f_q\\|\\le` ``NGUONG_RONG_CA``:math:`\\cdot\\|\\tilde q D_c^{-1/2}\\|`."""
        H, tong = self._ho_so(Fq)
        Z = np.asarray(H @ self._G)
        Hc = H @ sp.diags(self.ic) if sp.issparse(H) else H * self.ic
        nh = np.sqrt(np.asarray(Hc.multiply(Hc).sum(axis=1)).ravel()) if sp.issparse(Hc) \
            else np.linalg.norm(Hc, axis=1)
        return (tong <= 0) | (np.linalg.norm(Z, axis=1) <= NGUONG_RONG_CA * nh)

    def diem(self, Fq) -> np.ndarray:
        """Cosine giữa :math:`f_q` và toạ độ chính của tài liệu: ``số truy vấn × số tài liệu``; truy vấn rỗng
        cho hàng 0."""
        Z = self.chieu_truy_van(Fq)
        nz = np.linalg.norm(Z, axis=1, keepdims=True)
        rong = self.truy_van_rong(Fq)
        Z = np.where(rong[:, None], 0.0, Z / np.where(nz > 0, nz, 1.0))
        return Z @ self._D.T
