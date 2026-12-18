"""SVD rút gọn cho LSA: nghiệm tham chiếu S0, lặp không gian con S1, Golub–Kahan–Lanczos S2, SVD ngẫu nhiên S3,
Block Krylov S6 và các chỉ số chất lượng (đề cương 4.3–4.4, 4.12, 5.2).

Quy ước như ``src/weighting.py``: :math:`A` cỡ :math:`m \\times n`, hàng là từ, cột là tài liệu. Kết quả
một thuật toán là bộ ba :math:`(\\tilde U, \\tilde\\sigma, \\tilde V^T)` với :math:`\\tilde U` cỡ
:math:`m \\times k`, :math:`\\tilde\\sigma` giảm dần, :math:`\\tilde V^T` cỡ :math:`k \\times n`, sao cho
:math:`\\tilde A_k = \\tilde U\\,\\mathrm{diag}(\\tilde\\sigma)\\,\\tilde V^T`.

**S0 (nghiệm tham chiếu).** SVD đặc của LAPACK, driver ``gesdd`` (chia để trị), qua
``scipy.linalg.svd(..., full_matrices=False)``. Ma trận thưa được đổi sang đặc trước: ma trận tập chính kèm
tóm tắt cỡ 11.155 × 5.496 chiếm 0,49 GB ở float64, vừa bộ nhớ của container, nên S0 tính **toàn bộ phổ**
và không phụ thuộc thuật toán lặp nào (không dùng ``svds`` làm tham chiếu, vì ``svds`` là S4).

**S1 (lặp không gian con với QR).** Đề cương mục 4.4:

.. math::

    Q = \\mathrm{qr}(A\\Omega), \\qquad \\text{lặp: } Z = \\mathrm{qr}(A^T Q),\\; QR = \\mathrm{qr}(AZ),

với :math:`\\Omega` cỡ :math:`n \\times l` có phần tử chuẩn tắc độc lập, :math:`l = k + p`, :math:`p = 20`.
Sau mỗi vòng, giá trị kỳ dị của :math:`R` (ma trận nhỏ :math:`l \\times l`) bằng giá trị kỳ dị của
:math:`AZ` và là ước lượng của :math:`\\sigma_1, \\dots, \\sigma_l`. Dừng khi
:math:`\\max_{i \\le k} |\\sigma_i^{(t)} - \\sigma_i^{(t-1)}| / \\sigma_i^{(t)} < \\varepsilon` hoặc khi hết số
vòng tối đa. Cuối cùng là bước **Rayleigh–Ritz**: :math:`B = Q^T A` (cỡ :math:`l \\times n`, tính bằng
:math:`(A^T Q)^T`), :math:`B = \\hat U \\tilde\\Sigma \\tilde V^T`, và :math:`\\tilde U = Q \\hat U`. Lấy
:math:`k` bộ đầu.

Vì sao cần QR ở mỗi nửa vòng: không có QR thì mọi cột của :math:`(AA^T)^t A\\Omega` cùng tiến về
:math:`u_1` và mất hết thông tin về các hướng sau do làm tròn. QR giữ một cơ sở trực chuẩn của **không gian
con** (không phải từng vector). Sai số của hướng thứ :math:`i \\le k` giảm theo
:math:`(\\sigma_{l+1}/\\sigma_i)^{2t}`, nên phổ giảm chậm (như ma trận văn bản) thì hội tụ chậm; :math:`p`
cột dư làm tỉ số này nhỏ hơn :math:`(\\sigma_{k+1}/\\sigma_k)^{2t}`.

Chi phí mỗi vòng: hai phép nhân ma trận thưa với khối :math:`l` cột (:math:`O(\\mathrm{nnz}\\cdot l)`) và
hai phép QR Householder (:math:`O((m+n) l^2)`). Với ma trận thưa, :math:`A^T` được lưu sẵn dạng CSR.

**S2 (Golub–Kahan–Lanczos, GKL).** Hàm :func:`golub_kahan_lanczos`; nhận một **toán tử** (hai hàm
:math:`x \\mapsto Ax`, :math:`y \\mapsto A^Ty`, lớp :class:`ToanTu`) thay vì ma trận, để dùng lại cho phân tích
tương ứng (đề cương 4.11) khi ma trận đặc không được dựng ra. Xem docstring của hàm.

**S3 (SVD ngẫu nhiên, Halko và cộng sự [9]).** Hàm :func:`svd_ngau_nhien`: phác thảo :math:`A\\Omega`,
:math:`q` vòng luỹ thừa có QR sau **mỗi** phép nhân, rồi Rayleigh–Ritz. :math:`\\Omega` là ma trận Gauss hoặc
CountSketch (:func:`ma_tran_countsketch`).

**S6 (Block Krylov ngẫu nhiên, Musco & Musco [58]).** Hàm :func:`block_krylov`: giữ **mọi** khối
:math:`A\\Omega, (AA^T)A\\Omega, \\dots, (AA^T)^qA\\Omega` (khối :math:`b` cột), trực giao hoá từng khối mới với
mọi khối cũ, rồi Rayleigh–Ritz trên toàn bộ cơ sở.

S3 và S6 nhân :math:`A` với **khối** nhiều cột; :class:`ToanTu` có thêm ``matmat``/``rmatmat`` (nếu thiếu thì
nhân từng cột bằng ``matvec``/``rmatvec``).

**S4 (ARPACK).** Hàm :func:`s4_arpack`: ``scipy.sparse.linalg.svds(solver="arpack")`` – thư viện, dùng để đối
chiếu. Trong SciPy 1.18, ``svds`` gọi ``eigsh`` (ARPACK, Lanczos khởi động lại ngầm, Lehoucq, Sorensen & Yang
1998) trên toán tử Gram :math:`x\\mapsto A^T(Ax)` của phía nhỏ hơn, rồi làm Rayleigh–Ritz: SVD của :math:`AV`.

**S5 (trị riêng của ma trận Gram).** Hàm :func:`s5_tri_rieng_gram`: trị riêng :math:`\\lambda_i` của
:math:`A^TA` (hoặc :math:`AA^T`, phía nhỏ hơn), :math:`\\sigma_i=\\sqrt{\\lambda_i}`, phía kia dựng lại bằng
:math:`u_i=Av_i/\\sigma_i`. Minh hoạ bình phương số điều kiện.

**Đếm phép nhân.** :func:`dem_phep_nhan` bọc ma trận thành :class:`ToanTu` đếm **số cột** đã nhân với
:math:`A` và với :math:`A^T` (riêng từng phía); mọi thuật toán lặp nhận toán tử này.

**Chỉ số chất lượng** (đề cương mục 5.2), hàm :func:`do_chat_luong`.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as spl

P_MAC_DINH = 20          # số cột dư, l = k + p (đề cương mục 4.4)
SO_VONG_MAC_DINH = 100   # số vòng tối đa của S1
TOL_MAC_DINH = 1e-4      # ngưỡng thay đổi tương đối của k giá trị kỳ dị (như bảng 5.6c của đề cương)
HE_SO_O2_NHO = 10        # ||A - A_k||_F^2 <= 10·k·eps·||A||_F^2 thì coi như 0: độ vượt tối ưu trả nan


# --------------------------------------------------------------------------- tiện ích

def frobenius_binh_phuong(A) -> float:
    """:math:`\\|A\\|_F^2`, luôn cộng dồn bằng float64 (kể cả khi :math:`A` là float32); với ma trận thưa chỉ
    cộng bình phương mảng ``data``."""
    if sp.issparse(A):
        x = A.data.astype(np.float64, copy=False)
        return float(np.dot(x, x))
    A = np.asarray(A, dtype=np.float64)
    return float(np.vdot(A, A))


def _chuyen_vi(A):
    """Trả :math:`A^T` tiện cho phép nhân: CSR nếu :math:`A` thưa (lưu sẵn, nhanh hơn CSC), view nếu đặc."""
    return A.T.tocsr() if sp.issparse(A) else np.asarray(A).T


def _qr(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """QR Householder dạng rút gọn (``geqrf`` + ``orgqr``)."""
    return sl.qr(X, mode="economic", check_finite=False)


# --------------------------------------------------------------------------- S0

def s0_tham_chieu(A) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """S0: SVD đặc đầy đủ bằng LAPACK ``gesdd``; trả :math:`(U, \\sigma, V^T)` dạng rút gọn, :math:`\\sigma` giảm dần.

    Ma trận (thưa hoặc đặc, kể cả float32) luôn được đổi sang đặc **float64** để nghiệm tham chiếu có độ
    chính xác kép. Chỉ dùng khi :math:`m n` vừa bộ nhớ.
    """
    D = A.toarray().astype(np.float64, copy=False) if sp.issparse(A) else np.array(A, dtype=np.float64)
    return sl.svd(D, full_matrices=False, lapack_driver="gesdd", check_finite=False)


# --------------------------------------------------------------------------- S1

@dataclass
class KetQuaSVD:
    """Kết quả của một thuật toán SVD lặp.

    ``lich_su_sigma[t]`` là :math:`k` ước lượng giá trị kỳ dị sau vòng :math:`t+1` (từ ``svdvals(R)``);
    ``lich_su_thay_doi[t]`` là thay đổi tương đối lớn nhất so với vòng trước (vòng đầu là ``nan``).
    ``so_lan_nhan`` đếm số lần nhân :math:`A` hoặc :math:`A^T` với một khối :math:`l` cột; ``so_cot_nhan`` =
    ``so_lan_nhan`` :math:`\\cdot l` (:math:`l` cột với :math:`A`, :math:`l(t+1)` cột với mỗi phía sau
    :math:`t` vòng).
    """
    U: np.ndarray
    s: np.ndarray
    Vt: np.ndarray
    so_vong: int
    hoi_tu: bool
    l: int
    so_lan_nhan: int
    lich_su_sigma: np.ndarray = field(repr=False)
    lich_su_thay_doi: np.ndarray = field(repr=False)
    so_cot_nhan: int = 0


def lap_khong_gian_con(A, k: int, p: int = P_MAC_DINH, so_vong_toi_da: int = SO_VONG_MAC_DINH,
                       tol: float = TOL_MAC_DINH, seed: int = 0) -> KetQuaSVD:
    """S1: lặp không gian con với QR, rồi Rayleigh–Ritz; nhận :math:`A` thưa (scipy.sparse), đặc,
    ``LinearOperator`` hoặc :class:`ToanTu` (mọi phép nhân đi qua toán tử, nên đếm được bằng
    :func:`dem_phep_nhan`). Ma trận không phải float64 được đổi sang float64 một lần ở đầu.

    Tham số
    -------
    A : ma trận :math:`m \\times n` hoặc toán tử.
    k : số giá trị kỳ dị cần, :math:`1 \\le k \\le \\min(m, n)`.
    p : số cột dư; :math:`l = \\min(k + p, \\min(m, n))`.
    so_vong_toi_da : số vòng tối đa; mỗi vòng gồm nhân :math:`A^T`, QR, nhân :math:`A`, QR.
    tol : dừng khi thay đổi tương đối lớn nhất của :math:`k` giá trị kỳ dị giữa hai vòng liên tiếp nhỏ hơn
        ``tol``. Đặt ``tol=0`` để luôn chạy đủ ``so_vong_toi_da``.
    seed : hạt giống của :math:`\\Omega` (``numpy.random.default_rng``); cùng seed cho cùng kết quả.
    """
    op = toan_tu(_ma_tran_float64(A))
    m, n = op.shape
    if not 1 <= k <= min(m, n):
        raise ValueError(f"k phải nằm trong [1, {min(m, n)}], nhận {k}")
    if so_vong_toi_da < 1:
        raise ValueError("so_vong_toi_da phải >= 1")
    l = min(k + p, m, n)

    def nhan_A(X):
        return _nhan_khoi(op.matmat, op.matvec, X)

    def nhan_At(Y):
        return _nhan_khoi(op.rmatmat, op.rmatvec, Y)

    omega = np.random.default_rng(seed).standard_normal((n, l))
    Q, _ = _qr(nhan_A(omega))                 # vòng 0: Q là cơ sở trực chuẩn của range(A Ω)
    so_lan_nhan = 1
    cu = None
    ls_s, ls_d = [], []
    hoi_tu = False
    for t in range(1, so_vong_toi_da + 1):
        Z, _ = _qr(nhan_At(Q))                # nửa vòng 1: Z = qr(A^T Q), cơ sở của không gian hàng
        Q, R = _qr(nhan_A(Z))                 # nửa vòng 2: QR = qr(A Z), cơ sở của không gian cột
        so_lan_nhan += 2
        s_t = sl.svdvals(R, check_finite=False)[:k]
        d = np.nan if cu is None else float(np.max(np.abs(s_t - cu) / s_t))
        ls_s.append(s_t)
        ls_d.append(d)
        if cu is not None and d < tol:
            hoi_tu = True
            break
        cu = s_t
    # Rayleigh–Ritz trên range(Q): B = Q^T A = (A^T Q)^T, cỡ l × n.
    B = nhan_At(Q).T
    so_lan_nhan += 1
    Ub, s, Vt = sl.svd(B, full_matrices=False, lapack_driver="gesdd", check_finite=False)
    return KetQuaSVD(U=Q @ Ub[:, :k], s=s[:k].copy(), Vt=Vt[:k].copy(), so_vong=t, hoi_tu=hoi_tu, l=l,
                     so_lan_nhan=so_lan_nhan, lich_su_sigma=np.array(ls_s), lich_su_thay_doi=np.array(ls_d),
                     so_cot_nhan=so_lan_nhan * l)


# --------------------------------------------------------------------------- S2: toán tử

NGUONG_HONG = 1e-12      # α hoặc β ≤ NGUONG_HONG·(ước lượng ‖A‖) thì coi bằng 0: hết không gian Krylov
TOL_S2_MAC_DINH = 1e-8   # dừng khi β_j |e_j^T x_i| ≤ tol·θ_1 với mọi i ≤ k
KIEM_TRA_MOI = 10        # ước lượng phần dư mỗi bao nhiêu bước


@dataclass(frozen=True)
class ToanTu:
    """Ma trận :math:`A` (:math:`m \\times n`) chỉ được biết qua hai phép nhân.

    ``matvec(x)`` trả :math:`Ax` (:math:`x` cỡ :math:`n`), ``rmatvec(y)`` trả :math:`A^Ty` (:math:`y` cỡ
    :math:`m`). S2 chỉ gọi hai hàm này với **vector** một chiều; S3, S6 gọi
    ``matmat``/``rmatmat`` (khối nhiều cột) nếu có, nếu không thì gọi ``matvec``/``rmatvec`` cho từng cột.
    Dùng khi :math:`A` không được dựng ra, ví dụ
    ma trận phân tích tương ứng :math:`D_r^{-1/2}(P-rc^T)D_c^{-1/2}` (đề cương 4.11): đặc nếu dựng, nhưng nhân
    được bằng một phép nhân thưa trừ một số hạng hạng 1.
    """
    shape: tuple[int, int]
    matvec: Callable[[np.ndarray], np.ndarray]
    rmatvec: Callable[[np.ndarray], np.ndarray]
    dtype: np.dtype = np.dtype(np.float64)
    matmat: Callable[[np.ndarray], np.ndarray] | None = None    # AX với X cỡ n × c (S3, S6); None: từng cột
    rmatmat: Callable[[np.ndarray], np.ndarray] | None = None   # AᵀY với Y cỡ m × c


def toan_tu(A) -> ToanTu:
    """Bọc ma trận thành :class:`ToanTu`.

    - :class:`ToanTu`: trả nguyên.
    - ``scipy.sparse``: lưu :math:`A` và :math:`A^T` dạng CSR (nhân :math:`A^Ty` bằng CSR nhanh hơn CSC).
    - Đối tượng có ``matvec`` và ``rmatvec`` (``scipy.sparse.linalg.LinearOperator``): dùng hai hàm đó.
    - Mảng đặc: ``A @ x`` và ``A.T @ y`` (``A.T`` là view, không chép).

    Ma trận kiểu số nguyên được đổi sang float64.
    """
    if isinstance(A, ToanTu):
        return A
    if sp.issparse(A):
        A = A.tocsr()
        if not np.issubdtype(A.dtype, np.floating):
            A = A.astype(np.float64)
        At = A.T.tocsr()
        return ToanTu(tuple(A.shape), A.__matmul__, At.__matmul__, A.dtype, A.__matmul__, At.__matmul__)
    if hasattr(A, "matvec") and hasattr(A, "rmatvec"):
        dt = np.dtype(A.dtype) if getattr(A, "dtype", None) is not None else np.dtype(np.float64)
        return ToanTu(tuple(A.shape), A.matvec, A.rmatvec, dt, getattr(A, "matmat", None),
                      getattr(A, "rmatmat", None))
    D = np.asarray(A)
    if D.ndim != 2:
        raise ValueError("A phải là ma trận hai chiều")
    if not np.issubdtype(D.dtype, np.floating):
        D = D.astype(np.float64)
    return ToanTu(D.shape, D.__matmul__, D.T.__matmul__, D.dtype, D.__matmul__, D.T.__matmul__)


# --------------------------------------------------------------------------- đếm phép nhân

@dataclass
class BoDem:
    """Bộ đếm của :func:`dem_phep_nhan`.

    ``cot_A``: tổng số cột (vector) đã nhân với :math:`A`; ``cot_At``: với :math:`A^T`. ``lan_A``,
    ``lan_At``: số lần gọi (một vector hoặc một khối tính là một lần). Đơn vị "cột" so sánh được giữa các
    thuật toán: nhân một khối :math:`c` cột với ma trận thưa tốn :math:`O(\\mathrm{nnz}\\cdot c)`, đúng như
    :math:`c` lần nhân một vector (dù nhân khối nhanh hơn trên máy nhờ dùng bộ nhớ đệm tốt hơn).
    """
    cot_A: int = 0
    cot_At: int = 0
    lan_A: int = 0
    lan_At: int = 0

    def dat_lai(self) -> None:
        self.cot_A = self.cot_At = self.lan_A = self.lan_At = 0

    def thanh_dict(self) -> dict:
        return {"cot_A": self.cot_A, "cot_At": self.cot_At, "lan_A": self.lan_A, "lan_At": self.lan_At}


def _so_cot(X) -> int:
    return 1 if np.ndim(X) == 1 else int(np.shape(X)[1])


def dem_phep_nhan(A) -> tuple[ToanTu, BoDem]:
    """Bọc :math:`A` (ma trận thưa/đặc, ``LinearOperator`` hoặc :class:`ToanTu`) thành :class:`ToanTu` có
    đếm: mỗi lần gọi ``matvec``/``matmat`` cộng số cột vào ``cot_A``, ``rmatvec``/``rmatmat`` cộng vào
    ``cot_At``. Kết quả nhân giữ nguyên (không đổi số học), nên thuật toán chạy trên toán tử đếm cho đúng kết
    quả như trên ma trận. Toán tử gốc không có ``matmat`` thì khối được nhân từng cột (vẫn đếm đúng số cột).

    :math:`A^T` CSR được dựng **một lần** khi bọc (xem :func:`toan_tu`).
    """
    op = toan_tu(A)
    d = BoDem()

    def mv(x):
        d.cot_A += 1
        d.lan_A += 1
        return op.matvec(x)

    def rmv(y):
        d.cot_At += 1
        d.lan_At += 1
        return op.rmatvec(y)

    def mm(X):
        d.cot_A += _so_cot(X)
        d.lan_A += 1
        return op.matmat(X) if op.matmat is not None else _nhan_khoi(None, op.matvec, np.asarray(X).reshape(
            op.shape[1], -1))

    def rmm(Y):
        d.cot_At += _so_cot(Y)
        d.lan_At += 1
        return op.rmatmat(Y) if op.rmatmat is not None else _nhan_khoi(None, op.rmatvec, np.asarray(Y).reshape(
            op.shape[0], -1))

    return ToanTu(op.shape, mv, rmv, op.dtype, mm, rmm), d


def _linear_operator(op: ToanTu) -> spl.LinearOperator:
    """``scipy.sparse.linalg.LinearOperator`` gọi đúng bốn hàm của ``op`` (để ``svds``/``eigsh`` dùng được
    toán tử đếm)."""
    def mm(X):
        return op.matmat(X) if op.matmat is not None else _nhan_khoi(None, op.matvec, X)

    def rmm(Y):
        return op.rmatmat(Y) if op.rmatmat is not None else _nhan_khoi(None, op.rmatvec, Y)

    return spl.LinearOperator(op.shape, matvec=op.matvec, rmatvec=op.rmatvec, matmat=mm, rmatmat=rmm,
                              dtype=np.float64)


# --------------------------------------------------------------------------- S2: Golub–Kahan–Lanczos

@dataclass
class KetQuaGKL:
    """Kết quả của :func:`golub_kahan_lanczos`.

    ``U, s, Vt``: :math:`k` bộ ba Ritz, :math:`s` giảm dần (có thể ít hơn :math:`k` nếu không gian Krylov cạn
    sớm). ``so_buoc`` = :math:`j`, cỡ của :math:`B_j`. ``ly_do_dung``: ``"phan_du"`` (đạt tol),
    ``"het_krylov_beta"`` (:math:`\\beta_j\\approx0`), ``"het_krylov_alpha"`` (:math:`\\alpha_{j+1}\\approx0`),
    ``"so_buoc_toi_da"``. ``alpha, beta``: hệ số của :math:`B_j` (:math:`\\beta_j` là hệ số **ngoài**
    :math:`B_j`, dùng trong phần dư). ``theta``: **mọi** giá trị kỳ dị của ma trận hai đường chéo cuối.
    ``phan_du_uoc_luong[i]`` = :math:`\\beta_j|e_j^Tx_i|` (tuyệt đối). ``lich_su_*``: tại mỗi lần kiểm tra,
    số bước, :math:`\\max_{i\\le k}\\beta_j|e_j^Tx_i|/\\theta_1`, :math:`k` giá trị :math:`\\theta` và chỉ số
    :math:`i` (đếm từ 1) đạt max đó.
    ``co_so_U, co_so_V``: :math:`U_j, V_{j(+1)}` nếu gọi với ``giu_co_so=True``.
    """
    U: np.ndarray
    s: np.ndarray
    Vt: np.ndarray
    so_buoc: int
    hoi_tu: bool
    ly_do_dung: str
    tai_truc_giao: bool
    so_lan_nhan: int
    alpha: np.ndarray = field(repr=False)
    beta: np.ndarray = field(repr=False)
    theta: np.ndarray = field(repr=False)
    phan_du_uoc_luong: np.ndarray = field(repr=False)
    lich_su_buoc: np.ndarray = field(repr=False)
    lich_su_phan_du: np.ndarray = field(repr=False)
    lich_su_theta: list = field(repr=False)
    lich_su_chi_so_max: np.ndarray = field(repr=False)
    co_so_U: np.ndarray | None = field(default=None, repr=False)
    co_so_V: np.ndarray | None = field(default=None, repr=False)


def hai_duong_cheo(alpha: np.ndarray, beta: np.ndarray, them_cot: bool = False) -> np.ndarray:
    """Ma trận hai đường chéo trên :math:`B_j` (đặc): đường chéo :math:`\\alpha_1..\\alpha_j`, đường trên
    :math:`\\beta_1..\\beta_{j-1}`. ``them_cot=True`` trả :math:`[B_j\\,|\\,\\beta_je_j]` cỡ :math:`j\\times(j+1)`
    (dùng khi :math:`\\alpha_{j+1}=0`); khi đó ``beta`` phải có :math:`j` phần tử."""
    j = len(alpha)
    B = np.zeros((j, j + 1 if them_cot else j))
    B[np.arange(j), np.arange(j)] = alpha
    nb = j if them_cot else j - 1
    B[np.arange(nb), np.arange(1, nb + 1)] = beta[:nb]
    return B


def uoc_luong_phan_du(alpha: np.ndarray, beta: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """:math:`k` giá trị kỳ dị lớn nhất :math:`\\theta_i` của :math:`B_j` và :math:`|e_j^Tx_i|` (:math:`x_i` là
    vector kỳ dị **trái** của :math:`B_j`), không cần SVD đầy đủ của :math:`B_j`.

    Ma trận đối xứng :math:`\\begin{pmatrix}0&B\\\\B^T&0\\end{pmatrix}` có trị riêng :math:`\\pm\\theta_i`, vector
    riêng :math:`(x_i;y_i)/\\sqrt2`. Xếp ẩn theo thứ tự :math:`y_1,x_1,y_2,x_2,\\dots,y_j,x_j` thì nó là ma trận
    ba đường chéo cỡ :math:`2j`, đường chéo 0, đường phụ :math:`(\\alpha_1,\\beta_1,\\alpha_2,\\dots,\\alpha_j)`
    (ma trận Golub–Kahan). ``eigh_tridiagonal`` chỉ lấy :math:`k` trị riêng lớn nhất: chi phí :math:`O(jk)`
    thay vì :math:`O(j^3)`. :math:`|e_j^Tx_i| = \\sqrt2\\,|z_i[2j-1]|`.
    """
    j = len(alpha)
    k = min(k, j)
    e = np.empty(2 * j - 1)
    e[0::2] = alpha
    e[1::2] = beta[:j - 1]
    w, Z = sl.eigh_tridiagonal(np.zeros(2 * j), e, select="i", select_range=(2 * j - k, 2 * j - 1),
                               check_finite=False)
    return w[::-1].copy(), np.sqrt(2.0) * np.abs(Z[-1, ::-1])


def golub_kahan_lanczos(A, k: int, so_buoc_toi_da: int | None = None, tol: float = TOL_S2_MAC_DINH,
                        tai_truc_giao: bool = True, seed: int = 0, v1: np.ndarray | None = None,
                        kiem_tra_moi: int = KIEM_TRA_MOI, giu_co_so: bool = False) -> KetQuaGKL:
    """S2: song chéo hoá Golub–Kahan–Lanczos :math:`AV_j = U_jB_j`, rồi SVD của :math:`B_j` (đề cương 4.4).

    Hai hệ thức (số học chính xác), với :math:`B_j` hai đường chéo trên cỡ :math:`j\\times j`:

    .. math::

        AV_j = U_jB_j, \\qquad A^TU_j = V_jB_j^T + \\beta_j v_{j+1}e_j^T .

    Mỗi bước :math:`j`: :math:`u=Av_j-\\beta_{j-1}u_{j-1}`, :math:`\\alpha_j=\\|u\\|`, :math:`u_j=u/\\alpha_j`;
    :math:`w=A^Tu_j-\\alpha_jv_j`, :math:`\\beta_j=\\|w\\|`, :math:`v_{j+1}=w/\\beta_j`. Mỗi bước gọi đúng một
    ``matvec`` và một ``rmatvec``.

    **Tái trực giao** (``tai_truc_giao=True``): sau khi tính :math:`u` (và :math:`w`), trừ hình chiếu lên
    **mọi** vector cũ, làm **hai lần** (Gram–Schmidt cổ điển lặp: :math:`u \\leftarrow u - U(U^Tu)` hai lần;
    một lần chưa đủ khi :math:`u` gần nằm trong span cũ, hai lần là đủ – "twice is enough"). Chi phí
    :math:`O((m+n)j)` mỗi bước. Tắt thì chỉ còn truy hồi ba số hạng, :math:`U, V` mất trực giao dần khi một
    giá trị Ritz hội tụ (Paige) và sinh giá trị kỳ dị "ma" (bản sao); hàm **không** tự bật lại.

    **Ritz và phần dư.** :math:`B_j = X\\Theta Y^T`; :math:`\\tilde u_i=U_jx_i`, :math:`\\tilde v_i=V_jy_i`.
    Từ hai hệ thức: :math:`A\\tilde v_i=\\theta_i\\tilde u_i` và
    :math:`A^T\\tilde u_i-\\theta_i\\tilde v_i=\\beta_j(e_j^Tx_i)v_{j+1}`, nên khi :math:`U_j,V_{j+1}` trực
    chuẩn, phần dư bằng **đúng** :math:`\\beta_j|e_j^Tx_i|` (:math:`x_i` là vector kỳ dị trái, hàng cuối của
    :math:`X`), không cần nhân thêm với :math:`A`. Cứ ``kiem_tra_moi`` bước (khi :math:`j\\ge k`) tính đại lượng
    này bằng :func:`uoc_luong_phan_du`; dừng khi :math:`\\beta_j|e_j^Tx_i|\\le` ``tol``
    :math:`\\cdot\\theta_1` với mọi :math:`i\\le k`. ``tol=0``: chạy đủ ``so_buoc_toi_da`` bước.

    **Hết không gian Krylov.** Nếu :math:`\\beta_j \\le` ``NGUONG_HONG`` :math:`\\cdot` (ước lượng
    :math:`\\|A\\|`) thì :math:`A^TU_j=V_jB_j^T` đúng: span của :math:`U_j, V_j` bất biến, :math:`\\theta` là giá
    trị kỳ dị đúng của :math:`A` – dừng. Nếu :math:`\\alpha_{j+1}\\approx0` thì :math:`AV_{j+1}=U_j[B_j\\,|\\,
    \\beta_je_j]` đúng, dùng ma trận :math:`j\\times(j+1)` đó. Coi một số :math:`\\le 10^{-12}\\|A\\|` là 0 tương
    đương làm nhiễu :math:`A` một lượng cùng cỡ (sai số lùi). Trường hợp này xảy ra khi :math:`A` có hạng
    thấp hoặc :math:`j=\\min(m,n)`; khi đó có thể trả ít hơn :math:`k` bộ ba.

    Tham số
    -------
    A : ma trận thưa/đặc, ``LinearOperator`` hoặc :class:`ToanTu`.
    k : số bộ ba cần.
    so_buoc_toi_da : trần số bước :math:`J`, tối đa :math:`\\min(m,n)`, phải :math:`\\ge k`. Mặc định
        :math:`\\min(m, n, 10k+100)`. :math:`U` (:math:`m\\times J`) và :math:`V` (:math:`n\\times(J+1)`) được cấp
        phát trước, nên :math:`J` quyết định bộ nhớ: :math:`8(m+n)J` byte ở float64.
    tol : ngưỡng phần dư tương đối theo :math:`\\theta_1`.
    tai_truc_giao : bật/tắt tái trực giao toàn phần hai lần.
    seed : hạt giống của :math:`v_1` (chuẩn tắc, ``numpy.random.default_rng``), bỏ qua nếu có ``v1``.
    v1 : vector khởi đầu (sẽ được chuẩn hoá), dùng cho ví dụ tính tay; cỡ :math:`\\min(m,n)` (xem dưới).
    kiem_tra_moi : chu kỳ ước lượng phần dư.
    giu_co_so : trả cả :math:`U_j, V_j` (để đo mất trực giao của chính cơ sở Lanczos).

    **Ma trận ngang** (:math:`m<n`): hàm chạy trên :math:`A^T` rồi đổi vai :math:`U \\leftrightarrow V`; khi đó
    :math:`v_1` thuộc :math:`\\mathbb R^m` và phần dư ước lượng là :math:`\\|A\\tilde v_i-\\theta_i\\tilde u_i\\|`.

    **Cảnh báo:** khi ``tol > 0`` mà hết số bước tối đa trước khi đạt tol, hàm vẫn trả kết quả và phát
    ``RuntimeWarning``. ``tol = 0`` là chạy đủ số bước theo ý người gọi, không cảnh báo.
    """
    op = toan_tu(A)
    m, n = op.shape
    if m < n:
        # Ma trận ngang: chạy trên Aᵀ (cao) rồi đổi U ↔ V. Trên A ngang, U cạn sau m bước trong khi V chưa
        # cạn, nên dừng ở trần J = m với B_m vuông sẽ bỏ mất số hạng β_m e_m và cho σ sai.
        opT = ToanTu((n, m), op.rmatvec, op.matvec, op.dtype, op.rmatmat, op.matmat)
        r = golub_kahan_lanczos(opT, k, so_buoc_toi_da=so_buoc_toi_da, tol=tol, tai_truc_giao=tai_truc_giao,
                                seed=seed, v1=v1, kiem_tra_moi=kiem_tra_moi, giu_co_so=giu_co_so)
        r.U, r.Vt = np.ascontiguousarray(r.Vt.T), np.ascontiguousarray(r.U.T)
        r.co_so_U, r.co_so_V = r.co_so_V, r.co_so_U
        return r
    r = min(m, n)
    if not 1 <= k <= r:
        raise ValueError(f"k phải nằm trong [1, {r}], nhận {k}")
    J = min(r, 10 * k + 100) if so_buoc_toi_da is None else min(int(so_buoc_toi_da), r)
    if J < k:
        raise ValueError(f"so_buoc_toi_da ({so_buoc_toi_da}) phải >= k ({k})")
    if kiem_tra_moi < 1:
        raise ValueError("kiem_tra_moi phải >= 1")
    dt = np.float32 if op.dtype == np.float32 else np.float64
    U = np.zeros((m, J), dtype=dt, order="F")
    V = np.zeros((n, J + 1), dtype=dt, order="F")
    alpha = np.zeros(J)
    beta = np.zeros(J)
    v = np.random.default_rng(seed).standard_normal(n) if v1 is None else np.array(v1, dtype=np.float64).ravel()
    if v.shape != (n,) or not np.linalg.norm(v) > 0:
        raise ValueError("v1 phải là vector khác 0 cỡ n")
    V[:, 0] = v / np.linalg.norm(v)

    chuan = 0.0                         # ước lượng dưới của ‖A‖: max α, β đã gặp
    ly_do, hoi_tu, so_nhan = "so_buoc_toi_da", False, 0
    j_cuoi, them_cot = J, False
    ls_buoc, ls_pd, ls_theta, ls_i = [], [], [], []
    for j in range(J):                  # bước j + 1 theo đánh số của đề cương
        u = np.array(op.matvec(V[:, j]), dtype=dt).ravel()
        so_nhan += 1
        if j:
            u -= beta[j - 1] * U[:, j - 1]
            if tai_truc_giao:
                Uj = U[:, :j]
                for _ in range(2):
                    u -= Uj @ (Uj.T @ u)
        a = float(np.linalg.norm(u))
        chuan = max(chuan, a)
        if a <= NGUONG_HONG * chuan:    # α_{j+1} ≈ 0 (kể cả A v_1 = 0)
            j_cuoi, them_cot, ly_do, hoi_tu = j, True, "het_krylov_alpha", True
            break
        alpha[j] = a
        U[:, j] = u / a
        w = np.array(op.rmatvec(U[:, j]), dtype=dt).ravel()
        so_nhan += 1
        w -= a * V[:, j]
        if tai_truc_giao:
            Vj = V[:, :j + 1]
            for _ in range(2):
                w -= Vj @ (Vj.T @ w)
        b = float(np.linalg.norm(w))
        chuan = max(chuan, b)
        if b <= NGUONG_HONG * chuan:    # β_j ≈ 0: span(V_j) bất biến dưới AᵀA
            j_cuoi, ly_do, hoi_tu = j + 1, "het_krylov_beta", True
            break
        beta[j] = b
        V[:, j + 1] = w / b
        jj = j + 1
        if jj >= k and (jj % kiem_tra_moi == 0 or jj == J):
            th, ex = uoc_luong_phan_du(alpha[:jj], beta[:jj], k)
            pd = b * ex
            ls_buoc.append(jj)
            ls_pd.append(float(pd.max() / th[0]))
            ls_theta.append(th)
            ls_i.append(int(np.argmax(pd)) + 1)
            if tol > 0 and np.all(pd <= tol * th[0]):
                j_cuoi, ly_do, hoi_tu = jj, "phan_du", True
                break

    j = j_cuoi
    if j == 0:
        raise ValueError("A v_1 = 0: A bằng 0 hoặc v1 nằm trong không gian hạch")
    so_cot_v = j + 1 if them_cot else j
    alpha, beta = alpha[:j].copy(), beta[:j].copy()
    B = hai_duong_cheo(alpha, beta, them_cot=them_cot)
    X, theta, Yt = sl.svd(B, full_matrices=False, lapack_driver="gesdd", check_finite=False)
    kk = min(k, theta.size)
    beta_ngoai = 0.0 if ly_do.startswith("het_krylov") else beta[j - 1]
    pd = beta_ngoai * np.abs(X[-1, :kk])
    if tol > 0 and not hoi_tu:
        warnings.warn(f"S2 chưa hội tụ sau {j} bước (trần {J}): phần dư lớn nhất "
                      f"{pd.max() / theta[0]:.1e}·θ₁ > tol = {tol:g}", RuntimeWarning, stacklevel=2)
    Ur = U[:, :j] @ X[:, :kk].astype(dt, copy=False)
    Vtr = Yt[:kk].astype(dt, copy=False) @ V[:, :so_cot_v].T
    return KetQuaGKL(
        U=Ur, s=theta[:kk].copy(), Vt=Vtr, so_buoc=j, hoi_tu=hoi_tu, ly_do_dung=ly_do,
        tai_truc_giao=tai_truc_giao, so_lan_nhan=so_nhan, alpha=alpha, beta=beta, theta=theta,
        phan_du_uoc_luong=pd, lich_su_buoc=np.array(ls_buoc, dtype=int), lich_su_phan_du=np.array(ls_pd),
        lich_su_theta=ls_theta, lich_su_chi_so_max=np.array(ls_i, dtype=int),
        co_so_U=U[:, :j].copy() if giu_co_so else None,
        co_so_V=V[:, :so_cot_v + (0 if ly_do.startswith("het_krylov") else 1)].copy() if giu_co_so else None)


def phan_tich_sigma_ma(theta: np.ndarray, k: int = 100, s_tham_chieu: np.ndarray | None = None,
                       tol: float = 1e-8) -> dict:
    """Đếm giá trị kỳ dị "ma" trong :math:`k` giá trị lớn nhất của ``theta`` (thường là phổ của :math:`B_j`).

    - ``cap_trung_ke_nhau``: số :math:`i<k` có :math:`|\\theta_{i+1}-\\theta_i| < \\text{tol}\\cdot\\theta_1`.
      Đây đúng là định nghĩa của bản thăm dò (``20_do_huong_toi_uu.py``, đề cương 4.12/5.6j): một giá trị đúng
      xuất hiện :math:`c` lần thì góp :math:`c-1`. Ma trận văn bản có thể có hai :math:`\\sigma` thật gần nhau
      hơn ngưỡng, nên số này chỉ có nghĩa khi đối chiếu với cùng đại lượng trên phổ đúng
      (``cap_trung_ke_nhau_tham_chieu``).

    Khi có ``s_tham_chieu`` (phổ đúng, giảm dần), ngưỡng là :math:`\\text{tol}\\cdot\\sigma_1` và:

    - ``sai_vi_tri``: số :math:`i\\le k` có :math:`|\\theta_i-\\sigma_i| > \\text{tol}\\cdot\\sigma_1` – giá trị thứ
      :math:`i` trả về **không** phải :math:`\\sigma_i` (điều LSA thực sự quan tâm).
    - ``ban_sao``: số :math:`\\theta_i` khớp một :math:`\\sigma_l` đã được một :math:`\\theta` lớn hơn khớp trước đó.
    - ``khong_khop``: số :math:`\\theta_i` không gần :math:`\\sigma` thật nào (chưa hội tụ).
    - ``sigma_that_tim_duoc``: số :math:`\\sigma` thật khác nhau xuất hiện trong :math:`k` giá trị đầu.
    """
    t = np.sort(np.asarray(theta, dtype=np.float64))[::-1][:k]
    ra = {"k": int(t.size), "tol": tol,
          "cap_trung_ke_nhau": int((np.abs(np.diff(t)) < tol * t[0]).sum())}
    if s_tham_chieu is None:
        return ra
    s = np.sort(np.asarray(s_tham_chieu, dtype=np.float64))[::-1]
    ng = tol * s[0]
    ra["cap_trung_ke_nhau_tham_chieu"] = int((np.abs(np.diff(s[:k])) < tol * s[0]).sum())
    ra["sai_vi_tri"] = int((np.abs(t - s[:t.size]) > ng).sum())
    da_dung, ban_sao, khong_khop = set(), 0, 0
    for x in t:
        l = int(np.argmin(np.abs(s - x)))
        if abs(s[l] - x) > ng:
            khong_khop += 1
        elif l in da_dung:
            ban_sao += 1
        else:
            da_dung.add(l)
    ra.update(ban_sao=ban_sao, khong_khop=khong_khop, sigma_that_tim_duoc=len(da_dung))
    return ra


# --------------------------------------------------------------------------- S3, S6: phần dùng chung

KIEU_PHAC_THAO = ("gauss", "countsketch")


def _nhan_khoi(f_khoi, f_vec, X: np.ndarray) -> np.ndarray:
    """Nhân toán tử với khối ``X`` (mỗi cột một vector): dùng ``f_khoi(X)`` nếu có, nếu không gọi ``f_vec``
    cho từng cột. Kết quả luôn là mảng đặc **float64** hai chiều."""
    if X.shape[1] == 0:
        raise ValueError("khối rỗng")
    if f_khoi is not None:
        Y = f_khoi(X)
        Y = Y.toarray() if sp.issparse(Y) else np.asarray(Y)
    else:
        Y = np.column_stack([np.asarray(f_vec(X[:, i])).ravel() for i in range(X.shape[1])])
    return np.asarray(Y, dtype=np.float64).reshape(-1, X.shape[1])


def _ma_tran_float64(A):
    """Đổi ma trận thưa/đặc không phải float64 (float32, số nguyên) sang float64 **một lần** ở đầu S3/S6.

    Nếu để nguyên float32 thì mỗi phép nhân với khối float64 sẽ tạo một bản float64 tạm của :math:`A` (cỡ
    nnz với ma trận thưa), lặp lại ở mọi vòng. Đổi một lần tốn đúng một bản sao float64 suốt lần gọi. Toán tử
    (``LinearOperator``, :class:`ToanTu`) giữ nguyên; kết quả nhân của nó được ép float64 ở :func:`_nhan_khoi`.
    """
    if sp.issparse(A):
        return A if A.dtype == np.float64 else A.astype(np.float64)
    if isinstance(A, np.ndarray) and A.dtype != np.float64:
        return A.astype(np.float64)
    return A


def ma_tran_countsketch(n: int, l: int, rng: np.random.Generator) -> sp.csr_matrix:
    """Ma trận CountSketch :math:`\\Omega` cỡ :math:`n \\times l` (Clarkson & Woodruff [59]), dạng CSR.

    Hàng :math:`i` có **đúng một** phần tử khác 0, bằng :math:`s_i \\in \\{-1, +1\\}` (dấu đều, độc lập), ở cột
    :math:`h(i)` chọn đều trong :math:`\\{0, \\dots, l-1\\}`. Vậy :math:`A\\Omega` có cột :math:`c` bằng
    :math:`\\sum_{i:h(i)=c} s_i a_i` (:math:`a_i` là cột :math:`i` của :math:`A`): mỗi tài liệu rơi vào một ô với
    một dấu ngẫu nhiên. Với :math:`A` thưa, tích :math:`A\\Omega` tốn :math:`O(\\mathrm{nnz}(A))`, không phụ
    thuộc :math:`l`, so với :math:`O(\\mathrm{nnz}(A)\\,l)` của ma trận Gauss. :math:`\\Omega` chỉ chiếm
    :math:`n` phần tử, không bao giờ dựng đặc khi :math:`A` là ma trận.
    """
    if n < 1 or l < 1:
        raise ValueError("n, l phải >= 1")
    cot = rng.integers(0, l, n)
    dau = rng.choice(np.array([-1.0, 1.0]), n)
    return sp.csr_matrix((dau, cot, np.arange(n + 1)), shape=(n, l))


def _phac_thao(A, op: ToanTu, l: int, kieu: str, rng: np.random.Generator) -> np.ndarray:
    """:math:`A\\Omega` (cỡ :math:`m \\times l`, float64) với :math:`\\Omega` kiểu ``kieu``.

    CountSketch: nếu :math:`A` là ma trận thưa thì nhân thưa × thưa (một lượt qua phần tử khác 0); nếu đặc
    thì :math:`(\\Omega^T A^T)^T` (thưa × đặc); chỉ khi :math:`A` là toán tử mới dựng :math:`\\Omega` đặc.
    """
    n = op.shape[1]
    if kieu == "gauss":
        return _nhan_khoi(op.matmat, op.matvec, rng.standard_normal((n, l)))
    S = ma_tran_countsketch(n, l, rng)
    if sp.issparse(A):
        Y = sp.csr_matrix(A) @ S
        return np.asarray(Y.toarray(), dtype=np.float64)
    if isinstance(A, np.ndarray):
        return np.asarray((S.T @ A.T).T, dtype=np.float64)
    return _nhan_khoi(op.matmat, op.matvec, S.toarray())


def _rayleigh_ritz(op: ToanTu, Q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rayleigh–Ritz trên cơ sở trực chuẩn :math:`Q` (:math:`m \\times c`) của không gian cột.

    :math:`A^TQ = Q_bR` (QR); :math:`R = W S Z^T` (SVD, ma trận nhỏ). Khi đó :math:`Q^TA = Z S (Q_bW)^T`, nên
    :math:`QQ^TA = (QZ)\\,S\\,(Q_bW)^T` – đúng giả mã S3 ở đề cương 4.4. Lấy :math:`k` bộ đầu: đó là xấp xỉ hạng
    :math:`k` tốt nhất của :math:`QQ^TA` (Eckart–Young cho ma trận nhỏ). Trả ít hơn :math:`k` bộ nếu
    :math:`\\min(n, c) < k`.
    """
    Qb, R = _qr(_nhan_khoi(op.rmatmat, op.rmatvec, Q))
    Wr, s, Zt = sl.svd(R, full_matrices=False, lapack_driver="gesdd", check_finite=False)
    kk = min(k, s.size)
    return Q @ Zt[:kk].T, s[:kk].copy(), (Qb @ Wr[:, :kk]).T.copy()


def _kiem_tra_chung(op: ToanTu, k: int, q: int, kieu: str) -> tuple[int, int]:
    m, n = op.shape
    if not 1 <= k <= min(m, n):
        raise ValueError(f"k phải nằm trong [1, {min(m, n)}], nhận {k}")
    if q < 0:
        raise ValueError("q phải >= 0")
    if kieu not in KIEU_PHAC_THAO:
        raise ValueError(f"kieu phải là một trong {KIEU_PHAC_THAO}, nhận {kieu!r}")
    return m, n


@dataclass
class KetQuaNgauNhien:
    """Kết quả của :func:`svd_ngau_nhien` (S3) và :func:`block_krylov` (S6).

    ``l``: số cột của cơ sở cuối dùng cho Rayleigh–Ritz (S3: :math:`k+p`; S6: :math:`\\le b(q+1)`).
    ``so_lan_nhan``: số lần nhân :math:`A` hoặc :math:`A^T` với một **khối**; ``so_cot_nhan``: tổng số cột đã
    nhân (đơn vị "số cột nhân với :math:`A` hoặc :math:`A^T`" của đề cương 5.6j; tính cả bước Rayleigh–Ritz).
    ``so_vong``: số vòng luỹ thừa (S3) hoặc số khối mới đã thêm (S6) thực sự chạy. ``ly_do_dung``:
    ``"du_so_vong"`` (chạy đủ :math:`q`), ``"het_krylov"`` (S6: khối mới suy biến hoàn toàn, không gian Krylov
    đã bất biến) hoặc ``"het_chieu"`` (S6: cơ sở đã đủ :math:`m` cột). S3, S6 không có tiêu chí hội tụ: số vòng
    do người gọi chọn, nên ``hoi_tu`` không áp dụng (chất lượng đo bằng :func:`do_chat_luong`).
    """
    U: np.ndarray
    s: np.ndarray
    Vt: np.ndarray
    thuat_toan: str
    kieu: str
    l: int
    q: int
    b: int | None
    so_lan_nhan: int
    so_cot_nhan: int
    so_vong: int
    ly_do_dung: str


# --------------------------------------------------------------------------- S3: SVD ngẫu nhiên

def svd_ngau_nhien(A, k: int, p: int = P_MAC_DINH, q: int = 0, seed: int = 0,
                   kieu: str = "gauss") -> KetQuaNgauNhien:
    """S3: SVD ngẫu nhiên có lặp luỹ thừa (Halko, Martinsson & Tropp [9]; giả mã đề cương 4.4).

    .. code-block:: text

        Q = qr(A Ω),  Ω ngẫu nhiên n × l,  l = k + p
        lặp q lần:  Z = qr(Aᵀ Q);  Q = qr(A Z)        # QR sau MỖI phép nhân
        Q_b, R = qr(Aᵀ Q);  W, S, Zᵀ = svd(R)          # Rayleigh–Ritz
        trả Q Z[:, :k], S[:k], (Q_b W[:, :k])ᵀ

    Về toán, :math:`q` vòng cho :math:`Q` là cơ sở của :math:`(AA^T)^qA\\Omega`: giá trị kỳ dị thứ :math:`j`
    được nhân :math:`\\sigma_j^{2q+1}`, nên các hướng đuôi (:math:`j>k`) bị lấn át mạnh hơn. QR sau **mỗi**
    phép nhân là bắt buộc trong số học dấu phẩy động: không có nó, sau vài vòng mọi cột cùng hướng về
    :math:`u_1` và các hướng có :math:`\\sigma_j < \\varepsilon_{\\text{máy}}^{1/(2q+1)}\\sigma_1` bị làm tròn mất
    (Halko [9], mục 4.5). Đây chính là S1 với số vòng **cố định** :math:`q` (không có tiêu chí dừng).

    Chi phí: :math:`2q+2` lần nhân với khối :math:`l` cột, :math:`2q+2` QR cỡ :math:`m\\times l` hoặc
    :math:`n\\times l` và một SVD :math:`l \\times l`.

    Tham số
    -------
    A : ma trận thưa/đặc (không phải float64 thì đổi sang float64 một lần, xem :func:`_ma_tran_float64`),
        ``LinearOperator`` hoặc :class:`ToanTu`.
    k : số bộ ba cần. p : số cột dư, :math:`l=\\min(k+p, m, n)`. q : số vòng luỹ thừa, :math:`\\ge 0`.
    seed : hạt giống của :math:`\\Omega` (``numpy.random.default_rng``); cùng seed cho cùng kết quả.
    kieu : ``"gauss"`` (phần tử chuẩn tắc) hoặc ``"countsketch"`` (:func:`ma_tran_countsketch`).

    Không cần xử lý riêng ma trận ngang: :math:`Q` nằm trong :math:`\\mathbb R^m`, :math:`Q_b` trong
    :math:`\\mathbb R^n`, và :math:`l \\le \\min(m,n)`.
    """
    A = _ma_tran_float64(A)
    op = toan_tu(A)
    m, n = _kiem_tra_chung(op, k, q, kieu)
    if p < 0:
        raise ValueError("p phải >= 0")
    l = min(k + p, m, n)
    rng = np.random.default_rng(seed)
    Q, _ = _qr(_phac_thao(A, op, l, kieu, rng))
    so_lan = 1
    for _ in range(q):
        Z, _ = _qr(_nhan_khoi(op.rmatmat, op.rmatvec, Q))
        Q, _ = _qr(_nhan_khoi(op.matmat, op.matvec, Z))
        so_lan += 2
    U, s, Vt = _rayleigh_ritz(op, Q, k)
    so_lan += 1
    return KetQuaNgauNhien(U=U, s=s, Vt=Vt, thuat_toan="S3", kieu=kieu, l=l, q=q, b=None, so_lan_nhan=so_lan,
                           so_cot_nhan=so_lan * l, so_vong=q, ly_do_dung="du_so_vong")


# --------------------------------------------------------------------------- S6: Block Krylov

NGUONG_KHOI_SUY_BIEN = 1e-12   # |R_ii| ≤ ngưỡng·(chuẩn cột lớn nhất của khối trước khi chiếu) thì bỏ cột


def _truc_giao_khoi(B: np.ndarray | None, Y: np.ndarray) -> np.ndarray:
    """Trực chuẩn hoá khối mới :math:`Y` với cơ sở cũ :math:`B` (trực chuẩn), bỏ các cột suy biến.

    1. CGS2 theo khối: :math:`Y \\leftarrow Y - B(B^TY)`, làm **hai lần** ("twice is enough": lần một để lại
       sai số cỡ :math:`\\varepsilon\\|Y\\|\\kappa`, lần hai đưa về cỡ :math:`\\varepsilon\\|Y\\|`).
    2. QR **có chọn trụ** của phần còn lại; giữ :math:`r` cột đầu với :math:`|R_{ii}| >`
       ``NGUONG_KHOI_SUY_BIEN`` :math:`\\cdot\\max_j\\|y_j\\|` (chuẩn trước khi chiếu). Cột bị bỏ là hướng đã
       nằm trong span cũ (không gian Krylov không lớn thêm theo hướng đó) – QR Householder thường sẽ biến
       chúng thành vector tuỳ ý **không** trực giao với :math:`B`.
    3. Vì cột giữ lại có thể có chuẩn nhỏ (:math:`|R_{ii}|` sát ngưỡng) nên sau khi chuẩn hoá, phần dư dọc
       :math:`B` có thể phóng to tới :math:`\\varepsilon\\max\\|y_j\\|/|R_{ii}|`; chiếu thêm một lần và QR lại
       để đưa về cỡ :math:`\\varepsilon`.

    Trả khối :math:`m \\times r` (có thể :math:`r=0`).
    """
    thang = float(np.max(np.linalg.norm(Y, axis=0))) if Y.size else 0.0
    if not thang > 0:
        return Y[:, :0]
    if B is not None and B.shape[1]:
        for _ in range(2):
            Y = Y - B @ (B.T @ Y)
    Qy, R, _ = sl.qr(Y, mode="economic", pivoting=True, check_finite=False)
    d = np.abs(np.diag(R))
    r = int(np.sum(d > NGUONG_KHOI_SUY_BIEN * thang))
    Qy = Qy[:, :r]
    if r and B is not None and B.shape[1]:
        Qy, _ = _qr(Qy - B @ (B.T @ Qy))
    return Qy


def block_krylov(A, k: int, b: int, q: int, seed: int = 0, kieu: str = "gauss") -> KetQuaNgauNhien:
    """S6: Block Krylov ngẫu nhiên (Musco & Musco [58]; đề cương 4.4, 4.12).

    .. code-block:: text

        X_0 = trực chuẩn(A Ω),  Ω ngẫu nhiên n × b;   K = [X_0]
        với t = 1..q:
            Y = A (Aᵀ X_{t-1})                         # khối tiếp theo của (AAᵀ)^t AΩ
            Y = Y − K (Kᵀ Y), làm hai lần                # trực giao với MỌI khối cũ (CGS2)
            X_t = QR có chọn trụ của Y, bỏ cột suy biến   # (xem _truc_giao_khoi)
            K = [K, X_t]
        Rayleigh–Ritz trên K (m × b(q+1)): như S3

    Khác S3: S3 chỉ giữ khối **cuối** :math:`(AA^T)^qA\\Omega`, S6 giữ **mọi** khối, nên span của :math:`K` là
    không gian Krylov khối :math:`\\mathcal K_{q+1} = \\mathrm{span}\\{A\\Omega, (AA^T)A\\Omega, \\dots,
    (AA^T)^qA\\Omega\\}`. Không gian này chứa :math:`P(AA^T)A\\Omega` với **mọi** đa thức :math:`P` bậc
    :math:`\\le q`, trong đó có đa thức Chebyshev tách các :math:`\\sigma_i \\ge \\sigma_k` khỏi phần đuôi tốt hơn
    nhiều so với đơn thức :math:`x^q` mà S3 dùng; Rayleigh–Ritz chọn được tổ hợp tốt nhất trong không gian đó
    mà không cần biết :math:`P` (Musco & Musco [58]).

    Vì :math:`X_{t-1}` đã trực chuẩn, :math:`Y` là cơ sở của khối kế tiếp sai khác một phép biến đổi khả nghịch
    trong khối, nên span không đổi so với :math:`(AA^T)^tA\\Omega` (khi không có cột suy biến); chuẩn hoá từng
    khối tránh tràn số và tránh các cột cùng tiến về :math:`u_1`.

    Chi phí: :math:`2q+1` lần nhân với khối :math:`b` cột cộng một lần nhân :math:`A^T` với :math:`b(q+1)` cột
    (Rayleigh–Ritz): :math:`b(3q+2)` cột, ví dụ :math:`b=20, q=18`: 1.120 cột (như đề cương 5.6j). Bộ nhớ
    :math:`8\\,m\\,b(q+1)` byte cho cơ sở và :math:`8\\,n\\,b(q+1)` cho :math:`A^TK`.

    Tham số
    -------
    A : như :func:`svd_ngau_nhien`.
    k : số bộ ba cần, phải :math:`\\le b(q+1)`.
    b : số cột mỗi khối, :math:`1 \\le b \\le \\min(m,n)`. q : số khối thêm sau khối đầu, :math:`\\ge 0`.
    seed, kieu : như :func:`svd_ngau_nhien` (kiểu chỉ áp dụng cho :math:`\\Omega`).

    **Khối suy biến.** Nếu :math:`A` có hạng thấp hoặc :math:`b(q+1) > \\mathrm{rank}(A)`, khối mới có thể chỉ
    còn :math:`r<b` hướng mới: các cột suy biến bị bỏ, vòng sau nhân với khối nhỏ hơn; nếu :math:`r=0`
    (không gian Krylov đã bất biến dưới :math:`AA^T`, Ritz là giá trị kỳ dị đúng) thì dừng với
    ``ly_do_dung="het_krylov"``. Khi đó có thể trả ít hơn :math:`k` bộ ba nếu hạng của :math:`A` nhỏ hơn
    :math:`k`.
    """
    A = _ma_tran_float64(A)
    op = toan_tu(A)
    m, n = _kiem_tra_chung(op, k, q, kieu)
    if not 1 <= b <= min(m, n):
        raise ValueError(f"b phải nằm trong [1, {min(m, n)}], nhận {b}")
    if b * (q + 1) < k:
        raise ValueError(f"cơ sở Krylov b(q+1) = {b * (q + 1)} phải >= k = {k}")
    rng = np.random.default_rng(seed)
    X = _truc_giao_khoi(None, _phac_thao(A, op, b, kieu, rng))
    so_lan, so_cot = 1, b
    if X.shape[1] == 0:
        raise ValueError("A Ω = 0: A bằng 0")
    khoi = [X]
    c = X.shape[1]
    ly_do, so_vong = "du_so_vong", 0
    for _ in range(q):
        if c >= m:
            ly_do = "het_chieu"
            break
        Y = _nhan_khoi(op.matmat, op.matvec, _nhan_khoi(op.rmatmat, op.rmatvec, X))
        so_lan += 2
        so_cot += 2 * X.shape[1]
        K = np.hstack(khoi) if len(khoi) > 1 else khoi[0]
        X = _truc_giao_khoi(K, Y)
        if X.shape[1] == 0:
            ly_do = "het_krylov"
            break
        khoi.append(X)
        c += X.shape[1]
        so_vong += 1
    K = np.hstack(khoi) if len(khoi) > 1 else khoi[0]
    U, s, Vt = _rayleigh_ritz(op, K, k)
    so_lan += 1
    so_cot += K.shape[1]
    return KetQuaNgauNhien(U=U, s=s, Vt=Vt, thuat_toan="S6", kieu=kieu, l=K.shape[1], q=q, b=b,
                           so_lan_nhan=so_lan, so_cot_nhan=so_cot, so_vong=so_vong, ly_do_dung=ly_do)


# --------------------------------------------------------------------------- S4, S5: thư viện và ma trận Gram

@dataclass
class KetQuaThuVien:
    """Kết quả của :func:`s4_arpack` (S4) và :func:`s5_tri_rieng_gram` (S5).

    ``phia``: ``"AtA"`` (Gram :math:`A^TA`, cỡ :math:`n\\times n`, khi :math:`n\\le m`) hoặc ``"AAt"``.
    ``so_cot_A``, ``so_cot_At``: số cột đã nhân với :math:`A`, :math:`A^T` **qua toán tử** trong lần gọi này.
    ``so_buoc``: số lần áp toán tử Gram :math:`x\\mapsto A^T(Ax)` (S4 và S5 dạng toán tử; mỗi lần là một cột
    mỗi phía); ``None`` khi S5 dựng Gram đặc. ``cach``: S4 ``"svds_arpack"``; S5 ``"dac"`` hoặc ``"toan_tu"``.
    ``dung_gram``: S5 đặc – Gram dựng bằng tích ma trận (``"tich_ma_tran"``, không đi qua toán tử, nên không
    vào ``so_cot_*``) hay bằng :math:`N` cột của toán tử (``"qua_toan_tu"``). ``lambda_``: trị riêng của Gram
    (S5), giảm dần. ``ly_do_dung``: ``"hoi_tu_arpack"`` (ARPACK báo hội tụ; nếu không, SciPy ném
    ``ArpackNoConvergence``) hoặc ``"eigh_day_du"``.
    """
    U: np.ndarray
    s: np.ndarray
    Vt: np.ndarray
    thuat_toan: str
    cach: str
    phia: str
    so_cot_A: int
    so_cot_At: int
    so_buoc: int | None
    ly_do_dung: str
    dung_gram: str | None = None
    lambda_: np.ndarray | None = field(default=None, repr=False)


def _kiem_tra_k(op: ToanTu, k: int, nghiem_ngat: bool) -> int:
    N = min(op.shape)
    tran = N - 1 if nghiem_ngat else N
    if not 1 <= k <= tran:
        raise ValueError(f"k phải nằm trong [1, {tran}], nhận {k}")
    return N


def s4_arpack(A, k: int, tol: float = 0.0, seed: int = 0, ncv: int | None = None,
              maxiter: int | None = None) -> KetQuaThuVien:
    """S4: ``scipy.sparse.linalg.svds(..., solver="arpack")`` trên toán tử đếm (đối chiếu thư viện).

    Mã nguồn ``svds`` của SciPy 1.18: với :math:`A` cao (:math:`m\\ge n`), gọi ``eigsh`` (ARPACK, Lanczos đối
    xứng **khởi động lại ngầm**, Lehoucq, Sorensen & Yang 1998) cho :math:`k` trị riêng lớn nhất của toán tử
    :math:`x\\mapsto A^T(Ax)` với sai số ``tol**2``, trực chuẩn hoá lại vector riêng :math:`V` bằng QR, rồi lấy
    SVD của ma trận nhỏ :math:`AV` (:math:`m\\times k`): :math:`AV = \\hat U\\Sigma\\hat W^T`,
    :math:`\\tilde U=\\hat U`, :math:`\\tilde V=V\\hat W`. Bước cuối là Rayleigh–Ritz trên :math:`A` (không lấy
    :math:`\\sqrt{\\lambda}`), nên :math:`\\sigma` lớn không chịu bình phương số điều kiện như S5.
    Với :math:`A` ngang thì đổi vai :math:`A\\leftrightarrow A^T`.

    Đếm (lý thuyết, :math:`m \\ge n`): ``so_cot_At`` = số lần áp Gram :math:`J` (do ARPACK quyết định),
    ``so_cot_A`` = :math:`J + k` (thêm :math:`AV`). Hàm trả :math:`J` trong ``so_buoc``.

    Tham số
    -------
    A : ma trận thưa/đặc, ``LinearOperator`` hoặc :class:`ToanTu`.
    k : số bộ ba, :math:`1\\le k<\\min(m,n)` (ràng buộc của ARPACK).
    tol : sai số tương đối cho :math:`\\sigma`; ``0`` là độ chính xác máy (mặc định của ``svds``).
    seed : hạt giống của vector khởi đầu ``v0`` (chuẩn tắc, cỡ :math:`\\min(m,n)`). ARPACK là tất định với
        ``v0`` cố định.
    ncv, maxiter : như ``svds``/``eigsh`` (mặc định ``ncv`` = :math:`\\min(N, \\max(2k+1, 20))`).
    """
    op, d = dem_phep_nhan(_ma_tran_float64(A))
    N = _kiem_tra_k(op, k, nghiem_ngat=True)
    v0 = np.random.default_rng(seed).standard_normal(N)
    U, s, Vt = spl.svds(_linear_operator(op), k=k, tol=tol, v0=v0, ncv=ncv, maxiter=maxiter, solver="arpack")
    th = np.argsort(s)[::-1]
    m, n = op.shape
    return KetQuaThuVien(U=np.ascontiguousarray(U[:, th]), s=s[th].copy(), Vt=np.ascontiguousarray(Vt[th]),
                         thuat_toan="S4", cach="svds_arpack", phia="AtA" if m >= n else "AAt", so_cot_A=d.cot_A,
                         so_cot_At=d.cot_At, so_buoc=min(d.cot_A, d.cot_At), ly_do_dung="hoi_tu_arpack")


KIEU_S5 = ("dac", "toan_tu")
KHOI_DUNG_GRAM = 512     # số cột mỗi khối khi dựng Gram đặc qua toán tử


def s5_tri_rieng_gram(A, k: int, cach: str = "dac", tol: float = 0.0, seed: int = 0, ncv: int | None = None,
                      maxiter: int | None = None) -> KetQuaThuVien:
    """S5: :math:`k` trị riêng lớn nhất của ma trận Gram phía nhỏ hơn, :math:`\\sigma_i=\\sqrt{\\lambda_i}`.

    Với :math:`n\\le m`: :math:`G=A^TA` (:math:`n\\times n`), :math:`Gv_i=\\lambda_iv_i`,
    :math:`\\sigma_i=\\sqrt{\\lambda_i}`, :math:`u_i=Av_i/\\sigma_i`. Với :math:`m<n`: :math:`G=AA^T`, vector riêng
    là :math:`u_i`, :math:`v_i=A^Tu_i/\\sigma_i`. Chọn phía nhỏ hơn vì :math:`G` nhỏ hơn và hai phía có cùng
    trị riêng khác 0 (đề cương 4.4 viết :math:`AA^T`; với tập chính :math:`n = 5.496 < m = 11.155` nên phía nhỏ
    là :math:`A^TA`).

    - ``cach="dac"``: dựng :math:`G` đặc (ma trận thưa/đặc: tích ma trận :math:`A^TA`, rồi đổi sang đặc;
      toán tử: :math:`A^T(AI_N)` theo khối ``KHOI_DUNG_GRAM`` cột, được đếm), rồi
      ``scipy.linalg.eigh(subset_by_index=...)`` (LAPACK ``syevr``): chi phí :math:`O(N^3)` cho bước đưa về ba
      đường chéo, bộ nhớ :math:`8N^2` byte. Tất định, không dùng ``seed``.
    - ``cach="toan_tu"``: ``eigsh`` (ARPACK) trên :math:`x\\mapsto A^T(Ax)`, không lập :math:`G`; ``v0`` theo
      ``seed``; ``tol`` cho trị riêng (0 = độ chính xác máy).

    **Bình phương số điều kiện.** ``eigh`` ổn định lùi: :math:`\\lambda_i` có sai số tuyệt đối cỡ
    :math:`\\varepsilon\\|G\\|=\\varepsilon\\sigma_1^2`. Vì :math:`\\delta\\sigma_i\\approx\\delta\\lambda_i/(2\\sigma_i)`,
    sai số tương đối của :math:`\\sigma_i` cỡ :math:`\\tfrac12\\varepsilon(\\sigma_1/\\sigma_i)^2`, so với
    :math:`\\varepsilon\\,\\sigma_1/\\sigma_i` khi tính SVD trực tiếp trên :math:`A`. Khi
    :math:`\\sigma_i\\lesssim\\sqrt{\\varepsilon}\\,\\sigma_1\\approx1{,}5\\cdot10^{-8}\\sigma_1`, :math:`\\lambda_i`
    chìm trong sai số làm tròn (có thể âm; hàm cắt về 0) và mất hết chữ số đúng. Vector :math:`u_i=Av_i/\\sigma_i`
    còn khuếch đại sai số của :math:`v_i` thêm hệ số :math:`\\sigma_1/\\sigma_i`. LSA chỉ cần :math:`k` giá trị
    **lớn nhất**, với :math:`\\sigma_1/\\sigma_k` nhỏ (tập chính: :math:`\\sigma_1/\\sigma_{300}\\approx5`), nên
    ảnh hưởng ở đây nhỏ; minh hoạ bằng ma trận có phổ rộng trong
    ``tests/test_svd_s4_s5.py::test_s5_mat_chinh_xac_sigma_nho``.

    **σ nhỏ hoặc k lớn hơn hạng.** Nếu :math:`\\lambda_i\\le0` (do làm tròn, hoặc :math:`k>\\mathrm{rank}(A)`) thì
    :math:`\\sigma_i=0` và cột tương ứng của vector dựng lại (:math:`u_i`, hoặc :math:`v_i` khi Gram là
    :math:`AA^T`) được đặt bằng **0**, không chuẩn hoá. Nếu :math:`0<\\sigma_i` nhưng nhỏ, :math:`Av_i/\\sigma_i`
    vẫn được tính nhưng **không chuẩn hoá lại**: chuẩn của nó có thể khác 1 và các cột mất trực giao. Hàm phát
    ``RuntimeWarning`` khi có :math:`\\sigma_i\\le\\sqrt{\\varepsilon}\\,\\sigma_1` (kể cả :math:`\\sigma_i=0`),
    vì khi đó :math:`\\sigma_i` không còn chữ số đúng nào.

    ``which``: dạng toán tử gọi ``eigsh(which="LA")`` (trị riêng đại số lớn nhất), còn ``svds`` trong S4 gọi
    ``which="LM"`` (trị tuyệt đối lớn nhất). Với ma trận Gram nửa xác định dương mọi trị riêng :math:`\\ge0`, nên
    hai lựa chọn chọn cùng các trị riêng (trừ trị riêng âm cỡ :math:`\\varepsilon\\sigma_1^2` do làm tròn, vốn
    không thuộc *k* giá trị lớn nhất khi :math:`\\sigma_k\\gg\\sqrt\\varepsilon\\sigma_1`).

    Đếm (lý thuyết, :math:`n\\le m`): dạng đặc với ma trận: ``so_cot_A`` = :math:`k`, ``so_cot_At`` = 0 (dựng
    :math:`G` bằng tích ma trận, không đếm theo cột); dạng toán tử: ``so_cot_At`` = :math:`J`, ``so_cot_A`` =
    :math:`J+k`.
    """
    if cach not in KIEU_S5:
        raise ValueError(f"cach phải là một trong {KIEU_S5}, nhận {cach!r}")
    A = _ma_tran_float64(A)
    op, d = dem_phep_nhan(A)
    m, n = op.shape
    N = _kiem_tra_k(op, k, nghiem_ngat=(cach == "toan_tu"))
    gram_V = n <= m                           # True: G = AᵀA, vector riêng là v_i

    def ap_gram(X):
        return op.rmatmat(op.matmat(X)) if gram_V else op.matmat(op.rmatmat(X))

    dung_gram, so_buoc = None, None
    if cach == "dac":
        if sp.issparse(A) or isinstance(A, np.ndarray):
            M = sp.csr_matrix(A) if sp.issparse(A) else A
            G = (M.T @ M) if gram_V else (M @ M.T)
            G = G.toarray() if sp.issparse(G) else np.asarray(G)
            dung_gram = "tich_ma_tran"
        else:
            G = np.empty((N, N))
            for c in range(0, N, KHOI_DUNG_GRAM):
                E = np.zeros((N, min(KHOI_DUNG_GRAM, N - c)))
                E[np.arange(c, c + E.shape[1]), np.arange(E.shape[1])] = 1.0
                G[:, c:c + E.shape[1]] = np.asarray(ap_gram(E), dtype=np.float64).reshape(N, -1)
            dung_gram = "qua_toan_tu"
        lam, Z = sl.eigh(G, subset_by_index=[N - k, N - 1], driver="evr", check_finite=False)
        del G
        ly_do = "eigh_day_du"
    else:
        L = spl.LinearOperator((N, N), matvec=lambda x: np.asarray(ap_gram(x), dtype=np.float64).ravel(),
                               matmat=lambda X: np.asarray(ap_gram(X), dtype=np.float64), dtype=np.float64)
        v0 = np.random.default_rng(seed).standard_normal(N)
        lam, Z = spl.eigsh(L, k=k, which="LA", tol=tol, v0=v0, ncv=ncv, maxiter=maxiter)
        so_buoc = d.cot_A
        ly_do = "hoi_tu_arpack"
    th = np.argsort(lam)[::-1]
    lam, Z = lam[th], np.ascontiguousarray(Z[:, th])
    s = np.sqrt(np.maximum(lam, 0.0))
    W = np.asarray(op.matmat(Z) if gram_V else op.rmatmat(Z), dtype=np.float64)   # m × k (hoặc n × k)
    nguong = np.sqrt(np.finfo(np.float64).eps) * s[0] if s[0] > 0 else np.inf
    if np.any(s <= nguong):
        warnings.warn(f"S5: {int(np.sum(s <= nguong))} giá trị σ_i ≤ √ε·σ_1 = {nguong:.1e} (σ nhỏ nhất "
                      f"{s[-1]:.1e}): σ_i = √λ_i không còn chữ số đúng; cột dựng lại với σ_i = 0 được đặt bằng 0",
                      RuntimeWarning, stacklevel=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        W = np.where(s > 0, W / s, 0.0)
    if gram_V:
        U, Vt = W, Z.T.copy()
    else:
        U, Vt = Z, W.T.copy()
    return KetQuaThuVien(U=U, s=s, Vt=Vt, thuat_toan="S5", cach=cach, phia="AtA" if gram_V else "AAt",
                         so_cot_A=d.cot_A, so_cot_At=d.cot_At, so_buoc=so_buoc, ly_do_dung=ly_do,
                         dung_gram=dung_gram, lambda_=lam)


# --------------------------------------------------------------------------- chỉ số chất lượng

def do_chat_luong(A, U: np.ndarray, s: np.ndarray, Vt: np.ndarray, s_tham_chieu: np.ndarray | None = None,
                  fro2: float | None = None) -> dict:
    """Các chỉ số chất lượng của một SVD rút gọn :math:`(\\tilde U, \\tilde\\sigma, \\tilde V^T)` (đề cương 5.2).

    - ``sai_so_sigma``: :math:`\\max_{i\\le k}|\\tilde\\sigma_i-\\sigma_i|/\\sigma_i` so với S0
      (``sai_so_sigma_tung`` là từng :math:`i`). Cần ``s_tham_chieu``.
    - ``phan_du``: :math:`\\max_i(\\|A\\tilde v_i-\\tilde\\sigma_i\\tilde u_i\\|+\\|A^T\\tilde u_i-\\tilde\\sigma_i\\tilde v_i\\|)/\\sigma_1`,
      :math:`\\sigma_1` của S0 nếu có, nếu không thì :math:`\\tilde\\sigma_1`. Không cần nghiệm tham chiếu.
    - ``mat_truc_giao``: :math:`\\max(\\|\\tilde U^T\\tilde U-I\\|_{\\max},\\|\\tilde V^T\\tilde V-I\\|_{\\max})`.
    - ``do_vuot_toi_uu``: :math:`\\|A-\\tilde A_k\\|_F/\\|A-A_k\\|_F-1`. Mẫu số là chặn Eckart–Young
      :math:`\\sqrt{\\sum_{i>k}\\sigma_i^2}=\\sqrt{\\|A\\|_F^2-\\sum_{i\\le k}\\sigma_i^2}` (chỉ cần :math:`k`
      giá trị đầu của S0). Tử số tính **không dựng** :math:`\\tilde A_k` đặc và không giả định
      :math:`\\tilde U,\\tilde V` trực chuẩn:

      .. math::

          \\|A-\\tilde A_k\\|_F^2 = \\|A\\|_F^2 - 2\\sum_i\\tilde\\sigma_i\\tilde u_i^TA\\tilde v_i
          + \\langle \\tilde\\Sigma\\tilde U^T\\tilde U\\tilde\\Sigma,\\ \\tilde V^T\\tilde V\\rangle_F .

      Khi có ``s_tham_chieu`` mới tính được. Kết quả được viết dưới dạng :math:`(e^2-o^2)/(o(e+o))` với
      :math:`e=\\|A-\\tilde A_k\\|_F`, :math:`o=\\|A-A_k\\|_F`: dạng này chỉ tránh phép trừ **sau khi lấy
      căn** (:math:`e/o-1`), **không** tránh được triệt tiêu trong :math:`e^2-o^2`, vì cả :math:`e^2` và
      :math:`o^2` đều là :math:`\\|A\\|_F^2` trừ đi một lượng cỡ năng lượng giữ lại :math:`E\\|A\\|_F^2`. Sai số
      làm tròn của chỉ số vì vậy cỡ :math:`\\varepsilon_{\\text{máy}}/(2(1-E))`: cỡ :math:`10^{-16}` khi
      :math:`E` nhỏ (ma trận văn bản, :math:`E` = 14–28%), nhưng lớn dần khi :math:`E\\to1`. Khi
      :math:`o^2\\le` ``HE_SO_O2_NHO`` :math:`\\cdot k\\,\\varepsilon_{\\text{máy}}\\|A\\|_F^2` (tức :math:`A` có
      hạng :math:`\\le k` trong phạm vi làm tròn, chặn Eckart–Young bằng 0) chỉ số không xác định và trả ``nan``.
    """
    U = np.asarray(U)
    Vt = np.asarray(Vt)
    s = np.asarray(s, dtype=np.float64)
    k = s.size
    fro2 = frobenius_binh_phuong(A) if fro2 is None else float(fro2)
    AV = A @ Vt.T                      # m × k
    AtU = (U.T @ A).T if not sp.issparse(A) else _chuyen_vi(A) @ U   # n × k
    sigma1 = float(s_tham_chieu[0]) if s_tham_chieu is not None else float(s[0])
    r1 = np.linalg.norm(AV - U * s, axis=0)
    r2 = np.linalg.norm(AtU - Vt.T * s, axis=0)
    Ik = np.eye(k)
    UtU = U.T @ U
    VtV = Vt @ Vt.T
    ra = {
        "k": k,
        "phan_du": float(np.max(r1 + r2) / sigma1),
        "mat_truc_giao_U": float(np.abs(UtU - Ik).max()),
        "mat_truc_giao_V": float(np.abs(VtV - Ik).max()),
    }
    ra["mat_truc_giao"] = max(ra["mat_truc_giao_U"], ra["mat_truc_giao_V"])
    # ||A - Ã||_F^2 theo công thức khai triển.
    tich_cheo = float(np.sum(s * np.einsum("ij,ij->j", U, AV)))           # Σ σ̃_i ũ_iᵀ A ṽ_i
    chuan_xx = float(np.sum((s[:, None] * UtU * s[None, :]) * VtV))       # ||Ã||_F^2
    sai_so2 = fro2 - 2.0 * tich_cheo + chuan_xx
    ra["sai_so_xap_xi_F"] = float(np.sqrt(max(sai_so2, 0.0)))
    ra["sai_so_xap_xi_tuong_doi"] = ra["sai_so_xap_xi_F"] / np.sqrt(fro2)
    if s_tham_chieu is not None:
        sr = np.asarray(s_tham_chieu, dtype=np.float64)[:k]
        tung = np.abs(s - sr) / sr
        ra["sai_so_sigma"] = float(tung.max())
        ra["sai_so_sigma_tung"] = tung
        toi_uu2 = fro2 - float(np.dot(sr, sr))
        ra["chan_eckart_young_F"] = float(np.sqrt(max(toi_uu2, 0.0)))
        ra["nang_luong_giu_lai"] = float(np.dot(sr, sr) / fro2)
        if toi_uu2 > HE_SO_O2_NHO * k * np.finfo(np.float64).eps * fro2:
            # (e^2 - o^2) / (o (e + o)): tránh trừ sau khi lấy căn; e^2 - o^2 vẫn chịu sai số cỡ eps·||A||_F^2.
            e = ra["sai_so_xap_xi_F"]
            o = np.sqrt(toi_uu2)
            ra["do_vuot_toi_uu"] = float((sai_so2 - toi_uu2) / (o * (e + o)))
        else:
            ra["do_vuot_toi_uu"] = float("nan")   # A có hạng ≤ k (trong phạm vi làm tròn): chỉ số không xác định
    return ra


# --------------------------------------------------------------------------- N2: ổn định số

def mat_truc_giao_tung_buoc(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mất trực giao của cơ sở Lanczos sau **từng** bước: với :math:`Q_j` là :math:`j` cột đầu của ``Q``,
    trả hai mảng độ dài :math:`p` (số cột):

    - ``chuan_max[j-1]`` = :math:`\\|I-Q_j^TQ_j\\|_{\\max}` (định nghĩa của đề cương 5.2);
    - ``chuan_F[j-1]`` = :math:`\\|I-Q_j^TQ_j\\|_F`.

    Chỉ tính :math:`G=Q^TQ` một lần (:math:`O(mp^2)`), rồi cộng dồn theo tiền tố: khối :math:`j\\times j` của
    :math:`G-I` có thêm hàng/cột :math:`j` so với khối :math:`(j-1)\\times(j-1)`, nên
    :math:`\\|\\cdot\\|_F^2` tăng :math:`2\\sum_{a<j}E_{ja}^2+E_{jj}^2` và :math:`\\|\\cdot\\|_{\\max}` là max cộng dồn
    của :math:`\\max_{a\\le j}|E_{ja}|`.
    """
    Q = np.asarray(Q, dtype=np.float64)
    E = Q.T @ Q - np.eye(Q.shape[1])
    E = (E + E.T) / 2                    # đối xứng hoá: G tính bằng BLAS có thể lệch đối xứng cỡ ε
    T = np.tril(E)                       # hàng j: E[j, :j+1]
    hang_max = np.abs(T).max(axis=1)
    them = 2.0 * np.sum(T * T, axis=1) - np.diag(E) ** 2
    return np.maximum.accumulate(hang_max), np.sqrt(np.cumsum(them))


def nang_luong_va_sai_so(s: np.ndarray, fro2: float, cac_k) -> list[dict]:
    """Bảng năng lượng giữ lại và sai số Frobenius tương đối của ma trận tối ưu hạng :math:`k` (Eckart–Young).

    ``s``: phổ đầy đủ (hoặc ít nhất :math:`\\max k` giá trị lớn nhất, giảm dần); ``fro2`` = :math:`\\|A\\|_F^2`.
    Năng lượng :math:`E_k=\\sum_{i\\le k}\\sigma_i^2/\\|A\\|_F^2`; sai số
    :math:`\\|A-A_k\\|_F/\\|A\\|_F=\\sqrt{1-E_k}`. Khi có phổ đầy đủ, phần đuôi được tính thẳng
    :math:`\\sqrt{\\sum_{i>k}\\sigma_i^2}/\\|A\\|_F` (tránh trừ hai số gần nhau khi :math:`E_k\\to1`) và trả cả hai.
    "Phổ đầy đủ" nghĩa là :math:`|\\sum_i\\sigma_i^2-\\|A\\|_F^2|\\le10^{-10}\\|A\\|_F^2`; nếu không (chỉ có
    :math:`k` giá trị đầu), ``sai_so_F_tuong_doi_tu_duoi`` là ``nan``.
    """
    s = np.asarray(s, dtype=np.float64)
    pho_day_du = abs(float(np.dot(s, s)) - fro2) <= 1e-10 * fro2
    ra = []
    for k in cac_k:
        if k > s.size:
            raise ValueError(f"k = {k} lớn hơn số giá trị kỳ dị đã có ({s.size})")
        e = float(np.dot(s[:k], s[:k]) / fro2)
        d = {"k": int(k), "nang_luong": e, "sai_so_F_tuong_doi": float(np.sqrt(max(1.0 - e, 0.0))),
             "sigma_k": float(s[k - 1]), "sigma_k_tren_sigma_1": float(s[k - 1] / s[0])}
        if k < s.size:
            d["sai_so_F_tuong_doi_tu_duoi"] = (float(np.sqrt(np.dot(s[k:], s[k:]) / fro2)) if pho_day_du
                                              else float("nan"))
        ra.append(d)
    return ra
