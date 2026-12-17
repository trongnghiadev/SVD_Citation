"""SVD rút gọn cho LSA: nghiệm tham chiếu S0, lặp không gian con S1, Golub–Kahan–Lanczos S2 và các chỉ số chất
lượng (đề cương 4.3–4.4, 5.2).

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

**Chỉ số chất lượng** (đề cương mục 5.2), hàm :func:`do_chat_luong`.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp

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
    ``so_lan_nhan`` đếm số lần nhân :math:`A` hoặc :math:`A^T` với một khối :math:`l` cột.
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


def lap_khong_gian_con(A, k: int, p: int = P_MAC_DINH, so_vong_toi_da: int = SO_VONG_MAC_DINH,
                       tol: float = TOL_MAC_DINH, seed: int = 0) -> KetQuaSVD:
    """S1: lặp không gian con với QR, rồi Rayleigh–Ritz; nhận :math:`A` thưa (scipy.sparse) hoặc đặc.

    Tham số
    -------
    A : ma trận :math:`m \\times n`.
    k : số giá trị kỳ dị cần, :math:`1 \\le k \\le \\min(m, n)`.
    p : số cột dư; :math:`l = \\min(k + p, \\min(m, n))`.
    so_vong_toi_da : số vòng tối đa; mỗi vòng gồm nhân :math:`A^T`, QR, nhân :math:`A`, QR.
    tol : dừng khi thay đổi tương đối lớn nhất của :math:`k` giá trị kỳ dị giữa hai vòng liên tiếp nhỏ hơn
        ``tol``. Đặt ``tol=0`` để luôn chạy đủ ``so_vong_toi_da``.
    seed : hạt giống của :math:`\\Omega` (``numpy.random.default_rng``); cùng seed cho cùng kết quả.
    """
    m, n = A.shape
    if not 1 <= k <= min(m, n):
        raise ValueError(f"k phải nằm trong [1, {min(m, n)}], nhận {k}")
    if so_vong_toi_da < 1:
        raise ValueError("so_vong_toi_da phải >= 1")
    l = min(k + p, m, n)
    At = _chuyen_vi(A)
    omega = np.random.default_rng(seed).standard_normal((n, l))
    Q, _ = _qr(A @ omega)                     # vòng 0: Q là cơ sở trực chuẩn của range(A Ω)
    so_lan_nhan = 1
    cu = None
    ls_s, ls_d = [], []
    hoi_tu = False
    for t in range(1, so_vong_toi_da + 1):
        Z, _ = _qr(At @ Q)                    # nửa vòng 1: Z = qr(A^T Q), cơ sở của không gian hàng
        Q, R = _qr(A @ Z)                     # nửa vòng 2: QR = qr(A Z), cơ sở của không gian cột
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
    B = (At @ Q).T
    so_lan_nhan += 1
    Ub, s, Vt = sl.svd(B, full_matrices=False, lapack_driver="gesdd", check_finite=False)
    return KetQuaSVD(U=Q @ Ub[:, :k], s=s[:k].copy(), Vt=Vt[:k].copy(), so_vong=t, hoi_tu=hoi_tu, l=l,
                     so_lan_nhan=so_lan_nhan, lich_su_sigma=np.array(ls_s), lich_su_thay_doi=np.array(ls_d))


# --------------------------------------------------------------------------- S2: toán tử

NGUONG_HONG = 1e-12      # α hoặc β ≤ NGUONG_HONG·(ước lượng ‖A‖) thì coi bằng 0: hết không gian Krylov
TOL_S2_MAC_DINH = 1e-8   # dừng khi β_j |e_j^T x_i| ≤ tol·θ_1 với mọi i ≤ k
KIEM_TRA_MOI = 10        # ước lượng phần dư mỗi bao nhiêu bước


@dataclass(frozen=True)
class ToanTu:
    """Ma trận :math:`A` (:math:`m \\times n`) chỉ được biết qua hai phép nhân.

    ``matvec(x)`` trả :math:`Ax` (:math:`x` cỡ :math:`n`), ``rmatvec(y)`` trả :math:`A^Ty` (:math:`y` cỡ
    :math:`m`). S2 chỉ gọi hai hàm này với **vector** một chiều. Dùng khi :math:`A` không được dựng ra, ví dụ
    ma trận phân tích tương ứng :math:`D_r^{-1/2}(P-rc^T)D_c^{-1/2}` (đề cương 4.11): đặc nếu dựng, nhưng nhân
    được bằng một phép nhân thưa trừ một số hạng hạng 1.
    """
    shape: tuple[int, int]
    matvec: Callable[[np.ndarray], np.ndarray]
    rmatvec: Callable[[np.ndarray], np.ndarray]
    dtype: np.dtype = np.dtype(np.float64)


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
        return ToanTu(tuple(A.shape), A.__matmul__, At.__matmul__, A.dtype)
    if hasattr(A, "matvec") and hasattr(A, "rmatvec"):
        dt = np.dtype(A.dtype) if getattr(A, "dtype", None) is not None else np.dtype(np.float64)
        return ToanTu(tuple(A.shape), A.matvec, A.rmatvec, dt)
    D = np.asarray(A)
    if D.ndim != 2:
        raise ValueError("A phải là ma trận hai chiều")
    if not np.issubdtype(D.dtype, np.floating):
        D = D.astype(np.float64)
    return ToanTu(D.shape, D.__matmul__, D.T.__matmul__, D.dtype)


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
        opT = ToanTu((n, m), op.rmatvec, op.matvec, op.dtype)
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
