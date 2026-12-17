"""SVD rút gọn cho LSA: nghiệm tham chiếu S0, lặp không gian con S1 và các chỉ số chất lượng (đề cương 4.3–4.4, 5.2).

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

**Chỉ số chất lượng** (đề cương mục 5.2), hàm :func:`do_chat_luong`.
"""
from __future__ import annotations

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
