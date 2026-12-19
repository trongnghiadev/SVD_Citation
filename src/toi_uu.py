"""Tối ưu tính toán số hướng 3 và hướng 4 (đề cương 4.7) và các hướng bổ sung N10 (đề cương 4.12).

Mô-đun này **không** thay hàm nào đã khoá (``src/svd.py``, ``src/retrieval.py``...); nó chỉ thêm các biến thể
để đo trong N4, N5, N10. Mọi hàm đều nhận ma trận tf×idf :math:`A` (:math:`m\\times n`, hàng là từ, cột là
tài liệu, chỉ kho) như ``src/weighting.py``, trừ các hàm N10 nhận ma trận tổng quát.

**Hướng 3 – chiếu ngẫu nhiên và lấy mẫu.**

- *Chiếu Johnson–Lindenstrauss* (:class:`ChieuJL`): :math:`R\\in\\mathbb R^{m\\times d}` có phần tử
  :math:`N(0,1)/\\sqrt d` độc lập; toạ độ tài liệu là hàng của :math:`Y=A^TR` (:math:`n\\times d`), toạ độ truy
  vấn là :math:`R^Tq`. Bổ đề JL: với :math:`d=O(\\varepsilon^{-2}\\log N)` mọi tích vô hướng giữa :math:`N` vector
  được giữ trong sai số :math:`\\varepsilon\\|x\\|\\|y\\|` với xác suất cao, nên cosine trên :math:`Y` **xấp xỉ
  cosine TF-IDF (T1)**, không tìm cấu trúc ngữ nghĩa như LSA. Vì vậy JL là đối chứng để tách tác dụng "giảm
  chiều" khỏi tác dụng "ngữ nghĩa" (đề cương 4.7).
- *Lấy mẫu tài liệu rồi folding-in* (:func:`lsa_lay_mau`): chọn ngẫu nhiên :math:`s` cột của :math:`A` (không
  lặp), tính SVD rút gọn của :math:`A_S` (cùng S2 như cấu hình khoá), rồi đặt **mọi** tài liệu vào không gian
  :math:`k` chiều bằng folding-in :math:`v_j=\\Sigma_k^{-1}U_k^Ta_j` (như truy vấn). df, idf vẫn tính trên cả kho;
  chỉ SVD dùng mẫu. Xấp xỉ khi đó là :math:`U_kU_k^TA`, sai số :math:`\\|A\\|_F^2-\\|U_k^TA\\|_F^2`
  (:func:`nang_luong_chieu`).
- SVD ngẫu nhiên (S3) và Block Krylov (S6) dùng lại ``src.svd``; :func:`svd_ngau_nhien_qr` là S3 với QR
  thay được (hướng 4).

**Hướng 4 – tối ưu phép toán ma trận.**

- *Truy vấn theo lô* (:func:`diem_lsa_theo_lo` so với :func:`diem_lsa_tung_truy_van`): cùng công thức cosine
  của ``retrieval.LSA.diem``, một phép nhân ma trận :math:`\\hat Z\\hat D^T` (BLAS-3) thay cho một vòng lặp tích
  ma trận–vector (BLAS-2).
- *Chọn top k* (:func:`top_k_sap_xep_day_du`): sắp xếp toàn bộ mỗi hàng :math:`O(n\\log n)`, đối chứng với
  ``retrieval.top_k`` (``argpartition``, :math:`O(n)`); cùng quy tắc hoà.
- *CholeskyQR2* (:func:`cholesky_qr2`): :math:`R_1=\\mathrm{chol}(Y^TY)`, :math:`Q_1=YR_1^{-1}`, lặp thêm một
  lần trên :math:`Q_1`; :math:`R=R_2R_1`. Chủ yếu là BLAS-3 (``syrk``/``gemm`` và giải tam giác), nên nhanh hơn
  Householder (``geqrf`` + ``orgqr``, nhiều bước BLAS-2). Lần lặp đầu mất trực giao cỡ
  :math:`\\kappa(Y)^2u`; lần hai đưa về cỡ :math:`u` khi :math:`\\kappa(Y)^2u\\lesssim1` (Yamamoto và cộng sự
  [21]). Khi :math:`\\kappa(Y)\\gtrsim u^{-1/2}\\approx10^8`, :math:`Y^TY` mất tính xác định dương trong số học
  dấu phẩy động: Cholesky **thất bại** (hoặc thành công nhưng :math:`Q` không trực giao). Hàm bắt cả hai trường
  hợp và **quay về Householder**.
- *TSQR* (:func:`tsqr`): QR từng khối hàng song song, rồi QR của các :math:`R_i` xếp chồng.

**N10.** Nhân ma trận thưa với từng cột (:func:`nhan_tung_cot`), với cả khối (SpMM, ``A @ X``), chia hàng theo
luồng (:func:`nhan_chia_luong`); Frequent Directions (:func:`frequent_directions`) kèm một lượt Rayleigh–Ritz
(:func:`rayleigh_ritz_hang`).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp

from src import svd as sv
from src.retrieval import LSA, NGUONG_RONG_LSA

NGUONG_TRUC_GIAO_CQR2 = 1e-12   # ‖QᵀQ − I‖_max lớn hơn thì coi CholeskyQR2 không đạt và quay về Householder


# =========================================================================== hướng 3

def ma_tran_jl(m: int, d: int, seed: int = 0) -> np.ndarray:
    """Ma trận chiếu JL :math:`R` (:math:`m\\times d`), phần tử :math:`N(0,1)/\\sqrt d` độc lập
    (``numpy.random.default_rng(seed)``), nên :math:`E[R R^T]=I` và :math:`E\\|R^Tx\\|^2=\\|x\\|^2`."""
    if m < 1 or d < 1:
        raise ValueError("m, d phải >= 1")
    return np.random.default_rng(seed).standard_normal((m, d)) / np.sqrt(d)


@dataclass
class ChieuJL:
    """Biểu diễn tài liệu bằng chiếu JL :math:`y_j=R^Ta_j`; điểm là :math:`\\cos(R^Tq, y_j)`.

    ``R`` (:math:`m\\times d`); ``_Y``: toạ độ tài liệu đã chuẩn hoá độ dài 1 (:math:`n\\times d`). Truy vấn rỗng:
    :math:`\\|R^Tq\\|\\le` ``NGUONG_RONG_LSA``:math:`\\cdot\\|q\\|` (như LSA), điểm 0.
    """
    R: np.ndarray
    _Y: np.ndarray = field(repr=False)

    @classmethod
    def hoc(cls, A, d: int, seed: int = 0) -> "ChieuJL":
        """Dựng :math:`R` và toạ độ tài liệu :math:`A^TR` (một phép nhân thưa – đặc)."""
        R = ma_tran_jl(A.shape[0], d, seed)
        Y = np.asarray(A.T @ R)
        ny = np.linalg.norm(Y, axis=1, keepdims=True)
        return cls(R, Y / np.where(ny > 0, ny, 1.0))

    @property
    def d(self) -> int:
        return int(self.R.shape[1])

    def _RTq(self, Aq) -> np.ndarray:
        if Aq.shape[0] != self.R.shape[0]:
            raise ValueError("số hàng của Aq phải bằng số từ của kho")
        if sp.issparse(Aq):
            return np.asarray(sp.csr_matrix(Aq.T) @ self.R)
        return np.asarray(Aq).T @ self.R

    def truy_van_rong(self, Aq) -> np.ndarray:
        Z = self._RTq(Aq)
        nq = np.sqrt(np.asarray(Aq.multiply(Aq).sum(axis=0)).ravel()) if sp.issparse(Aq) \
            else np.linalg.norm(np.asarray(Aq), axis=0)
        return np.linalg.norm(Z, axis=1) <= NGUONG_RONG_LSA * nq

    def diem(self, Aq) -> np.ndarray:
        """Cosine trong không gian chiếu: ``số truy vấn × số tài liệu``; truy vấn rỗng cho hàng 0."""
        Z = self._RTq(Aq)
        nz = np.linalg.norm(Z, axis=1, keepdims=True)
        rong = self.truy_van_rong(Aq)
        Z = np.where(rong[:, None], 0.0, Z / np.where(nz > 0, nz, 1.0))
        return Z @ self._Y.T


def chon_mau(n: int, so_mau: int, seed: int) -> np.ndarray:
    """``so_mau`` chỉ số cột khác nhau chọn đều trong ``range(n)``, đã sắp tăng (``default_rng(seed)``)."""
    if not 1 <= so_mau <= n:
        raise ValueError(f"so_mau phải nằm trong [1, {n}]")
    return np.sort(np.random.default_rng(seed).choice(n, so_mau, replace=False))


def lsa_lay_mau(A, k: int, so_mau: int, seed: int = 0, seed_svd: int = 0, tol: float = sv.TOL_S2_MAC_DINH,
                kiem_tra_moi: int = 50, tran_buoc: int = 3200) -> tuple[LSA, dict]:
    """LSA học trên ``so_mau`` tài liệu chọn ngẫu nhiên, rồi folding-in mọi tài liệu của kho.

    1. :math:`S` = :func:`chon_mau` (``seed``); :math:`A_S` = các cột :math:`S` của :math:`A` (giữ nguyên trọng số
       tf×idf của cả kho).
    2. S2 (Golub–Kahan–Lanczos có tái trực giao, như cấu hình khoá: ``seed_svd`` = 0, ``tol`` = 1e-8, trần
       :math:`\\min(m, s,` ``tran_buoc`` :math:`)` bước, mặc định 3.200 = :math:`4k_{\\max}` như ``svd_lsa``) trên :math:`A_S`: :math:`A_S\\approx U_k\\Sigma_kW_k^T`.
    3. Folding-in mọi cột: :math:`V=A^TU_k\\Sigma_k^{-1}`. Lớp ``LSA`` (đã khoá) dùng toạ độ
       :math:`\\Sigma_kv_j=U_k^Ta_j`, nên tài liệu ngoài mẫu và truy vấn được chiếu cùng một cách.

    Với tài liệu trong mẫu, folding-in cho lại đúng :math:`w_j` (vì :math:`U_k^TA_S=\\Sigma_kW_k^T`). Trả
    ``(LSA, thông tin)``; thông tin gồm số bước S2, hội tụ, số tài liệu mẫu.
    """
    A = sp.csr_matrix(A)
    m, n = A.shape
    cot = chon_mau(n, so_mau, seed)
    As = A[:, cot].tocsr()
    if k > min(m, so_mau):
        raise ValueError(f"k = {k} lớn hơn min(m, số mẫu) = {min(m, so_mau)}")
    J = min(m, so_mau, tran_buoc)
    r = sv.golub_kahan_lanczos(As, k, so_buoc_toi_da=J, tol=tol, seed=seed_svd, kiem_tra_moi=kiem_tra_moi)
    if r.s.size < k:
        raise RuntimeError(f"chỉ tính được {r.s.size} < k = {k} bộ ba")
    U, s = r.U[:, :k], r.s[:k]
    V = np.asarray(A.T @ U) / s
    tt = {"so_mau": int(so_mau), "seed_mau": int(seed), "seed_svd": int(seed_svd), "so_buoc": int(r.so_buoc),
          "hoi_tu": bool(r.hoi_tu), "so_buoc_toi_da": int(J)}
    return LSA(U, s, V, {"thuat_toan": "S2_lay_mau", **tt}), tt


def nang_luong_chieu(A, U: np.ndarray) -> float:
    """:math:`\\|U^TA\\|_F^2` với :math:`U` trực chuẩn (:math:`m\\times k`), tính bằng :math:`\\|A^TU\\|_F^2`.

    Với mọi xấp xỉ dạng chiếu :math:`\\tilde A=UU^TA` (Rayleigh–Ritz của S3, S6, folding-in sau lấy mẫu, và
    S2 khi :math:`V\\Sigma=A^TU`): :math:`\\|A-\\tilde A\\|_F^2=\\|A\\|_F^2-\\|U^TA\\|_F^2` (Pythagoras).
    """
    Y = np.asarray(A.T @ U)
    return float(np.vdot(Y, Y))


def do_vuot_toi_uu_chieu(fro2: float, nang_luong: float, s_tham_chieu: np.ndarray) -> float:
    """:math:`\\sqrt{(\\|A\\|_F^2-\\|U^TA\\|_F^2)/(\\|A\\|_F^2-\\sum_{i\\le k}\\sigma_i^2)}-1` (đề cương 4.12)."""
    toi_uu = fro2 - float(np.sum(np.asarray(s_tham_chieu, dtype=np.float64) ** 2))
    if toi_uu <= 0:
        return float("nan")
    return float(np.sqrt(max(fro2 - nang_luong, 0.0) / toi_uu) - 1.0)


# =========================================================================== hướng 4: truy vấn và top k

def toa_do_lsa(U: np.ndarray, s: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Toạ độ tài liệu :math:`\\Sigma_kv_j` chuẩn hoá độ dài 1 (như ``LSA._D``)."""
    D = np.asarray(V) * np.asarray(s)
    nd = np.linalg.norm(D, axis=1, keepdims=True)
    return D / np.where(nd > 0, nd, 1.0)


def _cot_truy_van(Aq, i: int) -> np.ndarray:
    if sp.issparse(Aq):
        return np.asarray(Aq[:, [i]].toarray()).ravel()
    return np.asarray(Aq)[:, i]


def diem_lsa_tung_truy_van(U: np.ndarray, D: np.ndarray, Aq) -> np.ndarray:
    """Cosine LSA tính **từng truy vấn một** (đối chứng của hướng 4): với mỗi cột :math:`q`,
    :math:`z=U^Tq` (ma trận – vector), chuẩn hoá, :math:`s=Dz` (ma trận – vector). Truy vấn rỗng cho hàng 0."""
    nq = Aq.shape[1]
    S = np.zeros((nq, D.shape[0]))
    for i in range(nq):
        q = _cot_truy_van(Aq, i)
        z = U.T @ q
        nz = np.linalg.norm(z)
        if nz <= NGUONG_RONG_LSA * np.linalg.norm(q):
            continue
        S[i] = D @ (z / nz)
    return S


def diem_lsa_theo_lo(U: np.ndarray, D: np.ndarray, Aq) -> np.ndarray:
    """Cùng công thức như :func:`diem_lsa_tung_truy_van` nhưng cho mọi truy vấn trong **một** phép nhân:
    :math:`Z=Q^TU` (thưa × đặc), chuẩn hoá từng hàng, :math:`S=ZD^T` (``gemm``)."""
    if sp.issparse(Aq):
        Z = np.asarray(sp.csr_matrix(Aq.T) @ U)
        nq_ = np.sqrt(np.asarray(Aq.multiply(Aq).sum(axis=0)).ravel())
    else:
        Z = np.asarray(Aq).T @ U
        nq_ = np.linalg.norm(np.asarray(Aq), axis=0)
    nz = np.linalg.norm(Z, axis=1, keepdims=True)
    rong = nz.ravel() <= NGUONG_RONG_LSA * nq_
    Z = np.where(rong[:, None], 0.0, Z / np.where(nz > 0, nz, 1.0))
    return Z @ D.T


def top_k_sap_xep_day_du(S: np.ndarray, k: int, khoa_hoa: np.ndarray) -> np.ndarray:
    """Top ``k`` bằng **sắp xếp toàn bộ** mỗi hàng (``np.lexsort`` theo điểm giảm, ``khoa_hoa`` tăng):
    :math:`O(n\\log n)` mỗi truy vấn. Cùng thứ tự với ``retrieval.top_k`` và ``evaluation.xep_hang``."""
    S = np.asarray(S, dtype=np.float64)
    nq, n = S.shape
    ra = np.full((nq, k), -1, dtype=np.int64)
    kk = min(k, n)
    for i in range(nq):
        ra[i, :kk] = np.lexsort((khoa_hoa, -S[i]))[:kk]
    return ra


# =========================================================================== hướng 4: QR

def mat_truc_giao(Q: np.ndarray) -> float:
    """:math:`\\|Q^TQ-I\\|_{\\max}` (tính bằng float64)."""
    Q = np.asarray(Q, dtype=np.float64)
    G = Q.T @ Q
    G[np.diag_indices_from(G)] -= 1.0
    return float(np.abs(G).max())


def qr_householder(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """QR Householder rút gọn của LAPACK (``geqrf`` + ``orgqr``) qua ``scipy.linalg.qr``, như ``src.svd._qr``."""
    return sl.qr(X, mode="economic", check_finite=False)


@dataclass
class KetQuaQR:
    """Kết quả :func:`cholesky_qr2`: ``cach`` là ``"cholesky_qr2"`` hoặc ``"householder_quay_ve"``;
    ``ly_do`` (khi quay về): ``"cholesky_that_bai"`` (``LinAlgError``: :math:`Y^TY` không xác định dương trong
    số học máy) hoặc ``"mat_truc_giao"`` (Cholesky chạy được nhưng :math:`\\|Q^TQ-I\\|_{\\max}` vượt ngưỡng);
    ``mat_truc_giao_cqr2``: giá trị đo được trước khi quay về (``nan`` nếu Cholesky thất bại)."""
    Q: np.ndarray
    R: np.ndarray
    cach: str
    ly_do: str | None = None
    mat_truc_giao_cqr2: float = float("nan")


def _cholesky_qr_mot_lan(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Một lần CholeskyQR: :math:`G=Y^TY`, :math:`G=R^TR` (``cholesky`` tam giác trên), :math:`Q=YR^{-1}`.
    :math:`Q` tính bằng giải tam giác :math:`R^TQ^T=Y^T` (``trsm``), không nghịch đảo :math:`R`."""
    G = Y.T @ Y
    R = sl.cholesky(G, lower=False, check_finite=False)
    if not np.all(np.isfinite(R)):
        raise np.linalg.LinAlgError("Cholesky cho giá trị không hữu hạn")
    Q = sl.solve_triangular(R, Y.T, trans="T", lower=False, check_finite=False).T
    return Q, R


def cholesky_qr2(Y: np.ndarray, quay_ve: bool = True, kiem_truc_giao: bool = True,
                 nguong: float = NGUONG_TRUC_GIAO_CQR2) -> KetQuaQR:
    """CholeskyQR2 (Yamamoto và cộng sự [21]) có **tự quay về Householder**.

    .. code-block:: text

        Q1, R1 = CholeskyQR(Y);  Q, R2 = CholeskyQR(Q1);  R = R2 R1

    Lần thứ hai sửa phần mất trực giao của lần đầu (cỡ :math:`\\kappa(Y)^2u`); kết quả trực giao cỡ :math:`u`
    khi :math:`\\kappa(Y)\\lesssim u^{-1/2}`. Ngoài vùng đó:

    - :math:`Y^TY` (số điều kiện :math:`\\kappa^2`) không còn xác định dương trong số học máy, ``cholesky`` báo
      ``LinAlgError`` → quay về :func:`qr_householder`, ``ly_do="cholesky_that_bai"``;
    - hoặc Cholesky vẫn chạy nhưng :math:`Q` không trực giao: nếu ``kiem_truc_giao`` thì đo
      :math:`\\|Q^TQ-I\\|_{\\max}` (một ``gemm`` :math:`l\\times m\\times l`, rẻ hơn QR) và quay về khi vượt
      ``nguong`` (mặc định :math:`10^{-12}`, ngưỡng của đề cương 5.5), ``ly_do="mat_truc_giao"``.

    ``quay_ve=False``: không bắt lỗi (để đo tỉ lệ thất bại); ``LinAlgError`` được ném ra.
    """
    Y = np.asarray(Y, dtype=np.float64)
    try:
        Q1, R1 = _cholesky_qr_mot_lan(Y)
        Q, R2 = _cholesky_qr_mot_lan(Q1)
    except np.linalg.LinAlgError:
        if not quay_ve:
            raise
        Q, R = qr_householder(Y)
        return KetQuaQR(Q, R, "householder_quay_ve", "cholesky_that_bai")
    R = R2 @ R1
    if kiem_truc_giao:
        mt = mat_truc_giao(Q)
        if not mt <= nguong:
            if not quay_ve:
                return KetQuaQR(Q, R, "cholesky_qr2", "mat_truc_giao", mt)
            Qh, Rh = qr_householder(Y)
            return KetQuaQR(Qh, Rh, "householder_quay_ve", "mat_truc_giao", mt)
        return KetQuaQR(Q, R, "cholesky_qr2", None, mt)
    return KetQuaQR(Q, R, "cholesky_qr2")


def tsqr(X: np.ndarray, so_khoi: int = 8, so_luong: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """TSQR một tầng (Demmel và cộng sự [50]): chia :math:`X` (:math:`m\\times l`, :math:`m\\gg l`) thành
    ``so_khoi`` khối hàng :math:`X_i=Q_iR_i` (song song bằng luồng, LAPACK nhả GIL), rồi
    :math:`[R_1;\\dots;R_p]=\\hat Q R` và :math:`Q=\\mathrm{diag}(Q_i)\\hat Q`. Ổn định như Householder vì chỉ gồm
    các phép QR trực giao. Mỗi khối phải có ít nhất :math:`l` hàng."""
    X = np.asarray(X, dtype=np.float64)
    m, l = X.shape
    if so_khoi < 1 or m < so_khoi * l:
        raise ValueError("mỗi khối phải có ít nhất l hàng")
    bien = np.linspace(0, m, so_khoi + 1).astype(int)
    khoi = [X[bien[i]:bien[i + 1]] for i in range(so_khoi)]
    with ThreadPoolExecutor(so_luong or so_khoi) as ex:
        QR = list(ex.map(qr_householder, khoi))
    Qh, R = qr_householder(np.vstack([r for _, r in QR]))
    with ThreadPoolExecutor(so_luong or so_khoi) as ex:
        Qs = list(ex.map(lambda i: QR[i][0] @ Qh[i * l:(i + 1) * l], range(so_khoi)))
    return np.vstack(Qs), R


def ma_tran_so_dieu_kien(Y: np.ndarray, kappa: float, seed: int = 1) -> np.ndarray:
    """:math:`Y\\,P_1\\,\\mathrm{diag}(\\mathrm{logspace}(0,-\\log_{10}\\kappa))\\,P_2` với :math:`P_1,P_2` trực giao ngẫu
    nhiên (``seed``, ``seed+1``): cùng không gian cột với :math:`Y` nhưng số điều kiện khoảng
    :math:`\\kappa\\cdot\\kappa(Y)` (như bản thăm dò ``20_do_huong_toi_uu.py``)."""
    l = Y.shape[1]
    P1 = np.linalg.qr(np.random.default_rng(seed).standard_normal((l, l)))[0]
    P2 = np.linalg.qr(np.random.default_rng(seed + 1).standard_normal((l, l)))[0]
    return Y @ P1 @ np.diag(np.logspace(0, -np.log10(kappa), l)) @ P2


def svd_ngau_nhien_qr(A, k: int, p: int = sv.P_MAC_DINH, q: int = 0, seed: int = 0,
                      qr: str = "householder") -> tuple[sv.KetQuaNgauNhien, dict]:
    """S3 (như ``src.svd.svd_ngau_nhien``, phác thảo Gauss, cùng dãy số ngẫu nhiên) với **QR thay được**.

    ``qr="householder"`` cho đúng các phép tính của ``svd_ngau_nhien``; ``qr="cholesky_qr2"`` thay mọi QR (sau
    mỗi phép nhân và trong Rayleigh–Ritz) bằng :func:`cholesky_qr2` có quay về. Trả thêm số lần quay về.
    Dùng để đo nhận xét của đề cương 4.12: "trong cùng một thuật toán, QR chiếm phần lớn thời gian".
    """
    if qr not in ("householder", "cholesky_qr2"):
        raise ValueError("qr phải là 'householder' hoặc 'cholesky_qr2'")
    dem = {"so_qr": 0, "quay_ve": 0}

    def f_qr(X):
        dem["so_qr"] += 1
        if qr == "householder":
            return qr_householder(X)
        r = cholesky_qr2(X)
        dem["quay_ve"] += r.cach != "cholesky_qr2"
        return r.Q, r.R

    A = sv._ma_tran_float64(A)
    op = sv.toan_tu(A)
    m, n = sv._kiem_tra_chung(op, k, q, "gauss")
    l = min(k + p, m, n)
    rng = np.random.default_rng(seed)
    Q, _ = f_qr(sv._phac_thao(A, op, l, "gauss", rng))
    so_lan = 1
    for _ in range(q):
        Z, _ = f_qr(sv._nhan_khoi(op.rmatmat, op.rmatvec, Q))
        Q, _ = f_qr(sv._nhan_khoi(op.matmat, op.matvec, Z))
        so_lan += 2
    Qb, R = f_qr(sv._nhan_khoi(op.rmatmat, op.rmatvec, Q))
    Wr, s, Zt = sl.svd(R, full_matrices=False, lapack_driver="gesdd", check_finite=False)
    kk = min(k, s.size)
    so_lan += 1
    kq = sv.KetQuaNgauNhien(U=Q @ Zt[:kk].T, s=s[:kk].copy(), Vt=(Qb @ Wr[:, :kk]).T.copy(), thuat_toan="S3",
                            kieu="gauss", l=l, q=q, b=None, so_lan_nhan=so_lan, so_cot_nhan=so_lan * l, so_vong=q,
                            ly_do_dung="du_so_vong")
    return kq, dem


# =========================================================================== N10: nhân ma trận

def nhan_tung_cot(A, X: np.ndarray) -> np.ndarray:
    """:math:`AX` bằng ``X.shape[1]`` phép nhân ma trận thưa – vector (đối chứng của SpMM). ``X`` nên là
    Fortran-order để mỗi cột liên tục trong bộ nhớ."""
    return np.column_stack([A @ X[:, i] for i in range(X.shape[1])])


def chia_hang(A, so_phan: int) -> list:
    """Chia ma trận CSR thành ``so_phan`` khối hàng liên tiếp (gần bằng nhau về số hàng)."""
    bien = np.linspace(0, A.shape[0], so_phan + 1).astype(int)
    return [A[bien[i]:bien[i + 1]] for i in range(so_phan)]


def nhan_chia_luong(khoi: list, X: np.ndarray, ex: ThreadPoolExecutor) -> np.ndarray:
    """:math:`AX` với :math:`A` đã chia khối hàng (:func:`chia_hang`), mỗi khối nhân trên một luồng của ``ex``.
    Có lợi chỉ khi phép nhân thưa của SciPy nhả GIL và chạy một luồng."""
    return np.vstack(list(ex.map(lambda B: B @ X, khoi)))


# =========================================================================== N10: Frequent Directions

@dataclass
class KetQuaFD:
    """Phác thảo :math:`B` (:math:`l\\times m`, các hàng trực giao) của Frequent Directions; ``so_lan_co``: số
    lần co; ``tong_delta``: :math:`\\sum\\delta` (cận :math:`\\|A^TA-B^TB\\|_2\\le\\sum\\delta`)."""
    B: np.ndarray
    so_lan_co: int
    tong_delta: float


def frequent_directions(A, l: int, khoi: int | None = None) -> KetQuaFD:
    """Frequent Directions (Liberty; Ghashami và cộng sự [60]): **một lượt** qua các hàng của :math:`A`
    (:math:`n\\times m`, CSR), giữ phác thảo :math:`B` (:math:`l\\times m`) sao cho
    :math:`0\\preceq A^TA-B^TB` và :math:`\\|A^TA-B^TB\\|_2\\le\\|A-A_k\\|_F^2/(l-k)` với mọi :math:`k<l`.

    Mỗi lần nạp một khối :math:`X` (``khoi`` hàng, mặc định :math:`l`):

    1. :math:`C=[B;X]` (:math:`(r+b)\\times m`). Vì các hàng của :math:`B` trực giao, :math:`BB^T=\\mathrm{diag}(d)`
       nên Gram :math:`G=CC^T=\\begin{bmatrix}\\mathrm{diag}(d)&BX^T\\\\XB^T&XX^T\\end{bmatrix}` rẻ (không cần
       :math:`BB^T` đầy đủ); ``eigh(G)`` cho :math:`G=Z\\,\\mathrm{diag}(w)Z^T` (giảm dần).
    2. Co: :math:`\\delta=w_{l+1}` (0 nếu chưa đủ :math:`l+1` trị), giữ :math:`l` trị đầu,
       :math:`B\\leftarrow\\mathrm{diag}(\\sqrt{(w_i-\\delta)_+/w_i})\\,Z_l^TC`. Hàng :math:`i` của :math:`Z_l^TC` là
       :math:`\\sqrt{w_i}` lần vector kỳ dị phải thứ :math:`i` của :math:`C`, nên :math:`B` mới có hàng trực giao,
       chuẩn bình phương :math:`w_i-\\delta`.

    Chi phí mỗi khối: :math:`O(l^2m)` cho :math:`Z_B^TB` cộng phép nhân thưa; tổng :math:`O(nlm)` với
    :math:`b=l`. Bộ nhớ :math:`O(lm)`, không phụ thuộc :math:`n` (đúng mục đích: dữ liệu đến theo luồng).
    """
    A = sp.csr_matrix(A)
    n, m = A.shape
    if not 1 <= l <= m:
        raise ValueError(f"l phải nằm trong [1, {m}]")
    b = l if khoi is None else int(khoi)
    B = np.zeros((0, m))
    d = np.zeros(0)
    so_lan, tong = 0, 0.0
    for i in range(0, n, b):
        X = A[i:i + b]
        r = B.shape[0]
        XBt = np.asarray(X @ B.T) if r else np.zeros((X.shape[0], 0))
        G = np.block([[np.diag(d), XBt.T], [XBt, (X @ X.T).toarray()]])
        w, Z = np.linalg.eigh(G)
        w, Z = np.maximum(w[::-1], 0.0), Z[:, ::-1]
        delta = float(w[l]) if w.size > l else 0.0
        w, Z = w[:l], Z[:, :l]
        g = np.sqrt(np.maximum(w - delta, 0.0) / np.where(w > 0, w, 1.0))
        Bm = (np.asarray(X.T @ Z[r:])).T
        if r:
            Bm = Bm + Z[:r].T @ B
        B = Bm * g[:, None]
        d = np.maximum(w - delta, 0.0)
        so_lan += 1
        tong += delta
    return KetQuaFD(B, so_lan, tong)


def rayleigh_ritz_hang(A, B: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Một lượt Rayleigh–Ritz trên không gian hàng của phác thảo :math:`B` (:math:`l\\times m`):
    :math:`P` = cơ sở trực chuẩn của các hàng (QR của :math:`B^T`), :math:`Y=AP` (:math:`n\\times l`),
    :math:`Y=U\\Sigma W^T`; trả :math:`(U_k,\\sigma_k,(PW_k)^T)`, tức xấp xỉ :math:`U_k\\Sigma_k(PW_k)^T` của
    :math:`AP P^T`. Giá trị kỳ dị lấy từ :math:`AP`, không lấy thẳng từ :math:`B` (bị co, lệch nhiều)."""
    P, _ = qr_householder(np.asarray(B).T)
    Y = np.asarray(A @ P)
    U, s, Wt = sl.svd(Y, full_matrices=False, lapack_driver="gesdd", check_finite=False)
    return U[:, :k], s[:k], (P @ Wt[:k].T).T
