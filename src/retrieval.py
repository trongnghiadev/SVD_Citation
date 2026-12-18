"""Tính điểm truy hồi: so khớp từ T1, T2 và LSA L1 (đề cương mục 4.1–4.5; thí nghiệm T1, T2, L1 mục 5.1).

- **T1 – tf×idf và cosine.** Cột của :math:`A` (tài liệu) và vector truy vấn :math:`a_q` đều có độ dài 1
  (``weighting.TfIdf``), nên cosine là tích vô hướng: :math:`s = A^T a_q`. Với nhiều truy vấn
  :math:`S = A_q^T A` (truy vấn × tài liệu), một phép nhân hai ma trận thưa. Truy vấn rỗng có
  :math:`a_q = 0` nên cosine bằng 0 ở mọi tài liệu (không chia cho 0).
- **T2 – BM25.** :math:`s = W^T q` với :math:`q` là vector 0/1 (``weighting.BM25.diem``).
- **L1 – LSA trên ma trận tf×idf** (mục 4.3–4.5). SVD rút gọn :math:`A\\approx U_k\\Sigma_kV_k^T` tính
  **một lần trên kho** (truy vấn không nằm trong ma trận, mục 3.5). Truy vấn được đưa vào không gian
  *k* chiều bằng folding-in :math:`\\hat q=\\Sigma_k^{-1}U_k^Tq` (nghiệm của
  :math:`\\min_{\\hat q}\\|U_k\\Sigma_k\\hat q-q\\|_2`); điểm là
  :math:`\\cos(\\Sigma_k\\hat q,\\ \\Sigma_kv_j)`, tính thẳng bằng :math:`U_k^Tq` (``LSA``).
- **Top *k* bằng** ``argpartition`` (``top_k``): chọn *k* điểm cao nhất trong :math:`O(n)` mỗi truy vấn rồi
  chỉ sắp *k* phần tử đó; hoà điểm phá theo cùng luật với ``evaluation.xep_hang``.

Mọi thống kê của kho (:math:`n`, :math:`df`, idf, avgdl, SVD) đã được tính trên kho; các hàm ở đây chỉ nhân
ma trận, không đổi gì của kho.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from src import evaluation as ev
from src import svd as sv
from src.weighting import BM25, TfIdf


def diem_tf_idf(m: TfIdf, truy_van: Sequence[Sequence[str]]) -> np.ndarray:
    """T1: cosine tf×idf, ``số truy vấn × số tài liệu`` (mảng đặc).

    ``truy_van``: danh sách từ (đã tiền xử lý) của từng truy vấn.
    """
    Aq = m.bien_doi_truy_van(truy_van)                   # m × số truy vấn, cột độ dài 1 hoặc 0
    return np.asarray((Aq.T.tocsr() @ m.A).toarray())


def diem_bm25(m: BM25, truy_van: Sequence[Sequence[str]]) -> np.ndarray:
    """T2: BM25 :math:`s = W^T q`, ``số truy vấn × số tài liệu`` (mảng đặc)."""
    return m.diem(m.bien_doi_truy_van(truy_van))


def truy_van_rong(m: TfIdf | BM25, truy_van: Sequence[Sequence[str]]) -> np.ndarray:
    """Mảng bool: vector truy vấn **sau khi biến đổi theo mô hình** ``m`` là vector 0.

    Không xét "có từ thuộc từ vựng" mà xét trọng số thực sự của truy vấn, vì một từ thuộc từ vựng vẫn có
    thể mang trọng số 0:

    - tf×idf: cột :math:`a_q` không có phần tử khác 0 (``eliminate_zeros`` đã bỏ từ có :math:`idf=0`,
      tức :math:`df=0` hoặc :math:`df=n`);
    - BM25: :math:`\\sum_{i \\in q} idf_i = 0`, tức mọi từ của truy vấn có :math:`df=0` (idf BM25 dương
      khi :math:`df>0`), nên :math:`W^Tq = 0`.

    Kết quả có thể khác nhau giữa hai mô hình trên cùng truy vấn.
    """
    if isinstance(m, TfIdf):
        Aq = m.bien_doi_truy_van(truy_van).tocsc()
        return np.diff(Aq.indptr) == 0
    if isinstance(m, BM25):
        Q = m.bien_doi_truy_van(truy_van)
        return np.asarray(Q.T @ m.idf).ravel() == 0
    raise TypeError(f"mô hình không hỗ trợ: {type(m).__name__}")


def kiem_tra_cosine(m: TfIdf, truy_van: Sequence[Sequence[str]]) -> float:
    """Lệch lớn nhất giữa ``diem_tf_idf`` và cosine tính trực tiếp bằng chuẩn của từng vector (để kiểm tra)."""
    Aq = m.bien_doi_truy_van(truy_van).toarray()
    A = m.A.toarray() if sp.issparse(m.A) else m.A
    na = np.linalg.norm(A, axis=0)
    nq = np.linalg.norm(Aq, axis=0)
    C = (Aq.T @ A) / np.maximum(np.outer(nq, na), 1e-300)
    return float(np.abs(C - diem_tf_idf(m, truy_van)).max())


# ---------------------------------------------------------------------------
# L1: LSA (đề cương mục 4.3–4.5)
# ---------------------------------------------------------------------------

THUAT_TOAN_LSA = ("S2", "S4", "S0")
SEED_LSA = 0             # seed của vector khởi đầu v_1 (S2) hoặc v0 (S4)
NGUONG_RONG_LSA = 1e-12  # ‖U_kᵀq‖ ≤ ngưỡng·‖q‖ thì coi truy vấn không có thành phần nào trong không gian k chiều


@dataclass
class LSA:
    """Không gian LSA *k* chiều của một kho: :math:`A\\approx U_k\\Sigma_kV_k^T` (đề cương mục 4.3–4.5).

    ``U`` (:math:`m\\times k`, vector kỳ dị trái, một hàng mỗi từ), ``s`` (:math:`\\sigma_1\\ge\\dots\\ge\\sigma_k`),
    ``V`` (:math:`n\\times k`, hàng :math:`j` là :math:`v_j` của tài liệu :math:`j`). ``thong_tin``: thuật
    toán, seed, số bước, phần dư... để ghi log.

    **Folding-in** (``gap_truy_van``). Truy vấn :math:`q` (vector tf×idf cùng công thức với cột của :math:`A`,
    df và idf của kho) được đặt vào không gian ẩn bằng nghiệm bình phương tối thiểu

    .. math::

        \\hat q=\\arg\\min_x\\|U_k\\Sigma_kx-q\\|_2=\\Sigma_k^{-1}U_k^Tq ,

    dạng đóng vì :math:`U_k^TU_k=I`. Với một tài liệu của kho, :math:`U_k^Ta_j=\\Sigma_kv_j`
    (do :math:`U_k^TA=\\Sigma_kV_k^T`), nên folding-in của chính cột :math:`a_j` cho lại đúng :math:`v_j`:
    truy vấn và tài liệu nằm trong cùng hệ toạ độ.

    **Độ tương tự** (``diem``): :math:`s(q,d_j)=\\cos(\\Sigma_k\\hat q,\\ \\Sigma_kv_j)`, tức **có** nhân
    :math:`\\Sigma_k` ở cả hai vế trước khi lấy cosine (mỗi chiều được cân theo :math:`\\sigma_i`, như
    Deerwester [1]). Vì :math:`\\Sigma_k\\hat q=U_k^Tq`, chương trình tính thẳng :math:`U_k^Tq`, không chia cho
    :math:`\\sigma_i` rồi nhân lại (tránh khuếch đại sai số ở :math:`\\sigma` nhỏ). Toạ độ tài liệu
    :math:`\\Sigma_kv_j` là hàng :math:`j` của :math:`V_k\\Sigma_k`; cả hai vế được chuẩn hoá về độ dài 1 rồi
    nhân ma trận: :math:`S=\\hat Z\\hat D^T` (truy vấn × tài liệu).

    **Truy vấn rỗng** (``truy_van_rong``): :math:`\\|U_k^Tq\\|\\le` ``NGUONG_RONG_LSA``:math:`\\cdot\\|q\\|`
    (gồm :math:`q=0`). Khi đó cosine không xác định; điểm đặt bằng 0 và hàng này phải được báo "không tìm
    được" (chỉ số bằng 0, như T1).

    **Cắt *k*** (``cat``): *k* bộ ba đầu của một SVD lớn hơn là SVD rút gọn hạng *k* (Eckart–Young), nên
    tính một lần ở :math:`k_{\\max}` rồi cắt cho các *k* nhỏ hơn — đúng như nhau khi các bộ ba đã hội tụ và
    :math:`\\sigma_k>\\sigma_{k+1}` (kiểm tra trong log).
    """
    U: np.ndarray
    s: np.ndarray
    V: np.ndarray
    thong_tin: dict = field(default_factory=dict)

    def __post_init__(self):
        self.U = np.ascontiguousarray(self.U, dtype=np.float64)
        self.s = np.asarray(self.s, dtype=np.float64).ravel()
        self.V = np.ascontiguousarray(self.V, dtype=np.float64)
        k = self.s.size
        if self.U.shape[1] != k or self.V.shape[1] != k:
            raise ValueError("U, s, V phải có cùng số chiều k")
        if k and (np.any(self.s <= 0) or np.any(np.diff(self.s) > 0)):
            raise ValueError("s phải dương và giảm dần")
        D = self.V * self.s
        nd = np.linalg.norm(D, axis=1, keepdims=True)
        self._D = D / np.where(nd > 0, nd, 1.0)   # toạ độ tài liệu Σ_k v_j, độ dài 1

    @property
    def k(self) -> int:
        return int(self.s.size)

    @classmethod
    def hoc(cls, A, k: int, thuat_toan: str = "S2", seed: int = SEED_LSA, tol: float = sv.TOL_S2_MAC_DINH,
            so_buoc_toi_da: int | None = None, kiem_tra_moi: int = sv.KIEM_TRA_MOI) -> "LSA":
        """SVD rút gọn hạng ``k`` của ma trận tf×idf ``A`` (:math:`m\\times n`, **chỉ kho**).

        ``thuat_toan``: ``"S2"`` (Golub–Kahan–Lanczos có tái trực giao, thuật toán chính của đề cương mục
        4.4; dừng khi phần dư :math:`\\beta_j|e_j^Tx_i|\\le` ``tol``:math:`\\cdot\\theta_1` với mọi
        :math:`i\\le k`), ``"S4"`` (ARPACK, đối chiếu) hoặc ``"S0"`` (LAPACK đặc, chỉ cho ma trận nhỏ).
        ``seed`` cố định vector khởi đầu nên kết quả tái lập được (cùng máy, cùng BLAS, cùng số luồng).
        ``kiem_tra_moi``: chu kỳ ước lượng phần dư của S2. Mỗi lần ước lượng tìm *k* trị riêng của ma trận
        ba đường chéo cỡ :math:`2j`; với *k* = 800 một lần mất khoảng 1 giây, nên chu kỳ 10 bước chiếm gần
        nửa thời gian. Chu kỳ dài hơn chỉ làm S2 chạy thêm tối đa ``kiem_tra_moi`` − 1 bước sau khi đạt tol.
        """
        if thuat_toan not in THUAT_TOAN_LSA:
            raise ValueError(f"thuật toán không hỗ trợ: {thuat_toan!r}; chỉ có {THUAT_TOAN_LSA}")
        tt = {"thuat_toan": thuat_toan, "seed": seed, "k": k, "kich_thuoc": list(A.shape)}
        if thuat_toan == "S2":
            r = sv.golub_kahan_lanczos(A, k, so_buoc_toi_da=so_buoc_toi_da, tol=tol, seed=seed,
                                       kiem_tra_moi=kiem_tra_moi)
            tt.update(tol=tol, kiem_tra_moi=kiem_tra_moi, so_buoc=r.so_buoc, hoi_tu=r.hoi_tu, ly_do_dung=r.ly_do_dung,
                      phan_du_max_tuong_doi=float(r.phan_du_uoc_luong.max() / r.s[0]))
            U, s, Vt = r.U, r.s, r.Vt
        elif thuat_toan == "S4":
            r = sv.s4_arpack(A, k, seed=seed)
            U, s, Vt = r.U, r.s, r.Vt
        else:
            U, s, Vt = sv.s0_tham_chieu(A)
            U, s, Vt = U[:, :k], s[:k], Vt[:k]
        if s.size < k:
            raise RuntimeError(f"chỉ tính được {s.size} < k = {k} bộ ba (A có hạng thấp?)")
        return cls(U, s, Vt.T, tt)

    def cat(self, k: int) -> "LSA":
        """Không gian của ``k`` bộ ba đầu (``k`` không vượt quá ``self.k``)."""
        if not 1 <= k <= self.k:
            raise ValueError(f"k phải nằm trong [1, {self.k}]")
        return LSA(self.U[:, :k], self.s[:k], self.V[:, :k], {**self.thong_tin, "cat_tu_k": self.k, "k": k})

    def _UTq(self, Aq) -> np.ndarray:
        """:math:`U_k^Tq` cho mỗi cột của ``Aq`` (:math:`m\\times` số truy vấn): mảng ``số truy vấn × k``."""
        if Aq.shape[0] != self.U.shape[0]:
            raise ValueError("số hàng của Aq phải bằng số từ của kho")
        if sp.issparse(Aq):
            return np.asarray(sp.csr_matrix(Aq.T) @ self.U)
        return np.asarray(Aq).T @ self.U

    def gap_truy_van(self, Aq) -> np.ndarray:
        """Folding-in :math:`\\hat q=\\Sigma_k^{-1}U_k^Tq`: mảng ``số truy vấn × k`` (toạ độ cùng hệ với hàng của
        ``V``). Dùng để kiểm tra và minh hoạ; ``diem`` không chia cho :math:`\\sigma`."""
        return self._UTq(Aq) / self.s

    def truy_van_rong(self, Aq) -> np.ndarray:
        """Mảng bool: :math:`\\|U_k^Tq\\|\\le` ``NGUONG_RONG_LSA``:math:`\\cdot\\|q\\|` (gồm :math:`q=0`)."""
        Z = self._UTq(Aq)
        nq = np.sqrt(np.asarray(Aq.multiply(Aq).sum(axis=0)).ravel()) if sp.issparse(Aq) \
            else np.linalg.norm(np.asarray(Aq), axis=0)
        return np.linalg.norm(Z, axis=1) <= NGUONG_RONG_LSA * nq

    def diem(self, Aq) -> np.ndarray:
        """Cosine :math:`\\cos(U_k^Tq,\\ \\Sigma_kv_j)`: ``số truy vấn × số tài liệu`` (mảng đặc); truy vấn rỗng
        cho hàng 0."""
        Z = self._UTq(Aq)
        nz = np.linalg.norm(Z, axis=1, keepdims=True)
        rong = self.truy_van_rong(Aq)
        Z = np.where(rong[:, None], 0.0, Z / np.where(nz > 0, nz, 1.0))
        return Z @ self._D.T


def diem_lsa(m: TfIdf, lsa: LSA, truy_van: Sequence[Sequence[str]]) -> np.ndarray:
    """L1: cosine LSA, ``số truy vấn × số tài liệu``. ``lsa`` phải học trên ``m.A`` (cùng kho, cùng từ vựng)."""
    return lsa.diem(m.bien_doi_truy_van(truy_van))


def truy_van_rong_lsa(m: TfIdf, lsa: LSA, truy_van: Sequence[Sequence[str]]) -> np.ndarray:
    """Truy vấn rỗng của L1: vector tf×idf bằng 0 hoặc không có thành phần nào trong không gian *k* chiều."""
    return lsa.truy_van_rong(m.bien_doi_truy_van(truy_van))


# ---------------------------------------------------------------------------
# Top k bằng argpartition
# ---------------------------------------------------------------------------


def top_k(S: np.ndarray, k: int = ev.K_XEP_HANG, khoa_hoa: np.ndarray | None = None) -> np.ndarray:
    """Chỉ số ``k`` tài liệu điểm cao nhất của mỗi truy vấn (``số truy vấn × k``, ``-1`` nếu kho ít hơn ``k``).

    Cùng thứ tự với ``evaluation.xep_hang`` (điểm giảm dần, hoà thì ``khoa_hoa`` tăng dần) nhưng tính cho
    mọi truy vấn cùng lúc:

    1. ``np.argpartition(-S, k-1, axis=1)[:, :k]``: *k* chỉ số có điểm lớn nhất, chưa sắp, :math:`O(n)` mỗi
       hàng (introselect) thay vì :math:`O(n\\log n)` của sắp xếp đầy đủ.
    2. Sắp *k* phần tử đó theo (điểm giảm, ``khoa_hoa`` tăng) bằng ``np.lexsort``: :math:`O(k\\log k)`.
    3. **Hoà ở biên.** Nếu điểm thứ *k* là :math:`v` và có tài liệu điểm đúng bằng :math:`v` nằm ngoài nhóm
       đã chọn thì ``argpartition`` đã chọn tuỳ ý giữa các tài liệu hoà; chỉ các hàng này được tính lại
       bằng ``evaluation.xep_hang`` (chính xác khi hoà). Với điểm cosine LSA thực tế hầu như không có hàng
       nào như vậy; các hàng toàn 0 (truy vấn rỗng) rơi vào nhánh này.
    """
    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError("S phải là mảng 2 chiều (truy vấn × tài liệu)")
    if np.isnan(S).any():
        raise ValueError("điểm có NaN")
    nq, n = S.shape
    kh = ev.khoa_hoa_ngau_nhien(n) if khoa_hoa is None else np.asarray(khoa_hoa)
    if kh.shape != (n,):
        raise ValueError("khoa_hoa phải có một giá trị cho mỗi tài liệu")
    ra = np.full((nq, k), -1, dtype=np.int64)
    kk = min(k, n)
    if nq == 0 or kk == 0:
        return ra
    if kk < n:
        idx = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
    else:
        idx = np.broadcast_to(np.arange(n), (nq, n)).copy()
    diem_chon = np.take_along_axis(S, idx, axis=1)
    thu_tu = np.lexsort((kh[idx], -diem_chon), axis=-1)
    idx = np.take_along_axis(idx, thu_tu, axis=1)
    diem_chon = np.take_along_axis(diem_chon, thu_tu, axis=1)
    if kk < n:
        v = diem_chon[:, -1:]
        xau = (S == v).sum(axis=1) > (diem_chon == v).sum(axis=1)
        if xau.any():
            idx[xau] = ev.xep_hang(S[xau], kk, kh)
    ra[:, :kk] = idx
    return ra
