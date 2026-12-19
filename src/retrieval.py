"""Tính điểm truy hồi: so khớp từ T1, T2, LSA L1 và kết hợp H1–H3 (đề cương mục 4.1–4.6; thí nghiệm mục 5.1).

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
- **H1, H2 – kết hợp tuyến tính** (mục 4.6): chuẩn hoá min-max từng truy vấn (``chuan_hoa_min_max``) rồi
  :math:`s=\\alpha\\tilde s_{LSA}+(1-\\alpha)\\tilde s_{từ}` (``ket_hop_tuyen_tinh``); H1 dùng tf×idf, H2 dùng
  BM25 làm :math:`s_{từ}`. :math:`\\alpha=0` cho đúng thứ hạng của :math:`s_{từ}`.
- **H3 – RRF** (mục 4.6): :math:`1/(60+r_{LSA})+1/(60+r_{BM25})` (``ket_hop_rrf``, hạng ``hang_canh_tranh``).
- **Quy tắc chọn tham số** (mục 4.6): ``chon_cau_hinh``.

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


def ma_tran_l2(m: BM25) -> sp.csr_matrix:
    """L2: ma trận BM25 :math:`W` (từ × tài liệu) của ``m`` với :math:`(k_1,b)` hiện tại, mỗi cột chuẩn hoá về độ
    dài 1: :math:`\\tilde W=W\\,\\mathrm{diag}(1/\\|w_j\\|)` (đề cương mục 5.1, thí nghiệm L2).

    Song song với L1: L1 phân tích :math:`A` (tf×idf, cột độ dài 1) và chiếu truy vấn tf×idf; L2 phân tích
    :math:`\\tilde W` và chiếu **vector truy vấn của BM25** (0/1, ``BM25.bien_doi_truy_van``), tức đúng phía truy
    vấn của :math:`s=W^Tq`. Khi giữ đủ hạng, cosine LSA trên :math:`\\tilde W` bằng
    :math:`\\tilde w_j^Tq/\\|q'\\|` với :math:`q'` là hình chiếu của :math:`q` lên không gian cột, tức thứ hạng của
    BM25 trên tài liệu đã chuẩn hoá độ dài; L2 ở *k* nhỏ là bản giảm chiều của nó, như L1 đối với T1.
    Cột độ dài 0 (tài liệu không còn từ nào) giữ 0.
    """
    if m.W is None:
        raise RuntimeError("BM25 chưa hoc()")
    from src.weighting import chuan_hoa_cot
    return chuan_hoa_cot(m.W)


def diem_l2(m: BM25, lsa: LSA, truy_van: Sequence[Sequence[str]]) -> np.ndarray:
    """L2: cosine LSA giữa vector 0/1 của truy vấn và tài liệu; ``lsa`` phải học trên ``ma_tran_l2(m)``."""
    return lsa.diem(m.bien_doi_truy_van(truy_van))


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


# ---------------------------------------------------------------------------
# H1, H2, H3: kết hợp LSA với so khớp từ (đề cương mục 4.6)
# ---------------------------------------------------------------------------

CAC_ALPHA = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)   # lưới α của mục 4.6
HANG_SO_RRF = 60                              # hằng số c của RRF [14]
DUNG_SAI_CHON = 0.002                         # quy tắc chọn: nDCG@10 không thấp hơn tham chiếu quá 0,002


def chuan_hoa_min_max(S: np.ndarray) -> np.ndarray:
    """Chuẩn hoá min-max **theo từng hàng** (từng truy vấn): :math:`\\tilde s=(s-\\min s)/(\\max s-\\min s)`.

    Min và max lấy trên mọi tài liệu của kho (một hàng của ``S``), nên :math:`\\tilde s\\in[0,1]`, tài liệu
    điểm cao nhất được 1, thấp nhất được 0. Phép biến đổi là affine với hệ số dương trên mỗi hàng, nên không
    đổi thứ tự trong hàng.

    **Hàng hằng số** (:math:`\\max s=\\min s`, gồm truy vấn rỗng có điểm 0 ở mọi tài liệu): mẫu số bằng 0;
    quy ước :math:`\\tilde s=0` ở mọi tài liệu, tức nguồn đó không góp gì vào điểm kết hợp (nó không phân biệt
    được tài liệu nào). Không sinh NaN hay inf. Điểm có NaN hoặc inf thì báo lỗi.
    """
    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError("S phải là mảng 2 chiều (truy vấn × tài liệu)")
    if not np.isfinite(S).all():
        raise ValueError("điểm có NaN hoặc inf")
    if S.shape[1] == 0:
        return S.copy()
    lo = S.min(axis=1, keepdims=True)
    rong = S.max(axis=1, keepdims=True) - lo
    hang = rong > 0
    return np.where(hang, (S - lo) / np.where(hang, rong, 1.0), 0.0)


def ket_hop_tuyen_tinh(S_lsa: np.ndarray, S_tu: np.ndarray, alpha: float,
                       da_chuan_hoa: bool = False) -> np.ndarray:
    """H1/H2: :math:`s_{KH}=\\alpha\\,\\tilde s_{LSA}+(1-\\alpha)\\,\\tilde s_{từ}` (đề cương mục 4.6).

    ``S_lsa``: cosine LSA; ``S_tu``: điểm so khớp từ (BM25 cho H2, cosine tf×idf cho H1); cùng cỡ
    ``số truy vấn × số tài liệu``. ``alpha`` là **trọng số của LSA**, :math:`0\\le\\alpha\\le1`:

    - :math:`\\alpha=0`: :math:`s_{KH}=\\tilde s_{từ}`, một biến đổi đơn điệu tăng của :math:`s_{từ}` trên mỗi
      hàng, nên thứ hạng trùng với so khớp từ (quy trình có thể tự kết luận "LSA không giúp ích");
    - :math:`\\alpha=1`: chỉ còn LSA.

    ``da_chuan_hoa=True``: hai mảng đã qua ``chuan_hoa_min_max`` (để quét nhiều α mà không chuẩn hoá lại).
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha phải nằm trong [0, 1]")
    if np.shape(S_lsa) != np.shape(S_tu):
        raise ValueError("hai ma trận điểm phải cùng cỡ")
    a = np.asarray(S_lsa, dtype=np.float64) if da_chuan_hoa else chuan_hoa_min_max(S_lsa)
    b = np.asarray(S_tu, dtype=np.float64) if da_chuan_hoa else chuan_hoa_min_max(S_tu)
    if alpha == 0.0:
        return b.copy()
    if alpha == 1.0:
        return a.copy()
    return alpha * a + (1.0 - alpha) * b


def hang_canh_tranh(S: np.ndarray) -> np.ndarray:
    """Hạng của từng tài liệu trong từng hàng: :math:`r(d)=1+\\#\\{d': s(d')>s(d)\\}` (mảng ``int64``).

    Tài liệu điểm cao nhất có hạng 1. **Tài liệu hoà điểm nhận cùng hạng** (hạng nhỏ nhất của nhóm, kiểu
    "1, 2, 2, 4"): RRF chỉ dùng thứ tự, nên không có lý do cho tài liệu này đứng trước tài liệu kia khi điểm
    bằng nhau. Điều này quan trọng với BM25: mọi tài liệu không chung từ nào với truy vấn có điểm 0; phá hoà
    tuỳ ý sẽ gán cho chúng các hạng khác nhau và đưa nhiễu vào RRF. Hàng hằng số (truy vấn rỗng) cho mọi tài
    liệu hạng 1.

    Mỗi hàng: sắp tăng dần (:math:`O(n\\log n)`), rồi ``searchsorted(..., side="right")`` đếm số phần tử
    :math:`\\le s(d)`; số phần tử lớn hơn hẳn là :math:`n` trừ số đó.
    """
    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError("S phải là mảng 2 chiều (truy vấn × tài liệu)")
    if np.isnan(S).any():
        raise ValueError("điểm có NaN")
    nq, n = S.shape
    ra = np.empty((nq, n), dtype=np.int64)
    for i in range(nq):
        tang = np.sort(S[i])
        ra[i] = n - np.searchsorted(tang, S[i], side="right") + 1
    return ra


def ket_hop_rrf(S_lsa: np.ndarray, S_tu: np.ndarray, c: int = HANG_SO_RRF) -> np.ndarray:
    """H3: :math:`s_{RRF}(d)=\\frac1{c+r_{LSA}(d)}+\\frac1{c+r_{BM25}(d)}`, :math:`c=60` [14] (đề cương mục 4.6).

    Hạng tính trên **toàn bộ kho** bằng ``hang_canh_tranh`` (hoà thì cùng hạng). Chỉ dùng thứ tự, không dùng
    độ lớn điểm, nên không cần chuẩn hoá và không có trọng số: hai nguồn được coi ngang nhau. Một nguồn có hàng
    hằng số (truy vấn rỗng với nguồn đó) cho mọi tài liệu hạng 1, tức cộng cùng một hằng số, không đổi thứ tự.
    """
    if np.shape(S_lsa) != np.shape(S_tu):
        raise ValueError("hai ma trận điểm phải cùng cỡ")
    if c <= 0:
        raise ValueError("c phải dương")
    return 1.0 / (c + hang_canh_tranh(S_lsa)) + 1.0 / (c + hang_canh_tranh(S_tu))


def chon_cau_hinh(ket_qua: dict, ndcg_tham_chieu: float, dung_sai: float = DUNG_SAI_CHON) -> dict:
    """Quy tắc chọn :math:`(k,\\alpha)` của đề cương mục 4.6, bước 2.

    ``ket_qua``: ``{khoá cấu hình: {"nDCG@10": ..., "R@100": ...}}`` (trung bình trên truy vấn phát triển);
    khoá thường là ``(k, alpha)``. ``ndcg_tham_chieu``: nDCG@10 của so khớp từ đã chọn ở bước 1 (BM25 với
    :math:`(k_1,b)` tốt nhất).

    1. Giữ các cấu hình có nDCG@10 :math:`\\ge` ``ndcg_tham_chieu`` − ``dung_sai`` (so trên giá trị trung bình,
       mục 5.3: ngưỡng 0,002 chỉ dùng khi chọn cấu hình).
    2. Trong đó chọn cấu hình có R@100 cao nhất. **Hoà** (bằng nhau đến 1e-12): nDCG@10 cao hơn, rồi khoá
       nhỏ hơn theo thứ tự Python (với khoá ``(k, alpha)``: *k* nhỏ hơn rồi α nhỏ hơn, tức cấu hình rẻ hơn
       và gần so khớp từ hơn).

    Trả ``{"chon": khoá, "so_cau_hinh_dat": ..., "nguong_ndcg": ...}``; ``chon`` là ``None`` nếu không cấu
    hình nào đạt (không xảy ra khi lưới có α = 0, vì α = 0 chính là tham chiếu).
    """
    nguong = ndcg_tham_chieu - dung_sai
    dat = [kh for kh, v in ket_qua.items() if v["nDCG@10"] >= nguong - 1e-12]
    chon = None
    for kh in sorted(dat):
        if chon is None:
            chon = kh
            continue
        a, b = ket_qua[kh], ket_qua[chon]
        if a["R@100"] > b["R@100"] + 1e-12 or (abs(a["R@100"] - b["R@100"]) <= 1e-12
                                                and a["nDCG@10"] > b["nDCG@10"] + 1e-12):
            chon = kh
    return {"chon": chon, "so_cau_hinh_dat": len(dat), "so_cau_hinh": len(ket_qua), "nguong_ndcg": nguong}
