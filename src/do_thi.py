"""T3: làm trơn điểm BM25 trên đồ thị tài liệu, giải hệ :math:`(I-aS)x=b` bằng gradient liên hợp
(đề cương mục 4.8; thí nghiệm T3 ở mục 5.1; checklist ngày 14, mục (+)).

**Đồ thị** (``do_thi_lang_gieng``). Độ tương tự giữa hai tài liệu là cosine tf×idf
:math:`g_{ij}=a_i^Ta_j` (cột của :math:`A` đã có độ dài 1). Mỗi tài liệu nối tới ``so_lang_gieng`` = 20 tài liệu
khác có :math:`g_{ij}` lớn nhất (không nối với chính nó), trọng số cạnh là :math:`g_{ij}`. Đồ thị được làm
**đối xứng** bằng :math:`W=\\max(W,W^T)` (cạnh có nếu một trong hai đầu chọn đầu kia) và chuẩn hoá đối xứng
:math:`S=D^{-1/2}WD^{-1/2}`, :math:`D=\\mathrm{diag}(W\\mathbf 1)`. Ma trận :math:`g` cỡ :math:`n\\times n` không
bao giờ được giữ cả: tính theo khối ``khoi`` hàng (:math:`A_{\\text{khối}}^TA`, thưa nhân thưa rồi đổi sang đặc),
chọn 20 phần tử lớn nhất mỗi hàng bằng ``argpartition`` rồi bỏ khối.

**Hệ phương trình.** :math:`S` đối xứng và đồng dạng với ma trận ngẫu nhiên hàng :math:`D^{-1}W`
(:math:`S=D^{1/2}(D^{-1}W)D^{-1/2}`, trọng số không âm), nên mọi trị riêng nằm trong :math:`[-1,1]`; do đó :math:`I-aS` đối xứng xác định dương với :math:`0\\le a<1`, trị riêng
trong :math:`[1-a,1+a]`, số điều kiện không quá :math:`(1+a)/(1-a)` (bằng 3 khi :math:`a=0{,}5`). Đó là điều
kiện để dùng **gradient liên hợp** (CG), và CG hội tụ nhanh: sai số theo chuẩn năng lượng giảm ít nhất theo
:math:`2\\big((\\sqrt\\kappa-1)/(\\sqrt\\kappa+1)\\big)^t`. Nghiệm :math:`x=\\sum_t a^tS^tb` (chuỗi Neumann): điểm
BM25 lan dần sang các tài liệu láng giềng, hệ số giảm theo :math:`a^t`.

**CG nhiều vế phải** (``gradient_lien_hop``): mỗi truy vấn là một cột của :math:`B`; các cột chạy CG độc lập
(hệ số :math:`\\alpha,\\beta` riêng cho từng cột) nhưng phép nhân :math:`SP` làm chung một lần cho cả khối
(thưa nhân đặc, BLAS-3). Dừng khi :math:`\\max_j\\|r_j\\|/\\|b_j\\|<` ``tol``. Cột có :math:`b_j=0` (truy vấn rỗng
với BM25) có nghiệm 0 ngay.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp

SO_LANG_GIENG = 20
CAC_A = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)     # lưới a của thăm dò (mục 5.6f)
TOL_CG = 1e-6


def do_thi_lang_gieng(A, so_lang_gieng: int = SO_LANG_GIENG, khoi: int = 2000) -> sp.csr_matrix:
    """Ma trận kề chuẩn hoá :math:`S=D^{-1/2}\\max(W,W^T)D^{-1/2}` của đồ thị ``so_lang_gieng`` láng giềng gần nhất.

    ``A``: ma trận tf×idf từ × tài liệu, cột độ dài 1 (``weighting.TfIdf.A``). Trả CSR :math:`n\\times n`,
    đối xứng, đường chéo 0. Nút bậc 0 (không xảy ra khi :math:`n>` ``so_lang_gieng``) có hàng 0.
    """
    A = sp.csc_matrix(A, dtype=np.float64)
    n = A.shape[1]
    kn = min(so_lang_gieng, n - 1)
    if kn < 1:
        raise ValueError("cần ít nhất 2 tài liệu")
    At = A.T.tocsr()
    hang, cot, gt = [], [], []
    for i in range(0, n, khoi):
        G = (At[i:i + khoi] @ A).toarray()
        so = G.shape[0]
        G[np.arange(so), np.arange(i, i + so)] = -np.inf          # không tự nối
        ix = np.argpartition(-G, kn - 1, axis=1)[:, :kn]
        hang.append(np.repeat(np.arange(i, i + so), kn))
        cot.append(ix.ravel())
        gt.append(np.take_along_axis(G, ix, 1).ravel())
    W = sp.csr_matrix((np.concatenate(gt), (np.concatenate(hang), np.concatenate(cot))), shape=(n, n))
    W.eliminate_zeros()            # cạnh trọng số 0 (hai tài liệu không chung từ) không phải cạnh
    W = W.maximum(W.T).tocsr()
    bac = np.asarray(W.sum(axis=1)).ravel()
    d = np.where(bac > 0, 1.0 / np.sqrt(np.where(bac > 0, bac, 1.0)), 0.0)
    S = (sp.diags(d) @ W @ sp.diags(d)).tocsr()
    S.sort_indices()
    return S


def gradient_lien_hop(nhan: Callable[[np.ndarray], np.ndarray], B: np.ndarray, tol: float = TOL_CG,
                      so_vong_toi_da: int = 1000) -> tuple[np.ndarray, int, float]:
    """CG cho :math:`MX=B` với :math:`M` đối xứng xác định dương cho qua ``nhan(P)`` = :math:`MP` (khối cột).

    Mỗi cột :math:`j` là một hệ độc lập: :math:`\\alpha_j=r_j^Tr_j/p_j^TMp_j`, :math:`x_j\\mathrel{+}=\\alpha_jp_j`,
    :math:`r_j\\mathrel{-}=\\alpha_jMp_j`, :math:`\\beta_j=r_j^{\\text{mới}T}r_j^{\\text{mới}}/r_j^Tr_j`,
    :math:`p_j=r_j+\\beta_jp_j`. Trả ``(X, số vòng, phần dư tương đối lớn nhất)``.
    """
    B = np.asarray(B, dtype=np.float64)
    vec = B.ndim == 1
    if vec:
        B = B[:, None]
    X = np.zeros_like(B)
    R = B.copy()
    nb = np.linalg.norm(B, axis=0)
    co = nb > 0
    if not co.any():
        return (X[:, 0] if vec else X), 0, 0.0
    R[:, ~co] = 0.0
    P = R.copy()
    rr = (R * R).sum(axis=0)
    mau = np.where(co, nb, 1.0)
    pd = float((np.sqrt(rr) / mau).max())
    t = 0
    while pd >= tol and t < so_vong_toi_da:
        t += 1
        Q = nhan(P)
        pq = (P * Q).sum(axis=0)
        a = np.where(pq > 0, rr / np.where(pq > 0, pq, 1.0), 0.0)
        X += a * P
        R -= a * Q
        rr_moi = (R * R).sum(axis=0)
        pd = float((np.sqrt(rr_moi) / mau).max())
        b = np.where(rr > 0, rr_moi / np.where(rr > 0, rr, 1.0), 0.0)
        P = R + b * P
        rr = rr_moi
    return (X[:, 0] if vec else X), t, pd


def lam_tron_t3(S: sp.csr_matrix, diem_bm25: np.ndarray, a: float, tol: float = TOL_CG,
                so_vong_toi_da: int = 1000) -> tuple[np.ndarray, int, float]:
    """T3: nghiệm :math:`x` của :math:`(I-aS)x=b` cho mỗi truy vấn, :math:`b` = điểm BM25 trên kho.

    ``diem_bm25``: ``số truy vấn × số tài liệu`` (như ``retrieval.diem_bm25``). Trả điểm cùng hình dạng, số
    vòng CG và phần dư tương đối lớn nhất. :math:`a=0` cho lại đúng :math:`b`.
    """
    if not 0.0 <= a < 1.0:
        raise ValueError("a phải nằm trong [0, 1)")
    B = np.asarray(diem_bm25, dtype=np.float64).T
    if a == 0.0:
        return B.T.copy(), 0, 0.0
    X, t, pd = gradient_lien_hop(lambda P: P - a * (S @ P), B, tol, so_vong_toi_da)
    return np.ascontiguousarray(X.T), t, pd
