"""Tính điểm truy hồi của các baseline so khớp từ (đề cương mục 4.1, 4.2; thí nghiệm T1, T2 mục 5.1).

- **T1 – tf×idf và cosine.** Cột của :math:`A` (tài liệu) và vector truy vấn :math:`a_q` đều có độ dài 1
  (``weighting.TfIdf``), nên cosine là tích vô hướng: :math:`s = A^T a_q`. Với nhiều truy vấn
  :math:`S = A_q^T A` (truy vấn × tài liệu), một phép nhân hai ma trận thưa. Truy vấn rỗng có
  :math:`a_q = 0` nên cosine bằng 0 ở mọi tài liệu (không chia cho 0).
- **T2 – BM25.** :math:`s = W^T q` với :math:`q` là vector 0/1 (``weighting.BM25.diem``).

Mọi thống kê của kho (:math:`n`, :math:`df`, idf, avgdl) đã được tính trong ``hoc`` trên kho; các hàm ở
đây chỉ nhân ma trận, không đổi gì của kho. Phần LSA (folding-in, cosine trong không gian *k* chiều, top
*k* bằng ``argpartition``) thuộc ngày 12 và sẽ được thêm vào file này.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp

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
