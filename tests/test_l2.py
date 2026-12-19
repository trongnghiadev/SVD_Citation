"""Kiểm tra L2: LSA trên ma trận BM25 đã chuẩn hoá cột (đề cương mục 5.1)."""
import numpy as np
import scipy.sparse as sp

from src.retrieval import LSA, diem_l2, ma_tran_l2
from src.weighting import BM25, do_dai_cot

KHO = [["a", "b", "c"], ["a", "a", "d"], ["b", "e", "e", "f"], ["c", "d", "f", "g"], ["a", "g", "h"],
       ["e", "h", "h", "b"], ["c", "f"]]
TU = sorted({w for d in KHO for w in d})


def _bm25(k1=1.2, b=0.75):
    return BM25(k1, b).hoc(KHO, TU)


def test_cot_do_dai_1_va_cung_cau_truc_thua():
    m = _bm25()
    Wn = ma_tran_l2(m)
    assert np.allclose(do_dai_cot(Wn), 1.0, atol=1e-14)
    assert Wn.shape == m.W.shape and Wn.nnz == m.W.nnz
    # Mỗi cột tỉ lệ với cột của W.
    Wd, Wnd = m.W.toarray(), Wn.toarray()
    for j in range(Wd.shape[1]):
        assert np.allclose(Wnd[:, j] * np.linalg.norm(Wd[:, j]), Wd[:, j], atol=1e-14)


def test_dung_k1_b_hien_tai():
    m = _bm25()
    a = ma_tran_l2(m).toarray()
    m.dat_tham_so(0.6, 0.25)
    b = ma_tran_l2(m).toarray()
    assert not np.allclose(a, b)
    assert np.allclose(b, ma_tran_l2(BM25(0.6, 0.25).hoc(KHO, TU)).toarray(), atol=1e-15)


def test_cot_0_giu_0():
    m = BM25().hoc([["a", "b"], [], ["b", "c"]], ["a", "b", "c"])
    Wn = ma_tran_l2(m)
    assert np.all(Wn.toarray()[:, 1] == 0)


def test_du_hang_cho_thu_hang_bm25_chuan_hoa():
    """Giữ đủ hạng: điểm L2 nhân ‖q'‖ bằng W̃ᵀq, nên thứ hạng trùng BM25 trên tài liệu đã chuẩn hoá độ dài."""
    m = _bm25()
    Wn = ma_tran_l2(m)
    r = np.linalg.matrix_rank(Wn.toarray())
    lsa = LSA.hoc(Wn, r, thuat_toan="S0")
    truy_van = [["a", "f"], ["e", "h"], ["c"]]
    S = diem_l2(m, lsa, truy_van)
    Q = m.bien_doi_truy_van(truy_van)
    goc = np.asarray((Q.T @ Wn).toarray())
    q_chieu = np.linalg.norm(lsa.U.T @ Q.toarray(), axis=0)
    assert np.allclose(S * q_chieu[:, None], goc, atol=1e-12)


def test_truy_van_rong_cho_diem_0():
    m = _bm25()
    lsa = LSA.hoc(ma_tran_l2(m), 3, thuat_toan="S0")
    S = diem_l2(m, lsa, [["khong_co"], []])
    assert np.all(S == 0)
    assert sp.issparse(m.bien_doi_truy_van([["a"]]))
