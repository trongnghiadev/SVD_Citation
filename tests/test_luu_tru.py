"""Kiểm tra hướng 1 (lưu trữ): CSR, chỉ số int32/int64, điểm LSA theo kiểu số, nén int8 (đề cương 4.7)."""
import numpy as np
import pytest
import scipy.sparse as sp

from src import luu_tru as lt
from src.retrieval import LSA


def _ma_tran(m=60, n=40, mat_do=0.1, seed=0):
    return sp.random(m, n, density=mat_do, format="csr", random_state=seed, dtype=np.float64)


def test_bo_nho_csr_dung_cong_thuc():
    A = _ma_tran()
    assert A.indices.dtype == np.int32
    assert lt.bo_nho_csr(A) == lt.uoc_luong_csr(A.nnz, A.shape[0]) == 12 * A.nnz + 4 * (A.shape[0] + 1)
    B = lt.doi_chi_so(A, np.int64)
    assert B.indices.dtype == np.int64 and B.indptr.dtype == np.int64
    assert lt.bo_nho_csr(B) == lt.uoc_luong_csr(A.nnz, A.shape[0], 8, 8)
    x = np.arange(A.shape[1], dtype=float)
    assert np.array_equal(A @ x, B @ x)
    assert lt.bo_nho_dac(*A.shape) == 8 * A.shape[0] * A.shape[1]
    with pytest.raises(ValueError):
        lt.doi_chi_so(A, np.int16)


def test_at_csr_va_csc_cung_ket_qua():
    A = _ma_tran()
    y = np.random.default_rng(1).standard_normal(A.shape[0])
    At = A.T.tocsr()
    assert np.allclose(At @ y, A.T @ y, rtol=0, atol=1e-14)


def _lsa(seed=0, m=50, n=30, k=6):
    rng = np.random.default_rng(seed)
    A = rng.random((m, n)) * (rng.random((m, n)) < 0.3)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return A, U[:, :k], s[:k], Vt[:k].T


def test_diem_lsa_kieu_float64_trung_lsa():
    A, U, s, V = _lsa()
    Aq = sp.csr_matrix(np.random.default_rng(2).random((A.shape[0], 4)) * (np.arange(4) > 0))  # cột 0 rỗng
    S, rong = lt.diem_lsa_kieu(U, s, V, Aq)
    l = LSA(U, s, V)
    assert np.allclose(S, l.diem(Aq), atol=1e-14)
    assert np.array_equal(rong, l.truy_van_rong(Aq)) and rong[0] and not rong[1:].any()


def test_diem_lsa_float32_sai_so_nho():
    A, U, s, V = _lsa()
    Aq = np.random.default_rng(3).random((A.shape[0], 5))
    S64, _ = lt.diem_lsa_kieu(U, s, V, Aq)
    S32, _ = lt.diem_lsa_kieu(U, s, V, Aq, np.float32)
    assert S32.dtype == np.float32
    assert np.abs(S32 - S64).max() < 1e-6


def test_nen_int8_dung_cong_thuc_va_can():
    rng = np.random.default_rng(4)
    D = lt.toa_do_tai_lieu(rng.standard_normal((200, 16)), np.linspace(3, 1, 16))
    D[5] = 0
    Z, c = lt.nen_int8(D)
    assert Z.dtype == np.int8 and c.dtype == np.float32
    assert np.abs(Z).max() == 127 and (Z[5] == 0).all() and c[5] == 0
    i = 7
    assert np.array_equal(Z[i], np.rint(127 * D[i] / np.abs(D[i]).max()).astype(np.int8))
    Dt = lt.giai_nen_int8(Z, c)
    assert (np.abs(Dt - D).max(axis=1) <= c / 2 * (1 + 1e-6) + 1e-12).all()
    Qn = lt.toa_do_tai_lieu(rng.standard_normal((9, 16)), np.ones(16))
    S, S8 = Qn @ D.T, lt.diem_int8(Qn, Z, c, khoi=37)
    can = lt.can_sai_so_int8(c, 16)
    assert (np.abs(S8 - S) <= can[None, :] + 1e-6).all()
    assert lt.bo_nho_vector_tai_lieu(200, 16) == {"float64": 25600, "float32": 12800, "int8_kem_thang": 4000}


def test_chong_lan_va_do_thoi_gian():
    X = np.array([[1, 2, 3, -1], [4, 5, 6, 7]])
    Y = np.array([[3, 2, 9, -1], [7, 6, 5, 4]])
    assert np.allclose(lt.chong_lan(X, Y, 3), [2 / 3, 2 / 3])
    t = lt.do_thoi_gian(lambda: sum(range(100)), so_lan=5, khoi_dong=1)
    assert t["so_lan"] == 5 and t["min"] <= t["trung_vi"] <= t["max"]
