"""Cách lập ma trận ở ``results/xac_nhan/_chon_khong_nhan.py``."""
import importlib.util

import numpy as np
import pytest
import scipy.sparse as sp

from src.weighting import trong_so_tf_idf


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location("chon_khong_nhan", "results/xac_nhan/_chon_khong_nhan.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    return ra


X = sp.csr_matrix(np.array([[3.0, 0, 1, 0], [1, 2, 0, 0], [0, 4, 1, 0]]))
IDF = np.log(np.array([2.0, 2.0, 2.0])) * np.array([1.0, 1.5, 2.0])


def test_beta_1_la_quy_trinh_cua_de_tai(m):
    assert abs(m.trong_so(X, IDF, "1 + ln tf", 1.0) - trong_so_tf_idf(X, IDF)).max() < 1e-14


def test_beta_nua_do_dai_cot_la_can_bac_hai(m):
    A = np.diag(IDF) @ np.where(X.toarray() > 0, X.toarray(), 0)
    B = m.trong_so(X, IDF, "thô", 0.5).toarray()
    assert np.allclose(np.linalg.norm(B, axis=0), np.sqrt(np.linalg.norm(A, axis=0)))
    assert np.allclose(B[:, 3], 0) and np.isfinite(B).all()


def test_dang_co_khong(m):
    A = m.trong_so(X, np.ones(3), "có/không", 1.0).toarray()
    assert np.allclose(A[:, 0], [1 / np.sqrt(2), 1 / np.sqrt(2), 0])
