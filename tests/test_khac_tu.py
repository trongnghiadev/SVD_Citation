"""Chia tóm tắt thành hai phần không chung từ ở ``results/xac_nhan/_khac_tu.py``."""
import importlib.util

import numpy as np
import pytest
import scipy.sparse as sp


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location("khac_tu", "results/xac_nhan/_khac_tu.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    return ra


def test_tach(m):
    Y = sp.random(200, 30, 0.3, "csr", random_state=0, data_rvs=lambda n: np.arange(1, n + 1) % 4 + 1)
    q, H, C = m.tach(Y, 1, so_bai=8)
    assert H.multiply(C[:, q]).nnz == 0                                    # không chung từ
    assert abs(H + C[:, q] - Y[:, q]).sum() == 0                           # không mất từ nào
    con = np.setdiff1d(np.arange(30), q)
    assert abs(C[:, con] - Y[:, con]).sum() == 0                           # bài khác giữ nguyên
    assert (np.asarray((H > 0).sum(axis=0)).ravel() > 0).all()


def test_ti_le_tim_thay(m):
    S = np.array([[3.0, 2.0, 1.0], [0.0, 0.0, 0.0]])
    assert m.ti_le_tim_thay(S, np.array([0, 1]), 1) == 0.5                 # bằng điểm không được tính là tìm thấy
