"""Cập nhật SVD khi thêm tài liệu ở ``results/xac_nhan/_them_bai.py``."""
import importlib.util

import numpy as np
import pytest
import scipy.sparse as sp


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location("them_bai", "results/xac_nhan/_them_bai.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    return ra


def test_cap_nhat_dung_khi_khong_cat(m):
    """Nếu phần cũ có hạng đúng bằng k thì kết quả trùng SVD tính lại."""
    r = np.random.default_rng(0)
    A, D = r.standard_normal((40, 6)) @ r.standard_normal((6, 30)), sp.random(40, 9, 0.3, "csc", random_state=1)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    U2, s2 = m.cap_nhat(U[:, :6], s[:6], D, 6)
    U0, s0, _ = np.linalg.svd(np.hstack([A, D.toarray()]), full_matrices=False)
    assert np.allclose(s2, s0[:6]) and np.allclose(U2.T @ U2, np.eye(6))
    assert np.allclose(U2 @ U2.T, U0[:, :6] @ U0[:, :6].T)


def test_thu_tu(m):
    nhan, nam = ["a", "b", "a", "c", "b"], np.array([2001, 1999, 2005, 2000, 1999])
    for cach in ("ngẫu nhiên", "theo năm", "tạp chí mới"):
        assert sorted(m.thu_tu(cach, 1, nam, nhan)) == list(range(5))
    assert list(nam[m.thu_tu("theo năm", 1, nam, nhan)]) == sorted(nam)
    x = [nhan[i] for i in m.thu_tu("tạp chí mới", 1, nam, nhan)]
    assert sum(a != b for a, b in zip(x, x[1:])) == 2      # mỗi tạp chí nằm liền một khối
