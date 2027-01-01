"""Ghép hai danh sách ở ``results/xac_nhan/_hai_tang.py``."""
import importlib.util

import numpy as np


def test_ghep():
    spec = importlib.util.spec_from_file_location("hai_tang", "results/xac_nhan/_hai_tang.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    a, b = np.array([[5, 2, 7, 1]]), np.array([[7, 5, 9, 4]])
    assert m.ghep(a[:, :2], b, 4).tolist() == [[5, 2, 7, 9]]
    assert m.ghep(a[:, :2], a, 4).tolist() == a.tolist()                  # cùng danh sách thì không đổi
