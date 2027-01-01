"""Đếm cặp liên quan không chung từ ở ``results/xac_nhan/_khong_chung_tu.py``."""
import importlib.util

import numpy as np


def test_dem_khong_chung():
    spec = importlib.util.spec_from_file_location("khong_chung_tu", "results/xac_nhan/_khong_chung_tu.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    lq = np.array([[1, 1, 0, 1], [0, 1, 1, 0]], dtype=bool)
    chung = np.array([[1, 0, 0, 0], [0, 0, 1, 1]], dtype=bool)
    assert m.dem_khong_chung(np.array([[0, 1], [2, 3]]), lq, chung) == (3, 1)
