"""Năng lượng theo từ ở ``results/xac_nhan/_nang_luong_kho_moi.py``."""
import importlib.util

import numpy as np
import scipy.sparse as sp


def test_do():
    spec = importlib.util.spec_from_file_location("nang_luong_kho_moi", "results/xac_nhan/_nang_luong_kho_moi.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    r = np.random.default_rng(0)
    X = np.zeros((40, 200))
    X[0, :120] = 1                                         # một từ chung
    for i in range(1, 40):                                 # các từ hiếm, mỗi từ 8 tài liệu (4%)
        X[i, r.choice(200, 8, replace=False)] = 1
    df = (X > 0).sum(axis=1)
    ra = m.do(sp.csr_matrix(X), np.log(200 / df), df, [f"t{i}" for i in range(40)], 5)
    chung = [ra[str(p)]["ti_le_tu_chung_A"] for p in m.CAC_P]
    assert 1 > chung[0] > chung[1] > chung[2] > 0          # p lớn thì từ chung nhẹ đi
    assert len(ra["1"]["tu_nang_nhat"]) == 12 and ra["2"]["so_buoc"] > 0
