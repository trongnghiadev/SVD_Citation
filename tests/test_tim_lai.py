"""Phép đo không dùng nhãn: tiêu đề tìm lại tóm tắt của chính bài đó."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

GOC = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tl():
    spec = importlib.util.spec_from_file_location("tim_lai", GOC / "results/xac_nhan/_tim_lai.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_hang_dap_an(tl):
    S = np.array([[0.9, 0.5, 0.1], [0.2, 0.2, 0.8], [0.3, 0.3, 0.3]])
    assert tl.hang_dap_an(S, np.array([0, 1, 2])).tolist() == [1, 3, 3]      # bằng điểm: tính là đứng trước


def test_idf_dem_theo_tu(tl):
    """Mỗi tài liệu chứa một từ riêng và từ chung ở mọi tài liệu: idf của từ chung là 0, từ riêng là ln n."""
    import scipy.sparse as sp
    Y = sp.csr_matrix(np.array([[1, 1, 1, 1], [3, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0]], dtype=float))
    idf = tl.idf_tu(Y)
    assert np.allclose(idf, [0, np.log(4), np.log(4), 0])
