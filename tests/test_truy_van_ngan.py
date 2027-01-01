"""Cắt ngắn truy vấn ở ``results/xac_nhan/_truy_van_ngan.py``."""
import importlib.util

import pytest


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location("truy_van_ngan", "results/xac_nhan/_truy_van_ngan.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    return ra


def test_cat_ngan(m):
    q = [["a", "b", "a", "c", "la"], ["b"], ["la"]]
    ra = m.cat_ngan(q, ["a", "b", "c"], 2)
    assert len(ra[0]) == len(set(ra[0])) == 2 and set(ra[0]) <= {"a", "b", "c"}
    assert ra[1:] == [["b"], []]
    assert ra == m.cat_ngan(q, ["a", "b", "c"], 2)
    assert m.cat_ngan(q, ["a", "b", "c"], 9)[0] == ["a", "b", "c"]
