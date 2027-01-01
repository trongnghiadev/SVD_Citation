"""Kho thứ ba: chuẩn hoá tên tạp chí và tính tách biệt với tập cũ (chỉ đọc file đã ghi, không cần dữ liệu)."""
import csv
import importlib.util
from collections import Counter

import pytest


@pytest.fixture(scope="module")
def lk():
    spec = importlib.util.spec_from_file_location("lap_kho", "results/kho_ba/_lap_kho.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def doc(f):
    with open(f, encoding="utf8", newline="") as g:
        return list(csv.DictReader(g))


@pytest.mark.parametrize("a,b", [("The Journal of Parasitology", "Journal of Parasitology"), ("PEDIATRICS", "Pediatrics"),
                                 ("Gynecology & Obstetrics", "Gynecology and Obstetrics"), ("physica status solidi (a)", "Physica Status Solidi A")])
def test_hai_cach_viet_mot_tap_chi(lk, a, b):
    assert lk.khoa_ten(a) == lk.khoa_ten(b)


def test_khong_gop_hai_tap_chi_khac_nhau(lk):
    assert lk.khoa_ten("Technical Physics") != lk.khoa_ten("Technical Physics Letters")
    assert lk.khoa_ten("Theory of Computing") == "theory of computing"


def test_truy_van_khong_trung_tap_cu(lk):
    q = doc("results/kho_ba/truy_van.csv")
    cu = {r["doi"] for t in ("chinh", "mo_rong") for r in doc(f"configs/truy_van_{t}_v2.csv")} | {r["doi"] for r in doc("results/xac_nhan/truy_van.csv")}
    assert len(q) == len({r["doi"] for r in q}) and not {r["doi"] for r in q} & cu
    assert not {r["nhan"] for r in q} & {lk.khoa_ten(r["nhan"]) for r in doc("results/xac_nhan/truy_van.csv")}
    assert set(Counter(r["nhan"] for r in q).values()) == {lk.SO_TRUY_VAN}


def test_so_bai_moi_tap_chi(lk):
    d = doc("results/kho_ba/tap_chi.csv")
    assert min(int(r["so_bai"]) for r in d) >= lk.IT_NHAT_BAI and len({r["nhan"] for r in d}) == len(d)
    assert {r["nhan"] for r in d} == {r["nhan"] for r in doc("results/kho_ba/truy_van.csv")}
