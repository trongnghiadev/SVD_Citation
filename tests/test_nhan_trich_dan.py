"""Kiểm nhãn trích dẫn (``src/nhan_trich_dan.py``) và bộ truy vấn mới (``results/xac_nhan/``)."""
import csv
import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

from src.nhan_trich_dan import cap_trich_dan, chenh_co_nhan, ma_tran_nhan

GOC = Path(__file__).resolve().parents[1]
Q = [{"id": "q0", "ref": ["a", "b", "b", "d1"]}, None, {"id": "q2", "ref": []}, {"id": "q3", "ref": ["z"]}]
D = [{"id": "d0", "ref": ["a", "b", "c"]}, {"id": "d1", "ref": ["c"]}, {"id": "d2", "ref": ["q2", "a"]}, None]


def test_cap_tinh_tay():
    # q0–d0: chung a, b (b lặp chỉ tính một lần); q0 trích d1; q0–d2: chung a; d2 trích q2
    assert cap_trich_dan(Q, D) == [(0, 0, 2, 0), (0, 1, 0, 1), (0, 2, 1, 0), (2, 2, 0, 1)]


def test_ma_tran_nhan_theo_nguong():
    c = cap_trich_dan(Q, D)
    assert np.argwhere(ma_tran_nhan(c, 4, 4)).tolist() == [[0, 0], [0, 1], [0, 2], [2, 2]]
    assert np.argwhere(ma_tran_nhan(c, 4, 4, 2)).tolist() == [[0, 0], [0, 1], [2, 2]]
    with pytest.raises(ValueError):
        ma_tran_nhan(c, 4, 4, 0)


def test_khop_voi_dem_truc_tiep():
    r = np.random.default_rng(0)
    bai = [{"id": f"w{i}", "ref": [f"w{x}" for x in r.choice(40, r.integers(0, 9), replace=False)]} for i in range(40)]
    q, d = bai[:12], bai[12:]
    mong = [(i, j, n, t) for i, a in enumerate(q) for j, b in enumerate(d)
            for n, t in [(len(set(a["ref"]) & set(b["ref"])), int(b["id"] in a["ref"] or a["id"] in b["ref"]))] if n or t]
    assert cap_trich_dan(q, d) == mong


def test_chenh_chi_tinh_truy_van_co_nhan():
    a, b = np.array([1.0, 9.0, 0.5]), np.array([0.0, 0.0, 0.0])
    x = chenh_co_nhan(a, b, ["A", "B", "C"], [True, False, True])
    assert x["chenh"] == pytest.approx(0.75) and x["ci"][0] >= 0.5 and x["ci"][1] <= 1.0


def doc(f):
    with open(GOC / f, encoding="utf8", newline="") as g:
        return list(csv.DictReader(g))


def test_bo_truy_van_moi_khong_trung_truy_van_cu():
    moi = doc("results/xac_nhan/truy_van.csv")
    cu = {r["doi"] for t in ("chinh", "mo_rong") for r in doc(f"configs/truy_van_{t}_v2.csv")}
    ds = [r["doi"] for r in moi]
    assert len(ds) == len(set(ds)) == 892 and not set(ds) & cu
    dem = {}
    for r in moi:
        dem[r["nhan"]] = dem.get(r["nhan"], 0) + 1
    assert max(dem.values()) <= 8 and all(int(r["nam"]) >= 1950 for r in moi)


def test_quy_tac_loai_tieu_de():
    spec = importlib.util.spec_from_file_location("tv", GOC / "results/xac_nhan/_truy_van.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for x in ("Masthead: (Adv. Funct. Mater. 37/2018)", "Book ReviewTendon Surgery in the Hand", "Care of the High-Risk Neonate. 4th Ed",
              "IEEE Control Systems Society", "Directory of Dermatologic Societies"):
        assert m.BO_2.search(x), x
    for x in ("Lattice Dynamics of Ca in the Resonant Model Potential", "Correlation between Transportation of Oleic Acid Droplets",
              "Removal of anaesthetic waste gases", "Transactional memory for lattice codes", "Sociological factors of aging"):
        assert not m.BO_2.search(x), x
    assert isinstance(m.BO_1, re.Pattern)
