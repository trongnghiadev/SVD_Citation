"""Kiểm tra chuẩn bị và tính chỉ số chấm tay (đề cương 5.4). Chỉ dùng nhãn giả, không dùng nhãn thật."""
import csv
import math

import numpy as np
import pytest

from src import cham_tay as ct

TOP = {"Q1": {"T2": ["a", "b", "c"], "L1": ["c", "d", "e"], "H2": ["a", "c", "f"]},
       "Q2": {"T2": ["x", "y"], "L1": ["y", "z"], "H2": ["x", "z"]}}


def test_gop_bo_trung_va_sap():
    cap = ct.gop_top(TOP)
    assert [(c["ma"], c["doi"]) for c in cap] == sorted({(m, d) for m, x in TOP.items() for l in x.values()
                                                         for d in l})
    c = next(x for x in cap if (x["ma"], x["doi"]) == ("Q1", "c"))
    assert c["phuong_phap"] == {"H2": 2, "L1": 1, "T2": 3}
    assert len(cap) == 6 + 3


def test_gop_chi_lay_top_va_bao_loi_lap():
    cap = ct.gop_top({"Q": {"A": ["a", "b", "c"]}}, so_top=2)
    assert [c["doi"] for c in cap] == ["a", "b"]
    with pytest.raises(ValueError):
        ct.gop_top({"Q": {"A": ["a", "a"]}})


def test_xao_tron_tat_dinh_va_la_hoan_vi():
    cap = ct.gop_top(TOP)
    a, b = ct.xao_tron(cap, 20260105), ct.xao_tron(cap, 20260105)
    assert a == b
    assert [x["stt"] for x in a] == list(range(1, len(cap) + 1))
    assert sorted((x["ma"], x["doi"]) for x in a) == [(x["ma"], x["doi"]) for x in cap]
    thu = np.random.default_rng(20260105).permutation(len(cap))
    assert [(x["ma"], x["doi"]) for x in a] == [(cap[j]["ma"], cap[j]["doi"]) for j in thu]


def test_thong_ke_gop():
    tk = ct.thong_ke_gop(TOP)
    q1 = tk["theo_truy_van"]["Q1"]
    assert q1["so_cap_truoc_gop"] == 9 and q1["so_cap_sau_gop"] == 6
    assert q1["chung_H2_L1"] == 1 and q1["chung_H2_T2"] == 2 and q1["chung_L1_T2"] == 1
    assert q1["chung_ca_H2_L1_T2"] == 1
    assert tk["tong"]["so_cap_sau_gop"] == 9


def test_rut_cham_lai():
    cap = ct.gop_top(TOP)
    r = ct.rut_cham_lai(cap, 4, 20260111)
    chon = np.random.default_rng(20260111).choice(len(cap), 4, replace=False)
    assert r == [cap[i] for i in chon]
    assert len({(x["ma"], x["doi"]) for x in r}) == 4
    with pytest.raises(ValueError):
        ct.rut_cham_lai(cap, 100, 1)


def test_dcg_tinh_tay():
    # 2/log2(2) + 0 + 1/log2(4) = 2 + 0,5
    assert ct.dcg([2, 0, 1]) == pytest.approx(2.5)


def test_chi_so_nhan_gia():
    nhan = {("Q1", "a"): 2, ("Q1", "b"): 0, ("Q1", "c"): 1, ("Q1", "d"): 0, ("Q1", "e"): 0, ("Q1", "f"): 2,
            ("Q2", "x"): 0, ("Q2", "y"): 0, ("Q2", "z"): 0}
    r = ct.chi_so_cham_tay(TOP, nhan)
    idcg = 2 + 2 / math.log2(3) + 1 / math.log2(4)
    q1 = r["theo_truy_van"]["Q1"]
    assert q1["T2"]["nDCG@10"] == pytest.approx((2 + 1 / math.log2(4)) / idcg)
    assert q1["L1"]["nDCG@10"] == pytest.approx(1 / idcg)
    assert q1["H2"]["nDCG@10"] == pytest.approx((2 + 1 / math.log2(3) + 2 / math.log2(4)) / idcg)
    assert q1["T2"]["P@10"] == pytest.approx(0.2)        # mẫu luôn là 10
    assert r["theo_truy_van"]["Q2"]["H2"]["nDCG@10"] == 0.0   # không cặp nào liên quan
    assert r["trung_binh"]["L1"]["nDCG@10"] == pytest.approx(q1["L1"]["nDCG@10"] / 2)


def test_chi_so_bao_loi_thieu_nhan():
    with pytest.raises(ValueError):
        ct.chi_so_cham_tay(TOP, {("Q1", "a"): 1})


def test_thu_tu_hoan_hao_cho_ndcg_1():
    top = {"Q": {"A": ["a", "b", "c"], "B": ["c", "b", "a"]}}
    r = ct.chi_so_cham_tay(top, {("Q", "a"): 2, ("Q", "b"): 1, ("Q", "c"): 0})
    assert r["theo_truy_van"]["Q"]["A"]["nDCG@10"] == pytest.approx(1.0)
    assert r["theo_truy_van"]["Q"]["B"]["nDCG@10"] < 1.0


def test_doc_nhan(tmp_path):
    f = tmp_path / "n.csv"
    with open(f, "w", encoding="utf-8-sig", newline="") as g:
        w = csv.writer(g)
        w.writerow(["stt", "ma_truy_van", "nhan"])
        w.writerows([[1, "Q1", "2"], [2, "Q1", " 0 "], [3, "Q2", "1"]])
    assert ct.doc_nhan(str(f)) == {1: 2, 2: 0, 3: 1}
    with open(f, "a", encoding="utf-8", newline="") as g:
        csv.writer(g).writerow([4, "Q2", ""])
    with pytest.raises(ValueError):
        ct.doc_nhan(str(f))


def test_kappa_bac_hai():
    a = [0, 1, 2, 2, 1, 0, 2]
    assert ct.kappa_bac_hai(a, a) == pytest.approx(1.0)
    # So với công thức của scikit-learn (cohen_kappa_score, weights="quadratic").
    from sklearn.metrics import cohen_kappa_score
    b = [0, 2, 2, 1, 1, 0, 0]
    assert ct.kappa_bac_hai(a, b) == pytest.approx(cohen_kappa_score(a, b, weights="quadratic"))
    assert math.isnan(ct.kappa_bac_hai([1, 1], [1, 1]))
    with pytest.raises(ValueError):
        ct.kappa_bac_hai([0, 3], [0, 1])


def test_chi_so_truy_van_rong_van_tinh_0():
    # Q3 rỗng với cả ba phương pháp (không có trong top), Q2 rỗng riêng với L1: vẫn vào mẫu số, chỉ số 0.
    top = {"Q1": {"T2": ["a"], "L1": ["a"], "H2": ["a"]}, "Q2": {"T2": ["x"], "H2": ["x"]}}
    nhan = {("Q1", "a"): 2, ("Q2", "x"): 1}
    r = ct.chi_so_cham_tay(top, nhan, cac_truy_van=["Q1", "Q2", "Q3"], cac_phuong_phap=["T2", "L1", "H2"])
    assert r["so_truy_van"] == 3
    assert r["theo_truy_van"]["Q3"]["T2"] == {"nDCG@10": 0.0, "P@10": 0.0, "so_ket_qua": 0}
    assert r["theo_truy_van"]["Q2"]["L1"]["nDCG@10"] == 0.0
    assert r["trung_binh"]["T2"]["nDCG@10"] == pytest.approx((1.0 + 1.0 + 0.0) / 3)
    assert r["trung_binh"]["L1"]["nDCG@10"] == pytest.approx(1.0 / 3)
    with pytest.raises(ValueError):
        ct.chi_so_cham_tay(top, nhan, cac_truy_van=["Q1"])


@pytest.mark.parametrize("phan_cach", [",", ";"])
@pytest.mark.parametrize("bom", [True, False])
def test_doc_nhan_dau_phay_cham_phay(tmp_path, phan_cach, bom):
    f = tmp_path / "n.csv"
    with open(f, "w", encoding="utf-8-sig" if bom else "utf-8", newline="") as g:
        w = csv.writer(g, delimiter=phan_cach)
        w.writerow(["stt", "ma_truy_van", "tieu_de", "nhan"])
        w.writerows([[1, "Q1", "Màng mỏng; siêu dẫn, oxit", "2"], [2, "Q2", "Tiêu đề", "0"]])
    assert ct.doc_nhan(str(f)) == {1: 2, 2: 0}
    assert ct.doc_csv_cham(str(f))[0]["tieu_de"] == "Màng mỏng; siêu dẫn, oxit"


def test_doc_nhan_sai_ma_hoa_va_thieu_cot(tmp_path):
    f = tmp_path / "n.csv"
    f.write_bytes("stt;ma_truy_van;tieu_de;nhan\r\n1;Q1;Résumé thermique;2\r\n".encode("cp1252"))
    with pytest.raises(ValueError, match="UTF-8"):
        ct.doc_nhan(str(f))
    g = tmp_path / "m.csv"
    g.write_text("so|nhan\n1|2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stt"):
        ct.doc_nhan(str(g))
