"""Kho thứ tư: không chung truy vấn, không chung tạp chí với các kho trước (chỉ đọc file đã ghi)."""
import csv
import json


def doc(f):
    with open(f, encoding="utf8", newline="") as g:
        return list(csv.DictReader(g))


def test_tach_biet():
    q = doc("results/kho_tu/truy_van.csv")
    cu = {r["doi"] for f in ("configs/truy_van_chinh_v2.csv", "configs/truy_van_mo_rong_v2.csv", "results/xac_nhan/truy_van.csv", "results/kho_ba/truy_van.csv") for r in doc(f)}
    assert len({r["doi"] for r in q}) == len(q) == len({r["nhan"] for r in q}) and not {r["doi"] for r in q} & cu
    assert not {r["nhan"] for r in q} & {r["nhan"] for r in doc("results/kho_ba/tap_chi.csv")}


def test_co_kho_khop():
    with open("results/kho_tu/kho.json", encoding="utf8") as g:
        k = json.load(g)
    with open("results/kho_tu/kho_tu.json", encoding="utf8") as g:
        r = json.load(g)
    assert k["so_truy_van"] == r["kho"]["so_truy_van"] == len(doc("results/kho_tu/theo_truy_van.csv"))
    assert k["bai_moi_tap_chi"] == [5, 9] and r["kho"]["so_tai_lieu"] <= k["so_bai_kho"]
