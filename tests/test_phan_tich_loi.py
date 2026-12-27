"""Kiểm tra script phân tích ngày 21 bằng dữ liệu nhỏ tự tạo: không đọc kho, không đọc kết quả chấm."""
import csv
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "results/phan_tich"))
import _chieu_an as ca  # noqa: E402
import _phan_tich_loi as pt  # noqa: E402
import _tra_loi_cau_hoi as tl  # noqa: E402
from src.evaluation import bootstrap_cum  # noqa: E402
from src.hinh import dau_phay, so  # noqa: E402


def test_dac_diem_tinh_tay():
    tu_vung = ["gene", "laser", "cell"]
    X = sp.csr_matrix(np.array([[2, 0, 1, 0], [0, 3, 0, 0], [1, 1, 0, 0]]))        # từ × tài liệu
    df = {"gene": 2, "laser": 1, "cell": 2, "the": 4}                             # "the" có trong kho nhưng bị lọc
    idf = np.log(4 / np.array([2, 1, 2]))
    lq = np.array([[True, True, False, True], [False, False, True, True]])
    d = pt.dac_diem([["gene", "gene", "cell", "la"], ["the"]], tu_vung, df, idf, X, lq)
    assert list(d["so_tu"]) == [3, 1] and list(d["so_tu_vang"]) == [1, 0] and list(d["so_lien_quan"]) == [3, 2]
    assert d["idf_tb"][0] == pytest.approx(np.log(2)) and d["idf_max"][0] == pytest.approx(np.log(2)) and d["idf_tb"][1] == 0
    assert d["tu_chung_tb"][0] == pytest.approx((2 + 1 + 0) / 3) and d["ti_le_khong_chung"][0] == pytest.approx(1 / 3)
    assert d["tu_chung_tb"][1] == 0 and d["ti_le_khong_chung"][1] == 1


def test_kiem_so_nguyen_phat_hien_sai_so_bai():
    assert pt.kiem_so_nguyen([3 / 40, 0.25], np.array([40, 200])) < 1e-12
    assert pt.kiem_so_nguyen([3 / 40], np.array([39])) > 0.05


def test_cuc_tri_thu_tu_va_pha_hoa():
    doi = [f"10.1/{i}" for i in range(6)]
    d = np.array([0.5, 0.2, 0.2, 0.0, -0.1, -0.3])
    thang, thua, bien = pt.cuc_tri(d, doi, 2)
    nho = min((1, 2), key=lambda i: hashlib.sha256(doi[i].encode()).hexdigest())
    assert thang == [0, nho] and thua == [5, 4] and bien == [1, 0]
    thang, thua, _ = pt.cuc_tri(d, doi, 10)
    assert len(thang) == 3 and len(thua) == 2 and 3 not in thang + thua           # không lấy truy vấn hoà


def test_cuc_tri_khong_phu_thuoc_thu_tu_dong():
    doi, d = [f"10.1/{i}" for i in range(40)], np.round(np.random.default_rng(0).integers(-3, 4, 40) / 10, 5)
    o = np.random.default_rng(1).permutation(40)
    a, b = pt.cuc_tri(d, doi, 5), pt.cuc_tri(d[o], [doi[i] for i in o], 5)
    for x, y in zip(a[:2], b[:2]):
        assert [doi[i] for i in x] == [doi[o[i]] for i in y]


def test_chenh_lam_tron_va_dem():
    d = pt.chenh_truy_van([0.1234561, 0.2, 0.1], [0.1234559, 0.1, 0.3])
    assert list(d) == [0, 0.1, -0.2]
    e = pt.dem(d, np.array(["a", "b", "b"]))
    assert (e["thang"], e["hoa"], e["thua"]) == (1, 1, 1) and e["tb_khi_thua"] == pytest.approx(-0.2)
    assert e["tap_chi"] == {"duong": 0, "khong": 1, "am": 1}


def test_ba_nhom_gia_tri_bang_bien_vao_nhom_thap():
    g, b = pt.ba_nhom(np.arange(1, 10))
    assert b == [3, 6] and list(np.bincount(g)) == [3, 3, 3]
    x = np.array([1, 1, 1, 1, 2, 3])
    g, b = pt.ba_nhom(x)
    assert b == [1, 1] and list(g) == [0, 0, 0, 0, 2, 2]


def test_spearman_trung_scipy_va_lap_lai():
    rng = np.random.default_rng(2)
    M = np.round(rng.random((60, 3)), 1)                                          # có hoà hạng
    nhan = np.repeat(np.arange(12), 5)
    a = pt.spearman_cum(M, nhan, [(0, 1), (0, 2)], so_lan=200, seed=3)
    for x, j in zip(a, (1, 2)):
        assert x["rho"] == pytest.approx(spearmanr(M[:, 0], M[:, j]).statistic) and x["ci"][0] <= x["rho"] <= x["ci"][1]
    assert a == pt.spearman_cum(M, nhan, [(0, 1), (0, 2)], so_lan=200, seed=3)


def test_hai_dau_cua_mot_chieu():
    x = ca.hai_dau([0.6, -0.8, 0.0, 0.1], ["a", "b", "c", "d"], so=2)
    assert x["duong"] == ["a", "d"] and x["am"] == ["b"] and (x["so_tu_duong"], x["so_tu_am"]) == (2, 1) and x["tap_trung"] == pytest.approx(1)


def test_tach_nhom_va_bo_nho():
    d, nhan = np.array([1.0, 3.0, -1.0, 0.0]), np.array(["a", "a", "b", "c"])
    x = tl.tach_nhom(d, nhan, [True, True, False, False])
    assert x["trong"] == {"n": 2, "tb": 2.0, "thang": 2, "thua": 0} and x["ngoai"]["tb"] == pytest.approx(-0.5) and x["tat_ca"] == pytest.approx(0.75)
    assert tl.bo_nho_mib(1024, 128) == 1


def test_ci_phan_con_lai_dung_cum_va_dung_truy_van():
    rng = np.random.default_rng(5)
    d, nhan, trong = np.round(rng.normal(size=40), 3), np.repeat(np.array(list("abcdefgh")), 5), np.arange(40) % 7 == 0
    x = tl.tach_nhom(d, nhan, trong)["ngoai"]
    s = bootstrap_cum(d[~trong], nhan[~trong], pt.SO_LAN, pt.SEED)
    assert x["n"] == 34 and x["ci"] == [s["duoi"], s["tren"]] and x["tb"] == pytest.approx(d[~trong].mean())
    assert x["ci"] != tl.ptl.tb_ci(d, nhan)["ci"] and x["ci"][0] < x["tb"] < x["ci"][1]


def test_mat_na_tieng_duc_ghep_theo_ca_tap_va_doi():
    ds = {("chinh", "10.1/a"), ("mo_rong", "10.1/b")}
    assert list(tl.mat_na(ds, "chinh", ["10.1/a", "10.1/b", "10.1/c"])) == [True, False, False]
    assert list(tl.mat_na(ds, "mo_rong", ["10.1/a", "10.1/b", "10.1/c"])) == [False, True, False]


def test_danh_sach_tieng_duc_la_truy_van_cua_dung_tap():
    with open(tl.O / "tieu_de_tieng_duc.csv", encoding="utf8", newline="") as g:
        dong = [(d["tap"], d["doi"]) for d in csv.DictReader(g)]
    assert len(dong) == len(set(dong)) == 25
    for t, n in (("chinh", 7), ("mo_rong", 18)):
        assert tl.mat_na(set(dong), t, pt.doc_dac_diem(t)[0]).sum() == n


def test_theo_nhom_dem_hon_kem():
    x = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    cs = {"CA1": x + [0.1, -0.1, 0.1, 0, 0.1, 0.1], "L1": x, "T2": np.full(6, 0.35)}
    g = tl.theo_nhom(x, cs)
    assert g["bien"] == [0.2, 0.4] and [y["n"] for y in g["nhom"]] == [2, 2, 2]
    assert [y["hon_kem"]["L1"] for y in g["nhom"]] == [[1, 1], [1, 0], [2, 0]] and [y["hon_kem"]["T2"] for y in g["nhom"]] == [[0, 2], [2, 0], [2, 0]]
    assert g["nhom"][0]["CA1"] == pytest.approx(0.15) and g["nhom"][2]["L1"] == pytest.approx(0.55)


def test_chenh_theo_k_doc_dung_cot(tmp_path):
    """Ba cột nhiễu (k khác, chỉ số khác, phương pháp khác) phải bị bỏ qua; dấu là k1 − k2; CI đúng cụm và seed."""
    rng = np.random.default_rng(7)
    nhan = [c for c, n in zip("abcde", (1, 2, 3, 4, 5)) for _ in range(n)]
    a, b = np.round(rng.random(15), 4), np.round(rng.random(15), 4)
    f = tmp_path / "a.csv"
    f.write_text("nhan,L1_k300_R@100,L1_k800_R@100,L1_k100_nDCG@10,CA1_k100_R@100,L1_k100_R@100\n"
                 + "".join(f"{n},9,{y},8,7,{x}\n" for n, x, y in zip(nhan, a, b)), encoding="utf8")
    x = tl.chenh_theo_k(f, "L1_k{k}_{c}", 100, 800, "R@100")
    s = bootstrap_cum(a - b, np.array(nhan), pt.SO_LAN, pt.SEED)
    assert x["tb"] == pytest.approx((a - b).mean(), abs=1e-12) and x["ci"] == pytest.approx([s["duoi"], s["tren"]], abs=1e-12)
    assert tl.chenh_theo_k(f, "L1_k{k}_{c}", 800, 100, "R@100")["tb"] == pytest.approx(-x["tb"], abs=1e-12)


def test_muc_bang_chung_chi_la_kiem_dinh_o_chi_so_da_khai_bao():
    cap = {"T2 − L1": {"ho": "ho_chinh", "chi_so": "nDCG@10"}, "H2 − T2": {"ho": "ho_chinh", "chi_so": "R@100"}, "CA1 − L1": {"ho": "ho_bo_tro", "chi_so": "nDCG@10"}}
    assert tl.muc(cap, "CA1 − L1", "nDCG@10") == "kiểm định, cặp bổ trợ (m = 1)" and tl.muc(cap, "CA1 − L1", "R@100") == "mô tả"
    assert tl.muc(cap, "H2 − T2", "R@100") == "kiểm định, cặp chính (m = 2)" and tl.muc(cap, "H2 − T2", "nDCG@10") == "mô tả"
    assert tl.muc(cap, "CA1 − T2", "R@100") == "mô tả"


def test_nhan_muc_bang_chung_trong_bang_that():
    d = tl.doc_json(tl.RA)
    dong = {x.split(" | ")[0].strip("| "): x for x in tl.bang_cai_tien(d).splitlines()[2:]}
    ca1, ca2, h2 = (next(v.split(" | ")[-1] for k, v in dong.items() if k.endswith(f"({m})")) for m in ("CA1", "CA2", "H2"))
    assert ca1.startswith("nDCG@10: kiểm định, cặp bổ trợ (m = 2); R@100") and "mô tả" in ca1
    assert ca2.startswith("R@100 so T2: kiểm định, cặp bổ trợ (m = 2)") and h2.startswith("R@100 so T2: kiểm định, cặp chính (m = 4)")
    muc = {x.split(" | ")[0].strip("| "): x.split(" | ")[-2] for x in tl.bang_gia_thuyet(d).splitlines()[2:]}
    assert all("cặp chính (m = 4)" in muc[h] for h in ("H2a", "H2b", "H3")) and "kiểm định" not in muc["H2c"].lower()
    assert "tập phát triển" in muc["H1"] and "Kiểm định" not in muc["H1"]


def test_dan_muc():
    van = "## 1. Một\n\n### 1.2. Hai\n\nXem mục 1.2, mục 1, chương 13 (mục 5.3), report/22 mục 9, đề cương mục 8.8.\n"
    assert tl.de_muc(van) == {"1": "Một", "1.2": "Hai"} and tl.dan_muc_sai(van) == []
    assert tl.dan_muc_sai(van + "Mục 1.3 và mục 7.\n") == ["1.3", "7"]


def test_dan_muc_trong_bao_cao_co_that_va_dung_rq():
    van = tl.BAO_CAO.read_text(encoding="utf8")
    muc = tl.de_muc(van)
    assert tl.dan_muc_sai(van) == []
    dong = tl.bang_gia_thuyet(tl.doc_json(tl.RA)).splitlines()[2:]
    assert len(dong) == 8
    for x in dong:
        gt, nguon = x.split(" | ")[0].strip("| "), x.split(" | ")[-1]
        assert muc[re.match(r"Mục (\d\.\d);", nguon)[1]].startswith(f"RQ{gt[1]}:"), gt


def test_ba_luot_ca_doc_dung_nguon():
    ca = tl.doc_json(tl.KQ / "ca/ca_phat_trien.json")["ket_qua"]
    for t, dau in (("chinh", [154, 204]), ("mo_rong", [221, 336])):
        x = tl.ba_luot_ca(t, ca)
        assert x[0]["s"] == dau and x[1]["buoc"] == x[2]["buoc"] and x[1]["buoc"][1] > x[1]["buoc"][0]


def test_dinh_dang_so():
    assert tl.so_vn(0.00005, 4, True) == "+0,0001" and tl.so_vn(-0.00004, 4, True) == "0,0000" and tl.so_vn(-0.5) == "−0,5"
    assert tl.mu(2.9e-15) == "2,9·10⁻¹⁵" and tl.nguyen(232005846) == "232.005.846" and tl.giay(4.2734) == "4,27 s" and tl.giay(152.8) == "153 s"


def test_kiem_bat_loi_bang_va_loi_van():
    b = tl.bang(["A", "B"], ["---", "---:"], [["x", "0,1234"]])
    van = f"# T\n\nSố là 0,1234, ngưỡng 0,002.\n\n{b}\n\nHết.\n"
    assert tl.kiem([b], van) == []
    loi = tl.kiem([b], van.replace("| x | 0,1234 |", "| x | 0,1235 |"))
    assert loi == ["báo cáo khác số gốc: | A | B |", "thiếu hoặc lệch trong báo cáo: | A | B |", "số trong lời văn không có trong bảng: 0,1235"]
    assert tl.kiem([b], van.replace("Số là 0,1234", "Số là 0,1243")) == ["số trong lời văn không có trong bảng: 0,1243"]
    assert tl.kiem([b], "không có bảng") == ["thiếu hoặc lệch trong báo cáo: | A | B |"]


def test_hinh_dau_phay_giu_truc_log():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    assert so(0.1 + 0.2) == "0,3" and so(-0.05) == "−0,05" and so(3) == "3" and so(0.0036, n=4) == "0,0036"
    fig, ax = plt.subplots(1, 2)
    ax[1].set_yscale("log")
    cu = ax[1].yaxis.get_major_formatter()
    dau_phay(fig)
    assert ax[0].yaxis.get_major_formatter()(-0.5) == "−0,5" and ax[1].yaxis.get_major_formatter() is cu
    plt.close(fig)
