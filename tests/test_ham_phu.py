"""Kiểm tra các hàm phụ chưa có kiểm tra riêng: lọc theo ngưỡng, mô tả tập, đọc ghi danh sách truy vấn,
trọng số tf×idf từ tf và idf cho sẵn, vector nhị phân của truy vấn, đếm từ trong từ vựng, bỏ tiền tố
khuôn mẫu, và điểm cosin theo lô của N9.

Mọi dữ liệu ở đây là dữ liệu giả nhỏ; không đọc ``configs/truy_van_*_v2.csv``.
"""
import os

import numpy as np
import pytest
import scipy.sparse as sp

from src.data import Bai, doc_truy_van_csv, ghi_truy_van, loc_theo_nguong, mo_ta_tap, so_lo
from src.ma_tran_103gb import diem_theo_lo
from src.preprocess import bo_khuon_mau, so_tu_trong_tu_vung
from src.weighting import nhi_phan, trong_so_tf_idf


def _bai(doi, tap_chi, so_tu=30):
    return Bai(doi=doi, tieu_de="t " + doi, tap_chi=tap_chi, nam="2000", so_tu=so_tu)


# ---------------------------------------------------------------------------
# src/data.py
# ---------------------------------------------------------------------------


def test_loc_theo_nguong_dem_tren_chinh_danh_sach():
    bai = [_bai(f"a{i}", "A") for i in range(3)] + [_bai(f"b{i}", "B") for i in range(2)] + [_bai("c0", "C")]
    assert {b.doi for b in loc_theo_nguong(bai, 3)} == {"a0", "a1", "a2"}
    assert {b.tap_chi for b in loc_theo_nguong(bai, 2)} == {"A", "B"}
    assert len(loc_theo_nguong(bai, 1)) == 6
    assert loc_theo_nguong(bai, 4) == []


def test_mo_ta_tap():
    bai = ([_bai(f"a{i}", "A", 10 + i) for i in range(3)] + [_bai("b0", "B", 100)])
    m = mo_ta_tap(bai)
    assert m["so_bai"] == 4 and m["so_tap_chi"] == 2
    assert m["bai_moi_tap_chi"] == [1, 2.0, 3]
    assert m["so_tu_tom_tat_trung_vi"] == 11.5
    rong = mo_ta_tap([])
    assert rong["so_bai"] == 0 and rong["bai_moi_tap_chi"] is None and rong["so_tu_tom_tat_trung_vi"] is None


def test_so_lo(tmp_path):
    for i in (0, 7, 1064):
        (tmp_path / f"lo_{i:05d}.json").write_text("{}", encoding="utf8")
    (tmp_path / "khac.json").write_text("{}", encoding="utf8")
    assert so_lo(str(tmp_path)) == {0, 7, 1064}
    assert so_lo(str(tmp_path / "khong_co")) == set()


def test_ghi_va_doc_truy_van_khu_hoi(tmp_path):
    q = {"phat_trien": ["10.1/a", "10.1/b"], "kiem_thu": ["10.1/c"]}
    p = str(tmp_path / "truy_van.csv")
    ma = ghi_truy_van(p, q)
    assert len(ma) == 64
    assert doc_truy_van_csv(p) == {"phat_trien": {"10.1/a", "10.1/b"}, "kiem_thu": {"10.1/c"}}
    # Xuống dòng LF, không có file tạm còn sót.
    assert b"\r\n" not in open(p, "rb").read()
    assert not os.path.exists(p + ".tam")


def test_doc_truy_van_tu_choi_ten_tap_la(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("tap,doi\nkhac,10.1/a\n", encoding="utf8")
    with pytest.raises(KeyError):
        doc_truy_van_csv(str(p))


# ---------------------------------------------------------------------------
# src/weighting.py
# ---------------------------------------------------------------------------


def test_trong_so_tf_idf_khop_cong_thuc_va_chuan_hoa_cot():
    X = sp.csr_matrix(np.array([[1, 0, 3], [2, 1, 0], [0, 4, 1], [1, 1, 1]], dtype=float))
    idf = np.array([0.5, 1.2, 2.0, 0.0])
    A = trong_so_tf_idf(X, idf)
    D = X.toarray()
    mong = np.where(D > 0, (1 + np.log(np.where(D > 0, D, 1))) * idf[:, None], 0.0)
    mong /= np.linalg.norm(mong, axis=0, keepdims=True)
    assert np.abs(A.toarray() - mong).max() < 1e-15
    assert np.allclose(np.linalg.norm(A.toarray(), axis=0), 1.0, atol=1e-15)
    # Hàng có idf = 0 bị xoá khỏi cấu trúc thưa.
    assert A[3].nnz == 0
    assert A.has_sorted_indices


def test_nhi_phan_khong_doi_ban_goc():
    X = sp.csr_matrix(np.array([[0, 3], [2, 0], [0, 1]], dtype=float))
    Q = nhi_phan(X)
    assert np.array_equal(Q.toarray(), (X.toarray() > 0).astype(float))
    assert X.toarray()[0, 1] == 3


# ---------------------------------------------------------------------------
# src/preprocess.py
# ---------------------------------------------------------------------------


def test_so_tu_trong_tu_vung_dem_tu_khac_nhau():
    assert so_tu_trong_tu_vung(["film", "thin", "film", "xyz"], {"film", "thin"}) == 2
    assert so_tu_trong_tu_vung([], {"film"}) == 0
    assert so_tu_trong_tu_vung(["film"], {"film": 0}) == 1


def test_bo_khuon_mau_chi_bo_tien_to_dau_van_ban():
    assert bo_khuon_mau("ChemInform Abstract: Synthesis of X").strip() == "Synthesis of X"
    # Tiền tố ở giữa câu không bị bỏ.
    giua = "Synthesis of X. ChemInform Abstract: more"
    assert "ChemInform Abstract" in bo_khuon_mau(giua)
    assert bo_khuon_mau("Growth of [ITAL]in situ[/ITAL] films").split() == ["Growth", "of", "in", "situ", "films"]


# ---------------------------------------------------------------------------
# src/ma_tran_103gb.py
# ---------------------------------------------------------------------------


def test_diem_theo_lo_bang_cosin_tinh_thang():
    rng = np.random.default_rng(0)
    A = sp.random(40, 15, density=0.3, random_state=1, format="csr")
    V = rng.standard_normal((15, 4))
    truy_van = np.array([3, 0, 17, 39, 5])
    Y = A @ V
    Y = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
    ra = list(diem_theo_lo(A, V, truy_van, lo=2))
    assert [qi for qi, _ in ra] == truy_van.tolist()
    for qi, r in ra:
        assert r.shape == (40,)
        assert np.abs(r - Y @ Y[qi]).max() < 1e-14
    # Cùng truy vấn, kích thước lô khác nhau cho cùng điểm.
    ra_1 = dict(diem_theo_lo(A, V, truy_van, lo=1))
    for qi, r in ra:
        assert np.abs(ra_1[qi] - r).max() < 1e-14
