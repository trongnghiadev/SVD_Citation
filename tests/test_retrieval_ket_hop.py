"""Kiểm tra kết hợp H1, H2 (tuyến tính sau min-max) và H3 (RRF), quy tắc chọn (k, α) (checklist ngày 13)."""
import numpy as np
import pytest

from src import evaluation as ev
from src.retrieval import (CAC_ALPHA, LSA, chon_cau_hinh, chuan_hoa_min_max, diem_bm25, diem_tf_idf,
                           hang_canh_tranh, ket_hop_rrf, ket_hop_tuyen_tinh, top_k, truy_van_rong)
from src.weighting import BM25, TfIdf


def _kho_nho(seed=0, n=120, m=60, do_dai=12, so_q=25):
    """Kho tổng hợp: tài liệu là túi từ ngẫu nhiên theo luật Zipf, truy vấn 1–4 từ (có truy vấn rỗng)."""
    rng = np.random.default_rng(seed)
    tu_vung = [f"w{i:03d}" for i in range(m)]
    p = 1.0 / np.arange(1, m + 1)
    p /= p.sum()
    tai_lieu = [list(rng.choice(tu_vung, size=rng.integers(3, do_dai), p=p)) for _ in range(n)]
    truy_van = [list(rng.choice(tu_vung, size=rng.integers(1, 5))) for _ in range(so_q)]
    truy_van[3] = []                       # truy vấn rỗng
    truy_van[7] = ["khong_co_trong_tu_vung"]
    return tai_lieu, tu_vung, truy_van


# --------------------------------------------------------------------------- min-max

def test_min_max_tinh_tay():
    S = np.array([[2.0, 4.0, 3.0, 2.0], [-1.0, 1.0, 0.0, 0.5]])
    np.testing.assert_allclose(chuan_hoa_min_max(S), [[0, 1, 0.5, 0], [0, 1, 0.5, 0.75]], atol=0)


def test_min_max_hang_hang_so_cho_0_khong_nan():
    S = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0], [1.0, 2.0, 3.0]])
    T = chuan_hoa_min_max(S)
    assert np.isfinite(T).all()
    np.testing.assert_array_equal(T[:2], 0.0)
    np.testing.assert_allclose(T[2], [0, 0.5, 1])


def test_min_max_giu_thu_tu_va_nam_trong_0_1():
    rng = np.random.default_rng(1)
    S = rng.standard_normal((20, 300)) * 7 + 3
    T = chuan_hoa_min_max(S)
    assert T.min() == 0.0 and T.max() == 1.0
    np.testing.assert_array_equal(T.min(axis=1), 0.0)
    np.testing.assert_array_equal(T.max(axis=1), 1.0)
    kh = ev.khoa_hoa_ngau_nhien(300)
    np.testing.assert_array_equal(top_k(T, 100, kh), top_k(S, 100, kh))


def test_min_max_loi_dau_vao():
    with pytest.raises(ValueError):
        chuan_hoa_min_max(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        chuan_hoa_min_max(np.array([[1.0, np.nan]]))
    with pytest.raises(ValueError):
        chuan_hoa_min_max(np.array([[1.0, np.inf]]))
    assert chuan_hoa_min_max(np.zeros((3, 0))).shape == (3, 0)


# --------------------------------------------------------------------------- tuyến tính

def test_ket_hop_tuyen_tinh_tinh_tay():
    """α = 0,2: 0,2·[0, 1, 0,5] + 0,8·[1, 0, 0,25] = [0,8; 0,2; 0,3]."""
    S_lsa = np.array([[-0.2, 0.6, 0.2]])
    S_bm = np.array([[8.0, 0.0, 2.0]])
    np.testing.assert_allclose(ket_hop_tuyen_tinh(S_lsa, S_bm, 0.2), [[0.8, 0.2, 0.3]], rtol=1e-15)


def test_alpha_0_va_1_la_mot_nguon():
    rng = np.random.default_rng(2)
    a, b = rng.random((4, 50)), rng.random((4, 50)) * 10
    np.testing.assert_array_equal(ket_hop_tuyen_tinh(a, b, 0.0), chuan_hoa_min_max(b))
    np.testing.assert_array_equal(ket_hop_tuyen_tinh(a, b, 1.0), chuan_hoa_min_max(a))
    # da_chuan_hoa cho cùng kết quả
    np.testing.assert_array_equal(ket_hop_tuyen_tinh(chuan_hoa_min_max(a), chuan_hoa_min_max(b), 0.3,
                                                     da_chuan_hoa=True), ket_hop_tuyen_tinh(a, b, 0.3))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_alpha_0_cho_dung_thu_hang_bm25(seed):
    """Đề cương mục 5.5: α = 0 phải cho thứ hạng trùng hoàn toàn với BM25 (cả khi hoà, cả truy vấn rỗng)."""
    tai_lieu, tu_vung, truy_van = _kho_nho(seed)
    m1 = TfIdf().hoc(tai_lieu, tu_vung)
    m2 = BM25.tu_tf_idf(m1, k1=0.9, b=0.5)
    lsa = LSA.hoc(m1.A, 15, thuat_toan="S0")
    S_bm = diem_bm25(m2, truy_van)
    S_lsa = lsa.diem(m1.bien_doi_truy_van(truy_van))
    kh = ev.khoa_hoa_ngau_nhien(m1.n)
    S0 = ket_hop_tuyen_tinh(S_lsa, S_bm, 0.0)
    np.testing.assert_array_equal(top_k(S0, m1.n, kh), top_k(S_bm, m1.n, kh))
    np.testing.assert_array_equal(ev.xep_hang(S0, m1.n, kh), ev.xep_hang(S_bm, m1.n, kh))
    # BM25 có nhiều tài liệu hoà ở điểm 0: kiểm tra thật sự có hoà
    assert ((S_bm == 0).sum(axis=1) > 1).any()


def test_alpha_0_h1_cho_dung_thu_hang_tf_idf():
    tai_lieu, tu_vung, truy_van = _kho_nho(4)
    m1 = TfIdf().hoc(tai_lieu, tu_vung)
    lsa = LSA.hoc(m1.A, 10, thuat_toan="S0")
    S_tf = diem_tf_idf(m1, truy_van)
    S_lsa = lsa.diem(m1.bien_doi_truy_van(truy_van))
    kh = ev.khoa_hoa_ngau_nhien(m1.n)
    np.testing.assert_array_equal(top_k(ket_hop_tuyen_tinh(S_lsa, S_tf, 0.0), 100, kh), top_k(S_tf, 100, kh))


def test_truy_van_rong_cho_hang_0():
    tai_lieu, tu_vung, truy_van = _kho_nho(5)
    m1 = TfIdf().hoc(tai_lieu, tu_vung)
    m2 = BM25.tu_tf_idf(m1)
    lsa = LSA.hoc(m1.A, 10, thuat_toan="S0")
    rong = truy_van_rong(m2, truy_van)
    assert rong[3] and rong[7]
    for alpha in CAC_ALPHA:
        S = ket_hop_tuyen_tinh(lsa.diem(m1.bien_doi_truy_van(truy_van)), diem_bm25(m2, truy_van), alpha)
        assert np.isfinite(S).all()
        np.testing.assert_array_equal(S[rong], 0.0)


def test_ket_hop_tuyen_tinh_loi_dau_vao():
    a = np.zeros((2, 3))
    with pytest.raises(ValueError):
        ket_hop_tuyen_tinh(a, a, -0.1)
    with pytest.raises(ValueError):
        ket_hop_tuyen_tinh(a, a, 1.5)
    with pytest.raises(ValueError):
        ket_hop_tuyen_tinh(a, np.zeros((2, 4)), 0.2)


# --------------------------------------------------------------------------- RRF

def test_hang_canh_tranh():
    S = np.array([[3.0, 1.0, 3.0, 2.0], [0.0, 0.0, 0.0, 0.0], [0.1, 0.4, 0.3, 0.2]])
    np.testing.assert_array_equal(hang_canh_tranh(S), [[1, 4, 1, 3], [1, 1, 1, 1], [4, 1, 2, 3]])


def test_hang_canh_tranh_khop_dinh_nghia():
    rng = np.random.default_rng(6)
    S = rng.integers(0, 5, (6, 40)).astype(float)      # nhiều hoà
    R = hang_canh_tranh(S)
    R_ref = 1 + (S[:, None, :] > S[:, :, None]).sum(axis=2)
    np.testing.assert_array_equal(R, R_ref)


def test_rrf_tinh_tay():
    """Hạng LSA [2, 1, 3], hạng BM25 [1, 3, 2]: 1/62 + 1/61, 1/61 + 1/63, 1/63 + 1/62."""
    S_lsa = np.array([[0.5, 0.9, 0.1]])
    S_bm = np.array([[7.0, 1.0, 3.0]])
    np.testing.assert_allclose(ket_hop_rrf(S_lsa, S_bm),
                               [[1 / 62 + 1 / 61, 1 / 61 + 1 / 63, 1 / 63 + 1 / 62]], rtol=1e-15)


def test_rrf_nguon_hang_so_khong_doi_thu_tu():
    rng = np.random.default_rng(7)
    S_bm = rng.random((3, 30))
    S = ket_hop_rrf(np.zeros_like(S_bm), S_bm)
    kh = ev.khoa_hoa_ngau_nhien(30)
    np.testing.assert_array_equal(top_k(S, 30, kh), top_k(S_bm, 30, kh))


def test_rrf_loi_dau_vao():
    with pytest.raises(ValueError):
        ket_hop_rrf(np.zeros((2, 3)), np.zeros((2, 4)))
    with pytest.raises(ValueError):
        ket_hop_rrf(np.zeros((2, 3)), np.zeros((2, 3)), c=0)
    with pytest.raises(ValueError):
        hang_canh_tranh(np.array([[np.nan, 1.0]]))


# --------------------------------------------------------------------------- quy tắc chọn

def test_chon_cau_hinh_theo_quy_tac():
    kq = {(100, 0.0): {"nDCG@10": 0.190, "R@100": 0.120},     # = BM25
          (100, 0.2): {"nDCG@10": 0.1885, "R@100": 0.140},    # đạt (−0,0015)
          (100, 0.4): {"nDCG@10": 0.185, "R@100": 0.160},     # không đạt (−0,005)
          (300, 0.2): {"nDCG@10": 0.192, "R@100": 0.130}}
    r = chon_cau_hinh(kq, 0.190)
    assert r["chon"] == (100, 0.2)
    assert r["so_cau_hinh_dat"] == 3 and r["so_cau_hinh"] == 4
    assert r["nguong_ndcg"] == pytest.approx(0.188)


def test_chon_cau_hinh_bien_va_hoa():
    kq = {(100, 0.1): {"nDCG@10": 0.188, "R@100": 0.15},      # đúng biên 0,190 − 0,002: đạt
          (300, 0.1): {"nDCG@10": 0.189, "R@100": 0.15},      # hoà R@100, nDCG@10 cao hơn: thắng
          (50, 0.1): {"nDCG@10": 0.189, "R@100": 0.15}}       # hoà cả hai, khoá nhỏ hơn: thắng
    assert chon_cau_hinh(kq, 0.190)["chon"] == (50, 0.1)
    del kq[(50, 0.1)]
    assert chon_cau_hinh(kq, 0.190)["chon"] == (300, 0.1)


def test_chon_cau_hinh_alpha_0_luon_dat():
    kq = {(100, 0.0): {"nDCG@10": 0.19, "R@100": 0.12}, (100, 0.3): {"nDCG@10": 0.15, "R@100": 0.3}}
    assert chon_cau_hinh(kq, 0.19)["chon"] == (100, 0.0)
    assert chon_cau_hinh({(1, 0.5): {"nDCG@10": 0.1, "R@100": 0.3}}, 0.19)["chon"] is None
