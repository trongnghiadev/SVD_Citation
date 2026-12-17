"""Kiểm tra src/weighting.py, phần BM25 (đề cương mục 2.3, 4.2).

Công thức từng từ ở đây được viết lại độc lập bằng Python thuần (``Counter``, ``set``, ``math``), không
dùng hàm nào của ``weighting.py``, để so với dạng ma trận.
"""
import math
from collections import Counter

import numpy as np
import pytest
import scipy.sparse as sp

from src.preprocess import TienXuLy
from src.weighting import BM25, TfIdf, do_dai_tai_lieu, tinh_idf_bm25


def _kho(seed=0, n=300, m=80):
    """Kho tự tạo: độ dài 2–40 từ, phân bố từ lệch (Zipf) để có tf > 1 và độ dài khác nhau nhiều."""
    rng = np.random.default_rng(seed)
    tu = [f"t{i:02d}" for i in range(m)]
    p = 1.0 / np.arange(1, m + 1)
    p /= p.sum()
    tai_lieu = [list(rng.choice(tu, size=rng.integers(2, 41), p=p)) for _ in range(n)]
    return tai_lieu, tu


def _diem_tung_tu(truy_van, j, tai_lieu, tu_vung, k1, b):
    """BM25 của tài liệu j theo đúng công thức mục 4.2, cộng từng từ (không ma trận)."""
    tv = set(tu_vung)
    loc = [[w for w in x if w in tv] for x in tai_lieu]
    n = len(loc)
    avgdl = sum(len(x) for x in loc) / n
    tf = Counter(loc[j])
    s = 0.0
    for w in set(truy_van) & tv:
        if tf[w] == 0:
            continue
        df = sum(w in set(x) for x in loc)
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(loc[j]) / avgdl))
    return s


# ---------------------------------------------------------------------------
# Dạng ma trận so với công thức từng từ
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k1,b", [(1.2, 0.75), (0.6, 0.25), (2.0, 1.0), (0.9, 0.5)])
def test_ma_tran_khop_cong_thuc_100_cap(k1, b):
    tai_lieu, tu = _kho(seed=3)
    # Truy vấn tự tạo: 100 truy vấn ngắn (2–8 từ, có từ lặp và từ ngoài từ vựng), mỗi truy vấn ghép
    # với một tài liệu ngẫu nhiên; seed cố định.
    rng = np.random.default_rng(7)
    p = 1.0 / np.arange(1, len(tu) + 1)
    p /= p.sum()
    truy_van = [list(rng.choice(tu, size=rng.integers(2, 9), p=p)) + ["ngoai_tu_vung"] for _ in range(100)]
    j = rng.integers(0, len(tai_lieu), size=100)
    m = BM25(k1, b).hoc(tai_lieu, tu)
    S = m.diem(m.bien_doi_truy_van(truy_van))
    lech = [abs(S[q, j[q]] - _diem_tung_tu(truy_van[q], j[q], tai_lieu, tu, k1, b)) for q in range(100)]
    assert max(lech) < 1e-12
    assert sum(S[q, j[q]] > 0 for q in range(100)) >= 80       # phần lớn cặp có điểm khác 0, phép so có nghĩa


def test_tung_phan_tu_W_khop_cong_thuc():
    tai_lieu, tu = _kho(seed=4, n=120)
    m = BM25().hoc(tai_lieu, tu)
    W = m.W.toarray()
    n = len(tai_lieu)
    avgdl = sum(map(len, tai_lieu)) / n
    for i, w in enumerate(tu):
        df = sum(w in set(x) for x in tai_lieu)
        for j, x in enumerate(tai_lieu):
            tf = x.count(w)
            ky_vong = 0.0 if tf == 0 else math.log(1 + (n - df + .5) / (df + .5)) * tf * 2.2 / (tf + 1.2 * (.25 + .75 * len(x) / avgdl))
            assert abs(W[i, j] - ky_vong) < 1e-12


def test_vi_du_deerwester_de_cuong_muc_2_4():
    # 9 tiêu đề của Deerwester (đề cương mục 2.4); hàng = human, interface, computer, user, system,
    # response, time, EPS, survey, trees, graph, minors. Truy vấn "human computer interaction".
    X = np.array([[1, 0, 0, 1, 0, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0],
                  [0, 1, 1, 0, 1, 0, 0, 0, 0], [0, 1, 1, 2, 0, 0, 0, 0, 0], [0, 1, 0, 0, 1, 0, 0, 0, 0],
                  [0, 1, 0, 0, 1, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 1, 1]])
    tu = ["human", "interface", "computer", "user", "system", "response", "time", "eps", "survey", "trees",
          "graph", "minors"]
    tai_lieu = [[tu[i] for i in range(12) for _ in range(X[i, j])] for j in range(9)]
    m = BM25().hoc(tai_lieu, tu)
    s = m.diem(m.bien_doi_truy_van([["human", "computer", "interaction"]]))[0]
    assert np.round(s, 2).tolist() == [2.85, 1.02, 0, 1.26, 0, 0, 0, 0, 0]


# ---------------------------------------------------------------------------
# idf, df, độ dài
# ---------------------------------------------------------------------------


def test_idf_bm25_dung_dang_khong_am_va_giam_theo_df():
    n = 1000
    df = np.arange(0, n + 1)
    idf = tinh_idf_bm25(df, n)
    assert idf[0] == 0                                         # df = 0: quy ước 0
    assert np.allclose(idf[1:], np.log(1 + (n - df[1:] + .5) / (df[1:] + .5)), rtol=0, atol=1e-15)
    assert (idf[1:] > 0).all()                                 # kể cả df > n/2 và df = n
    assert (np.diff(idf[1:]) < 0).all()
    assert idf[n] == pytest.approx(math.log(1 + .5 / (n + .5)))
    # Gần ln(n/df) khi df nhỏ so với n: ln(1 + (n - df + 0,5)/(df + 0,5)) = ln((n + 1)/(df + 0,5)).
    assert np.allclose(idf[1:], np.log((n + 1) / (df[1:] + .5)), atol=1e-12)


def test_df_idf_dl_chi_tinh_tren_kho():
    tai_lieu, tu = _kho(seed=5, n=50, m=20)
    m = BM25().hoc(tai_lieu, tu)
    truoc = (m.df.copy(), m.idf.copy(), m.dl.copy(), m.avgdl, m.W.copy(), m.n)
    Q = m.bien_doi_truy_van([tu * 3, ["t00", "la"], []])
    m.diem(Q)
    m.dat_tham_so(0.9, 0.5)
    m.dat_tham_so(1.2, 0.75)
    assert np.array_equal(truoc[0], m.df) and np.array_equal(truoc[1], m.idf) and np.array_equal(truoc[2], m.dl)
    assert truoc[3] == m.avgdl and truoc[5] == m.n == 50
    assert abs(m.W - truoc[4]).max() == 0
    assert m.df.tolist() == [sum(w in set(x) for x in tai_lieu) for w in tu]


def test_do_dai_tinh_tren_tu_vung_da_loc():
    # "zz" ngoài từ vựng: không tính vào |d_j|; từ lặp tính đủ số lần.
    m = BM25().hoc([["a", "a", "b", "zz"], ["b", "c"], ["a", "c", "zz", "zz"]], ["a", "b", "c"])
    assert m.dl.tolist() == [3, 2, 2]
    assert m.avgdl == pytest.approx(7 / 3)
    assert do_dai_tai_lieu(m.X).tolist() == [3, 2, 2]


def test_tu_df_0_sau_buoc_7():
    m = BM25().hoc([["a", "b"], ["a", "c"]], ["a", "b", "c", "lone"])
    i = m.chi_so["lone"]
    assert m.df[i] == 0 and m.idf[i] == 0
    assert m.W.indptr[i + 1] == m.W.indptr[i]
    assert m.diem(m.bien_doi_truy_van([["lone"]])).tolist() == [[0.0, 0.0]]


# ---------------------------------------------------------------------------
# Truy vấn
# ---------------------------------------------------------------------------


def test_truy_van_rong_cho_diem_0_khong_nan():
    tai_lieu, tu = _kho(seed=6, n=40, m=15)
    m = BM25().hoc(tai_lieu, tu)
    S = m.diem(m.bien_doi_truy_van([[], ["khongco", "lala"], ["t00"]]))
    assert S.shape == (3, 40)
    assert np.isfinite(S).all()
    assert (S[0] == 0).all() and (S[1] == 0).all() and (S[2] > 0).any()


def test_truy_van_nhi_phan_tu_lap_tinh_mot_lan():
    tai_lieu, tu = _kho(seed=8, n=40, m=15)
    m = BM25().hoc(tai_lieu, tu)
    Q = m.bien_doi_truy_van([["t01", "t01", "t01", "t02"], ["t02", "t01"]])
    assert set(Q.data.tolist()) == {1.0}
    S = m.diem(Q)
    assert np.array_equal(S[0], S[1])
    # s = W^T q: tổng hai hàng của W.
    assert np.allclose(S[0], m.W[m.chi_so["t01"]].toarray()[0] + m.W[m.chi_so["t02"]].toarray()[0], atol=1e-15)


# ---------------------------------------------------------------------------
# Vai trò của k1 và b
# ---------------------------------------------------------------------------


def test_k1_bang_0_khong_phu_thuoc_tf():
    # d0 có "a" 1 lần, d1 có "a" 5 lần, cùng độ dài; với k1 = 0 mọi phần tử của W bằng idf của hàng.
    tai_lieu = [["a", "b", "c", "d", "e"], ["a", "a", "a", "a", "a"], ["b", "c"], ["d", "e", "b"]]
    m = BM25(0.0, 0.75).hoc(tai_lieu, list("abcde"))
    W = m.W.toarray()
    hang_idf = np.repeat(m.idf[:, None], 4, axis=1) * (m.X.toarray() > 0)
    assert np.allclose(W, hang_idf, atol=1e-15)
    s = m.diem(m.bien_doi_truy_van([["a"]]))[0]
    assert s[0] == s[1]
    # Với k1 > 0, tf lớn hơn cho điểm lớn hơn nhưng bị chặn bởi (k1 + 1) idf (bão hoà).
    m.dat_tham_so(1.2, 0.0)
    s = m.diem(m.bien_doi_truy_van([["a"]]))[0]
    assert s[1] > s[0] and s[1] < 2.2 * m.idf[0]


def test_b_bang_0_khong_phu_thuoc_do_dai():
    # "a" xuất hiện 1 lần ở tài liệu ngắn (2 từ) và tài liệu dài (8 từ).
    tai_lieu = [["a", "b"], ["a", "b", "c", "d", "e", "f", "g", "h"], ["c", "d"], ["e", "f", "g"]]
    m = BM25(1.2, 0.0).hoc(tai_lieu, list("abcdefgh"))
    s = m.diem(m.bien_doi_truy_van([["a"]]))[0]
    assert s[0] == s[1] > 0
    m.dat_tham_so(1.2, 0.75)
    s = m.diem(m.bien_doi_truy_van([["a"]]))[0]
    assert s[0] > s[1]                                         # b > 0: tài liệu dài bị giảm điểm


def test_tinh_lai_khop_dung_moi():
    tai_lieu, tu = _kho(seed=9, n=150, m=40)
    goc = BM25().hoc(tai_lieu, tu)
    for k1 in (0.6, 0.9, 1.2, 1.5, 2.0):
        for b in (0.25, 0.5, 0.75, 1.0):
            moi = BM25(k1, b).hoc(tai_lieu, tu)
            W = goc.tinh_W(k1, b)
            assert abs(W - moi.W).max() == 0
            assert np.array_equal(W.indptr, goc.X.indptr) and np.array_equal(W.indices, goc.X.indices)
    assert goc.k1 == 1.2 and goc.b == 0.75                     # tinh_W không đổi trạng thái


def test_tham_so_khong_hop_le():
    m = BM25().hoc([["a", "b"], ["a", "c"]], ["a", "b", "c"])
    for k1, b in ((-0.1, 0.5), (1.2, -0.1), (1.2, 1.5)):
        with pytest.raises(ValueError):
            m.tinh_W(k1, b)


# ---------------------------------------------------------------------------
# Cấu trúc và cách dựng
# ---------------------------------------------------------------------------


def test_W_csr_chuan_cung_cau_truc_X_khong_phan_tu_0():
    tai_lieu, tu = _kho(seed=10)
    m = BM25().hoc(tai_lieu, tu)
    assert m.W.format == "csr" and m.W.shape == (len(tu), len(tai_lieu))      # từ × tài liệu
    assert m.W.has_canonical_format
    assert (m.W.data > 0).all() and np.isfinite(m.W.data).all()
    assert m.W.nnz == m.X.nnz


def test_tu_tf_idf_va_tu_tien_xu_ly_cho_cung_W():
    kho = ["thin film growth", "thin film stress", "quantum dot laser", "quantum dot growth",
           "laser stress", "unique words only here", "film laser growth growth"]
    p = TienXuLy("tieu_de", ti_le_df_toi_da=1.0).hoc(kho)
    a = BM25.tu_tien_xu_ly(p)
    b = BM25.tu_tf_idf(TfIdf.tu_tien_xu_ly(p))
    c = BM25().hoc(p.tu_kho, p.tu_vung)
    assert a.n == int(p.giu.sum())
    assert abs(a.W - b.W).max() == 0 and abs(a.W - c.W).max() == 0


def test_chua_hoc_bao_loi():
    with pytest.raises(RuntimeError):
        BM25().bien_doi_truy_van([["a"]])
    with pytest.raises(ValueError):
        BM25().hoc([["a"]], ["a", "a"])
