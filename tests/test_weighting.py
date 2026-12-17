"""Kiểm tra src/weighting.py, phần tf×idf (đề cương mục 4.1).

Ví dụ tính tay: kho mini gồm 3 tiêu đề ngắn thuộc kho tập chính (không phải truy vấn), xem
``results/tf_idf/tinh_tay.json`` và ``report/05_kham_pha_tf_idf.md``. Ở đây chỉ dùng danh sách từ gốc
sau bước 1–5 của ba tiêu đề; đáp án ghi sẵn bằng số (làm tròn 6 chữ số) để so với mã.
"""
import math

import numpy as np
import pytest
import scipy.sparse as sp

from src.preprocess import TienXuLy
from src.weighting import TfIdf, chuan_hoa_cot, dem_tf, do_dai_cot, tinh_df, tinh_idf, tf_log

# Ba tiêu đề sau bước 1–5 (chế độ chỉ tiêu đề):
#   d1 "Propagation of Waves in Helical Wave Guides"
#   d2 "Sound propagation in a temporally varying waveguide"
#   d3 "Sound propagation through a bubbly wake"
MINI = [["propag", "wave", "helic", "wave", "guid"],
        ["sound", "propag", "tempor", "vari", "waveguid"],
        ["sound", "propag", "bubbl", "wake"]]
TU_VUNG_MINI = sorted({w for x in MINI for w in x})
# Đáp án tính tay (n = 3): từ -> (tf của d1, d2, d3; df; idf; trọng số đã chuẩn hoá của d1, d2, d3).
DAP_AN = {
    "bubbl":    ((0, 0, 1), 1, 1.098612, (0, 0, 0.684192)),
    "guid":     ((1, 0, 0), 1, 1.098612, (0.453295, 0, 0)),
    "helic":    ((1, 0, 0), 1, 1.098612, (0.453295, 0, 0)),
    "propag":   ((1, 1, 1), 3, 0.0,      (0, 0, 0)),
    "sound":    ((0, 1, 1), 2, 0.405465, (0, 0.208404, 0.252515)),
    "tempor":   ((0, 1, 0), 1, 1.098612, (0, 0.564673, 0)),
    "vari":     ((0, 1, 0), 1, 1.098612, (0, 0.564673, 0)),
    "wake":     ((0, 0, 1), 1, 1.098612, (0, 0, 0.684192)),
    "wave":     ((2, 0, 0), 1, 1.098612, (0.767495, 0, 0)),
    "waveguid": ((0, 1, 0), 1, 1.098612, (0, 0.564673, 0)),
}
DO_DAI_TRUOC_CHUAN_HOA = (2.423616, 1.945572, 1.605709)


@pytest.fixture
def mini():
    return TfIdf().hoc(MINI, TU_VUNG_MINI)


# ---------------------------------------------------------------------------
# Khớp phép tính tay
# ---------------------------------------------------------------------------


def test_khop_tinh_tay(mini):
    assert mini.n == 3 and mini.tu_vung == sorted(DAP_AN)
    A, X = mini.A.toarray(), mini.X.toarray()
    for i, w in enumerate(mini.tu_vung):
        tf, df, idf, ts = DAP_AN[w]
        assert X[i].tolist() == list(tf), w
        assert mini.df[i] == df, w
        assert mini.idf[i] == pytest.approx(idf, abs=1e-6), w
        assert A[i] == pytest.approx(ts, abs=1e-6), w


def test_tinh_tay_bang_cong_thuc_dong():
    # Giá trị đúng viết bằng công thức: idf = ln(3/df), wave: (1 + ln 2) ln 3, chuẩn hoá theo cột.
    l3, l15 = math.log(3), math.log(1.5)
    d1 = math.sqrt(((1 + math.log(2)) * l3) ** 2 + 2 * l3 ** 2)
    d2 = math.sqrt(l15 ** 2 + 3 * l3 ** 2)
    d3 = math.sqrt(l15 ** 2 + 2 * l3 ** 2)
    assert (d1, d2, d3) == pytest.approx(DO_DAI_TRUOC_CHUAN_HOA, abs=1e-6)
    A = TfIdf().hoc(MINI, TU_VUNG_MINI).A.toarray()
    i = TU_VUNG_MINI.index
    assert A[i("wave"), 0] == pytest.approx((1 + math.log(2)) * l3 / d1, abs=1e-14)
    assert A[i("sound"), 1] == pytest.approx(l15 / d2, abs=1e-14)
    assert A[i("sound"), 2] == pytest.approx(l15 / d3, abs=1e-14)
    assert A[i("wake"), 2] == pytest.approx(l3 / d3, abs=1e-14)


def test_tu_co_trong_moi_tai_lieu_idf_0_va_bi_xoa_khoi_cau_truc(mini):
    # "propag" có df = n nên idf = 0: hàng của nó không còn phần tử nào được lưu.
    i = mini.chi_so["propag"]
    assert mini.idf[i] == 0
    assert mini.A.indptr[i + 1] - mini.A.indptr[i] == 0
    assert mini.X.nnz == 13 and mini.A.nnz == 10


# ---------------------------------------------------------------------------
# Bất biến của ma trận
# ---------------------------------------------------------------------------


def _kho_ngau_nhien(seed=0, n=200, m=60):
    rng = np.random.default_rng(seed)
    tu = [f"t{i:02d}" for i in range(m)]
    tai_lieu = [list(rng.choice(tu, size=rng.integers(2, 15), p=np.r_[np.full(m, 1 / m)])) for _ in range(n)]
    return tai_lieu, tu


def test_moi_cot_do_dai_1_nen_frobenius_binh_phuong_bang_n():
    tai_lieu, tu = _kho_ngau_nhien()
    m = TfIdf().hoc(tai_lieu, tu)
    assert np.allclose(do_dai_cot(m.A), 1.0, atol=1e-12)
    assert sp.linalg.norm(m.A, "fro") ** 2 == pytest.approx(m.n, abs=1e-9)
    assert np.allclose(np.linalg.norm(m.A.toarray(), axis=0), 1.0, atol=1e-12)


def test_dang_ma_tran_khop_vong_lap_tung_phan_tu():
    tai_lieu, tu = _kho_ngau_nhien(seed=1)
    m = TfIdf().hoc(tai_lieu, tu)
    n = len(tai_lieu)
    df = {w: sum(w in set(x) for x in tai_lieu) for w in tu}
    A = np.zeros((len(tu), n))
    for j, x in enumerate(tai_lieu):
        for w in set(x):
            if df[w]:
                A[tu.index(w), j] = (1 + math.log(x.count(w))) * math.log(n / df[w])
        A[:, j] /= np.linalg.norm(A[:, j]) or 1
    assert np.abs(m.A.toarray() - A).max() < 1e-14


def test_csr_dang_chuan_khong_phan_tu_0_tuong_minh():
    tai_lieu, tu = _kho_ngau_nhien(seed=2)
    m = TfIdf().hoc(tai_lieu, tu)
    for M in (m.X, m.A):
        assert sp.issparse(M) and M.format == "csr"
        assert M.has_canonical_format and M.has_sorted_indices
        assert (M.data != 0).all()
    assert m.A.shape == (len(tu), len(tai_lieu))     # quy ước đề cương: từ × tài liệu
    # Cả trường hợp có từ mang idf = 0 (ví dụ mini).
    mini = TfIdf().hoc(MINI, TU_VUNG_MINI)
    assert (mini.A.data != 0).all() and mini.A.has_canonical_format


def test_coo_cong_don_tu_lap():
    X = dem_tf([["a", "b", "a", "a"], ["b", "x"]], {"a": 0, "b": 1}, 2)
    assert X.toarray().tolist() == [[3, 0], [1, 1]]       # "x" ngoài từ vựng bị bỏ qua
    assert tinh_df(X).tolist() == [1, 2]


def test_tf_log_khong_dung_phan_tu_0():
    X = sp.csr_matrix(np.array([[0, 1, 4], [2, 0, 0]], dtype=float))
    L = tf_log(X)
    assert L.nnz == 3
    assert np.allclose(L.toarray(), [[0, 1, 1 + math.log(4)], [1 + math.log(2), 0, 0]])
    assert X.data.tolist() == [1, 4, 2]                    # không sửa ma trận gốc


# ---------------------------------------------------------------------------
# Vector 0 và truy vấn
# ---------------------------------------------------------------------------


def test_vector_0_khong_nan():
    A = sp.csr_matrix(np.array([[1.0, 0, 0], [2.0, 0, 3.0]]))
    B = chuan_hoa_cot(A)
    assert np.isfinite(B.data).all()
    assert do_dai_cot(B).tolist() == pytest.approx([1, 0, 1])
    assert tinh_idf(np.array([0, 1, 4]), 4).tolist() == pytest.approx([0, math.log(4), 0])


def test_truy_van_rong_va_tu_ngoai_tu_vung_cho_vector_0(mini):
    Q = mini.bien_doi_truy_van([[], ["khongco", "lala"], ["propag"], ["sound", "wave"]])
    assert Q.shape == (10, 4)
    d = do_dai_cot(Q)
    assert d[:3].tolist() == [0, 0, 0]                     # "propag" có idf = 0 nên cũng cho vector 0
    assert d[3] == pytest.approx(1)
    assert np.isfinite(Q.data).all() and (Q.data != 0).all()


def test_df_idf_chi_tinh_tren_kho(mini):
    df, idf, A = mini.df.copy(), mini.idf.copy(), mini.A.copy()
    Q = mini.bien_doi_truy_van([["sound", "sound", "tumor", "wave", "propag"], ["helic", "tumor"]])
    assert np.array_equal(df, mini.df) and np.array_equal(idf, mini.idf) and mini.n == 3
    assert (mini.A != A).nnz == 0
    assert "tumor" not in mini.chi_so
    # Truy vấn dùng idf của kho: sound (tf 2, idf ln 1,5), wave (tf 1, idf ln 3).
    q = Q[:, 0].toarray().ravel()
    w = np.array([(1 + math.log(2)) * math.log(1.5), math.log(3)])
    w /= np.linalg.norm(w)
    assert q[mini.chi_so["sound"]] == pytest.approx(w[0]) and q[mini.chi_so["wave"]] == pytest.approx(w[1])


def test_truy_van_giong_tai_lieu_cung_noi_dung(mini):
    # Truy vấn có đúng nội dung của d3 cho đúng cột d3 (cùng công thức, cùng idf).
    q = mini.bien_doi_truy_van([MINI[2]]).toarray().ravel()
    assert np.allclose(q, mini.A[:, 2].toarray().ravel(), atol=1e-15)


def test_tu_tien_xu_ly_dung_kho_sau_buoc_7_va_df_0():
    kho = ["thin film growth", "thin film stress", "quantum dot laser", "quantum dot growth",
           "laser stress", "unique words only here"]
    p = TienXuLy("tieu_de", ti_le_df_toi_da=1.0).hoc(kho)
    m = TfIdf.tu_tien_xu_ly(p)
    assert m.n == int(p.giu.sum()) == m.A.shape[1]
    assert m.tu_vung == p.tu_vung
    assert np.allclose(do_dai_cot(m.A), 1)
    # Từ có df = 0 sau bước 7 (nếu có) có idf = 0, không vô hạn.
    assert np.isfinite(m.idf).all()


def test_tu_df_0_sau_buoc_7_idf_0():
    # "lone" thuộc từ vựng nhưng tài liệu chứa nó không có trong kho đưa vào TfIdf.
    m = TfIdf().hoc([["a", "b"], ["a", "c"]], ["a", "b", "c", "lone"])
    i = m.chi_so["lone"]
    assert m.df[i] == 0 and m.idf[i] == 0
    assert m.bien_doi_truy_van([["lone"]]).nnz == 0


def test_tu_vung_trung_bao_loi():
    with pytest.raises(ValueError):
        TfIdf().hoc([["a"]], ["a", "a"])


def test_chua_hoc_bao_loi():
    with pytest.raises(RuntimeError):
        TfIdf().bien_doi_truy_van([["a"]])
