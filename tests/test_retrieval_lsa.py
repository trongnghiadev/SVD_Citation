"""Kiểm tra L1 (LSA): folding-in, cosine trong không gian k chiều, top k bằng argpartition (checklist ngày 12)."""
import numpy as np
import pytest
import scipy.sparse as sp

from src import evaluation as ev
from src.retrieval import LSA, diem_lsa, top_k, truy_van_rong_lsa
from src.weighting import TfIdf

# Ma trận đếm 12 × 9 của Deerwester và cộng sự [1] (đề cương mục 2.4), như tests/test_svd.py.
# Hàng: human, interface, computer, user, system, response, time, EPS, survey, trees, graph, minors.
DEERWESTER = np.array([
    [1, 0, 0, 1, 0, 0, 0, 0, 0],
    [1, 0, 1, 0, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 1, 0, 0, 0, 0],
    [0, 1, 1, 2, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 1, 0, 0, 0, 0],
    [0, 1, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 1, 1],
], dtype=float)


def _ma_tran_ngau_nhien(m=300, n=200, mat_do=0.05, seed=3):
    A = sp.random(m, n, density=mat_do, random_state=seed, format="csr")
    A.data = 1.0 + A.data
    return A


# --------------------------------------------------------------------------- folding-in

@pytest.mark.parametrize("thuat_toan", ["S0", "S2", "S4"])
def test_folding_in_tai_lieu_kho_cho_lai_hang_V(thuat_toan):
    """Với cột a_j của kho, Σ_k⁻¹U_kᵀa_j = v_j (vì U_kᵀA = Σ_kV_kᵀ), sai số cỡ độ chính xác máy."""
    A = _ma_tran_ngau_nhien()
    lsa = LSA.hoc(A, 20, thuat_toan=thuat_toan, seed=0, tol=1e-12)
    q_mu = lsa.gap_truy_van(A)                       # mọi cột của A làm truy vấn
    assert q_mu.shape == (A.shape[1], 20)
    assert np.abs(q_mu - lsa.V).max() < 1e-10
    # Cosine của tài liệu với chính nó trong không gian k chiều bằng 1.
    S = lsa.diem(A)
    assert np.allclose(np.diag(S), 1.0, atol=1e-12)


def test_folding_in_la_nghiem_binh_phuong_toi_thieu():
    """q̂ = Σ_k⁻¹U_kᵀq trùng nghiệm lstsq của min ‖U_kΣ_k x − q‖ với q ngoài kho."""
    A = _ma_tran_ngau_nhien()
    lsa = LSA.hoc(A, 15, thuat_toan="S0")
    q = np.random.default_rng(7).random((A.shape[0], 3))
    x, *_ = np.linalg.lstsq(lsa.U * lsa.s, q, rcond=None)
    assert np.allclose(lsa.gap_truy_van(q), x.T, atol=1e-12)


def test_diem_bang_cong_thuc_cos_sigma_q_sigma_v():
    """diem = cos(Σ_k q̂, Σ_k v_j), tính trực tiếp từ q̂ (có nhân Σ ở cả hai vế)."""
    A = _ma_tran_ngau_nhien()
    lsa = LSA.hoc(A, 25, thuat_toan="S2", seed=1, tol=1e-12)
    q = sp.random(A.shape[0], 4, density=0.03, random_state=9, format="csc")
    a = lsa.gap_truy_van(q) * lsa.s
    d = lsa.V * lsa.s
    C = (a @ d.T) / np.outer(np.linalg.norm(a, axis=1), np.linalg.norm(d, axis=1))
    assert np.abs(C - lsa.diem(q)).max() < 1e-13


# --------------------------------------------------------------------------- Deerwester c3, c5

def test_deerwester_c3_c5():
    """Bảng mục 2.4 của đề cương: k = 2, truy vấn "human computer interaction" (human, computer).

    c3 và c5 không chứa từ nào của truy vấn (cosine tần số thô 0) nhưng có cosine LSA 1,00 và 0,91.
    """
    q = np.zeros((12, 1))
    q[[0, 2], 0] = 1
    for tt in ("S0", "S2"):
        lsa = LSA.hoc(sp.csr_matrix(DEERWESTER), 2, thuat_toan=tt, tol=1e-12)
        assert np.round(lsa.s, 2).tolist() == [3.34, 2.54]
        s = lsa.diem(q).ravel()
        assert np.round(s, 2).tolist() == [1.00, 0.94, 1.00, 0.99, 0.91, -0.12, -0.11, -0.10, 0.05]
        tho = (q.T @ DEERWESTER).ravel()
        assert tho[2] == 0 and tho[4] == 0               # c3, c5: không có từ chung với truy vấn
        assert s[2] > 0.99 and s[4] > 0.9
        # Folding-in của truy vấn: q̂ = Σ⁻¹Uᵀq (đã kiểm ở trên là nghiệm bình phương tối thiểu).
        assert np.allclose(lsa.gap_truy_van(q).ravel() * lsa.s, lsa.U.T @ q.ravel())


# --------------------------------------------------------------------------- truy vấn rỗng, cắt k

def test_truy_van_rong():
    A = _ma_tran_ngau_nhien()
    lsa = LSA.hoc(A, 10, thuat_toan="S0")
    q = np.zeros((A.shape[0], 2))
    q[5, 1] = 1.0
    rong = lsa.truy_van_rong(q)
    assert rong.tolist() == [True, False]
    S = lsa.diem(q)
    assert np.all(S[0] == 0) and np.isfinite(S).all()


def test_diem_lsa_va_truy_van_rong_qua_tf_idf():
    kho = [["graph", "tree"], ["graph", "minor"], ["human", "computer"], ["computer", "user", "system"],
           ["user", "system", "time"], ["tree", "minor", "graph"]]
    m = TfIdf().hoc(kho, sorted({w for d in kho for w in d}))
    lsa = LSA.hoc(m.A, 3, thuat_toan="S0")
    S = diem_lsa(m, lsa, [["computer", "user"], ["khong_co"]])
    assert S.shape == (2, 6)
    assert truy_van_rong_lsa(m, lsa, [["computer", "user"], ["khong_co"]]).tolist() == [False, True]
    assert np.all(S[1] == 0)


def test_cat_k_bang_svd_hang_k():
    """k bộ ba đầu của SVD k = 30 cho cùng điểm với SVD tính thẳng ở k = 10."""
    A = _ma_tran_ngau_nhien()
    lon = LSA.hoc(A, 30, thuat_toan="S2", seed=0, tol=1e-12)
    nho = LSA.hoc(A, 10, thuat_toan="S2", seed=0, tol=1e-12)
    q = sp.random(A.shape[0], 5, density=0.03, random_state=2, format="csc")
    assert lon.cat(10).k == 10
    assert np.allclose(lon.cat(10).s, nho.s, rtol=1e-12)
    assert np.abs(lon.cat(10).diem(q) - nho.diem(q)).max() < 1e-9
    with pytest.raises(ValueError):
        lon.cat(31)


def test_s2_trung_s0():
    A = _ma_tran_ngau_nhien()
    q = sp.random(A.shape[0], 5, density=0.03, random_state=4, format="csc")
    a = LSA.hoc(A, 20, thuat_toan="S2", tol=1e-12).diem(q)
    b = LSA.hoc(A, 20, thuat_toan="S0").diem(q)
    assert np.abs(a - b).max() < 1e-9           # dấu của vector kỳ dị không ảnh hưởng cosine


def test_tai_lap_theo_seed():
    """Cùng seed: kết quả giống hệt từng bit. Khác seed: cùng không gian con nên điểm gần như bằng nhau."""
    A = _ma_tran_ngau_nhien()
    q = sp.random(A.shape[0], 5, density=0.03, random_state=5, format="csc")
    a = LSA.hoc(A, 15, thuat_toan="S2", seed=0)
    b = LSA.hoc(A, 15, thuat_toan="S2", seed=0)
    c = LSA.hoc(A, 15, thuat_toan="S2", seed=1)
    assert np.array_equal(a.U, b.U) and np.array_equal(a.s, b.s) and np.array_equal(a.V, b.V)
    assert np.array_equal(a.diem(q), b.diem(q))
    assert np.abs(a.diem(q) - c.diem(q)).max() < 1e-6
    assert a.thong_tin["hoi_tu"] and a.thong_tin["seed"] == 0


def test_loi_dau_vao():
    A = _ma_tran_ngau_nhien()
    with pytest.raises(ValueError):
        LSA.hoc(A, 5, thuat_toan="S9")
    with pytest.raises(ValueError):
        LSA(np.ones((3, 2)), np.array([1.0, 2.0]), np.ones((4, 2)))    # s tăng dần
    lsa = LSA.hoc(A, 5, thuat_toan="S0")
    with pytest.raises(ValueError):
        lsa.diem(np.ones((A.shape[0] + 1, 1)))


# --------------------------------------------------------------------------- top k bằng argpartition

def _sap_xep_day_du(S, k, kh):
    """Sắp xếp đầy đủ từng hàng theo (điểm giảm, khoá phá hoà tăng): tham chiếu O(n log n)."""
    return np.array([np.lexsort((kh, -s))[:k] for s in S])


@pytest.mark.parametrize("roi_rac", [False, True])
def test_argpartition_cung_top10_voi_sap_xep_day_du(roi_rac):
    """Checklist ngày 12: argpartition cho cùng top 10 với sắp xếp đầy đủ (cả khi có nhiều điểm hoà)."""
    rng = np.random.default_rng(11)
    S = rng.integers(0, 4, (200, 500)).astype(float) if roi_rac else rng.standard_normal((200, 500))
    kh = ev.khoa_hoa_ngau_nhien(500)
    for k in (10, 100):
        assert np.array_equal(top_k(S, k, kh), _sap_xep_day_du(S, k, kh))
        assert np.array_equal(top_k(S, k, kh), ev.xep_hang(S, k, kh))


def test_argpartition_tren_diem_lsa():
    A = _ma_tran_ngau_nhien(m=400, n=600, mat_do=0.03)
    lsa = LSA.hoc(A, 30, thuat_toan="S2")
    q = sp.random(400, 50, density=0.02, random_state=6, format="csc")
    S = lsa.diem(q)
    kh = ev.khoa_hoa_ngau_nhien(600)
    assert np.array_equal(top_k(S, 10, kh), _sap_xep_day_du(S, 10, kh))


def test_top_k_bien():
    S = np.array([[0.0, 0.0, 0.0], [3.0, 1.0, 2.0]])
    kh = np.array([2, 0, 1])
    r = top_k(S, 5, kh)                 # k > n: phần thiếu ghi -1
    assert r.tolist() == [[1, 2, 0, -1, -1], [0, 2, 1, -1, -1]]
    assert top_k(S, 1, kh).tolist() == [[1], [0]]     # hàng toàn 0: phá hoà theo khoá
    with pytest.raises(ValueError):
        top_k(np.array([[np.nan, 1.0]]), 1)
