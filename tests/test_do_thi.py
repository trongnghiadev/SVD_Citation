"""Kiểm tra T3: đồ thị 20 láng giềng và gradient liên hợp cho (I − aS)x = b (đề cương mục 4.8)."""
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from src.do_thi import do_thi_lang_gieng, gradient_lien_hop, lam_tron_t3
from src.weighting import chuan_hoa_cot


def _A(m=200, n=120, seed=5):
    A = sp.random(m, n, density=0.06, random_state=seed, format="csr")
    A.data = 1.0 + A.data
    return chuan_hoa_cot(A)


def test_do_thi_doi_xung_duong_cheo_0_va_dung_lang_gieng():
    A = _A()
    S = do_thi_lang_gieng(A, so_lang_gieng=5, khoi=37)      # khối lẻ để thử nối các khối
    assert abs(S - S.T).max() < 1e-15
    assert np.all(S.diagonal() == 0)
    # Dựng lại bằng cách đặc: W_ij = g_ij nếu j thuộc 5 láng giềng của i (hoặc ngược lại).
    G = (A.T @ A).toarray()
    np.fill_diagonal(G, -np.inf)
    W = np.zeros_like(G)
    for i in range(G.shape[0]):
        j = np.argsort(-G[i], kind="stable")[:5]
        W[i, j] = G[i, j]
    W = np.maximum(W, W.T)
    W[~np.isfinite(W)] = 0
    d = W.sum(1)
    d = np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 0)
    assert np.abs(S.toarray() - d[:, None] * W * d[None, :]).max() < 1e-12
    ev = np.linalg.eigvalsh(S.toarray())
    assert ev.min() >= -1 - 1e-12 and ev.max() <= 1 + 1e-12


@pytest.mark.parametrize("a", [0.1, 0.5, 0.9])
def test_cg_bang_spsolve(a):
    A = _A()
    S = do_thi_lang_gieng(A, so_lang_gieng=20)
    n = S.shape[0]
    B = np.random.default_rng(0).random((n, 4))
    B[:, 2] = 0                                       # vế phải 0 (truy vấn rỗng) cho nghiệm 0
    M = (sp.identity(n, format="csc") - a * S).tocsc()
    X, t, pd = gradient_lien_hop(lambda P: P - a * (S @ P), B, tol=1e-12)
    X_ref = spl.spsolve(M, B)
    assert pd < 1e-12 and t > 0
    assert np.abs(X - X_ref).max() / np.abs(X_ref).max() < 1e-10
    assert np.all(X[:, 2] == 0)


def test_cg_mot_vector_va_so_vong_theo_dieu_kien():
    """Số vòng tăng khi a tiến về 1 (số điều kiện (1 + a)/(1 − a) tăng)."""
    S = do_thi_lang_gieng(_A(), so_lang_gieng=10)
    b = np.random.default_rng(3).random(S.shape[0])
    vong = []
    for a in (0.1, 0.5, 0.9):
        x, t, _ = gradient_lien_hop(lambda P: P - a * (S @ P), b, tol=1e-10)
        assert x.shape == b.shape
        assert np.abs(x - a * (S @ x) - b).max() < 1e-8
        vong.append(t)
    assert vong[0] < vong[1] < vong[2]


def test_lam_tron_a0_cho_lai_bm25():
    S = do_thi_lang_gieng(_A(), so_lang_gieng=10)
    b = np.random.default_rng(1).random((3, S.shape[0]))
    x, t, _ = lam_tron_t3(S, b, 0.0)
    assert t == 0 and np.array_equal(x, b)
    with pytest.raises(ValueError):
        lam_tron_t3(S, b, 1.0)
