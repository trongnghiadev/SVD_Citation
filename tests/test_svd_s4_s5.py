"""Kiểm tra S4 (ARPACK qua ``svds``), S5 (trị riêng của ma trận Gram) và bộ đếm số cột nhân với A, Aᵀ
(checklist ngày 9; đề cương 4.4, bảng N1)."""
import numpy as np
import pytest
import scipy.sparse as sp

from src.svd import (block_krylov, dem_phep_nhan, do_chat_luong, golub_kahan_lanczos, lap_khong_gian_con,
                     s0_tham_chieu, s4_arpack, s5_tri_rieng_gram, svd_ngau_nhien)
from tests.test_svd import DEERWESTER, _dung_pho


@pytest.fixture(scope="module")
def pho_giam():
    """300 × 200, σ_i = 0,95^i (như tests/test_svd.py)."""
    s = 0.95 ** np.arange(200)
    return _dung_pho(300, 200, s, seed=1), s


# --------------------------------------------------------------------------- Deerwester

@pytest.mark.parametrize("ham", [
    lambda A: s4_arpack(A, 2),
    lambda A: s5_tri_rieng_gram(A, 2, cach="dac"),
    lambda A: s5_tri_rieng_gram(A, 2, cach="toan_tu"),
])
def test_s4_s5_deerwester(ham):
    """🔢 σ₁ = 3,34; σ₂ = 2,54; khớp LAPACK tới độ chính xác máy."""
    r = ham(sp.csr_matrix(DEERWESTER))
    assert np.round(r.s, 2).tolist() == [3.34, 2.54]
    s_ref = np.linalg.svd(DEERWESTER, compute_uv=False)
    q = do_chat_luong(DEERWESTER, r.U, r.s, r.Vt, s_ref)
    assert q["sai_so_sigma"] < 1e-13 and q["phan_du"] < 1e-12 and q["mat_truc_giao"] < 1e-13
    assert r.phia == "AtA"                         # 12 × 9: n = 9 < m = 12


# --------------------------------------------------------------------------- so với LAPACK

@pytest.mark.parametrize("k", [1, 10, 40])
@pytest.mark.parametrize("ham", ["S4", "S5_dac", "S5_toan_tu"])
def test_s4_s5_so_voi_lapack(pho_giam, ham, k):
    """σ_1/σ_k ≤ 0,95^-39 ≈ 7,4: S5 chỉ mất hệ số (σ₁/σ_k)² ≈ 55 so với ε, vẫn dưới 1e-12."""
    A, s = pho_giam
    r = {"S4": lambda: s4_arpack(A, k), "S5_dac": lambda: s5_tri_rieng_gram(A, k, cach="dac"),
         "S5_toan_tu": lambda: s5_tri_rieng_gram(A, k, cach="toan_tu")}[ham]()
    q = do_chat_luong(A, r.U, r.s, r.Vt, s)
    assert q["sai_so_sigma"] < 1e-12 and q["phan_du"] < 1e-10 and q["mat_truc_giao"] < 1e-10
    assert abs(q["do_vuot_toi_uu"]) < 1e-10


@pytest.mark.parametrize("seed", [5, 6, 7, 8, 9])
def test_s5_mat_chinh_xac_sigma_nho(seed):
    """Bình phương số điều kiện: σ_i = 10^-i (i = 0..12). Sai số tương đối của S5 cỡ ε(σ₁/σ_i)²/2, của SVD
    trực tiếp (S0) cỡ ε·σ₁/σ_i. Ở σ = 1e-6 dự đoán S5 ~1e-4, S0 ~1e-10: test đòi S5 > 1e-6 và S0 < 1e-10, tức
    S5 kém S0 **ít nhất 10⁴ lần**. Ở σ ≤ 1e-9 < √ε·σ₁: S5 lệch trên 10% (mất hết chữ số đúng) và phát cảnh báo."""
    s = 10.0 ** -np.arange(13)
    A = _dung_pho(40, 20, s, seed=seed)
    with pytest.warns(RuntimeWarning, match="√ε"):
        r5 = s5_tri_rieng_gram(A, 13, cach="dac")
    _, s0, _ = s0_tham_chieu(A)
    sai5 = np.abs(r5.s - s) / s
    sai0 = np.abs(s0[:13] - s) / s
    assert sai5[:3].max() < 1e-12                 # σ lớn: không ảnh hưởng
    assert sai0[6] < 1e-10 and sai5[6] > 1e-6     # σ = 1e-6: S5 kém S0 ít nhất 10⁴ lần
    assert sai5[9:].min() > 0.1                   # σ ≤ 1e-9: λ = σ² < ε·σ₁², chìm trong làm tròn
    assert sai0[9:].max() < 1e-3                  # S0 vẫn còn vài chữ số đúng
    # Vector trái dựng lại u_i = A v_i / σ_i: mất trực giao lớn dần khi σ_i nhỏ.
    q = do_chat_luong(A, r5.U[:, :8], r5.s[:8], r5.Vt[:8])
    assert q["mat_truc_giao_U"] > 1e-6 and q["mat_truc_giao_V"] < 1e-13


def test_s5_canh_bao_va_cot_0_khi_k_lon_hon_hang():
    """k > hạng: σ_i = 0 thì cột u_i đặt bằng 0 (không chia cho 0) và có RuntimeWarning; σ lớn không cảnh báo."""
    A = _dung_pho(30, 20, np.array([3.0, 2.0, 1.0]), seed=1)      # hạng 3
    with pytest.warns(RuntimeWarning, match="σ_i ≤ √ε"):
        r = s5_tri_rieng_gram(A, 5, cach="dac")
    assert np.all(np.isfinite(r.U))
    assert np.all(r.U[:, r.s == 0] == 0)
    np.testing.assert_allclose(r.s[:3], [3.0, 2.0, 1.0], rtol=1e-13)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s5_tri_rieng_gram(A, 3, cach="dac")


def test_s5_ma_tran_ngang_dung_AAt():
    """m < n: Gram là AAᵀ (m × m), vector phải dựng lại bằng Aᵀu/σ."""
    A = _dung_pho(120, 300, 0.9 ** np.arange(120), seed=6)
    s_ref = np.linalg.svd(A, compute_uv=False)
    for cach in ("dac", "toan_tu"):
        r = s5_tri_rieng_gram(A, 15, cach=cach)
        assert r.phia == "AAt" and r.U.shape == (120, 15) and r.Vt.shape == (15, 300)
        q = do_chat_luong(A, r.U, r.s, r.Vt, s_ref)
        assert q["sai_so_sigma"] < 1e-12 and q["phan_du"] < 1e-10
    r = s4_arpack(A, 15)
    assert r.phia == "AAt"
    assert r.so_cot_At - r.so_cot_A == 15          # ma trận ngang: phần thêm k cột nằm ở phía Aᵀ


def test_s5_dac_qua_toan_tu_bang_tich_ma_tran(pho_giam):
    """Gram dựng qua toán tử (N cột mỗi phía, đếm được) cho cùng σ như tích ma trận."""
    A, s = pho_giam
    op, d = dem_phep_nhan(A)
    r1 = s5_tri_rieng_gram(A, 10, cach="dac")
    r2 = s5_tri_rieng_gram(op, 10, cach="dac")
    assert r1.dung_gram == "tich_ma_tran" and r2.dung_gram == "qua_toan_tu"
    np.testing.assert_allclose(r2.s, r1.s, rtol=1e-13)
    assert (r2.so_cot_A, r2.so_cot_At) == (200 + 10, 200)
    assert (d.cot_A, d.cot_At) == (210, 200)       # bộ đếm ngoài thấy cùng số


def test_s4_s5_xac_dinh_theo_seed(pho_giam):
    A, _ = pho_giam
    for ham in (lambda sd: s4_arpack(A, 10, seed=sd), lambda sd: s5_tri_rieng_gram(A, 10, "toan_tu", seed=sd)):
        a, b = ham(3), ham(3)
        np.testing.assert_array_equal(a.s, b.s)
        assert a.so_cot_A == b.so_cot_A


def test_s4_s5_tham_so_sai(pho_giam):
    A, _ = pho_giam
    with pytest.raises(ValueError):
        s4_arpack(A, 200)                          # ARPACK cần k < min(m, n)
    with pytest.raises(ValueError):
        s4_arpack(A, 0)
    with pytest.raises(ValueError):
        s5_tri_rieng_gram(A, 5, cach="cholesky")
    with pytest.raises(ValueError):
        s5_tri_rieng_gram(A, 200, cach="toan_tu")
    assert s5_tri_rieng_gram(A, 200, cach="dac").s.size == 200   # eigh lấy được toàn bộ phổ


# --------------------------------------------------------------------------- đếm phép nhân theo công thức

def test_dem_s1_cong_thuc(pho_giam):
    """S1 sau t vòng: l(t+1) cột với A (AΩ + t lần AZ) và l(t+1) với Aᵀ (t lần AᵀQ + Rayleigh–Ritz)."""
    A, _ = pho_giam
    op, d = dem_phep_nhan(sp.csr_matrix(A))
    r = lap_khong_gian_con(op, 10, p=20, tol=1e-6, so_vong_toi_da=50)
    l, t = r.l, r.so_vong
    assert (d.cot_A, d.cot_At) == (l * (t + 1), l * (t + 1))
    assert (d.lan_A, d.lan_At) == (t + 1, t + 1)
    assert r.so_cot_nhan == d.cot_A + d.cot_At
    r0 = lap_khong_gian_con(sp.csr_matrix(A), 10, p=20, tol=1e-6, so_vong_toi_da=50)
    np.testing.assert_array_equal(r.s, r0.s)       # bọc đếm không đổi số học


def test_dem_s2_cong_thuc(pho_giam):
    """S2 dừng theo phần dư sau j bước: đúng j cột mỗi phía (một matvec và một rmatvec mỗi bước)."""
    A, _ = pho_giam
    op, d = dem_phep_nhan(A)
    r = golub_kahan_lanczos(op, 10, tol=1e-10)
    assert r.ly_do_dung == "phan_du"
    assert (d.cot_A, d.cot_At) == (r.so_buoc, r.so_buoc) and d.cot_A + d.cot_At == r.so_lan_nhan
    np.testing.assert_array_equal(r.s, golub_kahan_lanczos(A, 10, tol=1e-10).s)


def test_dem_s2_ma_tran_ngang():
    """A ngang: S2 chạy trên Aᵀ nên vai trò đổi nhưng vẫn j cột mỗi phía."""
    A = _dung_pho(80, 150, 0.9 ** np.arange(80), seed=7)
    op, d = dem_phep_nhan(A)
    r = golub_kahan_lanczos(op, 5, tol=1e-10)
    assert d.cot_A == d.cot_At == r.so_buoc


@pytest.mark.parametrize("q", [0, 2])
def test_dem_s3_cong_thuc(pho_giam, q):
    """S3: l(q+1) cột mỗi phía (AΩ, q lần AZ; q lần AᵀQ, Rayleigh–Ritz)."""
    A, _ = pho_giam
    op, d = dem_phep_nhan(A)
    r = svd_ngau_nhien(op, 10, p=20, q=q)
    assert (d.cot_A, d.cot_At) == (30 * (q + 1), 30 * (q + 1)) and r.so_cot_nhan == d.cot_A + d.cot_At
    np.testing.assert_array_equal(r.s, svd_ngau_nhien(A, 10, p=20, q=q).s)


def test_dem_s6_cong_thuc(pho_giam):
    """S6 (không có khối suy biến): b(q+1) cột với A, bq + b(q+1) với Aᵀ; tổng b(3q+2)."""
    A, _ = pho_giam
    op, d = dem_phep_nhan(A)
    b, q = 8, 5
    r = block_krylov(op, 10, b=b, q=q)
    assert r.ly_do_dung == "du_so_vong"
    assert (d.cot_A, d.cot_At) == (b * (q + 1), b * q + b * (q + 1)) and r.so_cot_nhan == b * (3 * q + 2)
    np.testing.assert_array_equal(r.s, block_krylov(A, 10, b=b, q=q).s)


def test_dem_s4_s5_cong_thuc(pho_giam):
    """S4 và S5 dạng toán tử: J lần áp Gram (J cột mỗi phía) + k cột với A để dựng phía kia. S5 đặc trên
    ma trận: chỉ k cột với A (Gram dựng bằng tích ma trận)."""
    A, _ = pho_giam
    k = 10
    for r in (s4_arpack(A, k), s5_tri_rieng_gram(A, k, cach="toan_tu")):
        assert r.so_cot_A == r.so_buoc + k and r.so_cot_At == r.so_buoc and r.so_buoc >= k
    op, d = dem_phep_nhan(A)
    r = s4_arpack(op, k)
    assert (d.cot_A, d.cot_At) == (r.so_cot_A, r.so_cot_At)        # bộ đếm ngoài khớp bộ đếm trong
    r = s5_tri_rieng_gram(sp.csr_matrix(A), k, cach="dac")
    assert (r.so_cot_A, r.so_cot_At, r.so_buoc) == (k, 0, None)


def test_dem_vector_va_khoi():
    """matvec cộng 1 cột, matmat cộng số cột của khối; toán tử không có matmat vẫn đếm đúng."""
    A = np.arange(12.0).reshape(4, 3)
    op, d = dem_phep_nhan(A)
    op.matvec(np.ones(3))
    op.matmat(np.ones((3, 5)))
    op.rmatvec(np.ones(4))
    op.rmatmat(np.ones((4, 2)))
    assert d.thanh_dict() == {"cot_A": 6, "cot_At": 3, "lan_A": 2, "lan_At": 2}
    from src.svd import ToanTu
    op2, d2 = dem_phep_nhan(ToanTu((4, 3), lambda x: A @ x, lambda y: A.T @ y))
    np.testing.assert_allclose(op2.matmat(np.eye(3)), A)
    assert d2.cot_A == 3
    d2.dat_lai()
    assert d2.cot_A == 0
