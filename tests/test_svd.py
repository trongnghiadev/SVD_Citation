"""Kiểm tra src/svd.py: S0, S1 (lặp không gian con), S2 (Golub–Kahan–Lanczos), S3 (SVD ngẫu nhiên, Gauss và
CountSketch), S6 (Block Krylov) và các chỉ số chất lượng (đề cương 4.3–4.4, 4.12, 5.2, 5.5)."""
import numpy as np
import pytest
import scipy.linalg as sl
import scipy.sparse as sp

from scipy.sparse.linalg import aslinearoperator

from src.svd import (ToanTu, block_krylov, do_chat_luong, frobenius_binh_phuong, golub_kahan_lanczos,
                     hai_duong_cheo, lap_khong_gian_con, ma_tran_countsketch, phan_tich_sigma_ma, s0_tham_chieu,
                     svd_ngau_nhien, toan_tu, uoc_luong_phan_du)

# Ma trận đếm từ × tài liệu 12 × 9 của Deerwester và cộng sự [1] (đề cương mục 2.4).
# Hàng: human, interface, computer, user, system, response, time, EPS, survey, trees, graph, minors.
# Cột: c1..c5, m1..m4. "system" xuất hiện 2 lần trong c4.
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
], dtype=np.float64)


@pytest.fixture(scope="module")
def ngau_nhien():
    """Ma trận Gauss 200 × 100, seed cố định, và SVD của numpy làm đáp án."""
    A = np.random.default_rng(42).standard_normal((200, 100))
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return A, U, s, Vt


# --------------------------------------------------------------------------- Deerwester

@pytest.mark.parametrize("p", [4, 20])
def test_deerwester_sigma(p):
    """🔢 σ₁ = 3,34; σ₂ = 2,54 (k = 2). Với p = 20 thì l bị cắt về 9 = n, không gian con là toàn bộ."""
    r = lap_khong_gian_con(DEERWESTER, 2, p=p, tol=1e-12)
    assert r.hoi_tu
    assert np.round(r.s, 2).tolist() == [3.34, 2.54]
    assert r.l == min(2 + p, 9)
    s_ref = np.linalg.svd(DEERWESTER, compute_uv=False)
    q = do_chat_luong(DEERWESTER, r.U, r.s, r.Vt, s_ref)
    # σ hội tụ nhanh gấp đôi vector (sai số σ cỡ bình phương sai số vector), nên dừng theo σ ở 1e-12
    # vẫn để lại phần dư cỡ 1e-8 khi p = 4. Độ vượt tối ưu cũng bậc hai theo sai số vector.
    assert q["sai_so_sigma"] < 1e-12 and q["phan_du"] < 1e-6 and q["mat_truc_giao"] < 1e-13
    assert abs(q["do_vuot_toi_uu"]) < 1e-10


def test_deerwester_c3_c5_gan_truy_van():
    """Như bảng mục 2.4: với k = 2, c3 và c5 (không chứa từ của truy vấn) vẫn có cosine cao với truy vấn."""
    r = lap_khong_gian_con(sp.csr_matrix(DEERWESTER), 2, p=4, tol=1e-12)
    q = np.zeros(12)
    q[[0, 2]] = 1                                   # "human computer interaction": human, computer
    a = r.U.T @ q                                   # toạ độ truy vấn trong không gian k chiều
    D = r.s[:, None] * r.Vt                         # toạ độ tài liệu: Σ_k V_k^T
    cos = a @ D / np.linalg.norm(a) / np.linalg.norm(D, axis=0)
    assert np.round(cos, 2)[[2, 4]].tolist() == [1.00, 0.91]
    assert cos[:5].min() > 0.9 and cos[5:].max() < 0.1


def test_s0_deerwester():
    U, s, Vt = s0_tham_chieu(sp.csr_matrix(DEERWESTER))
    assert np.round(s[:2], 2).tolist() == [3.34, 2.54]
    assert np.allclose((U * s) @ Vt, DEERWESTER, atol=1e-13)


# --------------------------------------------------------------------------- so với numpy trên 200 × 100

@pytest.mark.parametrize("k", [5, 10])
def test_so_voi_numpy(ngau_nhien, k):
    """Sau 100 vòng: σ lệch tương đối < 1e-12, không gian con khớp (góc chính lớn nhất < 1e-8)."""
    A, U0, s0, V0t = ngau_nhien
    r = lap_khong_gian_con(A, k, so_vong_toi_da=100, tol=0.0)
    assert r.so_vong == 100 and not r.hoi_tu
    assert np.max(np.abs(r.s - s0[:k]) / s0[:k]) < 1e-12
    assert sl.subspace_angles(r.U, U0[:, :k]).max() < 1e-8
    assert sl.subspace_angles(r.Vt.T, V0t[:k].T).max() < 1e-8
    # Các σ đầu của ma trận này tách nhau đủ, nên từng vector cũng khớp (sai khác dấu).
    assert np.abs(np.sum(r.U * U0[:, :k], axis=0)).min() > 1 - 1e-10
    q = do_chat_luong(A, r.U, r.s, r.Vt, s0)
    assert q["phan_du"] < 1e-12 and q["mat_truc_giao"] < 1e-13 and abs(q["do_vuot_toi_uu"]) < 1e-12


def test_sai_so_giam_theo_so_vong(ngau_nhien):
    """Sai số σ giảm khi tăng số vòng; ít vòng thì còn sai số thấy được."""
    A, _, s0, _ = ngau_nhien
    sai = [do_chat_luong(A, *_bo3(lap_khong_gian_con(A, 10, so_vong_toi_da=t, tol=0.0)), s0)["sai_so_sigma"]
           for t in (1, 3, 10, 30)]
    assert sai[0] > 1e-3
    assert all(b <= a * 1.01 + 1e-15 for a, b in zip(sai, sai[1:]))
    assert sai[-1] < 1e-10


def test_dung_theo_tol(ngau_nhien):
    """Dừng sớm khi thay đổi tương đối < tol; lịch sử khớp số vòng; vòng đầu không có thay đổi."""
    A, _, s0, _ = ngau_nhien
    r = lap_khong_gian_con(A, 5, tol=1e-8, so_vong_toi_da=500)
    assert r.hoi_tu and r.so_vong < 500
    assert r.lich_su_sigma.shape == (r.so_vong, 5) and r.lich_su_thay_doi.shape == (r.so_vong,)
    assert np.isnan(r.lich_su_thay_doi[0]) and r.lich_su_thay_doi[-1] < 1e-8
    assert np.all(r.lich_su_thay_doi[1:-1] >= 1e-8)
    assert r.so_lan_nhan == 2 * r.so_vong + 2
    assert np.max(np.abs(r.s - s0[:5]) / s0[:5]) < 1e-6


# --------------------------------------------------------------------------- thưa và đặc, seed

def test_thua_va_dac_cung_ket_qua():
    rng = np.random.default_rng(7)
    A = sp.random(300, 150, density=0.05, random_state=rng, format="csr")
    r1 = lap_khong_gian_con(A, 8, so_vong_toi_da=30, tol=0.0, seed=3)
    r2 = lap_khong_gian_con(A.toarray(), 8, so_vong_toi_da=30, tol=0.0, seed=3)
    assert np.allclose(r1.s, r2.s, rtol=1e-12, atol=0)
    # Cùng Ω nên cùng dấu; chỉ khác thứ tự cộng trong phép nhân thưa.
    assert np.allclose(r1.U, r2.U, atol=1e-9) and np.allclose(r1.Vt, r2.Vt, atol=1e-9)
    s_ref = np.linalg.svd(A.toarray(), compute_uv=False)
    q1 = do_chat_luong(A, r1.U, r1.s, r1.Vt, s_ref)
    q2 = do_chat_luong(A.toarray(), r1.U, r1.s, r1.Vt, s_ref)
    for khoa in ("sai_so_sigma", "phan_du", "mat_truc_giao", "do_vuot_toi_uu"):
        assert q1[khoa] == pytest.approx(q2[khoa], rel=1e-6, abs=1e-14)


def test_xac_dinh_theo_seed(ngau_nhien):
    A = ngau_nhien[0]
    a = lap_khong_gian_con(A, 5, so_vong_toi_da=3, tol=0.0, seed=1)
    b = lap_khong_gian_con(A, 5, so_vong_toi_da=3, tol=0.0, seed=1)
    c = lap_khong_gian_con(A, 5, so_vong_toi_da=3, tol=0.0, seed=2)
    assert np.array_equal(a.s, b.s) and np.array_equal(a.U, b.U) and np.array_equal(a.Vt, b.Vt)
    assert not np.array_equal(a.s, c.s)


def test_tham_so_sai():
    with pytest.raises(ValueError):
        lap_khong_gian_con(DEERWESTER, 0)
    with pytest.raises(ValueError):
        lap_khong_gian_con(DEERWESTER, 10)
    with pytest.raises(ValueError):
        lap_khong_gian_con(DEERWESTER, 2, so_vong_toi_da=0)


# --------------------------------------------------------------------------- chỉ số chất lượng trên ví dụ biết trước

@pytest.fixture(scope="module")
def dung_san():
    """A = U Σ V^T dựng sẵn, 60 × 40, σ = 10, 9, ..., biết trước mọi đáp án."""
    rng = np.random.default_rng(0)
    U, _ = np.linalg.qr(rng.standard_normal((60, 40)))
    V, _ = np.linalg.qr(rng.standard_normal((40, 40)))
    s = np.linspace(10, 0.25, 40)
    return (U * s) @ V.T, U, s, V.T


def test_chat_luong_nghiem_dung(dung_san):
    """Nghiệm đúng: sai số σ, phần dư, mất trực giao, độ vượt tối ưu đều cỡ độ chính xác máy."""
    A, U, s, Vt = dung_san
    k = 5
    q = do_chat_luong(A, U[:, :k], s[:k], Vt[:k], s)
    assert q["sai_so_sigma"] < 1e-14 and q["phan_du"] < 1e-14 and q["mat_truc_giao"] < 1e-14
    assert abs(q["do_vuot_toi_uu"]) < 1e-13
    # Chặn Eckart–Young và năng lượng đúng như định nghĩa.
    assert q["chan_eckart_young_F"] == pytest.approx(np.sqrt(np.sum(s[k:] ** 2)), rel=1e-13)
    assert q["sai_so_xap_xi_F"] == pytest.approx(np.linalg.norm(A - (U[:, :k] * s[:k]) @ Vt[:k]), rel=1e-12)
    assert q["nang_luong_giu_lai"] == pytest.approx(np.sum(s[:k] ** 2) / np.sum(s ** 2), rel=1e-13)


def test_chat_luong_nghiem_sai_da_biet(dung_san):
    """Nghiệm sai có kiểm soát, so với giá trị tính trực tiếp bằng ma trận đặc."""
    A, U, s, Vt = dung_san
    k = 4
    # 1) Sai σ: nhân σ̃ với 1,01 → sai số σ = 0,01; phần dư = max_i 2·0,01·σ_i/σ_1 = 0,02.
    q = do_chat_luong(A, U[:, :k], 1.01 * s[:k], Vt[:k], s)
    assert q["sai_so_sigma"] == pytest.approx(0.01, rel=1e-10)
    assert q["phan_du"] == pytest.approx(0.02, rel=1e-10)
    assert q["mat_truc_giao"] < 1e-14
    # 2) Lấy nhầm hướng thứ k+1 thay cho hướng thứ k: σ̃ đúng phổ nhưng sai vector.
    idx = [0, 1, 2, 4]
    q = do_chat_luong(A, U[:, idx], s[:k], Vt[idx], s)
    Ah = (U[:, idx] * s[:k]) @ Vt[idx]
    e = np.linalg.norm(A - Ah)
    o = np.sqrt(np.sum(s[k:] ** 2))
    assert q["do_vuot_toi_uu"] == pytest.approx(e / o - 1, rel=1e-10)
    assert q["do_vuot_toi_uu"] > 0
    # 3) Mất trực giao: cộng 1e-6 lần vector u_2 vào u_1 → ‖U^TU − I‖_max ≈ 1e-6.
    Ub = U[:, :k].copy()
    Ub[:, 0] += 1e-6 * Ub[:, 1]
    q = do_chat_luong(A, Ub, s[:k], Vt[:k], s)
    assert q["mat_truc_giao_U"] == pytest.approx(1e-6, rel=1e-6)
    assert q["mat_truc_giao_V"] < 1e-14
    # Tử số của độ vượt tối ưu tính bằng khai triển khớp với dựng Ã_k đặc khi Ũ không trực chuẩn.
    e = np.linalg.norm(A - (Ub * s[:k]) @ Vt[:k])
    assert q["sai_so_xap_xi_F"] == pytest.approx(e, rel=1e-9)


def test_frobenius_thua_dac():
    A = sp.random(50, 30, density=0.1, random_state=1, format="csr")
    assert frobenius_binh_phuong(A) == pytest.approx(np.linalg.norm(A.toarray()) ** 2, rel=1e-14)
    assert frobenius_binh_phuong(DEERWESTER) == pytest.approx(DEERWESTER.sum() + 2, rel=1e-15)  # 1 phần tử bằng 2


def _bo3(r):
    return r.U, r.s, r.Vt


# --------------------------------------------------------------------------- float32 và trường hợp biên của độ vượt tối ưu

def test_float32_ep_ve_float64():
    """CSR float32: S0 và ‖A‖_F² tính bằng float64, khớp tham chiếu float64 của cùng giá trị."""
    A32 = sp.random(80, 50, density=0.1, random_state=3, format="csr", dtype=np.float32)
    A64 = A32.astype(np.float64)
    U, s, Vt = s0_tham_chieu(A32)
    assert s.dtype == np.float64 and U.dtype == np.float64 and Vt.dtype == np.float64
    s_ref = np.linalg.svd(A64.toarray(), compute_uv=False)
    assert np.max(np.abs(s - s_ref) / s_ref[0]) < 1e-12
    assert frobenius_binh_phuong(A32) == pytest.approx(float(np.sum(A64.toarray() ** 2)), rel=1e-14)
    assert frobenius_binh_phuong(A32.toarray()) == pytest.approx(float(np.sum(A64.toarray() ** 2)), rel=1e-14)
    assert isinstance(frobenius_binh_phuong(A32), float)


def test_do_vuot_toi_uu_k_bang_hang_tra_nan():
    """Deerwester có hạng 9: với k = 9 thì ‖A − A_k‖_F = 0, chỉ số không xác định → nan, không phải −1."""
    U, s, Vt = s0_tham_chieu(DEERWESTER)
    q = do_chat_luong(DEERWESTER, U, s, Vt, s)
    assert np.isnan(q["do_vuot_toi_uu"])
    assert q["sai_so_sigma"] < 1e-14 and q["chan_eckart_young_F"] < 1e-6
    q8 = do_chat_luong(DEERWESTER, U[:, :8], s[:8], Vt[:8], s)
    assert np.isfinite(q8["do_vuot_toi_uu"]) and abs(q8["do_vuot_toi_uu"]) < 1e-10


# =========================================================================== S2: Golub–Kahan–Lanczos

def _dung_pho(m, n, s, seed=0):
    """A = U diag(s) V^T với U, V trực chuẩn ngẫu nhiên; trả A và s (giảm dần)."""
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((m, len(s))))
    V, _ = np.linalg.qr(rng.standard_normal((n, len(s))))
    return (U * s) @ V.T


@pytest.fixture(scope="module")
def pho_giam():
    """300 × 200, σ_i = 0,95^i: phổ giảm, S2 hội tụ trước khi hết không gian Krylov."""
    s = 0.95 ** np.arange(200)
    return _dung_pho(300, 200, s, seed=1), s


@pytest.fixture(scope="module")
def co_sigma_troi():
    """600 × 300, ba σ trội (100, 60, 30) rồi 297 σ từ 5 xuống 0,01: σ₁ hội tụ rất sớm, dễ sinh σ "ma"."""
    s = np.r_[100.0, 60.0, 30.0, np.linspace(5, 0.01, 297)]
    return _dung_pho(600, 300, s, seed=0), s


def test_s2_deerwester():
    """🔢 σ₁ = 3,34; σ₂ = 2,54. Ma trận 12 × 9 đủ hạng 9: sau 9 bước β₉ = 0, Ritz là giá trị kỳ dị đúng."""
    r = golub_kahan_lanczos(sp.csr_matrix(DEERWESTER), 2, tol=1e-14, kiem_tra_moi=1)
    assert np.round(r.s, 2).tolist() == [3.34, 2.54]
    s_ref = np.linalg.svd(DEERWESTER, compute_uv=False)
    q = do_chat_luong(DEERWESTER, r.U, r.s, r.Vt, s_ref)
    assert q["sai_so_sigma"] < 1e-13 and q["phan_du"] < 1e-12 and q["mat_truc_giao"] < 1e-13


def test_s2_vi_du_tay_3x3():
    """Ví dụ tính tay: A = I + P (P hoán vị vòng), v₁ = e₁.
    α₁ = √2, β₁ = 1, α₂ = √2, β₂ = 0 → dừng sau 2 bước, θ = (2, 1) đúng là σ₁, σ₂ của A (σ = 2, 1, 1)."""
    A = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=float)
    r = golub_kahan_lanczos(A, 2, v1=np.array([1.0, 0, 0]), giu_co_so=True)
    assert r.so_buoc == 2 and r.ly_do_dung == "het_krylov_beta"
    assert np.allclose(r.alpha, [np.sqrt(2), np.sqrt(2)], atol=1e-15) and np.allclose(r.beta, [1, 0], atol=1e-15)
    assert np.allclose(r.co_so_U, np.array([[1, 0], [0, 1], [1, 0]]) * [1 / np.sqrt(2), 1], atol=1e-15)
    assert np.allclose(r.co_so_V, np.array([[1, 0], [0, 1], [0, 1]]) * [1, 1 / np.sqrt(2)], atol=1e-15)
    assert np.allclose(r.s, [2, 1], atol=1e-14)


@pytest.mark.parametrize("k", [5, 10])
def test_s2_so_voi_lapack_ngau_nhien(ngau_nhien, k):
    """Gauss 200 × 100 (như ngày 6), có tái trực giao: sai số σ < 1e-12, vector khớp, phần dư nhỏ."""
    A, U0, s0, V0t = ngau_nhien
    r = golub_kahan_lanczos(A, k, tol=1e-12)
    assert r.hoi_tu
    assert np.max(np.abs(r.s - s0[:k]) / s0[:k]) < 1e-12
    assert sl.subspace_angles(r.U, U0[:, :k]).max() < 1e-8
    q = do_chat_luong(A, r.U, r.s, r.Vt, s0)
    assert q["phan_du"] < 1e-10 and q["mat_truc_giao"] < 1e-13 and abs(q["do_vuot_toi_uu"]) < 1e-12


def test_s2_so_voi_lapack_pho_giam(pho_giam):
    """Phổ giảm: dừng theo phần dư **trước** khi hết không gian Krylov (j < 200) mà σ vẫn sai < 1e-12."""
    A, s = pho_giam
    r = golub_kahan_lanczos(A, 10, tol=1e-10)
    assert r.ly_do_dung == "phan_du" and r.so_buoc < 150
    assert np.max(np.abs(r.s - s[:10]) / s[:10]) < 1e-12
    assert r.phan_du_uoc_luong.max() <= 1e-10 * r.s[0]


def test_s2_uoc_luong_phan_du_khop_phan_du_that(ngau_nhien):
    """β_j|e_jᵀx_i| = ‖Aᵀũ_i − θ_iṽ_i‖ (có tái trực giao), và Aṽ_i = θ_iũ_i (sai lệch cỡ làm tròn).
    Dùng ma trận Gauss (phổ phẳng, hội tụ chậm) và dừng ở 30 bước để phần dư còn lớn."""
    A = ngau_nhien[0]
    r = golub_kahan_lanczos(A, 10, so_buoc_toi_da=30, tol=0)
    that = np.linalg.norm(A.T @ r.U - r.Vt.T * r.s, axis=0)
    assert r.phan_du_uoc_luong.min() > 1e-8                         # phần dư thấy được, không phải 0
    assert np.allclose(r.phan_du_uoc_luong, that, rtol=1e-8, atol=1e-14 * r.s[0])
    assert np.linalg.norm(A @ r.Vt.T - r.U * r.s, axis=0).max() < 1e-13 * r.s[0]
    # Ước lượng bằng ma trận ba đường chéo (dùng khi kiểm tra định kỳ) khớp SVD đặc của B_j.
    th, ex = uoc_luong_phan_du(r.alpha, r.beta, 10)
    X, th2, _ = np.linalg.svd(hai_duong_cheo(r.alpha, r.beta))
    assert np.allclose(th, th2[:10], rtol=1e-13) and np.allclose(ex, np.abs(X[-1, :10]), atol=1e-10)


def test_s2_toan_tu_va_ma_tran_cung_ket_qua():
    """Ma trận thưa, ma trận đặc, LinearOperator và ToanTu tự viết (hai hàm) cho cùng kết quả."""
    A = sp.random(300, 150, density=0.05, random_state=np.random.default_rng(7), format="csr")
    D = A.toarray()
    goc = golub_kahan_lanczos(D, 8, tol=1e-10, seed=3)
    tu_viet = ToanTu(D.shape, lambda x: D @ x, lambda y: D.T @ y)
    for X in (A, aslinearoperator(A), tu_viet, toan_tu(D)):
        r = golub_kahan_lanczos(X, 8, tol=1e-10, seed=3)
        assert r.so_buoc == goc.so_buoc and r.so_lan_nhan == goc.so_lan_nhan == 2 * goc.so_buoc
        assert np.allclose(r.s, goc.s, rtol=1e-12, atol=0)
        assert np.allclose(r.U, goc.U, atol=1e-9) and np.allclose(r.Vt, goc.Vt, atol=1e-9)
    # Hai hàm tự viết gọi trên cùng mảng đặc: giống hệt từng bit.
    r = golub_kahan_lanczos(tu_viet, 8, tol=1e-10, seed=3)
    assert np.array_equal(r.s, goc.s) and np.array_equal(r.U, goc.U)


def test_s2_het_krylov_beta_bang_0():
    """Ma trận cao đủ hạng cột 40 × 6: sau 6 bước V đã phủ R⁶, β₆ = 0 → dừng đúng, σ chính xác."""
    A = np.random.default_rng(3).standard_normal((40, 6))
    r = golub_kahan_lanczos(A, 3, tol=0)
    assert r.so_buoc == 6 and r.ly_do_dung == "het_krylov_beta" and r.hoi_tu
    assert np.allclose(r.s, np.linalg.svd(A, compute_uv=False)[:3], rtol=1e-13)
    assert np.all(r.phan_du_uoc_luong == 0)


def test_s2_hang_thap_dung_dung():
    """Hạng 5 (50 × 30): U không thể có quá 5 hướng, α₆ = 0 → dừng ở 5 bước, dùng [B₅ | β₅e₅]; σ khớp."""
    rng = np.random.default_rng(4)
    L = rng.standard_normal((50, 5)) @ rng.standard_normal((5, 30))
    s_ref = np.linalg.svd(L, compute_uv=False)
    r = golub_kahan_lanczos(L, 3, tol=0)
    assert r.so_buoc == 5 and r.ly_do_dung == "het_krylov_alpha"
    assert np.allclose(r.s, s_ref[:3], rtol=1e-13)
    q = do_chat_luong(L, r.U, r.s, r.Vt, s_ref)
    assert q["phan_du"] < 1e-13 and q["mat_truc_giao"] < 1e-13
    # Xin k = 7 > hạng: chỉ trả 5 bộ ba (không bịa thêm).
    r7 = golub_kahan_lanczos(L, 7, tol=0)
    assert r7.s.size == 5 and np.allclose(r7.s, s_ref[:5], rtol=1e-12)


def test_s2_tat_tai_truc_giao_sinh_sigma_ma(co_sigma_troi):
    """120 bước: có tái trực giao thì 20 giá trị đầu đều đúng; tắt thì cơ sở mất trực giao, σ₁ = 100 bị lặp
    nhiều lần (σ "ma"), và hàm vẫn trả kết quả, không tự bật lại tái trực giao."""
    A, s = co_sigma_troi
    co = golub_kahan_lanczos(A, 20, so_buoc_toi_da=120, tol=0, tai_truc_giao=True, giu_co_so=True)
    tat = golub_kahan_lanczos(A, 20, so_buoc_toi_da=120, tol=0, tai_truc_giao=False, giu_co_so=True)
    m_co, m_tat = phan_tich_sigma_ma(co.theta, 20, s), phan_tich_sigma_ma(tat.theta, 20, s)
    assert m_co["ban_sao"] == 0 and m_co["sai_vi_tri"] == 0 and m_co["cap_trung_ke_nhau"] == 0
    assert m_tat["ban_sao"] >= 5 and m_tat["cap_trung_ke_nhau"] >= 5 and m_tat["sai_vi_tri"] >= 5
    assert abs(tat.s[1] - 100) < 1e-8 * 100                          # bản sao của σ₁ đứng ở vị trí 2
    assert not tat.tai_truc_giao and tat.so_buoc == 120
    mat = lambda Q: np.abs(Q.T @ Q - np.eye(Q.shape[1])).max()
    assert mat(co.co_so_U) < 1e-13 and mat(co.co_so_V) < 1e-13
    assert mat(tat.co_so_U) > 0.5 and mat(tat.co_so_V) > 0.5


def test_phan_tich_sigma_ma_vi_du_tay():
    s = np.array([10.0, 8.0, 5.0, 3.0, 1.0])
    th = np.array([10.0, 10.0, 8.0, 6.5, 5.0])        # 1 bản sao của 10, 1 giá trị lạc (6,5)
    r = phan_tich_sigma_ma(th, 5, s)
    assert r == {"k": 5, "tol": 1e-8, "cap_trung_ke_nhau": 1, "cap_trung_ke_nhau_tham_chieu": 0, "sai_vi_tri": 4,
                 "ban_sao": 1, "khong_khop": 1, "sigma_that_tim_duoc": 3}


def test_s2_xac_dinh_theo_seed(ngau_nhien):
    A = ngau_nhien[0]
    a = golub_kahan_lanczos(A, 5, so_buoc_toi_da=20, tol=0, seed=1)
    b = golub_kahan_lanczos(A, 5, so_buoc_toi_da=20, tol=0, seed=1)
    c = golub_kahan_lanczos(A, 5, so_buoc_toi_da=20, tol=0, seed=2)
    assert np.array_equal(a.s, b.s) and np.array_equal(a.U, b.U) and np.array_equal(a.Vt, b.Vt)
    assert np.array_equal(a.alpha, b.alpha) and np.array_equal(a.beta, b.beta)
    assert not np.array_equal(a.s, c.s)


def test_s2_lich_su_va_dung_theo_tol(pho_giam):
    """Lịch sử ghi mỗi `kiem_tra_moi` bước từ j ≥ k; giá trị cuối ≤ tol, các giá trị trước > tol."""
    A, _ = pho_giam
    r = golub_kahan_lanczos(A, 10, tol=1e-9, kiem_tra_moi=5)
    assert r.lich_su_buoc[0] == 10 and np.all(np.diff(r.lich_su_buoc) == 5) and r.lich_su_buoc[-1] == r.so_buoc
    assert r.lich_su_phan_du[-1] <= 1e-9 and np.all(r.lich_su_phan_du[:-1] > 1e-9)
    assert r.so_lan_nhan == 2 * r.so_buoc
    assert len(r.lich_su_theta) == len(r.lich_su_buoc) and r.lich_su_theta[-1].shape == (10,)


def test_s2_float32():
    """Toán tử float32 → cơ sở float32; σ khớp tới độ chính xác đơn."""
    A = sp.random(200, 120, density=0.1, random_state=5, format="csr", dtype=np.float32)
    r = golub_kahan_lanczos(A, 5, tol=1e-5)
    s_ref = np.linalg.svd(A.toarray().astype(np.float64), compute_uv=False)
    assert r.U.dtype == np.float32
    assert np.max(np.abs(r.s - s_ref[:5]) / s_ref[:5]) < 1e-5


def test_s2_tham_so_sai():
    with pytest.raises(ValueError):
        golub_kahan_lanczos(DEERWESTER, 0)
    with pytest.raises(ValueError):
        golub_kahan_lanczos(DEERWESTER, 10)
    with pytest.raises(ValueError):
        golub_kahan_lanczos(DEERWESTER, 3, so_buoc_toi_da=2)
    with pytest.raises(ValueError):
        golub_kahan_lanczos(DEERWESTER, 2, v1=np.zeros(9))
    with pytest.raises(ValueError):
        golub_kahan_lanczos(np.zeros((5, 4)), 1)


@pytest.mark.parametrize("m,n,k", [(6, 40, 6), (8, 50, 8), (40, 6, 6)])
def test_s2_ma_tran_ngang_va_cao_k_bang_hang(m, n, k):
    """k = min(m, n): ma trận ngang (m < n) phải chạy trên Aᵀ, nếu không σ cuối sai; so LAPACK < 1e-12."""
    A = np.random.default_rng(m * n).standard_normal((m, n))
    U0, s0, V0t = np.linalg.svd(A, full_matrices=False)
    r = golub_kahan_lanczos(A, k, tol=1e-12)
    assert r.U.shape == (m, k) and r.Vt.shape == (k, n)
    assert np.max(np.abs(r.s - s0[:k]) / s0[:k]) < 1e-12
    q = do_chat_luong(A, r.U, r.s, r.Vt, s0)
    assert q["phan_du"] < 1e-12 and q["mat_truc_giao"] < 1e-13


def test_s2_ma_tran_ngang_toan_tu_va_v1():
    """Ma trận ngang qua toán tử hàm cho cùng kết quả như ma trận; v1 khi đó có cỡ m."""
    A = np.random.default_rng(9).standard_normal((8, 50))
    tu_viet = ToanTu(A.shape, lambda x: A @ x, lambda y: A.T @ y)
    a = golub_kahan_lanczos(A, 3, tol=1e-10, seed=2)
    b = golub_kahan_lanczos(tu_viet, 3, tol=1e-10, seed=2)
    assert np.array_equal(a.s, b.s)
    c = golub_kahan_lanczos(A, 3, tol=1e-10, v1=np.ones(8))
    assert np.allclose(c.s, a.s, rtol=1e-12)


def test_s2_canh_bao_khi_cham_tran(ngau_nhien):
    """tol > 0 mà chạm trần số bước: vẫn trả kết quả, kèm RuntimeWarning; tol = 0 thì không cảnh báo."""
    A = ngau_nhien[0]
    with pytest.warns(RuntimeWarning, match="chưa hội tụ"):
        r = golub_kahan_lanczos(A, 10, so_buoc_toi_da=20, tol=1e-10)
    assert not r.hoi_tu and r.ly_do_dung == "so_buoc_toi_da" and r.so_buoc == 20
    import warnings as w
    with w.catch_warnings():
        w.simplefilter("error")
        golub_kahan_lanczos(A, 10, so_buoc_toi_da=20, tol=0)


def test_s2_khong_thay_sigma_boi():
    """Lanczos một vector không thấy σ bội: A = I + P có σ = 2, 1, 1; S2 (k = 3) chỉ trả 2 giá trị (2, 1),
    còn S1 (khối 3 cột) trả đủ 3."""
    A = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=float)
    r = golub_kahan_lanczos(A, 3, tol=1e-12)
    assert r.ly_do_dung.startswith("het_krylov") and r.s.size == 2 and np.allclose(r.s, [2, 1], atol=1e-13)
    r1 = lap_khong_gian_con(A, 3, tol=1e-12)
    assert np.allclose(r1.s, [2, 1, 1], atol=1e-12)


def test_s2_lich_su_chi_so_max(pho_giam):
    A, _ = pho_giam
    r = golub_kahan_lanczos(A, 10, tol=1e-9, kiem_tra_moi=5)
    assert r.lich_su_chi_so_max.shape == r.lich_su_buoc.shape
    assert np.all((1 <= r.lich_su_chi_so_max) & (r.lich_su_chi_so_max <= 10))



# =========================================================================== S3 (SVD ngẫu nhiên) và S6 (Block Krylov)

@pytest.fixture(scope="module")
def pho_giam_nhanh():
    """300 × 200, σ_i = 0,8^i: phổ giảm nhanh, S3 với q vừa phải và S6 đạt độ chính xác máy."""
    s = 0.8 ** np.arange(200)
    return _dung_pho(300, 200, s, seed=3), s


@pytest.fixture(scope="module")
def pho_giam_cham():
    """400 × 300, σ_i = (i+1)^(-0,3): phổ giảm chậm như ma trận văn bản (σ_100/σ_1 ≈ 0,25)."""
    s = (1.0 + np.arange(300)) ** -0.3
    return _dung_pho(400, 300, s, seed=4), s


def _vuot(A, r, s_ref):
    return do_chat_luong(A, r.U, r.s, r.Vt, s_ref)["do_vuot_toi_uu"]


def test_s3_s6_deerwester():
    """🔢 σ₁ = 3,34; σ₂ = 2,54 với S3 (l = 6, q = 10: (σ₇/σ₂)^21 ≈ 1e-10) và S6 (b = 3: sau 3 khối
    cơ sở phủ không gian cột hạng 9, khối thứ tư suy biến)."""
    s_ref = np.linalg.svd(DEERWESTER, compute_uv=False)
    for r in (svd_ngau_nhien(sp.csr_matrix(DEERWESTER), 2, p=4, q=10),
              block_krylov(sp.csr_matrix(DEERWESTER), 2, b=3, q=3)):
        assert np.round(r.s, 2).tolist() == [3.34, 2.54]
        q = do_chat_luong(DEERWESTER, r.U, r.s, r.Vt, s_ref)
        assert q["sai_so_sigma"] < 1e-10 and q["mat_truc_giao"] < 1e-13
    assert r.ly_do_dung == "het_krylov" and r.l == 9


@pytest.mark.parametrize("kieu", ["gauss", "countsketch"])
def test_s3_so_voi_lapack_pho_giam_nhanh(pho_giam_nhanh, kieu):
    """Phổ giảm nhanh, k = 10, p = 10, q = 6: (σ₂₁/σ₁₀)^(2q+1) = 0,8^143 ≈ 1e-14 → khớp LAPACK < 1e-10."""
    A, s = pho_giam_nhanh
    r = svd_ngau_nhien(A, 10, p=10, q=6, kieu=kieu)
    q = do_chat_luong(A, r.U, r.s, r.Vt, s)
    assert q["sai_so_sigma"] < 1e-10 and q["phan_du"] < 1e-10 and q["mat_truc_giao"] < 1e-13
    assert abs(q["do_vuot_toi_uu"]) < 1e-10
    assert r.so_lan_nhan == 2 * 6 + 2 and r.so_cot_nhan == (2 * 6 + 2) * 20 and r.ly_do_dung == "du_so_vong"


def test_s6_so_voi_lapack_pho_giam_nhanh(pho_giam_nhanh):
    A, s = pho_giam_nhanh
    r = block_krylov(A, 10, b=10, q=6)
    q = do_chat_luong(A, r.U, r.s, r.Vt, s)
    assert q["sai_so_sigma"] < 1e-10 and q["phan_du"] < 1e-10 and q["mat_truc_giao"] < 1e-13
    assert abs(q["do_vuot_toi_uu"]) < 1e-10
    assert r.l == 70 and r.so_vong == 6 and r.ly_do_dung == "du_so_vong"


def test_s3_sai_so_giam_khi_q_tang(pho_giam_cham):
    """Phổ giảm chậm: độ vượt tối ưu trung bình 5 seed giảm ngặt khi q = 0, 1, 2, 4; q = 0 còn lớn."""
    A, s = pho_giam_cham
    tb = [np.mean([_vuot(A, svd_ngau_nhien(A, 20, q=q, seed=sd), s) for sd in range(5)]) for q in (0, 1, 2, 4)]
    assert all(a > b for a, b in zip(tb, tb[1:]))
    assert tb[0] > 10 * tb[-1] and tb[-1] > 0


def test_s6_tot_hon_s3_cung_so_cot_nhan(pho_giam_cham):
    """Cùng 400 cột nhân với A hoặc Aᵀ (S3: l = 40, q = 4 → 10·40; S6: b = 20, q = 6 → 20·(3·6+2)),
    S6 có độ vượt tối ưu trung bình (5 seed) nhỏ hơn S3."""
    A, s = pho_giam_cham
    r3 = [svd_ngau_nhien(A, 20, p=20, q=4, seed=sd) for sd in range(5)]
    r6 = [block_krylov(A, 20, b=20, q=6, seed=sd) for sd in range(5)]
    assert r3[0].so_cot_nhan == r6[0].so_cot_nhan == 400
    assert np.mean([_vuot(A, r, s) for r in r6]) < 0.5 * np.mean([_vuot(A, r, s) for r in r3])


def test_s6_so_cot_nhan_dem_that():
    """so_cot_nhan khớp số cột thực sự đi qua toán tử; b = 20, q = 18 → 1.120 (như đề cương 5.6j)."""
    A = np.random.default_rng(0).standard_normal((500, 450))
    dem = [0]

    def mm(X):
        dem[0] += X.shape[1]
        return A @ X

    def rmm(Y):
        dem[0] += Y.shape[1]
        return A.T @ Y

    op = ToanTu(A.shape, A.__matmul__, A.T.__matmul__, A.dtype, mm, rmm)
    r = block_krylov(op, 100, b=20, q=18)
    assert r.so_cot_nhan == dem[0] == 1120 and r.l == 380
    dem[0] = 0
    r = svd_ngau_nhien(op, 100, p=20, q=2)
    assert r.so_cot_nhan == dem[0] == 720


def test_countsketch_dung_phan_phoi():
    """Mỗi hàng đúng một phần tử khác 0, bằng ±1; cột và dấu phân bố đều (kiểm định χ², mức rất chặt)."""
    n, l = 60000, 40
    S = ma_tran_countsketch(n, l, np.random.default_rng(7))
    assert S.shape == (n, l) and sp.isspmatrix_csr(S)
    assert np.all(np.diff(S.indptr) == 1)
    assert set(np.unique(S.data).tolist()) == {-1.0, 1.0}
    dem = np.bincount(S.indices, minlength=l)
    ky_vong = n / l
    chi2 = float(((dem - ky_vong) ** 2 / ky_vong).sum())
    assert chi2 < 90                               # bậc tự do 39: P(χ² > 90) ≈ 1e-5
    ti_le_duong = float((S.data > 0).mean())
    assert abs(ti_le_duong - 0.5) < 5 * 0.5 / np.sqrt(n)
    # cùng rng cho cùng ma trận
    assert (ma_tran_countsketch(n, l, np.random.default_rng(7)) != S).nnz == 0


def test_countsketch_gan_gauss():
    """Ma trận thưa ngẫu nhiên phổ giảm chậm: q = 0, độ vượt tối ưu trung bình 10 seed của CountSketch và Gauss
    cùng l lệch nhau dưới 25% (lý thuyết: phép nhúng cùng cỡ cho cùng bậc sai số)."""
    rng = np.random.default_rng(11)
    A = sp.random(600, 2000, density=0.01, random_state=rng, format="csr")
    A.data = rng.random(A.nnz) + 0.5
    s = np.linalg.svd(A.toarray(), compute_uv=False)
    g = np.mean([_vuot(A, svd_ngau_nhien(A, 20, q=0, seed=sd), s) for sd in range(10)])
    c = np.mean([_vuot(A, svd_ngau_nhien(A, 20, q=0, seed=sd, kieu="countsketch"), s) for sd in range(10)])
    assert g > 0 and c > 0 and abs(c / g - 1) < 0.25


@pytest.mark.parametrize("ham", [svd_ngau_nhien, block_krylov])
def test_countsketch_thua_dac_toan_tu_cung_ket_qua(ham):
    """CountSketch đi ba nhánh (thưa × thưa, thưa × đặc, Ω đặc qua toán tử) nhưng cùng Ω: cùng kết quả."""
    rng = np.random.default_rng(5)
    A = sp.random(80, 150, density=0.1, random_state=rng, format="csr")
    kw = dict(q=2, seed=3, kieu="countsketch")
    if ham is block_krylov:
        kw["b"] = 10
    a = ham(A, 8, **kw)
    b = ham(A.toarray(), 8, **kw)
    c = ham(aslinearoperator(A), 8, **kw)
    for r in (b, c):
        assert np.allclose(r.s, a.s, rtol=1e-12)
        assert np.allclose(np.abs(r.U.T @ a.U), np.eye(8), atol=1e-8)


@pytest.mark.parametrize("ham,kw", [(svd_ngau_nhien, dict(p=10, q=8)), (block_krylov, dict(b=8, q=6))])
@pytest.mark.parametrize("m,n", [(40, 120), (120, 40)])
def test_s3_s6_ma_tran_ngang_va_cao(ham, kw, m, n):
    s = 0.7 ** np.arange(40)
    A = _dung_pho(m, n, s, seed=2)
    r = ham(A, 8, **kw)
    q = do_chat_luong(A, r.U, r.s, r.Vt, s)
    assert r.U.shape == (m, 8) and r.Vt.shape == (8, n)
    assert q["sai_so_sigma"] < 1e-10 and q["mat_truc_giao"] < 1e-13


def test_s3_s6_k_bang_min_mn():
    """k = min(m, n) = 30 trên ma trận ngang 30 × 200: S3 với l = 30 là toàn bộ không gian cột (chính xác
    ngay với q = 0); S6 dừng khi cơ sở đủ 30 cột (``het_chieu``)."""
    A = np.random.default_rng(1).standard_normal((30, 200))
    s = np.linalg.svd(A, compute_uv=False)
    r3 = svd_ngau_nhien(A, 30, q=0)
    r6 = block_krylov(A, 30, b=10, q=5)
    assert r6.ly_do_dung == "het_chieu" and r6.l == 30 and r6.so_vong == 2
    for r in (r3, r6):
        assert np.allclose(r.s, s, rtol=1e-12)
        assert do_chat_luong(A, r.U, r.s, r.Vt)["mat_truc_giao"] < 1e-13


def test_s6_khoi_suy_bien_hang_thap():
    """Hạng 5, b = 4, q = 5: khối thứ hai chỉ có 1 hướng mới, khối thứ ba suy biến → dừng ``het_krylov``;
    σ đúng tới độ chính xác máy, cơ sở vẫn trực chuẩn; k = 8 > hạng thì trả 5 bộ."""
    s = np.array([5.0, 4, 3, 2, 1])
    A = _dung_pho(60, 50, s, seed=6)
    r = block_krylov(A, 5, b=4, q=5)
    assert r.ly_do_dung == "het_krylov" and r.l == 5 and r.so_vong == 1
    q = do_chat_luong(A, r.U, r.s, r.Vt, s)
    assert q["sai_so_sigma"] < 1e-12 and q["mat_truc_giao"] < 1e-13 and q["phan_du"] < 1e-12
    r8 = block_krylov(A, 8, b=4, q=5)
    assert r8.s.size == 5 and np.allclose(r8.s, s, rtol=1e-12)
    # S3 với l > hạng: Householder bù hướng tuỳ ý nhưng vẫn trực chuẩn, k = 5 bộ đầu đúng.
    r3 = svd_ngau_nhien(A, 5, p=10, q=1)
    q3 = do_chat_luong(A, r3.U, r3.s, r3.Vt, s)
    assert q3["sai_so_sigma"] < 1e-12 and q3["mat_truc_giao"] < 1e-13


def test_s6_thay_sigma_boi():
    """A = I + P có σ = 2, 1, 1: S2 (một vector) chỉ thấy (2, 1); S6 với khối b = 2 thấy đủ σ bội."""
    A = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=float)
    r = block_krylov(A, 3, b=2, q=1)
    assert np.allclose(r.s, [2, 1, 1], atol=1e-12)


@pytest.mark.parametrize("ham,kw", [(svd_ngau_nhien, dict(q=2)), (block_krylov, dict(b=10, q=4))])
def test_s3_s6_xac_dinh_theo_seed(ngau_nhien, ham, kw):
    A = ngau_nhien[0]
    a, b, c = ham(A, 10, seed=4, **kw), ham(A, 10, seed=4, **kw), ham(A, 10, seed=5, **kw)
    assert np.array_equal(a.s, b.s) and np.array_equal(a.U, b.U) and np.array_equal(a.Vt, b.Vt)
    assert not np.array_equal(a.s, c.s)


@pytest.mark.parametrize("ham,kw", [(svd_ngau_nhien, dict(q=3)), (block_krylov, dict(b=6, q=4))])
def test_s3_s6_toan_tu_ham_bang_ma_tran(pho_giam, ham, kw):
    """Cùng seed: ma trận, ``LinearOperator`` và :class:`ToanTu` chỉ có ``matvec``/``rmatvec`` (nhân từng cột)
    cho cùng kết quả tới sai số làm tròn."""
    A, _ = pho_giam
    a = ham(A, 6, seed=2, **kw)
    op_vec = ToanTu(A.shape, lambda x: A @ x, lambda y: A.T @ y)
    for B in (aslinearoperator(A), op_vec, sp.csr_matrix(A)):
        r = ham(B, 6, seed=2, **kw)
        assert np.allclose(r.s, a.s, rtol=1e-12)
        assert np.allclose(np.abs(np.sum(r.U * a.U, axis=0)), 1, atol=1e-8)


@pytest.mark.parametrize("ham,kw", [(svd_ngau_nhien, dict(q=2)), (block_krylov, dict(b=10, q=3))])
def test_s3_s6_float32(pho_giam, ham, kw):
    """Đầu vào float32 (đặc và thưa): đổi sang float64 một lần rồi tính, σ lệch bản float64 cỡ sai số làm tròn
    của A."""
    A, _ = pho_giam
    a = ham(A, 10, **kw)
    for B in (A.astype(np.float32), sp.csr_matrix(A.astype(np.float32))):
        r = ham(B, 10, **kw)
        assert r.U.dtype == np.float64 and r.Vt.dtype == np.float64
        assert np.allclose(r.s, a.s, rtol=1e-5)


def test_ma_tran_float64_doi_mot_lan():
    """S3/S6 đổi ma trận float32/số nguyên sang float64 một lần; ma trận float64 giữ nguyên đối tượng."""
    from src.svd import _ma_tran_float64
    A = sp.random(30, 20, density=0.3, random_state=0, format="csr")
    assert _ma_tran_float64(A) is A
    assert _ma_tran_float64(A.astype(np.float32)).dtype == np.float64
    D = np.arange(12).reshape(3, 4)
    assert _ma_tran_float64(D).dtype == np.float64
    op = aslinearoperator(A)
    assert _ma_tran_float64(op) is op


def test_s3_s6_tham_so_sai(ngau_nhien):
    A = ngau_nhien[0]
    with pytest.raises(ValueError):
        svd_ngau_nhien(A, 0)
    with pytest.raises(ValueError):
        svd_ngau_nhien(A, 101)
    with pytest.raises(ValueError):
        svd_ngau_nhien(A, 5, q=-1)
    with pytest.raises(ValueError):
        svd_ngau_nhien(A, 5, p=-1)
    with pytest.raises(ValueError):
        svd_ngau_nhien(A, 5, kieu="rademacher")
    with pytest.raises(ValueError):
        block_krylov(A, 10, b=3, q=2)               # b(q+1) = 9 < k
    with pytest.raises(ValueError):
        block_krylov(A, 5, b=0, q=2)
    with pytest.raises(ValueError):
        block_krylov(A, 5, b=101, q=0)
    with pytest.raises(ValueError):
        block_krylov(np.zeros((20, 10)), 2, b=2, q=1)   # A = 0


# --------------------------------------------------------------------------- N2: ổn định số

def test_mat_truc_giao_tung_buoc_bang_tinh_truc_tiep():
    from src.svd import mat_truc_giao_tung_buoc
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.standard_normal((50, 12)))[0]
    Q[:, 7] += 1e-3 * Q[:, 2]            # làm hỏng trực giao từ cột 8
    Q[:, 10] = Q[:, 0]                   # bản sao: mất trực giao cỡ 1 từ cột 11
    mx, fr = mat_truc_giao_tung_buoc(Q)
    for j in range(1, 13):
        E = Q[:, :j].T @ Q[:, :j] - np.eye(j)
        assert abs(mx[j - 1] - np.abs(E).max()) < 1e-15
        assert abs(fr[j - 1] - np.linalg.norm(E)) < 1e-14
    assert mx[6] < 1e-14 and mx[7] > 1e-4 and mx[10] > 0.9
    assert np.all(np.diff(mx) >= 0)


def test_mat_truc_giao_gkl_co_va_khong_tai_truc_giao():
    """Ma trận có phổ tách tốt: không tái trực giao thì cơ sở mất trực giao rõ rệt sau khi σ₁ hội tụ."""
    from src.svd import mat_truc_giao_tung_buoc
    rng = np.random.default_rng(1)
    U = np.linalg.qr(rng.standard_normal((300, 120)))[0]
    V = np.linalg.qr(rng.standard_normal((120, 120)))[0]
    A = (U * np.geomspace(100, 1e-2, 120)) @ V.T
    co = golub_kahan_lanczos(A, 5, so_buoc_toi_da=80, tol=0, tai_truc_giao=True, giu_co_so=True)
    khong = golub_kahan_lanczos(A, 5, so_buoc_toi_da=80, tol=0, tai_truc_giao=False, giu_co_so=True)
    m_co = mat_truc_giao_tung_buoc(co.co_so_V)[0]
    m_khong = mat_truc_giao_tung_buoc(khong.co_so_V)[0]
    assert m_co[-1] < 1e-13
    assert m_khong[-1] > 1e-2


def test_nang_luong_va_sai_so():
    from src.svd import nang_luong_va_sai_so
    s = np.array([3.0, 2.0, 1.0, 0.5])
    fro2 = float(np.dot(s, s))
    b = nang_luong_va_sai_so(s, fro2, [1, 2, 4])
    assert abs(b[0]["nang_luong"] - 9 / fro2) < 1e-15
    assert abs(b[1]["sai_so_F_tuong_doi"] - np.sqrt(1.25 / fro2)) < 1e-15
    assert abs(b[1]["sai_so_F_tuong_doi_tu_duoi"] - np.sqrt(1.25 / fro2)) < 1e-15
    assert b[2]["sai_so_F_tuong_doi"] == 0 and "sai_so_F_tuong_doi_tu_duoi" not in b[2]
    A = np.random.default_rng(2).standard_normal((20, 8))
    s = np.linalg.svd(A, compute_uv=False)
    U, _, Vt = np.linalg.svd(A, full_matrices=False)
    A2 = (U[:, :2] * s[:2]) @ Vt[:2]
    e = nang_luong_va_sai_so(s, float(np.sum(A * A)), [2])[0]
    assert abs(e["sai_so_F_tuong_doi"] - np.linalg.norm(A - A2) / np.linalg.norm(A)) < 1e-13
    with pytest.raises(ValueError):
        nang_luong_va_sai_so(s, 1.0, [9])
    # chỉ có 4 giá trị đầu của một phổ dài hơn: không tính được đuôi
    c = nang_luong_va_sai_so(s[:4], float(np.sum(A * A)), [2])[0]
    assert np.isnan(c["sai_so_F_tuong_doi_tu_duoi"])
    assert abs(c["sai_so_F_tuong_doi"] - e["sai_so_F_tuong_doi"]) < 1e-15
