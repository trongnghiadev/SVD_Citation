"""Kiểm tra src/svd.py: S0, S1 (lặp không gian con) và các chỉ số chất lượng (đề cương 4.3–4.4, 5.2, 5.5)."""
import numpy as np
import pytest
import scipy.linalg as sl
import scipy.sparse as sp

from src.svd import do_chat_luong, frobenius_binh_phuong, lap_khong_gian_con, s0_tham_chieu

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
