"""Kiểm tra phân tích tương ứng (CA, đề cương mục 4.11; checklist ngày 14)."""
import numpy as np
import pytest
import scipy.sparse as sp

from src import svd as sv
from src.ca import CA, ma_tran_ca_dac, thanh_phan_ca, toan_tu_ca

# Bảng 3 × 3 tính tay. F = I + (dịch vòng một bước), tổng 6, P = F/6, r = c = (1/3, 1/3, 1/3).
# S = D_r^{-1/2}(P − rcᵀ)D_c^{-1/2} = 3(P − 1/9) = F/2 − 1/3:
#   phần tử có F = 1: 1/2 − 1/3 = 1/6;  phần tử có F = 0: −1/3.
# F là ma trận vòng, trị riêng 1 + ω^j (ω = e^{2πi/3}): j = 0 cho 2 (vector 1, chính là nghiệm tầm thường
# √r = √c ∝ 1, bị trừ hết), j = 1, 2 cho |1 + ω| = 1. Vậy giá trị kỳ dị của S là (1/2, 1/2, 0).
F_TAY = np.array([[1, 1, 0],
                  [0, 1, 1],
                  [1, 0, 1]], dtype=float)
S_TAY = np.array([[1 / 6, 1 / 6, -1 / 3],
                  [-1 / 3, 1 / 6, 1 / 6],
                  [1 / 6, -1 / 3, 1 / 6]])


def _dem_ngau_nhien(n=150, m=90, mat_do=0.08, seed=4):
    rng = np.random.default_rng(seed)
    F = sp.random(n, m, density=mat_do, random_state=seed, format="csr")
    F.data = rng.integers(1, 5, F.nnz).astype(float)
    # Mỗi hàng, mỗi cột có ít nhất một phần tử (như kho thật sau bước 6–7).
    F = F + sp.csr_matrix((np.ones(n), (np.arange(n), np.arange(n) % m)), shape=(n, m))
    F = F + sp.csr_matrix((np.ones(m), (np.arange(m) % n, np.arange(m))), shape=(n, m))
    return F.tocsr()


def test_bang_3x3_tinh_tay():
    assert np.abs(ma_tran_ca_dac(F_TAY) - S_TAY).max() < 1e-15
    tp = thanh_phan_ca(F_TAY)
    assert np.allclose(tp.r, 1 / 3) and np.allclose(tp.c, 1 / 3)
    op = toan_tu_ca(tp)
    assert np.abs(op.matmat(np.eye(3)) - S_TAY).max() < 1e-15
    assert np.allclose(np.linalg.svd(S_TAY, compute_uv=False), [0.5, 0.5, 0.0], atol=1e-15)


def test_Sx_va_STy_thua_bang_dac():
    F = _dem_ngau_nhien()
    Sd = ma_tran_ca_dac(F)
    op = toan_tu_ca(thanh_phan_ca(F))
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal(F.shape[1]), rng.standard_normal(F.shape[0])
    X, Y = rng.standard_normal((F.shape[1], 7)), rng.standard_normal((F.shape[0], 5))
    assert np.abs(op.matvec(x) - Sd @ x).max() < 1e-12
    assert np.abs(op.rmatvec(y) - Sd.T @ y).max() < 1e-12
    assert np.abs(op.matmat(X) - Sd @ X).max() < 1e-12
    assert np.abs(op.rmatmat(Y) - Sd.T @ Y).max() < 1e-12


def test_nghiem_tam_thuong_bi_tru():
    """T√c = √r, Tᵀ√r = √c, σ_max(T) = 1; S√c = 0 và Sᵀ√r = 0."""
    F = _dem_ngau_nhien()
    tp = thanh_phan_ca(F)
    assert np.abs(tp.T @ tp.sc - tp.sr).max() < 1e-15
    assert np.abs(tp.Tt @ tp.sr - tp.sc).max() < 1e-15
    assert abs(np.linalg.svd(tp.T.toarray(), compute_uv=False)[0] - 1.0) < 1e-13
    op = toan_tu_ca(tp)
    assert np.abs(op.matvec(tp.sc)).max() < 1e-15
    assert np.abs(op.rmatvec(tp.sr)).max() < 1e-15


def test_hang_cot_khong():
    F = _dem_ngau_nhien().tolil()
    F[3, :] = 0
    F[:, 5] = 0
    F = F.tocsr()
    Sd = ma_tran_ca_dac(F)
    assert np.all(np.isfinite(Sd)) and np.all(Sd[3] == 0) and np.all(Sd[:, 5] == 0)
    op = toan_tu_ca(thanh_phan_ca(F))
    assert np.abs(op.matmat(np.eye(F.shape[1])) - Sd).max() < 1e-12


def test_F_am_hoac_bang_khong_bao_loi():
    with pytest.raises(ValueError):
        thanh_phan_ca(-F_TAY)
    with pytest.raises(ValueError):
        thanh_phan_ca(np.zeros((2, 2)))


@pytest.mark.parametrize("hinh", [(150, 90), (90, 150)])
def test_S2_tren_toan_tu_bang_S0(hinh):
    """20 giá trị kỳ dị của S2 (qua toán tử, không dựng S) trùng LAPACK trên S đặc."""
    F = _dem_ngau_nhien(*hinh)
    ca = CA.hoc(F, 20, tol=1e-12)
    s_dac = np.linalg.svd(ma_tran_ca_dac(F), compute_uv=False)[:20]
    assert np.abs(ca.s - s_dac).max() < 1e-12
    assert ca.s[0] < 1.0      # nghiệm tầm thường (σ = 1 của T) không còn


def test_cong_thuc_chuyen_tai_lieu_kho():
    """Chiếu hồ sơ của chính tài liệu i như một truy vấn cho lại toạ độ chính D_r^{-1/2}U_kΣ_k của nó."""
    F = _dem_ngau_nhien()
    for tt in ("S0", "S2"):
        ca = CA.hoc(F, 15, thuat_toan=tt, tol=1e-12)
        assert np.abs(ca.chieu_truy_van(F) - ca.toa_do_tai_lieu()).max() < 1e-10
        assert np.allclose(np.diag(ca.diem(F)), 1.0, atol=1e-10)
        # √cᵀV_k = 0: các vector kỳ dị phải trực giao với nghiệm tầm thường.
        assert np.abs(np.sqrt(thanh_phan_ca(F).c) @ ca.V).max() < 1e-12


def test_truy_van_chi_phu_thuoc_ho_so():
    """Nhân q với hằng số dương không đổi f_q (truy vấn dùng hồ sơ q/Σq); dạng thưa và đặc cho cùng kết quả."""
    F = _dem_ngau_nhien()
    ca = CA.hoc(F, 10, thuat_toan="S0")
    q = np.zeros((2, F.shape[1]))
    q[0, [1, 4, 7]] = [1, 2, 1]
    q[1, [3]] = 1
    assert np.allclose(ca.chieu_truy_van(q), ca.chieu_truy_van(3 * q), atol=1e-15)
    assert np.allclose(ca.diem(q), ca.diem(sp.csr_matrix(q)), atol=1e-14)


def test_cosine_bang_cong_thuc():
    F = _dem_ngau_nhien()
    ca = CA.hoc(F, 12, thuat_toan="S0")
    q = np.random.default_rng(2).integers(0, 2, (4, F.shape[1])).astype(float)
    f = (q / q.sum(1, keepdims=True)) @ (ca.V / np.sqrt(thanh_phan_ca(F).c)[:, None])
    D = ca.toa_do_tai_lieu()
    cos = (f @ D.T) / np.outer(np.linalg.norm(f, axis=1), np.linalg.norm(D, axis=1))
    assert np.abs(ca.diem(q) - cos).max() < 1e-12


def test_truy_van_rong():
    F = _dem_ngau_nhien()
    ca = CA.hoc(F, 10, thuat_toan="S0")
    q = np.zeros((2, F.shape[1]))
    q[1, 2] = 1
    rong = ca.truy_van_rong(q)
    assert rong.tolist() == [True, False]
    S = ca.diem(q)
    assert np.all(S[0] == 0) and np.all(np.isfinite(S))


def test_cat_k_bang_tinh_lai():
    F = _dem_ngau_nhien()
    lon = CA.hoc(F, 30, tol=1e-12)
    nho = CA.hoc(F, 10, tol=1e-12)
    assert np.abs(lon.cat(10).s - nho.s).max() < 1e-12
    q = F[:5]
    assert np.abs(lon.cat(10).diem(q) - nho.diem(q)).max() < 1e-8


def test_dem_phep_nhan_qua_toan_tu():
    """S2 chỉ gọi matvec/rmatvec của toán tử CA (không dựng S): đếm được số lần nhân."""
    F = _dem_ngau_nhien()
    op, dem = sv.dem_phep_nhan(toan_tu_ca(thanh_phan_ca(F)))
    r = sv.golub_kahan_lanczos(op, 5, tol=1e-10)
    assert dem.cot_A + dem.cot_At == r.so_lan_nhan > 0
