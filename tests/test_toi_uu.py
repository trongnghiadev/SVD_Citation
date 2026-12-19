"""Kiểm tra src/toi_uu.py: hướng 3 (JL, lấy mẫu + folding-in), hướng 4 (theo lô, top k, CholeskyQR2, TSQR),
N10 (SpMM, Frequent Directions)."""
import numpy as np
import pytest
import scipy.sparse as sp

from src import svd as sv
from src import toi_uu as tu
from src.evaluation import khoa_hoa_ngau_nhien
from src.retrieval import LSA, top_k


def _ma_tran_thua(m=300, n=200, mat_do=0.05, seed=0):
    A = sp.random(m, n, density=mat_do, random_state=seed, format="csr")
    A.data = np.abs(A.data) + 0.1
    return A


def _truy_van(m=300, nq=7, seed=1):
    Q = sp.random(m, nq, density=0.03, random_state=seed, format="csc")
    Q = Q.tolil()
    Q[:, 0] = 0          # truy vấn rỗng
    return Q.tocsr()


# --------------------------------------------------------------------------- hướng 3

def test_jl_giu_cosine_khi_d_lon():
    A = _ma_tran_thua()
    Aq = _truy_van()
    jl = tu.ChieuJL.hoc(A, 4000, seed=0)
    S = jl.diem(Aq)
    An = A.toarray() / np.linalg.norm(A.toarray(), axis=0)
    Qd = Aq.toarray()
    nq = np.linalg.norm(Qd, axis=0)
    T1 = (Qd / np.where(nq > 0, nq, 1)).T @ An
    assert S.shape == (7, 200)
    assert np.all(S[0] == 0) and jl.truy_van_rong(Aq)[0] and not jl.truy_van_rong(Aq)[1:].any()
    assert np.abs(S[1:] - T1[1:]).max() < 0.1          # sai số JL cỡ 1/sqrt(d)


def test_jl_tai_lap_va_ty_le():
    R1, R2 = tu.ma_tran_jl(50, 10, 3), tu.ma_tran_jl(50, 10, 3)
    assert np.array_equal(R1, R2)
    R = tu.ma_tran_jl(2000, 400, 0)
    assert abs(np.mean(np.sum(R ** 2, axis=1)) - 1) < 0.02


def test_chon_mau():
    c = tu.chon_mau(100, 30, 5)
    assert len(set(c.tolist())) == 30 and np.all(np.diff(c) > 0) and c.max() < 100
    assert np.array_equal(c, tu.chon_mau(100, 30, 5))
    with pytest.raises(ValueError):
        tu.chon_mau(10, 11, 0)


def test_lay_mau_toan_bo_bang_lsa_day_du():
    A = _ma_tran_thua()
    Aq = _truy_van()
    l_mau, tt = tu.lsa_lay_mau(A, 10, A.shape[1], seed=0)
    l_du = LSA.hoc(A, 10, thuat_toan="S0")
    assert np.allclose(l_mau.s, l_du.s, rtol=1e-8)
    assert np.allclose(l_mau.diem(Aq), l_du.diem(Aq), atol=1e-7)
    assert tt["so_mau"] == 200


def test_lay_mau_folding_in_cho_lai_toa_do_trong_mau():
    A = _ma_tran_thua()
    l_mau, tt = tu.lsa_lay_mau(A, 8, 120, seed=2)
    cot = tu.chon_mau(200, 120, 2)
    r = sv.s0_tham_chieu(A[:, cot])
    # V của tài liệu trong mẫu = vector kỳ dị phải của A_S (sai khác dấu từng cột)
    W = r[2][:8].T
    dau = np.sign(np.sum(l_mau.V[cot] * W, axis=0))
    assert np.allclose(l_mau.V[cot], W * dau, atol=1e-7)


def test_nang_luong_va_vuot_toi_uu():
    A = _ma_tran_thua()
    U, s, _ = sv.s0_tham_chieu(A)
    fro2 = sv.frobenius_binh_phuong(A)
    e = tu.nang_luong_chieu(A, U[:, :10])
    assert np.isclose(e, np.sum(s[:10] ** 2))
    assert abs(tu.do_vuot_toi_uu_chieu(fro2, e, s[:10])) < 1e-10
    Ux = np.linalg.qr(U[:, :10] + 0.1 * np.random.default_rng(0).standard_normal(U[:, :10].shape))[0]
    assert tu.do_vuot_toi_uu_chieu(fro2, tu.nang_luong_chieu(A, Ux), s[:10]) > 0


# --------------------------------------------------------------------------- hướng 4

def test_theo_lo_bang_tung_truy_van_bang_lsa():
    A = _ma_tran_thua()
    Aq = _truy_van()
    l = LSA.hoc(A, 12, thuat_toan="S0")
    D = tu.toa_do_lsa(l.U, l.s, l.V)
    S1 = tu.diem_lsa_tung_truy_van(l.U, D, Aq)
    S2 = tu.diem_lsa_theo_lo(l.U, D, Aq)
    assert np.allclose(S1, S2, atol=1e-12)
    assert np.allclose(S2, l.diem(Aq), atol=1e-12)
    assert np.all(S1[0] == 0)


def test_sap_xep_day_du_bang_argpartition_ca_khi_hoa():
    rng = np.random.default_rng(0)
    S = np.round(rng.random((20, 500)), 2)        # nhiều điểm hoà
    S[3] = 0.0                                     # hàng toàn 0
    kh = khoa_hoa_ngau_nhien(500)
    assert np.array_equal(tu.top_k_sap_xep_day_du(S, 100, kh), top_k(S, 100, kh))


def test_cholesky_qr2_dieu_kien_tot():
    Y = np.random.default_rng(0).standard_normal((3000, 40))
    r = tu.cholesky_qr2(Y)
    assert r.cach == "cholesky_qr2" and r.ly_do is None
    assert tu.mat_truc_giao(r.Q) < 1e-14
    assert np.allclose(r.Q @ r.R, Y, atol=1e-12 * np.abs(Y).max())
    assert np.allclose(np.tril(r.R, -1), 0)


def test_cholesky_qr2_quay_ve_khi_dieu_kien_xau():
    Y = np.random.default_rng(0).standard_normal((3000, 40))
    Yx = tu.ma_tran_so_dieu_kien(Y, 1e10)
    assert np.linalg.cond(Yx) > 1e9
    r = tu.cholesky_qr2(Yx)
    assert r.cach == "householder_quay_ve" and r.ly_do in ("cholesky_that_bai", "mat_truc_giao")
    assert tu.mat_truc_giao(r.Q) < 1e-12                       # đề cương 5.5
    assert np.allclose(r.Q @ r.R, Yx, atol=1e-12 * np.abs(Yx).max())


def test_cholesky_qr2_khong_quay_ve_bao_loi_hoac_danh_dau():
    Y = np.random.default_rng(0).standard_normal((3000, 40))
    Yx = tu.ma_tran_so_dieu_kien(Y, 1e12)
    try:
        r = tu.cholesky_qr2(Yx, quay_ve=False)
    except np.linalg.LinAlgError:
        return
    assert r.ly_do == "mat_truc_giao" and r.mat_truc_giao_cqr2 > 1e-12


def test_tsqr():
    X = np.random.default_rng(1).standard_normal((4000, 30))
    Q, R = tu.tsqr(X, so_khoi=8)
    assert Q.shape == (4000, 30) and tu.mat_truc_giao(Q) < 1e-13
    assert np.allclose(Q @ R, X, atol=1e-11)
    with pytest.raises(ValueError):
        tu.tsqr(X[:100], so_khoi=8)


def test_svd_ngau_nhien_qr_householder_trung_s3():
    A = _ma_tran_thua(400, 300, 0.05)
    r0 = sv.svd_ngau_nhien(A, 10, p=10, q=2, seed=3)
    r1, dem = tu.svd_ngau_nhien_qr(A, 10, p=10, q=2, seed=3, qr="householder")
    assert np.allclose(r0.s, r1.s, rtol=1e-13)
    assert dem["so_qr"] == 2 * 2 + 2 and r1.so_cot_nhan == r0.so_cot_nhan
    r2, dem2 = tu.svd_ngau_nhien_qr(A, 10, p=10, q=2, seed=3, qr="cholesky_qr2")
    assert np.allclose(r0.s, r2.s, rtol=1e-10) and dem2["quay_ve"] == 0
    with pytest.raises(ValueError):
        tu.svd_ngau_nhien_qr(A, 10, qr="gram")


# --------------------------------------------------------------------------- N10

def test_nhan_tung_cot_va_chia_luong():
    from concurrent.futures import ThreadPoolExecutor
    A = _ma_tran_thua(500, 300, 0.02)
    X = np.asfortranarray(np.random.default_rng(0).standard_normal((300, 12)))
    assert np.allclose(tu.nhan_tung_cot(A, X), A @ X)
    with ThreadPoolExecutor(3) as ex:
        assert np.allclose(tu.nhan_chia_luong(tu.chia_hang(A, 3), X, ex), A @ X)


def test_frequent_directions_cam_ket_sai_so():
    A = _ma_tran_thua(600, 80, 0.1, seed=4)      # n × m, hàng là tài liệu
    l, k = 30, 10
    r = tu.frequent_directions(A, l)
    Ad = A.toarray()
    E = Ad.T @ Ad - r.B.T @ r.B
    s = np.linalg.svd(Ad, compute_uv=False)
    ev = np.linalg.eigvalsh(E)
    assert ev.min() > -1e-8 * s[0] ** 2                     # AᵀA − BᵀB nửa xác định dương
    assert ev.max() <= np.sum(s[k:] ** 2) / (l - k) + 1e-8   # cận của Ghashami và cộng sự
    assert r.B.shape == (l, 80)
    G = r.B @ r.B.T
    assert np.allclose(G - np.diag(np.diag(G)), 0, atol=1e-8 * s[0] ** 2)   # hàng trực giao


def test_frequent_directions_hang_thap_la_chinh_xac():
    rng = np.random.default_rng(0)
    A = sp.csr_matrix(rng.standard_normal((500, 6)) @ rng.standard_normal((6, 50)))
    r = tu.frequent_directions(A, 10, khoi=37)
    U, s, Vt = tu.rayleigh_ritz_hang(A, r.B, 6)
    s0 = np.linalg.svd(A.toarray(), compute_uv=False)[:6]
    assert np.allclose(s, s0, rtol=1e-9)
    assert np.allclose((U * s) @ Vt, A.toarray(), atol=1e-8)


def test_rayleigh_ritz_sai_so_bang_fro2_tru_tong_sigma2_va_khac_phep_chieu():
    """Sai số của xấp xỉ Rayleigh–Ritz :math:`X=U_k\\Sigma_k(PW_k)^T` là :math:`\\|A\\|_F^2-\\sum\\sigma_k^2`
    (cách đo ``vuot_rr``); phép chiếu :math:`U_kU_k^TA` có sai số nhỏ hơn hoặc bằng (không thay được cho nhau)."""
    A = _ma_tran_thua(800, 120, 0.08, seed=5)
    Ad = A.toarray()
    r = tu.frequent_directions(A, 30)
    U, s, Vt = tu.rayleigh_ritz_hang(A, r.B, 10)
    fro2 = float(np.sum(Ad ** 2))
    loi_rr = float(np.sum((Ad - (U * s) @ Vt) ** 2))
    assert np.isclose(loi_rr, fro2 - np.sum(s ** 2), rtol=1e-10)
    loi_chieu = fro2 - tu.nang_luong_chieu(A, U)
    assert np.isclose(loi_chieu, float(np.sum((Ad - U @ (U.T @ Ad)) ** 2)), rtol=1e-10)
    assert loi_chieu <= loi_rr * (1 + 1e-12)
