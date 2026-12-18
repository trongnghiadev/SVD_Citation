"""Kiểm tra src/ma_tran_103gb.py (N9): bung khối, tích cộng dồn theo khối, A_đủᵀA_đủ = AᵀCA, cùng σ giữa bản
gộp có trọng số và bản không gộp, đếm từ hiếm theo DOI, lọc trùng DOI ở top 10, đọc Parquet."""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import scipy.sparse as sp

from src.ma_tran_103gb import (
    DuLieuGop,
    bung_khoi,
    cac_khoi,
    chon_truy_van,
    cos_goc_nho_nhat,
    df_theo_doi,
    doc_parquet,
    dung_ma_tran,
    gram_gop,
    gram_khong_gop,
    kich_thuoc_csr,
    lech_sigma,
    ma_tran_khoi_tao,
    nhan_can_c,
    sin_goc_lon_nhat,
    so_top10,
    svd_ngau_nhien_gram,
    top10_loc_trung_doi,
    xep_hang_loc_trung_doi,
    trong_so_dong,
)


def ma_tran_nho(m=40, n=25, seed=0, mat_do=0.2):
    rng = np.random.default_rng(seed)
    A = sp.random(m, n, density=mat_do, random_state=rng, format="csr")
    A.data += 0.1
    c = rng.integers(1, 9, size=m)
    return A.tocsr(), c


def bung_het(A, c):
    return A[np.repeat(np.arange(A.shape[0]), c)]


# --------------------------------------------------------------------------- khối

@pytest.mark.parametrize("so_dong", [1, 5, 17, 10_000])
def test_cac_khoi_phu_kin_va_khong_vuot(so_dong):
    c = np.array([3, 1, 7, 2, 2, 9, 1, 1, 4])
    khoi = list(cac_khoi(c, so_dong))
    assert khoi[0][0] == 0 and khoi[-1][1] == len(c)
    assert all(a[1] == b[0] for a, b in zip(khoi, khoi[1:]))      # liền nhau, không chồng
    for i, j in khoi:
        assert j > i
        assert c[i:j].sum() <= so_dong or j == i + 1               # chỉ vượt khi một hàng đã quá ngưỡng


def test_cac_khoi_tham_so_sai():
    with pytest.raises(ValueError):
        list(cac_khoi(np.array([1, 2]), 0))


def test_bung_khoi_dung_so_dong_va_noi_dung():
    A, c = ma_tran_nho()
    D = bung_het(A, c)
    ghep = sp.vstack([bung_khoi(A, c, i, j) for i, j in cac_khoi(c, 11)]).tocsr()
    assert ghep.shape == (c.sum(), A.shape[1])
    assert abs(ghep - D).max() == 0


@pytest.mark.parametrize("so_dong", [1, 7, 50, 10_000])
def test_tich_cong_don_theo_khoi_bang_tich_truc_tiep(so_dong):
    A, c = ma_tran_nho(seed=1)
    Q = np.random.default_rng(2).standard_normal((A.shape[1], 6))
    D = bung_het(A, c)
    dem = []
    R = gram_khong_gop(A, c, Q, so_dong, theo_doi=lambda b, d: dem.append((b, d)))
    np.testing.assert_allclose(R, D.T @ (D @ Q), rtol=1e-13, atol=1e-12)
    assert dem[-1][1] == c.sum() and dem[-1][0] == len(list(cac_khoi(c, so_dong)))


def test_gram_bung_bang_gram_co_trong_so():
    """A_đủᵀA_đủ = AᵀCA = WᵀW với W = C^{1/2}A (kiểm bằng số, đề cương 3.7)."""
    A, c = ma_tran_nho(seed=3)
    D = bung_het(A, c)
    G1 = (D.T @ D).toarray()
    G2 = (A.T @ sp.diags(c.astype(float)) @ A).toarray()
    W = nhan_can_c(A, c)
    np.testing.assert_allclose(G1, G2, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(G1, (W.T @ W).toarray(), rtol=1e-13, atol=1e-13)
    Q = np.eye(A.shape[1])
    np.testing.assert_allclose(gram_gop(W)(Q), G1, rtol=1e-13, atol=1e-13)


def test_c_mu_mot_phan_hai_cho_cung_sigma_voi_ma_tran_bung():
    A, c = ma_tran_nho(seed=4)
    s_bung = np.linalg.svd(bung_het(A, c).toarray(), compute_uv=False)
    s_gop = np.linalg.svd(nhan_can_c(A, c).toarray(), compute_uv=False)
    np.testing.assert_allclose(s_gop, s_bung, rtol=1e-12)


# --------------------------------------------------------------------------- thuật toán dùng chung

def test_khoi_tao_giong_nhau_theo_seed():
    Q1, Q2 = ma_tran_khoi_tao(30, 5, 1), ma_tran_khoi_tao(30, 5, 1)
    assert np.array_equal(Q1, Q2)
    np.testing.assert_allclose(Q1.T @ Q1, np.eye(5), atol=1e-14)
    assert not np.array_equal(Q1, ma_tran_khoi_tao(30, 5, 2))


def test_svd_gram_gop_va_khong_gop_cung_ket_qua():
    A, c = ma_tran_nho(m=60, n=30, seed=5, mat_do=0.3)
    k = 5
    r1 = svd_ngau_nhien_gram(gram_gop(nhan_can_c(A, c)), A.shape[1], k, p=5, q=2, seed=1)
    r2 = svd_ngau_nhien_gram(lambda Q: gram_khong_gop(A, c, Q, 13), A.shape[1], k, p=5, q=2, seed=1)
    assert r1.so_lan_gram == r2.so_lan_gram == 3 and r1.l == 10
    assert lech_sigma(r1.s, r2.s) < 1e-12
    assert cos_goc_nho_nhat(r1.V, r2.V) > 1 - 1e-12


def test_svd_gram_dung_khi_du_chieu():
    """l = n thì không gian con là toàn bộ R^n: σ phải đúng bằng SVD đặc (không gộp)."""
    A, c = ma_tran_nho(m=50, n=12, seed=6, mat_do=0.4)
    s_dung = np.linalg.svd(bung_het(A, c).toarray(), compute_uv=False)
    r = svd_ngau_nhien_gram(lambda Q: gram_khong_gop(A, c, Q, 9), 12, 4, p=8, q=0, seed=0)
    np.testing.assert_allclose(r.s, s_dung[:4], rtol=1e-10)
    np.testing.assert_allclose(r.V.T @ r.V, np.eye(4), atol=1e-12)


def test_svd_gram_tham_so_sai():
    with pytest.raises(ValueError):
        svd_ngau_nhien_gram(lambda Q: Q, 10, 0)
    with pytest.raises(ValueError):
        svd_ngau_nhien_gram(lambda Q: Q, 10, 5, p=6)


def test_lech_sigma_va_cos_goc():
    assert lech_sigma(np.array([2.0, 1.0]), np.array([2.0, 1.0])) == 0
    assert abs(lech_sigma(np.array([2.0, 1.1]), np.array([2.0, 1.0])) - 0.1) < 1e-12
    V = np.linalg.qr(np.random.default_rng(0).standard_normal((8, 3)))[0]
    assert abs(cos_goc_nho_nhat(V, V @ np.diag([1, -1, 1])) - 1) < 1e-12   # đổi dấu cột: cùng không gian
    E = np.eye(8)
    assert cos_goc_nho_nhat(E[:, :2], E[:, 1:3]) < 1e-12


# --------------------------------------------------------------------------- dựng ma trận

def test_df_theo_doi_khong_theo_dong():
    # từ 0 có ở 3 hàng nhưng chỉ 1 DOI; từ 1 ở 2 DOI
    N = sp.csr_matrix(np.array([[1, 1], [2, 0], [1, 0], [0, 1]], dtype=float))
    doi = np.array(["a", "a", "a", "b"], dtype=object)
    assert df_theo_doi(N, doi).tolist() == [1, 2]


def test_trong_so_dong_bang_tf_idf_tren_ma_tran_bung():
    """Trọng số tính trên hàng gộp (idf theo số dòng) = tf×idf tính thẳng trên D-đủ, hàng lặp c lần."""
    rng = np.random.default_rng(7)
    N = sp.random(15, 8, density=0.4, random_state=rng, format="csr")
    N.data = rng.integers(1, 4, N.nnz).astype(float)
    N = N[np.flatnonzero(N.getnnz(axis=1))].tocsr()
    c = rng.integers(1, 6, N.shape[0])
    A = trong_so_dong(N, c)
    D = bung_het(N, c).toarray()
    df = (D > 0).sum(0)
    idf = np.log(D.shape[0] / np.maximum(df, 1))
    T = np.where(D > 0, 1 + np.log(np.where(D > 0, D, 1)), 0) * idf
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    np.testing.assert_allclose(bung_het(A, c).toarray(), T, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(np.asarray(A.multiply(A).sum(1)).ravel(), 1, rtol=1e-13)


def du_lieu_vi_du():
    # 12 DOI; "magnet" có ở 1 DOI nhưng 1.500 dòng (phải bị bỏ vì đếm theo DOI); "the" là stop word.
    tieu_de, doi, c = [], [], []
    hat = ["photon", "neutron", "proton", "electron", "muon", "pion"]   # mỗi từ ở đúng 2 DOI
    for i in range(12):
        tieu_de.append(f"quantum spin chain {hat[i // 2]} {'graphene' if i < 2 else ''}")
        doi.append(f"10.1/{i:02d}")
        c.append(1)
    tieu_de.append("the magnet")
    doi.append("10.1/00")
    c.append(1500)
    tieu_de.append("graphene spin")
    doi.append("10.1/01")
    c.append(3)
    return DuLieuGop(np.array(doi, dtype=object), np.zeros(len(doi), dtype=np.int64), tieu_de,
                     np.array(c, dtype=np.int64), {"so_bo_doi_loai_tieu_de": len(doi)})


def test_dung_ma_tran_dem_tu_hiem_theo_doi():
    M = dung_ma_tran(du_lieu_vi_du(), ti_le_df_toi_da=0.5)
    tu = M.tu.tolist()
    assert "magnet" not in tu                    # 1 DOI dù 1.500 dòng
    assert "graphen" in tu                       # 2 DOI
    assert "the" not in tu
    assert "quantum" not in tu and "spin" not in tu   # có ở > 50% số DOI
    assert tu == sorted(tu)
    assert M.thong_ke["so_hang_bi_bo"] == 1      # "the magnet" không còn từ nào
    assert M.A.shape[0] == len(M.c) == len(M.doi) == 13
    assert M.thong_ke["dong_khong_gop"] == 15
    nz = np.diff(M.A.indptr)
    assert M.thong_ke["nnz_khong_gop"] == int((nz * M.c).sum())


def test_kich_thuoc_csr():
    assert kich_thuoc_csr(2, 3) == 3 * 12 + 3 * 8


def test_doc_parquet_gop_giua_cac_file_va_sap(tmp_path):
    def ghi(ten, hang, so_dong):
        t = pa.table({"doi": [h[0] for h in hang], "loai": pa.array([h[1] for h in hang], pa.int8()),
                      "title": [h[2] for h in hang], "so_ban_sao": pa.array([h[3] for h in hang], pa.int32())})
        pq.write_table(t.replace_schema_metadata({"so_dong": str(so_dong)}), tmp_path / ten)
    ghi("phan_001.parquet", [("10.1/b", 3, "beta", 4), ("10.1/a", 3, "alpha", 2)], 10)
    ghi("phan_002.parquet", [("10.1/a", 3, "alpha", 5), ("10.1/a", 22, "alpha", 1), ("10.1/a", 3, "alpha x", 1)], 9)
    d = doc_parquet(str(tmp_path))
    assert d.doi.tolist() == ["10.1/a"] * 3 + ["10.1/b"]
    assert d.loai.tolist() == [22, 3, 3, 3]          # sắp theo str(loai): "22" < "3"
    assert d.tieu_de == ["alpha", "alpha", "alpha x", "beta"]
    assert d.c.tolist() == [1, 7, 1, 4]
    assert d.thong_ke == {"so_file": 2, "tong_dong_csv": 19, "dong_co_tieu_de": 13, "doi_co_tieu_de": 2,
                          "so_bo_doi_loai_tieu_de": 4}
    assert doc_parquet(str(tmp_path), so_file=1).thong_ke["so_file"] == 1
    with pytest.raises(FileNotFoundError):
        doc_parquet(str(tmp_path / "khong_co"))


# --------------------------------------------------------------------------- top 10

def test_top10_loc_trung_doi_va_bo_chinh_no():
    # 6 hàng, hàng 0 và 1 cùng DOI "x"; hàng 2, 3 cùng DOI "y" (bản sao); truy vấn là hàng 0
    A = sp.csr_matrix(np.array([[1, 0], [1, 0.01], [1, 0.02], [1, 0.02], [1, 0.5], [0, 1]], dtype=float))
    doi = np.array(["x", "x", "y", "y", "z", "w"], dtype=object)
    L = top10_loc_trung_doi(A, np.eye(2), doi, np.array([0]), top=3, ung_vien=2)
    assert L == [["y", "z", "w"]]                 # không có "x" (chính nó), "y" một lần; thiếu ứng viên thì sắp hết
    L2 = top10_loc_trung_doi(A, np.eye(2), doi, np.array([0, 5]), top=10, lo=1)
    assert L2[0] == ["y", "z", "w"] and L2[1][0] == "z"


def test_so_top10_va_chon_truy_van():
    a = [["1", "2"], ["3", "4"], ["5", "6"]]
    b = [["2", "1"], ["3", "4"], ["5", "7"]]
    r = so_top10(a, b)
    assert r["cung_tap"] == 2 and r["cung_thu_tu"] == 1 and abs(r["so_bai_chung_trung_binh"] - 5 / 3) < 1e-12
    q = chon_truy_van(100, 10, seed=6)
    assert len(set(q.tolist())) == 10 and np.array_equal(q, chon_truy_van(100, 10, seed=6))


def xep_hang_sap_toan_bo(r, doi, qi, top):
    """Tham chiếu: sắp toàn bộ theo (điểm giảm, chỉ số tăng), lọc trùng DOI."""
    o = np.lexsort((np.arange(len(r)), -r))
    L, da = [], {doi[qi]}
    for j in o:
        if doi[j] not in da:
            da.add(doi[j])
            L.append((doi[j], float(r[j]), int(j)))
            if len(L) == top:
                break
    return L


def test_xep_hang_nhom_hoa_lon_hon_so_ung_vien():
    """Nhóm 50 hàng cùng điểm cao nhất, chỉ 5 ứng viên: thứ tự phải giống sắp toàn bộ (hoà xếp theo chỉ số
    hàng), kể cả hàng hoà nằm cuối mảng."""
    rng = np.random.default_rng(0)
    n = 400
    r = rng.uniform(0, 0.5, n)
    hoa = rng.choice(n, 50, replace=False)
    r[hoa] = 0.9
    doi = np.array([f"d{i // 2}" for i in range(n)], dtype=object)   # mỗi DOI 2 hàng
    for qi in (0, int(hoa[3]), n - 1):
        for uv in (5, 11, 60, n):
            assert xep_hang_loc_trung_doi(r, doi, qi, 10, uv) == xep_hang_sap_toan_bo(r, doi, qi, 10)
    L = xep_hang_loc_trung_doi(r, doi, 0, 10, 5)
    assert [x[2] for x in L] == sorted(x[2] for x in L)           # trong nhóm hoà: chỉ số tăng


def test_xep_hang_ngau_nhien_nhieu_hoa_va_thieu_bai():
    rng = np.random.default_rng(1)
    for lan in range(20):
        n = int(rng.integers(20, 200))
        r = rng.integers(0, 6, n).astype(float) / 5          # rất nhiều hoà
        doi = rng.integers(0, max(3, n // 4), n).astype(str).astype(object)
        qi = int(rng.integers(n))
        uv = int(rng.integers(1, 30))
        assert xep_hang_loc_trung_doi(r, doi, qi, 10, uv) == xep_hang_sap_toan_bo(r, doi, qi, 10)


def test_sin_goc_lon_nhat():
    rng = np.random.default_rng(2)
    V = np.linalg.qr(rng.standard_normal((30, 4)))[0]
    assert sin_goc_lon_nhat(V, V @ np.diag([1, -1, 1, -1])) < 1e-14
    t = 1e-10                                            # góc nhỏ: cosin = 1 trong float64, sin vẫn thấy
    W = V.copy()
    W[:, 0] = np.cos(t) * V[:, 0] + np.sin(t) * np.linalg.qr(np.c_[V, rng.standard_normal(30)])[0][:, 4]
    assert 1 - cos_goc_nho_nhat(V, W) < 1e-15                # cosin không phân biệt được góc 1e-10
    assert abs(sin_goc_lon_nhat(V, W) - t) < 1e-15
