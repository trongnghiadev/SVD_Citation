"""Kiểm tra src/bam_tu.py: nhớ đệm stemming và feature hashing (N4, hướng 5)."""
import importlib.util

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.feature_extraction import FeatureHasher

from src import bam_tu as bt
from src import preprocess as pp
from src.retrieval import diem_bm25, diem_tf_idf, truy_van_rong
from src.weighting import BM25, TfIdf, dem_tf

VAN_BAN = ["Superconductivity in copper oxides", "Copper oxide superconductors and superconducting films",
           "Treatment of heart attack in diabetic patients", "Diabetic patients: treatments and outcomes",
           "Über die Messung der Größe", "The running runners ran running races"]
TU = [pp.tien_xu_ly(s) for s in VAN_BAN]
TV = sorted({w for x in TU for w in x})


# ---------------------------------------------------------------------------- stemming

def test_co_dem_va_khong_dem_cung_chuoi():
    token = [w for s in VAN_BAN for w in pp.tach_tu(s)] * 3
    a, b = bt.goc_tung_token(token), bt.goc_co_dem(token)
    assert a == b and len(a) == len(token)
    tt = pp.goc_tu.cache_info()
    assert tt.misses == len(set(token)) and tt.hits == len(token) - len(set(token))


def test_xoa_dem():
    token = ["running", "running"]
    bt.goc_co_dem(token)
    bt.goc_co_dem(token, xoa_dem=False)
    assert pp.goc_tu.cache_info().misses == 1 and pp.goc_tu.cache_info().hits == 3


def test_khong_dem_cho_cung_ket_qua_va_tra_lai_ham_cu():
    cu = pp.goc_tu
    pp.goc_tu.cache_clear()
    with bt.khong_dem():
        tu = [pp.tien_xu_ly(s) for s in VAN_BAN]
        assert pp.goc_tu is not cu
    assert pp.goc_tu is cu and cu.cache_info().misses == 0
    assert tu == TU
    with pytest.raises(ZeroDivisionError):
        with bt.khong_dem():
            1 / 0
    assert pp.goc_tu is cu


# ---------------------------------------------------------------------------- hàm băm

@pytest.mark.parametrize("so_o", [4, 64, 2 ** 14])
def test_trung_feature_hasher_cua_sklearn_o_seed_0(so_o):
    H = FeatureHasher(n_features=so_o, input_type="string", alternate_sign=False).transform(TU).T.tocsr()
    X = dem_tf(TU, bt.BangBam(so_o, 0), so_o)
    assert abs(H - X).max() == 0


def test_o_bam_trong_khoang_tai_lap_va_doi_theo_seed():
    o = [[bt.o_bam(w, 1024, s) for w in TV] for s in (0, 0, 1)]
    assert o[0] == o[1] != o[2]
    assert all(0 <= x < 1024 for x in o[0] + o[2])
    assert bt.BangBam(1024, 1).get("từ không có trong kho") is not None
    with pytest.raises(ValueError):
        bt.BangBam(0)


@pytest.mark.parametrize("seed", [0, 3])
def test_ma_tran_bam_bang_bam_truc_tiep(seed):
    X = dem_tf(TU, {w: i for i, w in enumerate(TV)}, len(TV))
    P = bt.ma_tran_bam(TV, 8, seed)
    assert np.all(np.asarray(P.sum(axis=0)) == 1)
    Xh = dem_tf(TU, bt.BangBam(8, seed), 8)
    assert abs(P @ X - Xh).max() == 0
    X2 = bt.dem_tf_bam(TU + [[]], 8, seed)
    assert X2.shape == (8, len(TU) + 1) and abs(X2[:, :-1] - Xh).max() == 0 and X2[:, -1].nnz == 0
    assert np.allclose(Xh.sum(axis=0), X.sum(axis=0))          # độ dài tài liệu không đổi


def test_thong_ke_va_cham():
    tk = bt.thong_ke_va_cham(TV, 1, dem=np.ones(len(TV)))
    assert tk["ti_le_tu_va_cham"] == tk["ti_le_token_va_cham"] == tk["ky_vong"] == 1.0
    assert tk["so_tu_nhieu_nhat_mot_o"] == len(TV) and tk["so_o_dung"] == 1
    tu = [f"tu{i}" for i in range(4000)]
    tk = bt.thong_ke_va_cham(tu, 4096, seed=2)
    assert abs(tk["ti_le_tu_va_cham"] - tk["ky_vong"]) < 0.03     # phân bố gần đều
    o = [bt.o_bam(w, 4096, 2) for w in tu]
    assert tk["ti_le_tu_va_cham"] == np.mean([o.count(x) > 1 for x in o])


def test_co_dau_lam_hong_tf():
    """Lý do dùng bản không dấu: có dấu thì tf của ô có thể âm hoặc bằng 0 dù từ có mặt."""
    H = FeatureHasher(n_features=4, input_type="string", alternate_sign=True).transform(TU).toarray()
    K = FeatureHasher(n_features=4, input_type="string", alternate_sign=False).transform(TU).toarray()
    assert (H < 0).any() and ((H == 0) & (K > 0)).any() and (K >= 0).all()


# ---------------------------------------------------------------------------- mô hình trên các ô

def _khong_va_cham(so_o=2 ** 20):
    for s in range(20):
        if bt.thong_ke_va_cham(TV, so_o, s)["ti_le_tu_va_cham"] == 0:
            return so_o, s
    raise AssertionError


def test_khong_va_cham_thi_diem_bang_tu_dien():
    so_o, s = _khong_va_cham()
    a, b = TfIdf().hoc(TU, TV), bt.TfIdfBam().hoc(TU, so_o, s)
    q = [["copper", "oxid"], ["patient"], []]
    assert np.allclose(diem_tf_idf(a, q), diem_tf_idf(b, q), atol=1e-14)
    wa, wb = BM25.tu_tf_idf(a, 0.9, 0.75), BM25.tu_tf_idf(b, 0.9, 0.75)
    assert np.allclose(diem_bm25(wa, q), diem_bm25(wb, q), atol=1e-13)
    assert truy_van_rong(b, q).tolist() == [False, False, True] == truy_van_rong(wb, q).tolist()


@pytest.mark.parametrize("seed", [1, 3])
def test_diem_khi_co_va_cham_va_seed_khac_0(seed):
    """Truy vấn phải băm bằng **cùng seed** với kho. Đối chứng: thay mỗi từ bằng tên ô của nó rồi dùng từ điển thường
    trên các tên ô; điểm phải trùng cả khi có va chạm."""
    so_o = 8
    q = [["copper", "oxid"], ["patient", "treatment", "heart"], ["superconduct"], ["run", "tu-khong-co-trong-kho"]]

    def ten_o(ds):
        return [[f"o{bt.o_bam(w, so_o, seed)}" for w in x] for x in ds]

    assert bt.thong_ke_va_cham(TV, so_o, seed)["ti_le_tu_va_cham"] > 0
    assert ten_o(q) != [[f"o{bt.o_bam(w, so_o, 0)}" for w in x] for x in q]
    kho_o = ten_o(TU)
    a = TfIdf().hoc(kho_o, sorted({o for x in kho_o for o in x}))
    b = bt.TfIdfBam().hoc(TU, so_o, seed)
    assert np.allclose(diem_tf_idf(a, ten_o(q)), diem_tf_idf(b, q), atol=1e-14)
    wa, wb = BM25.tu_tf_idf(a, 0.9, 0.75), BM25.tu_tf_idf(b, 0.9, 0.75)
    assert np.allclose(diem_bm25(wa, ten_o(q)), diem_bm25(wb, q), atol=1e-13)


def test_df_idf_tinh_tren_o():
    m = bt.TfIdfBam().hoc(TU, 4, 0)
    dung = np.array([sum(any(bt.o_bam(w, 4, 0) == o for w in x) for x in TU) for o in range(4)])
    assert np.array_equal(m.df, dung)
    co = dung > 0
    assert np.allclose(m.idf[co], np.log(len(TU) / dung[co]))
    W = BM25.tu_tf_idf(m).W
    assert (W.data > 0).all() and np.isfinite(W.data).all()


def test_loc_o_theo_df():
    so_o, s = _khong_va_cham()
    m = bt.TfIdfBam().hoc(TU, so_o, s, loc_df=(2, 0.5))
    tv = pp.chon_tu_vung(pp.dem_df(TU), len(TU), 2, 0.5)
    assert set(np.flatnonzero(m.df)) == {bt.o_bam(w, so_o, s) for w in tv}      # không va chạm: đúng bước 6
    d = TfIdf().hoc(TU, tv)
    q = [["copper", "oxid", "superconduct"], ["patient", "treatment"]]
    assert np.allclose(diem_tf_idf(d, q), diem_tf_idf(m, q), atol=1e-14)


def test_hang_khac_0_giu_svd():
    m = bt.TfIdfBam().hoc(TU, 256, 1)
    h = bt.hang_khac_0(m.A)
    assert np.allclose(np.linalg.svd(m.A.toarray(), compute_uv=False)[:6],
                       np.linalg.svd(m.A[h].toarray(), compute_uv=False)[:6])
    assert sp.issparse(m.A[h]) and m.A[h].nnz == m.A.nnz


# ---------------------------------------------------------------------------- ngưỡng 0,002

def test_dat_nguong_so_tren_so_chua_lam_tron():
    assert bt.dat_nguong([0.01, -0.002], 0.002) and bt.dat_nguong([0.183 - 0.185], 0.002)
    assert not bt.dat_nguong([0.01, -0.002004], 0.002) and not bt.dat_nguong([-0.0020004], 0.002)


def test_chenh_cua_script_khong_lam_tron_truoc_khi_so_nguong():
    spec = importlib.util.spec_from_file_location("n4h5cl", "results/n4/_n4_huong5_chat_luong.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    def cs(x):
        return {"T1": {t: x for t in m.ev.TEN_CHI_SO}}

    goc = cs(0.2)
    # -0,0020004 qua e3 thành đúng -0,002: so sau khi làm tròn thì đạt nhầm.
    r = m.chenh([cs(0.2), cs(0.2 - 0.0020004)], goc)["T1"]
    assert r["R@100"]["chenh_min"] == -0.002 and r["dat"] is False
    assert m.chenh([cs(0.2 - 0.002004)], goc)["T1"]["dat"] is False
    assert m.chenh([cs(0.2 - 0.002)], goc)["T1"]["dat"] is True
