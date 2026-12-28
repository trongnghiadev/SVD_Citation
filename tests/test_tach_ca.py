"""Kiểm ``src/tach_ca.py``: hai góc trùng L1 và CA1, công thức chuyển của truy vấn, giới hạn đủ hạng."""
import numpy as np
import pytest
import scipy.sparse as sp

from src import svd as sv
from src.ca import CA, ma_tran_ca_dac
from src.retrieval import LSA
from src.tach_ca import CAC_MA, BienThe, KhongGian, cap_theo_yeu_to
from src.weighting import TfIdf


def svd_dac(op, k):
    A = op.matmat(np.eye(op.shape[1])) if isinstance(op, sv.ToanTu) else op.toarray()
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k], s[:k], Vt[:k]


@pytest.fixture(scope="module")
def kho():
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.full(40, 0.3), size=5)
    van = [[f"t{w}" for w in rng.choice(40, size=rng.integers(8, 30), p=p[i % 5])] for i in range(60)]
    m = TfIdf().hoc(van[:50], [f"t{w}" for w in range(40)])
    from src.weighting import dem_tf
    return m, m.X.T.tocsr(), van[50:], dem_tf(van[50:], m.chi_so, 40).T.tocsr()


def test_ma_va_cap():
    assert len(set(CAC_MA)) == 16 and CAC_MA[0] == "0" and CAC_MA[-1] == "DCHE"
    assert all(BienThe.tu_ma(m).ma == m for m in CAC_MA)
    for y in "DCHE":
        c = cap_theo_yeu_to(y)
        assert len(c) == 8 and all(set(a) - set(b) - {"0"} == {y} and b in CAC_MA for a, b in c)
    for sai in ("", "X", "DX"):
        with pytest.raises(ValueError):
            BienThe.tu_ma(sai)
    with pytest.raises(ValueError):
        BienThe(dem="khac")


def test_goc_l1_trung_lsa(kho):
    m, X, van_q, Xq = kho
    kg = KhongGian(X, BienThe.tu_ma("0"), 8, svd_dac)
    assert abs(kg.M - m.A.T).max() < 1e-14
    S, _ = kg.diem(Xq, 6)
    np.testing.assert_allclose(S, LSA.hoc(m.A, 6, thuat_toan="S0").diem(m.bien_doi_truy_van(van_q)), atol=1e-10)


def test_goc_ca1_trung_ca(kho):
    _, X, _, Xq = kho
    kg = KhongGian(X, BienThe.tu_ma("DCHE"), 8, svd_dac)
    np.testing.assert_allclose(kg.ma_tran_dac(), ma_tran_ca_dac(X), atol=1e-14)
    np.testing.assert_allclose(kg.diem(Xq, 6)[0], CA.hoc(X, 6, thuat_toan="S0").diem(Xq), atol=1e-10)


@pytest.mark.parametrize("ma", CAC_MA)
def test_tai_lieu_lam_truy_van_cho_lai_chinh_no(kho, ma):
    """Công thức truy vấn áp cho một tài liệu của kho phải cho đúng hướng toạ độ của tài liệu đó."""
    _, X, _, _ = kho
    kg = KhongGian(X, BienThe.tu_ma(ma), 10, svd_dac)
    np.testing.assert_allclose(np.diag(kg.diem(X, 7)[0]), 1.0, atol=1e-10)


@pytest.mark.parametrize("ma", ("0", "E", "DCH", "DCHE"))
def test_arpack_trung_svd_dac(kho, ma):
    _, X, _, Xq = kho
    a, b = KhongGian(X, BienThe.tu_ma(ma), 6), KhongGian(X, BienThe.tu_ma(ma), 6, svd_dac)
    np.testing.assert_allclose(a.s, b.s, atol=1e-12)
    np.testing.assert_allclose(a.diem(Xq, 6)[0], b.diem(Xq, 6)[0], atol=1e-9)


def test_du_hang_l1_cho_thu_hang_tf_idf(kho):
    m, X, van_q, Xq = kho
    kg = KhongGian(X, BienThe.tu_ma("0"), 40, svd_dac)
    r = int((kg.s > 1e-10).sum())
    T1 = (m.bien_doi_truy_van(van_q).T @ m.A).toarray()
    S, _ = kg.diem(Xq, r)
    ti = np.linalg.norm(S, axis=1) / np.linalg.norm(T1, axis=1)     # hai điểm chỉ khác một hệ số mỗi truy vấn
    np.testing.assert_allclose(S, T1 * ti[:, None], atol=1e-10)


def test_truy_van_rong_va_loi(kho):
    _, X, _, _ = kho
    for ma in ("0", "DCHE"):
        kg = KhongGian(X, BienThe.tu_ma(ma), 5, svd_dac)
        S, rong = kg.diem(sp.csr_matrix((1, 40)), 5)
        assert rong.tolist() == [True] and not S.any()
        with pytest.raises(ValueError):
            kg.diem(X, 6)
    with pytest.raises(ValueError):
        KhongGian(sp.vstack([X, sp.csr_matrix((1, 40))]), BienThe(), 5, svd_dac)


# ------------------------------------------------------------------- số đã ghi

@pytest.mark.parametrize("t", ("chinh", "mo_rong"))
def test_json_khop_csv_theo_truy_van(t):
    """Tính lại số trung bình, tác động chính và CI từ chỉ số của từng truy vấn trong CSV."""
    import csv
    import json

    from src import evaluation as ev
    with open("results/ca_tach/tach_ca.json", encoding="utf8") as g:
        r = json.load(g)["tap"][t]
    with open(f"results/ca_tach/theo_truy_van_{t}.csv", encoding="utf8") as g:
        dong = list(csv.DictReader(g))
    assert len(dong) == r["so_truy_van"] and r["lech_lon_nhat_so_voi_ban_cu"] <= 1.0001e-4
    nhan = [d["nhan"] for d in dong]
    v = {(m, c): np.array([float(d[f"{m}_k{x['k']}_{c}"]) for d in dong]) for m, x in r["bien_the"].items() for c in ("nDCG@10", "R@100")}
    for m, x in r["bien_the"].items():
        assert x["k"] == max((100, 200, 300, 500, 800), key=lambda k: x["theo_k"][str(k)][0])
        assert all(abs(v[m, c].mean() - x[c]) < 6e-5 for c in ("nDCG@10", "R@100"))
    for y, x in r["tac_dong_chinh"]["k_rieng"].items():
        for c, z in x.items():
            b = ev.bootstrap_cum(np.mean([v[p, c] - v[q, c] for p, q in cap_theo_yeu_to(y)], axis=0), nhan)
            np.testing.assert_allclose([b["trung_binh"], b["duoi"], b["tren"]], [z["chenh"], *z["ci"]], atol=6e-5)
