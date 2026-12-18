"""Kiểm tra ``src/evaluation.py`` và ``src/retrieval.py`` (checklist ngày 11).

Ví dụ tính tay 5 tài liệu (``test_vi_du_5_tai_lieu``)::

    Kho: d0..d4, tạp chí [X, Y, X, Y, X]. Điểm của hai truy vấn (đã sắp sẵn giảm dần):
        q0 (tạp chí X): [0,9; 0,8; 0,7; 0,6; 0,5]   -> thứ tự d0 d1 d2 d3 d4, trúng 1 0 1 0 1, R = 3
        q1 (tạp chí Y): [0,9; 0,8; 0,7; 0,6; 0,5]   -> cùng thứ tự,        trúng 0 1 0 1 0, R = 2

    Chiết khấu 1/log2(i+1): i=1: 1; i=2: 0,630930; i=3: 0,5; i=4: 0,430677; i=5: 0,386853.

    q0: DCG  = 1 + 0,5 + 0,386853           = 1,886853
        IDCG = 1 + 0,630930 + 0,5 (R=3)      = 2,130930
        nDCG@10 = 1,886853 / 2,130930        = 0,885460
        P@10  = 3 / 10 = 0,3   (chỉ có 5 kết quả nhưng mẫu vẫn là 10)
        R@100 = 3 / min(100, 3) = 1
    q1: DCG  = 0,630930 + 0,430677           = 1,061606
        IDCG = 1 + 0,630930 (R=2)            = 1,630930
        nDCG@10 = 1,061606 / 1,630930        = 0,650921
        P@10  = 2 / 10 = 0,2;  R@100 = 2 / 2 = 1
    Trung bình: nDCG@10 = (0,885460 + 0,650921) / 2 = 0,768190; P@10 = 0,25; R@100 = 1.
"""
import numpy as np
import pytest

from src import evaluation as ev
from src.retrieval import diem_bm25, diem_tf_idf, kiem_tra_cosine, truy_van_rong
from src.weighting import BM25, TfIdf

TAP_CHI = np.array(["X", "Y", "X", "Y", "X"])
DIEM = np.array([[0.9, 0.8, 0.7, 0.6, 0.5]] * 2)


# ---------------------------------------------------------------------------
# Ví dụ tính tay
# ---------------------------------------------------------------------------


def test_vi_du_5_tai_lieu():
    cs = ev.danh_gia(DIEM, ["X", "Y"], TAP_CHI)
    assert cs["R"].tolist() == [3, 2]
    assert cs["nDCG@10"] == pytest.approx([0.885460, 0.650921], abs=1e-6)
    assert cs["P@10"] == pytest.approx([0.3, 0.2])
    assert cs["R@100"] == pytest.approx([1.0, 1.0])
    tb = ev.trung_binh(cs)
    assert tb["nDCG@10"] == pytest.approx(0.768190, abs=1e-6)
    assert tb["P@10"] == pytest.approx(0.25)


def test_chiet_khau():
    assert ev.chiet_khau(3) == pytest.approx([1.0, 1 / np.log2(3), 0.5])


def test_ndcg_hoan_hao_bang_1_va_te_nhat_bang_0():
    S = np.array([[5.0, 1.0, 4.0, 2.0, 3.0]])        # thứ tự d0 d2 d4 d3 d1: ba bài X đứng đầu
    assert ev.danh_gia(S, ["X"], TAP_CHI)["nDCG@10"][0] == pytest.approx(1.0)
    S = np.array([[1.0, 5.0, 1.0, 4.0, 1.0]])        # hai bài Y đứng đầu
    cs = ev.danh_gia(S, ["X"], TAP_CHI)
    assert cs["nDCG@10"][0] < 1                      # bài X ở hạng 3–5 vẫn được điểm
    assert ev.danh_gia(S, ["Z"], TAP_CHI)["nDCG@10"][0] == 0


# ---------------------------------------------------------------------------
# R@100 chia cho min(100, R)
# ---------------------------------------------------------------------------


def test_r100_mau_la_min_100_R():
    n = 300
    nhan = np.array(["A"] * 150 + ["B"] * 150)
    S = np.zeros((2, n))
    S[0, :150] = np.arange(150, 0, -1)                # truy vấn A: 150 bài A đứng đầu
    S[1, :50] = 1000.0                                 # truy vấn B: 50 bài A rồi 150 bài B
    S[1, 150:] = np.arange(150, 0, -1)
    cs = ev.danh_gia(S, ["A", "B"], nhan)
    assert cs["R"].tolist() == [150, 150]
    assert cs["R@100"][0] == pytest.approx(1.0)       # 100/min(100,150) = 1, không phải 100/150
    assert cs["R@100"][1] == pytest.approx(0.5)       # 50 bài B trong 100 đầu
    assert cs["P@10"].tolist() == [1.0, 0.0]


# ---------------------------------------------------------------------------
# Trường hợp biên
# ---------------------------------------------------------------------------


def test_khong_co_bai_lien_quan():
    cs = ev.danh_gia(DIEM[:1], ["Z"], TAP_CHI)
    assert cs["R"][0] == 0 and cs["so_khong_lien_quan"] == 1
    assert all(cs[t][0] == 0 for t in ev.TEN_CHI_SO)
    assert not any(np.isnan(cs[t]).any() for t in ev.TEN_CHI_SO)


def test_truy_van_rong_cho_0():
    # Mọi điểm bằng 0: luật phá hoà vẫn trả 5 bài, trong đó có bài X, nhưng truy vấn rỗng phải cho 0.
    S = np.zeros((1, 5))
    assert ev.danh_gia(S, ["X"], TAP_CHI)["P@10"][0] > 0
    cs = ev.danh_gia(S, ["X"], TAP_CHI, truy_van_rong=[True])
    assert all(cs[t][0] == 0 for t in ev.TEN_CHI_SO)


def test_it_hon_k_ket_qua():
    xep = ev.xep_hang(DIEM, k=100)
    assert xep.shape == (2, 100)
    assert xep[0, :5].tolist() == [0, 1, 2, 3, 4]
    assert (xep[:, 5:] == -1).all()
    xep10 = ev.xep_hang(DIEM, k=10)                   # chi_so tự đệm lên 100 cột
    cs = ev.chi_so(xep10, ev.ma_tran_lien_quan(["X", "Y"], TAP_CHI))
    assert cs["R@100"] == pytest.approx([1.0, 1.0])


def test_kho_rong_va_nan():
    assert (ev.xep_hang(np.zeros((1, 0)), k=3) == -1).all()
    with pytest.raises(ValueError):
        ev.xep_hang(np.array([[0.1, np.nan]]))


def test_loai_tru_bai_truy_van_tu_than():
    # Truy vấn chính là d0 (tạp chí X) và lỡ nằm trong kho: d0 không được trả về, R giảm từ 3 xuống 2.
    cs = ev.danh_gia(DIEM[:1], ["X"], TAP_CHI, loai_tru=[0])
    assert cs["R"][0] == 2
    xep = ev.xep_hang(DIEM[:1], k=5, loai_tru=[0])
    assert xep[0].tolist() == [1, 2, 3, 4, -1]
    # thứ tự d1 d2 d3 d4: trúng 0 1 0 1 -> DCG = 0,630930 + 0,430677; IDCG = 1 + 0,630930
    assert cs["nDCG@10"][0] == pytest.approx(0.650921, abs=1e-6)
    assert cs["R@100"][0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Hoà điểm
# ---------------------------------------------------------------------------


def test_hoa_diem_theo_khoa_hoa():
    S = np.array([[1.0, 1.0, 1.0, 0.0, 0.0]])
    assert ev.xep_hang(S, 3, khoa_hoa=np.array([2, 0, 1, 3, 4]))[0].tolist() == [1, 2, 0]
    assert ev.xep_hang(S, 3, khoa_hoa=np.arange(5))[0].tolist() == [0, 1, 2]


def test_hoa_o_bien_top_k():
    # Ba bài hoà ở vị trí thứ 2; chỉ một bài được vào top 2, là bài có khoa_hoa nhỏ nhất.
    S = np.array([[0.5, 0.9, 0.5, 0.5]])
    assert ev.xep_hang(S, 2, khoa_hoa=np.array([3, 0, 1, 2]))[0].tolist() == [1, 2]
    assert ev.xep_hang(S, 2, khoa_hoa=np.array([0, 1, 2, 3]))[0].tolist() == [1, 0]


def test_xep_hang_trung_voi_sap_xep_day_du_khi_nhieu_hoa():
    rng = np.random.default_rng(1)
    S = rng.integers(0, 4, size=(30, 200)).astype(float)   # rất nhiều hoà
    kh = ev.khoa_hoa_ngau_nhien(200, seed=5)
    xep = ev.xep_hang(S, 50, khoa_hoa=kh)
    for q in range(30):
        assert xep[q].tolist() == np.lexsort((kh, -S[q]))[:50].tolist()


def test_khoa_hoa_mac_dinh_tat_dinh():
    S = np.zeros((1, 50))
    assert ev.xep_hang(S, 10).tolist() == ev.xep_hang(S, 10).tolist()
    assert ev.xep_hang(S, 10)[0].tolist() != list(range(10))   # không phá hoà theo thứ tự DOI


# ---------------------------------------------------------------------------
# Lọc trùng DOI
# ---------------------------------------------------------------------------


def test_gop_va_loc_trung_doi():
    doi = np.array(["a", "a", "b", "c", "c", "c"])
    S = np.array([[0.9, 0.9, 0.5, 0.7, 0.7, 0.7]])
    Sg, u = ev.gop_theo_doi(S, doi)
    assert u.tolist() == ["a", "b", "c"]
    assert Sg[0].tolist() == [0.9, 0.5, 0.7]
    xep = ev.xep_hang(S, 6, khoa_hoa=np.arange(6))
    loc = ev.loc_trung(xep, doi, k=3)
    assert doi[loc[0]].tolist() == ["a", "c", "b"]
    assert u[ev.xep_hang(Sg, 3, khoa_hoa=np.arange(3))[0]].tolist() == ["a", "c", "b"]


# ---------------------------------------------------------------------------
# Holm
# ---------------------------------------------------------------------------


def test_holm_vi_du_sach_giao_khoa():
    """m = 4, p = (0,01; 0,04; 0,03; 0,005).

    Sắp tăng: 0,005 (H4), 0,01 (H1), 0,03 (H3), 0,04 (H2); nhân với 4, 3, 2, 1:
    0,02; 0,03; 0,06; 0,04; lấy max cộng dồn: 0,02; 0,03; 0,06; 0,06.
    Ở mức 0,05 bác bỏ H4 và H1, dừng ở H3 nên không bác bỏ H3, H2 (dù 0,04 < 0,05).
    """
    p = ev.holm([0.01, 0.04, 0.03, 0.005])
    assert p == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert (p <= 0.05).tolist() == [True, False, False, True]


def test_holm_cat_o_1_va_mot_kiem_dinh():
    assert ev.holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])
    assert ev.holm([0.2]) == pytest.approx([0.2])
    with pytest.raises(ValueError):
        ev.holm([1.2])


# ---------------------------------------------------------------------------
# Bootstrap và hoán vị
# ---------------------------------------------------------------------------


def _du_lieu(seed=0, G=12, moi=8, lech=0.0):
    rng = np.random.default_rng(seed)
    cum = np.repeat(np.arange(G), moi)
    hieu_ung = rng.normal(0, 0.05, G)[cum]           # truy vấn cùng tạp chí tương quan
    a = 0.3 + hieu_ung + rng.normal(0, 0.05, G * moi)
    b = a - lech + rng.normal(0, 0.02, G * moi)
    return a, b, cum


def test_bootstrap_tai_lap_theo_seed():
    a, b, cum = _du_lieu()
    assert ev.bootstrap_cum(a - b, cum, 2000, seed=7) == ev.bootstrap_cum(a - b, cum, 2000, seed=7)
    assert ev.bootstrap_cum(a - b, cum, 2000, seed=7) != ev.bootstrap_cum(a - b, cum, 2000, seed=8)
    assert ev.bootstrap_truy_van(a - b, 2000, seed=7) == ev.bootstrap_truy_van(a - b, 2000, seed=7)


def test_bootstrap_hang_so_va_chua_trung_binh():
    c = ev.bootstrap_cum(np.full(20, 0.1), np.repeat(np.arange(4), 5), 500)
    assert c["duoi"] == pytest.approx(0.1) and c["tren"] == pytest.approx(0.1)
    a, b, cum = _du_lieu(lech=0.05)
    c = ev.bootstrap_cum(a - b, cum, 2000)
    assert c["duoi"] <= c["trung_binh"] <= c["tren"]
    assert c["so_cum"] == 12


def test_bootstrap_cum_rong_hon_khi_truy_van_tuong_quan():
    # Chênh lệch giống hệt nhau trong mỗi tạp chí: thông tin thật chỉ có 12 cụm, không phải 96 truy vấn.
    rng = np.random.default_rng(3)
    cum = np.repeat(np.arange(12), 8)
    d = rng.normal(0, 1, 12)[cum]
    c, t = ev.bootstrap_cum(d, cum, 4000), ev.bootstrap_truy_van(d, 4000)
    assert c["tren"] - c["duoi"] > 1.8 * (t["tren"] - t["duoi"])


def test_hoan_vi_tai_lap_va_khop_ban_chinh_xac():
    a, b, cum = _du_lieu(G=8, lech=0.01)
    r1 = ev.hoan_vi_cum(a, b, cum, 10_000, seed=11)
    assert r1 == ev.hoan_vi_cum(a, b, cum, 10_000, seed=11)
    p = ev.hoan_vi_cum_chinh_xac(a, b, cum)          # 2^8 = 256 tổ hợp dấu
    assert abs(r1["p"] - p) < 0.02
    assert 0 < r1["p"] <= 1


def test_hoan_vi_cum_cac_truong_hop_ro_rang():
    a, b, cum = _du_lieu(G=4)
    assert ev.hoan_vi_cum(a, a, cum, 1000)["p"] == pytest.approx(1.0)   # chênh 0: mọi tổ hợp đều >= 0
    # Mọi tạp chí đều lệch cùng chiều và bằng nhau: chỉ 2/16 tổ hợp dấu cho |T| lớn nhất -> p = 0,125.
    cum = np.repeat(np.arange(4), 3)
    a = np.ones(12)
    assert ev.hoan_vi_cum_chinh_xac(a, np.zeros(12), cum) == pytest.approx(2 / 16)
    assert ev.hoan_vi_cum(a, np.zeros(12), cum, 10_000)["p"] == pytest.approx(0.125, abs=0.015)


def test_so_sanh_du_ba_chi_so():
    a, b, cum = _du_lieu(lech=0.03)
    A = {t: a for t in ev.TEN_CHI_SO}
    B = {t: b for t in ev.TEN_CHI_SO}
    r = ev.so_sanh(A, B, cum, so_lan=500)
    assert set(r) == set(ev.TEN_CHI_SO)
    assert r["nDCG@10"]["chenh"] == pytest.approx(float((a - b).mean()))
    assert r["nDCG@10"]["ci_cum"]["duoi"] > 0


# ---------------------------------------------------------------------------
# Gộp nhãn tạp chí trùng tên (configs/gop_tap_chi.csv, quyết định 18/12/2026)
# ---------------------------------------------------------------------------

BON_CAP = {
    "Journal of the American Medical Association": "JAMA: The Journal of the American Medical Association",
    "Journal of Neuroscience": "The Journal of Neuroscience",
    "Journal of Infectious Diseases": "The Journal of Infectious Diseases",
    "Journal of the Chemical Society, Chemical Communications": "Chemical Communications",
}


def test_bang_gop_trong_repo_dung_4_cap():
    bang = ev.doc_bang_gop_tap_chi()
    assert bang == BON_CAP
    # Các cặp chưa rõ không được gộp.
    for ten in ("Journal of Geophysical Research", "Physical Review", "Atmospheric Chemistry and Physics"):
        assert ten not in bang and ten not in bang.values()


def test_nhan_danh_gia_anh_xa_va_giu_ten_khac():
    bang = ev.doc_bang_gop_tap_chi()
    vao = ["Journal of Neuroscience", "The Journal of Neuroscience", "Physical Review B", "Chemical Communications",
           "Journal of the Chemical Society, Chemical Communications"]
    assert ev.nhan_danh_gia(vao, bang) == ["The Journal of Neuroscience", "The Journal of Neuroscience",
                                           "Physical Review B", "Chemical Communications", "Chemical Communications"]
    assert ev.nhan_danh_gia(vao, {}) == vao                       # bảng rỗng: nhãn gốc
    assert ev.nhan_danh_gia(vao) == ev.nhan_danh_gia(vao, bang)   # mặc định đọc configs/gop_tap_chi.csv
    # Áp dụng hai lần không đổi gì (bảng phẳng).
    assert ev.nhan_danh_gia(ev.nhan_danh_gia(vao, bang), bang) == ev.nhan_danh_gia(vao, bang)


def test_bang_gop_tu_choi_chuoi_va_lap(tmp_path):
    f = tmp_path / "g.csv"
    f.write_text("# ghi chú\nten_goc,ten_chuan\nA,B\nB,C\n", encoding="utf8")
    with pytest.raises(ValueError):
        ev.doc_bang_gop_tap_chi(str(f))
    f.write_text("ten_goc,ten_chuan\nA,B\nA,C\n", encoding="utf8")
    with pytest.raises(ValueError):
        ev.doc_bang_gop_tap_chi(str(f))
    f.write_text("ten_goc,ten_chuan\n\"X, Y\",Z\n", encoding="utf8")
    assert ev.doc_bang_gop_tap_chi(str(f)) == {"X, Y": "Z"}


def test_gop_lam_hai_ten_cu_thanh_lien_quan():
    bang = {"J Old": "J New"}
    kho = ["J Old", "J New", "Other", "J Old"]
    q = ["J New", "Other"]
    lq_goc = ev.ma_tran_lien_quan(ev.nhan_danh_gia(q, {}), ev.nhan_danh_gia(kho, {}))
    lq_gop = ev.ma_tran_lien_quan(ev.nhan_danh_gia(q, bang), ev.nhan_danh_gia(kho, bang))
    assert lq_goc.tolist() == [[False, True, False, False], [False, False, True, False]]
    assert lq_gop.tolist() == [[True, True, False, True], [False, False, True, False]]
    # R_q và chỉ số đổi theo: truy vấn J New có 3 bài liên quan thay vì 1.
    S = np.array([[0.9, 0.8, 0.7, 0.6], [0.1, 0.2, 0.9, 0.3]])
    cs = ev.danh_gia(S, ev.nhan_danh_gia(q, bang), ev.nhan_danh_gia(kho, bang), khoa_hoa=np.arange(4))
    assert cs["R"].tolist() == [3, 1]
    assert cs["P@10"][0] == pytest.approx(0.3)
    assert ev.danh_gia(S, q, kho, khoa_hoa=np.arange(4))["R"].tolist() == [1, 1]


def test_gop_lam_cum_bootstrap_va_hoan_vi_gop_lai():
    bang = {"J Old": "J New"}
    cum_goc = ["J Old", "J Old", "J New", "J New", "B", "B"]
    cum = ev.nhan_danh_gia(cum_goc, bang)
    x = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert ev.bootstrap_cum(x, cum_goc, 100)["so_cum"] == 3
    assert ev.bootstrap_cum(x, cum, 100)["so_cum"] == 2
    assert ev.hoan_vi_cum(x, np.zeros(6), cum, 100)["so_cum"] == 2
    # Với 2 cụm, p hoán vị chính xác của chênh dương ở mọi cụm là 2/4.
    assert ev.hoan_vi_cum_chinh_xac(x, np.zeros(6), cum) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# retrieval.py: T1 (tf×idf cosine) và T2 (BM25)
# ---------------------------------------------------------------------------

KHO = [["ham", "film", "thin"], ["film", "superconduct", "film"], ["lung", "cancer"], ["cancer", "tumor", "lung"],
       ["thin", "superconduct", "transit"]]
TU_VUNG = sorted({w for x in KHO for w in x})


def test_t1_cosine_bang_tinh_truc_tiep():
    m = TfIdf().hoc(KHO, TU_VUNG)
    q = [["thin", "film"], ["cancer"], ["khong_co"], []]
    S = diem_tf_idf(m, q)
    assert S.shape == (4, 5)
    assert kiem_tra_cosine(m, q) < 1e-12
    assert (S[2:] == 0).all()
    assert truy_van_rong(m, q).tolist() == [False, False, True, True]
    assert S[0].argmax() == 0 and S[1, 2] > 0 and S[1, 0] == 0


def test_truy_van_rong_theo_trong_so_cua_tung_mo_hinh():
    # "chung" có ở mọi tài liệu: idf tf×idf = log(3/3) = 0, idf BM25 = log(1 + 0,5/3,5) > 0.
    # "ma" thuộc từ vựng nhưng không tài liệu nào chứa: df = 0, idf = 0 ở cả hai mô hình.
    kho = [["chung", "a"], ["chung", "b"], ["chung", "a", "b"]]
    tv = ["a", "b", "chung", "ma"]
    t1, t2 = TfIdf().hoc(kho, tv), BM25().hoc(kho, tv)
    q = [["chung"], ["ma"], ["a"], ["ngoai"]]
    assert truy_van_rong(t1, q).tolist() == [True, True, False, True]
    assert truy_van_rong(t2, q).tolist() == [False, True, False, True]
    # Khớp với điểm: truy vấn rỗng cho điểm 0 ở mọi tài liệu, truy vấn không rỗng có điểm dương.
    assert ((diem_tf_idf(t1, q) != 0).any(axis=1) == ~truy_van_rong(t1, q)).all()
    assert ((diem_bm25(t2, q) != 0).any(axis=1) == ~truy_van_rong(t2, q)).all()


def test_t2_bm25_bang_cong_thuc_tung_tu():
    m = BM25().hoc(KHO, TU_VUNG)
    q = [["thin", "film", "film"]]                    # từ lặp trong truy vấn chỉ tính một lần
    S = diem_bm25(m, q)
    n = 5
    dl = np.array([len(x) for x in KHO], dtype=float)
    avg = dl.mean()
    for j, x in enumerate(KHO):
        s = 0.0
        for w in {"thin", "film"}:
            tf = x.count(w)
            if tf:
                df = sum(w in y for y in KHO)
                s += np.log(1 + (n - df + .5) / (df + .5)) * tf * 2.2 / (tf + 1.2 * (.25 + .75 * dl[j] / avg))
        assert S[0, j] == pytest.approx(s, abs=1e-12)
