"""Kiểm tra src/demo.py và app/app.py trên một kho tổng hợp nhỏ (không đọc /data)."""
import json
import os

import numpy as np
import pytest

from src import demo as dm
from src import preprocess as pp
from src.ca import CA
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k
from src.weighting import BM25, TfIdf, dem_tf

VAN_BAN = [
    "quantum entanglement of photon pairs in optical fibres",
    "photon detectors for quantum optics experiments",
    "entanglement swapping with photon sources",
    "protein folding pathways studied by molecular dynamics",
    "molecular dynamics of protein membranes",
    "membrane protein structure from crystallography",
    "medieval trade routes and urban history",
    "urban history of medieval european cities",
    "trade guilds in medieval cities",
    "deep neural networks for image recognition",
    "image recognition with convolutional networks",
    "neural networks trained on optical images",
]
DOI = [f"10.1000/X{i}" for i in range(len(VAN_BAN))]


# khoa.json thu nhỏ cho kho tổng hợp (cùng cấu trúc với configs/khoa.json)
KHOA_THU = {
    "cau_hinh": {"thu": {"T2": {"k1": 1.2, "b": 0.75}, "L1": {"k": 4},
                         "H2": {"k": 3, "alpha": 0.5, "k1": 1.2, "b": 0.75},
                         "CA2": {"k": 3, "alpha": 0.5, "k1": 1.2, "b": 0.75},
                         "kho": {"so_tai_lieu_sau_buoc_7": 12, "so_tu": 0}}},
    "svd": {"thuat_toan": "S0", "seed": 0, "tol": 1e-8, "k_max": 5, "kiem_tra_moi": 50},
}


def _cau_hinh():
    return dm.cau_hinh_demo(KHOA_THU, "thu")


def _kho(van_ban=VAN_BAN, doi=DOI):
    tu = [pp.tien_xu_ly(v) for v in van_ban]
    tu_vung = sorted({w for x in tu for w in x})
    m1 = TfIdf().hoc(tu, tu_vung)
    lsa = LSA.hoc(m1.A, 5, thuat_toan="S0")
    ca = CA.hoc(m1.X.T.tocsr(), 5, thuat_toan="S0")
    tai_lieu = [{"doi": d, "tieu_de": v, "tap_chi": "J", "nam": "2000", "trich": dm.trich_doan(v, 3)}
                for d, v in zip(doi, van_ban)]
    return m1, tu_vung, lsa, ca, tai_lieu


@pytest.fixture()
def mo_hinh():
    m1, tu_vung, lsa, ca, tai_lieu = _kho()
    return dm.dung_mo_hinh(m1.X, tu_vung, lsa, ca, tai_lieu, _cau_hinh(), m1=m1)


@pytest.fixture()
def thu_muc_luu(tmp_path):
    m1, tu_vung, lsa, ca, tai_lieu = _kho()
    dm.luu_du_lieu(str(tmp_path), m1.X, tu_vung, lsa, ca, tai_lieu, _cau_hinh(),
                   np.random.default_rng(0).permutation(m1.n))
    (tmp_path / "khoa_thu.json").write_text(json.dumps(KHOA_THU), encoding="utf8")
    return tmp_path


# --- phần thuần ----------------------------------------------------------------


def test_chuan_hoa_doi():
    assert dm.chuan_hoa_doi("https://doi.org/10.1/AbC ") == "10.1/abc"
    assert dm.chuan_hoa_doi("doi: 10.1/ABC") == "10.1/abc"
    assert dm.chuan_hoa_doi("http://dx.doi.org/10.1/abc") == "10.1/abc"


def test_loc_trung_doi_giu_bai_dau_va_thu_tu():
    doi = ["10.1/a", "10.1/A", "10.1/b", "https://doi.org/10.1/b", "10.1/c"]
    assert dm.loc_trung_doi([1, 0, -1, 3, 2, 4], doi, 10) == [1, 3, 4]
    assert dm.loc_trung_doi([0, 1, 2, 3, 4], doi, 2) == [0, 2]
    assert dm.loc_trung_doi([-1, -1], doi, 10) == []


def test_trich_doan():
    assert dm.trich_doan(None) == ""
    assert dm.trich_doan("a b c", 5) == "a b c"
    assert dm.trich_doan("a b c d", 2) == "a b …"


def test_thoat_markdown():
    assert dm.thoat_markdown("C$_2$ [x] *y*") == "C\\$\\_2\\$ \\[x\\] \\*y\\*"
    assert dm.thoat_markdown("binh thuong") == "binh thuong"


def test_cau_hinh_demo_doc_dung_khoa():
    with open("configs/khoa.json", encoding="utf8") as g:
        khoa = json.load(g)
    for tap in ("chinh", "mo_rong"):
        c = dm.cau_hinh_demo(khoa, tap)
        k = khoa["cau_hinh"][tap]
        assert (c["T2"]["k1"], c["T2"]["b"]) == (k["T2"]["k1"], k["T2"]["b"])
        assert c["L1"]["k"] == k["L1"]["k"]
        assert (c["H2"]["k"], c["H2"]["alpha"]) == (k["H2"]["k"], k["H2"]["alpha"])
        assert (c["CA2"]["k"], c["CA2"]["alpha"]) == (k["CA2"]["k"], k["CA2"]["alpha"])
    c = dm.cau_hinh_demo(khoa, "mo_rong")
    assert (c["T2"]["k1"], c["T2"]["b"], c["L1"]["k"], c["H2"]["k"], c["CA2"]["k"]) == (0.9, 0.75, 800, 100, 300)


def test_cau_hinh_demo_tu_choi_k1b_lech():
    with open("configs/khoa.json", encoding="utf8") as g:
        khoa = json.load(g)
    khoa["cau_hinh"]["mo_rong"]["H2"]["k1"] = 1.2
    with pytest.raises(ValueError):
        dm.cau_hinh_demo(khoa, "mo_rong")
    with pytest.raises(ValueError):
        dm.cau_hinh_demo(khoa, "kiem_thu")


# --- truy hồi --------------------------------------------------------------------


def test_tim_dung_cong_thuc(mo_hinh):
    kq = dm.tim(mo_hinh, "Quantum entanglement of photons")
    assert kq.thong_bao == "" and kq.tu_trong_tu_vung == ["quantum", "entangl", "photon"]
    tu_q = [kq.tu_trong_tu_vung]
    m1 = mo_hinh.m1
    m2 = BM25.tu_tf_idf(m1).dat_tham_so(1.2, 0.75)
    S_bm = m2.diem(m2.bien_doi_truy_van(tu_q))
    Aq = m1.bien_doi_truy_van(tu_q)
    S_h2 = ket_hop_tuyen_tinh(chuan_hoa_min_max(mo_hinh.lsa_h2.diem(Aq)), chuan_hoa_min_max(S_bm), 0.5,
                              da_chuan_hoa=True)
    Fq = dem_tf(tu_q, m1.chi_so, len(m1.tu_vung)).T.tocsr()
    S_ca2 = ket_hop_tuyen_tinh(chuan_hoa_min_max(mo_hinh.ca.diem(Fq)), chuan_hoa_min_max(S_bm), 0.5,
                               da_chuan_hoa=True)
    mong = {"T2": S_bm, "L1": mo_hinh.lsa_l1.diem(Aq), "H2": S_h2, "CA2": S_ca2}
    for ma, S in mong.items():
        hop_le = [int(j) for j in top_k(S, 10, mo_hinh.khoa_hoa)[0] if j >= 0]
        if ma == "T2":                                     # cột BM25 chỉ hiện bài điểm dương
            hop_le = [j for j in hop_le if S[0, j] > 0]
        assert [r["chi_so"] for r in kq.ket_qua[ma]] == hop_le[:10]
        assert [r["hang"] for r in kq.ket_qua[ma]] == list(range(1, len(kq.ket_qua[ma]) + 1))
    assert kq.ket_qua["T2"][0]["chi_so"] in (0, 2)          # bài có đủ ba từ đứng đầu BM25
    assert mo_hinh.lsa_l1.k == 4 and mo_hinh.lsa_h2.k == 3 and mo_hinh.ca.k == 3


@pytest.mark.parametrize("cau", ["", "   ", None])
def test_truy_van_trong(mo_hinh, cau):
    kq = dm.tim(mo_hinh, cau)
    assert kq.thong_bao and all(kq.rong.values()) and not any(kq.ket_qua.values())


def test_truy_van_ngoai_tu_vung(mo_hinh):
    kq = dm.tim(mo_hinh, "zebra giraffe savannah")
    assert kq.tu_sau_tien_xu_ly and kq.tu_trong_tu_vung == []
    assert "từ vựng" in kq.thong_bao and all(kq.rong.values())


def test_truy_van_chi_stop_word_va_so(mo_hinh):
    kq = dm.tim(mo_hinh, "the of and 2024 an")
    assert kq.tu_sau_tien_xu_ly == [] and "không còn từ nào" in kq.thong_bao


def test_tim_loc_trung_doi():
    van_ban = VAN_BAN + [VAN_BAN[0]]
    doi = DOI + ["https://doi.org/10.1000/x0"]            # cùng DOI với bài 0, khác cách viết
    m1, tu_vung, lsa, ca, tai_lieu = _kho(van_ban, doi)
    mh = dm.dung_mo_hinh(m1.X, tu_vung, lsa, ca, tai_lieu, _cau_hinh(), m1=m1)
    kq = dm.tim(mh, "quantum entanglement photon")
    for ma in dm.PHUONG_PHAP:
        ds = [dm.chuan_hoa_doi(mh.doi[r["chi_so"]]) for r in kq.ket_qua[ma]]
        assert len(ds) == len(set(ds))
        assert "10.1000/x0" in ds
    assert sum(kq.so_bo_trung.values()) >= 1


# --- lưu và nạp ------------------------------------------------------------------


def test_luu_nap_cho_cung_ket_qua(mo_hinh, thu_muc_luu):
    mh = dm.nap_du_lieu(str(thu_muc_luu), kiem_sha=True, khoa=KHOA_THU)
    assert mh.m1.n == mo_hinh.m1.n and mh.m1.tu_vung == mo_hinh.m1.tu_vung
    assert mh.lsa_l1.k == 4 and mh.lsa_h2.k == 3 and mh.ca.k == 3
    np.testing.assert_array_equal(mh.m1.A.toarray(), mo_hinh.m1.A.toarray())
    for cau in ("quantum photon", "medieval cities", "neural image", "protein membrane dynamics"):
        np.testing.assert_array_equal(mo_hinh.khoa_hoa, mh.khoa_hoa)
        a = dm.tim(mo_hinh, cau)
        b = dm.tim(mh, cau)
        for ma in dm.PHUONG_PHAP:
            assert [r["chi_so"] for r in a.ket_qua[ma]] == [r["chi_so"] for r in b.ket_qua[ma]]
            np.testing.assert_allclose([r["diem"] for r in a.ket_qua[ma]], [r["diem"] for r in b.ket_qua[ma]],
                                       rtol=0, atol=1e-12)
    meta = json.loads((thu_muc_luu / dm.FILE_META).read_text(encoding="utf8"))
    assert meta["k_lsa_luu"] == 4 and meta["k_ca_luu"] == 3 and meta["so_tai_lieu"] == len(VAN_BAN)


def test_nap_thieu_du_lieu(tmp_path):
    with pytest.raises(dm.LoiDuLieuDemo, match="python -m src.demo"):
        dm.nap_du_lieu(str(tmp_path))


def test_nap_sai_sha(thu_muc_luu):
    with open(thu_muc_luu / dm.FILE_TAI_LIEU, "a", encoding="utf8") as g:
        g.write(" ")
    dm.nap_du_lieu(str(thu_muc_luu), khoa=KHOA_THU)        # không kiểm SHA: vẫn nạp được
    with pytest.raises(dm.LoiDuLieuDemo, match="SHA-256"):
        dm.nap_du_lieu(str(thu_muc_luu), kiem_sha=True, khoa=KHOA_THU)


# --- ứng dụng Streamlit ------------------------------------------------------------


def _app(thu_muc, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("DEMO_DU_LIEU", str(thu_muc))
    monkeypatch.setenv("DEMO_KHOA", str(thu_muc / "khoa_thu.json"))
    return AppTest.from_file(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app", "app.py")),
                             default_timeout=60).run()


def test_app_tim_hien_bon_cot(thu_muc_luu, monkeypatch):
    at = _app(thu_muc_luu, monkeypatch)
    assert not at.exception
    at.text_input(key="cau").input("quantum entanglement photon")
    at.button[0].click().run()
    assert not at.exception and not at.warning
    assert [h.value for h in at.subheader] == [dm.TEN_PHUONG_PHAP[m] for m in dm.PHUONG_PHAP]
    assert len(at.markdown) >= 4


def test_app_truy_van_ngoai_tu_vung_bao_ro(thu_muc_luu, monkeypatch):
    at = _app(thu_muc_luu, monkeypatch)
    at.text_input(key="cau").input("zebra giraffe")
    at.button[0].click().run()
    assert not at.exception
    assert len(at.warning) == 1 and "từ vựng" in at.warning[0].value


def test_app_thieu_du_lieu_bao_loi_ro(tmp_path, monkeypatch):
    at = _app(tmp_path / "khong_co", monkeypatch)
    assert not at.exception
    assert len(at.error) == 1 and "python -m src.demo" in at.error[0].value


# --- sửa sau review: BM25 với từ hiếm, đối chiếu cấu hình khi nạp -------------------------


def test_bm25_tu_hiem_chi_hien_bai_diem_duong(mo_hinh):
    """'crystallography' chỉ có trong 1 bài (df = 1 < 10): cột BM25 hiện đúng 1 bài và ghi chú; H2, CA2 vẫn đủ 10."""
    kq = dm.tim(mo_hinh, "crystallography")
    assert kq.thong_bao == "" and kq.tu_trong_tu_vung == ["crystallographi"]
    assert [r["chi_so"] for r in kq.ket_qua["T2"]] == [5]
    assert all(r["diem"] > 0 for r in kq.ket_qua["T2"])
    assert kq.ghi_chu.get("T2") == "Chỉ có 1 bài chứa từ của truy vấn."
    assert len(kq.ket_qua["H2"]) == 10 and len(kq.ket_qua["CA2"]) == 10
    assert "H2" not in kq.ghi_chu and "CA2" not in kq.ghi_chu
    # Mã chấm không đổi: top_k trên toàn kho vẫn cho 10 chỉ số, 9 bài điểm 0 xếp theo phá hoà.
    S, _ = dm.diem_bon_phuong_phap(mo_hinh, [kq.tu_trong_tu_vung])["T2"]
    xep = top_k(S, 10, mo_hinh.khoa_hoa)[0]
    assert xep[0] == 5 and (S[0, xep[1:]] == 0).all()


def test_bm25_du_bai_khong_ghi_chu(mo_hinh):
    kq = dm.tim(mo_hinh, "quantum photon protein medieval neural image networks history trade dynamics")
    n_duong = sum(1 for r in kq.ket_qua["T2"] if r["diem"] > 0)
    assert n_duong == len(kq.ket_qua["T2"])
    assert ("T2" in kq.ghi_chu) == (len(kq.ket_qua["T2"]) < dm.SO_HIEN)


def test_nap_doi_chieu_cau_hinh_khoa(thu_muc_luu):
    khac = json.loads(json.dumps(KHOA_THU))
    khac["cau_hinh"]["thu"]["H2"]["alpha"] = 0.3
    with pytest.raises(dm.LoiDuLieuDemo, match="khoa.json"):
        dm.nap_du_lieu(str(thu_muc_luu), khoa=khac)
    with pytest.raises(dm.LoiDuLieuDemo, match="khoa.json"):
        dm.nap_du_lieu(str(thu_muc_luu))                    # configs/khoa.json không có tập "thu"
    dm.nap_du_lieu(str(thu_muc_luu), khoa=str(thu_muc_luu / "khoa_thu.json"))
    dm.nap_du_lieu(str(thu_muc_luu), khoa=None)             # bỏ qua đối chiếu


def test_ghi_chu_bm25_dem_diem_duong_truoc_loc_trung():
    """Hai bản của bài 5 (DOI khác cách viết): 2 bài có điểm dương, lọc trùng chỉ hiện 1; ghi chú đếm 2."""
    van_ban = VAN_BAN + [VAN_BAN[5]]
    doi = DOI + ["https://doi.org/10.1000/x5"]
    m1, tu_vung, lsa, ca, tai_lieu = _kho(van_ban, doi)
    mh = dm.dung_mo_hinh(m1.X, tu_vung, lsa, ca, tai_lieu, _cau_hinh(), m1=m1)
    kq = dm.tim(mh, "crystallography")
    assert len(kq.ket_qua["T2"]) == 1          # bản trùng DOI bị lọc (đứng sau bài được giữ)
    assert kq.ghi_chu["T2"] == "Chỉ có 2 bài chứa từ của truy vấn."


def test_nap_loi_doc_khoa(thu_muc_luu, tmp_path):
    with pytest.raises(dm.LoiDuLieuDemo, match="không đọc được khoa.json"):
        dm.nap_du_lieu(str(thu_muc_luu), khoa=str(tmp_path / "khong_co.json"))
    hong = tmp_path / "hong.json"
    hong.write_text("{khong phai json", encoding="utf8")
    with pytest.raises(dm.LoiDuLieuDemo, match="không đọc được khoa.json"):
        dm.nap_du_lieu(str(thu_muc_luu), khoa=str(hong))


def test_khoa_mac_dinh_khong_phu_thuoc_thu_muc_hien_tai(thu_muc_luu, tmp_path, monkeypatch):
    assert os.path.isabs(dm.KHOA_TUYET_DOI) and os.path.exists(dm.KHOA_TUYET_DOI)
    monkeypatch.chdir(tmp_path)
    # Đọc được configs/khoa.json thật dù cwd khác; lỗi là do tập "thu" không có trong đó, không phải thiếu file.
    with pytest.raises(dm.LoiDuLieuDemo, match="không đối chiếu được"):
        dm.nap_du_lieu(str(thu_muc_luu))
