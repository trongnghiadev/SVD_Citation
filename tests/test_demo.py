"""Kiểm tra src/demo.py, src/nap_san.py và app/app.py trên một kho tổng hợp nhỏ (không đọc /data)."""
import asyncio
import importlib.util
import json
import os
import threading
import time

import numpy as np
import pytest

from src import demo as dm
from src import nap_san as ns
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


# --- ngày 19: từ trùng ---------------------------------------------------------------------


def test_tu_trung_dung_ma_tran_X_va_khop_diem_bm25(mo_hinh):
    """Từ trùng = từ của truy vấn có X_ij > 0; rỗng khi và chỉ khi điểm BM25 của bài bằng 0, với mọi bài của kho."""
    for cau in ("quantum entanglement photon photon", "medieval protein networks", "crystallography history"):
        _, tu_q = dm.tach_tu_truy_van(cau, mo_hinh.m1.chi_so)
        moi_bai = list(range(mo_hinh.m1.n))
        tt = dm.tu_trung(mo_hinh, tu_q, moi_bai)
        S = dm.diem_bon_phuong_phap(mo_hinh, [tu_q])["T2"][0][0]
        for j in moi_bai:
            tu_bai = set(pp.tien_xu_ly(VAN_BAN[j]))
            assert tt[j] == [w for w in dict.fromkeys(tu_q) if w in tu_bai]
            assert bool(tt[j]) == (S[j] > 0)


def test_tu_trung_bien(mo_hinh):
    assert dm.tu_trung(mo_hinh, [], [0, 1]) == [[], []]
    assert dm.tu_trung(mo_hinh, ["zebra"], [0]) == [[]]
    assert dm.tu_trung(mo_hinh, ["quantum"], []) == []


def test_tim_kem_tu_trung_theo_dung_bai(mo_hinh):
    kq = dm.tim(mo_hinh, "photon entanglement zebra")
    assert kq.tu_trong_tu_vung == ["photon", "entangl"] and kq.tu_ngoai_tu_vung == ["zebra"]
    for ma in dm.PHUONG_PHAP:
        for r in kq.ket_qua[ma]:
            assert r["tu_trung"] == dm.tu_trung(mo_hinh, kq.tu_trong_tu_vung, [r["chi_so"]])[0]
    assert all(r["tu_trung"] for r in kq.ket_qua["T2"])                  # BM25 chỉ hiện bài có từ trùng
    assert any(not r["tu_trung"] for r in kq.ket_qua["L1"])              # LSA có thể trả bài không trùng từ nào


# --- ngày 19: nạp một lần, đọc song song, ánh xạ bộ nhớ ---------------------------------------


def test_nap_mot_lan_nhieu_luong_chi_chay_mot_lan():
    dem, mo = [], threading.Event()

    def ham():
        dem.append(1)
        mo.wait(5)
        return object()

    bo = ns.NapMotLan(ham)
    bo.bat_dau()
    ra = []
    luong = [threading.Thread(target=lambda: ra.append(bo.lay())) for _ in range(8)]
    for t in luong:
        t.start()
    assert not bo.xong and ra == []            # trang mở sớm phải chờ, chưa có kết quả
    mo.set()
    for t in luong:
        t.join(5)
    assert len(ra) == 8 and len({id(x) for x in ra}) == 1 and len(dem) == 1 and bo.so_lan_chay == 1 and bo.xong


def test_nap_mot_lan_loi_thi_nem_lai_va_lan_sau_chay_lai():
    ket = [ns.LoiDuLieuDemo("thiếu"), 42]

    def ham():
        x = ket.pop(0)
        if isinstance(x, Exception):
            raise x
        return x

    bo = ns.NapMotLan(ham)
    with pytest.raises(ns.LoiDuLieuDemo, match="thiếu"):
        bo.lay()
    assert not bo.xong
    assert bo.lay() == 42 and bo.lay() == 42 and bo.so_lan_chay == 2


def test_doc_mang_anh_xa_U_va_dung_tung_bit(thu_muc_luu):
    z = ns.doc_mang(str(thu_muc_luu))
    assert set(ns.MOI_MANG) <= set(z)
    m1, _, lsa, ca, _ = _kho()
    for ten in ns.MANG_ANH_XA:
        assert isinstance(z[ten], np.memmap) and not z[ten].flags.writeable and z[ten].flags.c_contiguous
    np.testing.assert_array_equal(z["lsa_U"], lsa.U[:, :4])
    np.testing.assert_array_equal(z["lsa_U_h2"], lsa.U[:, :3])
    np.testing.assert_array_equal(z["lsa_V"], lsa.V[:, :4])
    np.testing.assert_array_equal(z["ca_V"], ca.V[:, :3])
    np.testing.assert_array_equal(z["X_data"], m1.X.data)
    # U không bị chép vào bộ nhớ khi dựng LSA: vẫn trỏ vào file ánh xạ.
    mh = dm.nap_du_lieu(str(thu_muc_luu), khoa=KHOA_THU, mang=lambda: z)
    assert np.shares_memory(mh.lsa_l1.U, z["lsa_U"]) and np.shares_memory(mh.lsa_h2.U, z["lsa_U_h2"])


def test_nap_song_song_cho_cung_ket_qua(mo_hinh, thu_muc_luu, capsys):
    mh = ns.nap_song_song(str(thu_muc_luu), str(thu_muc_luu / "khoa_thu.json"))
    assert "DEMO_NAP_S " in capsys.readouterr().out
    for cau in ("quantum photon", "medieval cities", "protein membrane dynamics"):
        a, b = dm.tim(mo_hinh, cau), dm.tim(mh, cau)
        for ma in dm.PHUONG_PHAP:
            assert [r["chi_so"] for r in a.ket_qua[ma]] == [r["chi_so"] for r in b.ket_qua[ma]]


def test_nap_thieu_mot_mang_bao_loi_ro(thu_muc_luu):
    os.remove(ns.file_mang(str(thu_muc_luu), "ca_V"))
    with pytest.raises(dm.LoiDuLieuDemo, match="python -m src.demo"):
        ns.nap_song_song(str(thu_muc_luu), str(thu_muc_luu / "khoa_thu.json"))


def test_nap_mang_hong_bao_loi_ro(thu_muc_luu):
    with open(ns.file_mang(str(thu_muc_luu), "ca_V"), "wb") as g:
        g.write(b"hong")
    with pytest.raises(dm.LoiDuLieuDemo, match="không đọc được dữ liệu"):
        dm.nap_du_lieu(str(thu_muc_luu), khoa=KHOA_THU)


def test_bo_nap_dung_chung_theo_thu_muc(thu_muc_luu, tmp_path):
    k = str(thu_muc_luu / "khoa_thu.json")
    assert ns.bo_nap(str(thu_muc_luu), k) is ns.bo_nap(str(thu_muc_luu) + "/", k)
    assert ns.bo_nap(str(thu_muc_luu), k) is not ns.bo_nap(str(tmp_path / "khac"), k)


def _ghi_ban_1(cu, mo_hinh, c):
    """Dữ liệu giả ở dạng ngày 18 (một file npz)."""
    m1, tu_vung, lsa, ca, tai_lieu = _kho()
    cu.mkdir()
    l4, c3 = lsa.cat(4), ca.cat(3)
    np.savez(cu / "ma_tran.npz", X_data=m1.X.data, X_indices=m1.X.indices, X_indptr=m1.X.indptr,
             X_shape=np.asarray(m1.X.shape), tu_vung=np.asarray(tu_vung, dtype=str), lsa_U=l4.U, lsa_s=l4.s, lsa_V=l4.V,
             ca_U=c3.U, ca_s=c3.s, ca_V=c3.V, ca_ir=c3.ir, ca_ic=c3.ic, khoa_hoa=mo_hinh.khoa_hoa)
    (cu / dm.FILE_TAI_LIEU).write_text(json.dumps(tai_lieu), encoding="utf8")
    meta = {"phien_ban": 1, "cau_hinh": c, "svd": {}, "so_doi_trung_sau_chuan_hoa": 0,
            "sha256": {f: dm.sha256(str(cu / f)) for f in ("ma_tran.npz", dm.FILE_TAI_LIEU)}}
    (cu / dm.FILE_META).write_text(json.dumps(meta), encoding="utf8")


def test_chuyen_doi_ban_1(mo_hinh, tmp_path):
    """Dữ liệu bản 1 (một file npz) chuyển sang bản mới: mảng trùng từng bit, kết quả tìm không đổi."""
    cu, moi = tmp_path / "cu", tmp_path / "moi"
    _ghi_ban_1(cu, mo_hinh, _cau_hinh())
    _, meta_moi, log = dm.chuyen_doi(str(cu), str(moi))
    assert log["so_mang_khac"] == 0 and meta_moi["phien_ban"] == dm.PHIEN_BAN_DU_LIEU
    assert not (moi / dm.FILE_META).exists()                      # chưa đối chiếu thì chưa có meta.json
    mh = dm.nap_du_lieu(str(moi), kiem_sha=True, khoa=KHOA_THU, ten_meta=dm.FILE_META_CHO)
    for cau in ("quantum photon", "medieval cities"):
        a, b = dm.tim(mo_hinh, cau), dm.tim(mh, cau)
        for ma in dm.PHUONG_PHAP:
            assert [(r["chi_so"], r["diem"]) for r in a.ket_qua[ma]] == [(r["chi_so"], r["diem"]) for r in b.ket_qua[ma]]
    os.replace(moi / dm.FILE_META_CHO, moi / dm.FILE_META)
    with pytest.raises(dm.LoiDuLieuDemo, match="không phải dữ liệu bản 1"):
        dm.chuyen_doi(str(moi), str(tmp_path / "x"))


@pytest.mark.parametrize("ra", ["C:/Program Files/Git/data/tom_tat/demo/x", "thu", os.path.abspath("results/demo/x")])
def test_khong_ghi_du_lieu_demo_vao_repo(ra):
    with pytest.raises(SystemExit, match="ngoài repo"):
        dm.main(["--ra", ra])
    dm.kiem_thu_muc_ghi("/data/tom_tat/demo/v2/mo_rong")


def test_nap_san_la_module_nhe():
    """Server import app/app.py lúc khởi động; src.nap_san không được kéo theo numpy, scipy hay nltk."""
    import subprocess
    import sys
    goc = os.path.dirname(os.path.dirname(os.path.abspath(ns.__file__)))
    ma = "import sys; import src.nap_san; print([m for m in ('numpy', 'scipy', 'nltk', 'src.demo') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", ma], cwd=goc, capture_output=True, text=True).stdout.strip() == "[]"


# --- ngày 19: ứng dụng ------------------------------------------------------------------------


APP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app", "app.py"))


def test_streamlit_run_nhan_ra_app_va_lifespan_nap_san(thu_muc_luu, monkeypatch):
    """`streamlit run app/app.py` phải thấy ``app = st.App(...)``; lifespan khởi động việc nạp mà không chờ nó."""
    from pathlib import Path

    from streamlit.web.server.app_discovery import discover_asgi_app
    kq = discover_asgi_app(Path(APP))
    assert kq.is_asgi_app and kq.import_string == "app:app"

    monkeypatch.setenv("DEMO_DU_LIEU", str(thu_muc_luu))
    monkeypatch.setenv("DEMO_KHOA", str(thu_muc_luu / "khoa_thu.json"))
    mo, that = threading.Event(), ns.nap_song_song
    monkeypatch.setattr(ns, "nap_song_song", lambda *k: (mo.wait(10), that(*k))[1])
    spec = importlib.util.spec_from_file_location("app_thu", APP)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert type(m.app).__name__ == "App"
    bo = ns.bo_nap(str(thu_muc_luu), str(thu_muc_luu / "khoa_thu.json"))
    assert bo.so_lan_chay == 0                                    # import file chưa nạp gì

    async def chay():
        async with m.khoi_dong(m.app):
            return bo.so_lan_chay, bo.xong

    t0 = time.perf_counter()
    assert asyncio.run(chay()) == (1, False)                      # đã bắt đầu, server không phải chờ nạp xong
    assert time.perf_counter() - t0 < 5
    threading.Timer(0.5, mo.set).start()
    at = _app(thu_muc_luu, monkeypatch)                           # trang mở trước khi nạp xong: chờ, rồi dùng được
    assert not at.exception and not at.error and len(at.text_input) == 1
    assert bo.so_lan_chay == 1 and bo.xong                        # không nạp lần thứ hai


def test_app_thieu_du_lieu_tao_xong_tai_lai_trang_thi_chay(thu_muc_luu, tmp_path, monkeypatch):
    """README: thiếu dữ liệu thì tạo rồi tải lại trang, không cần mở lại demo (lần nạp lỗi không bị giữ)."""
    import shutil
    d = tmp_path / "sau"
    d.mkdir()
    shutil.copy(thu_muc_luu / "khoa_thu.json", d)
    at = _app(d, monkeypatch)
    assert len(at.error) == 1
    for f in thu_muc_luu.glob("*.*"):
        if f.is_file():
            shutil.copy(f, d)
    at.run()
    assert not at.error and not at.exception and len(at.text_input) == 1


def test_app_hien_tu_truy_van_va_tu_trung(thu_muc_luu, monkeypatch):
    at = _app(thu_muc_luu, monkeypatch)
    at.text_input(key="cau").input("photon entanglement zebra")
    at.button[0].click().run()
    assert not at.exception
    md = [x.value for x in at.markdown]
    dau = next(x for x in md if x.startswith("Từ dùng để tìm"))
    assert "photon, entangl" in dau and "dạng gốc từ" in dau and "Không có trong từ vựng" in dau and "zebra" in dau
    assert any("Từ trùng: photon, entangl" in x for x in md)
    assert any("Không có từ trùng, bài được tìm qua chủ đề ẩn" in x for x in md)


def test_app_nut_trinh_dien_tim_ngay(thu_muc_luu, monkeypatch):
    monkeypatch.setattr(dm, "TRUY_VAN_TRINH_DIEN",
                        ({"ma": "a", "nhan": "A", "cau": "medieval cities", "giai_thich": "vì sao A"},
                         {"ma": "b", "nhan": "B", "cau": "zebra", "giai_thich": "vì sao B"}))
    at = _app(thu_muc_luu, monkeypatch)
    at.button(key="trinh_dien_a").click().run()
    assert not at.exception and at.text_input(key="cau").value == "medieval cities"
    assert [h.value for h in at.subheader] == [dm.TEN_PHUONG_PHAP[m] for m in dm.PHUONG_PHAP]
    assert [x.value for x in at.info] == ["vì sao A"]
    at.button(key="trinh_dien_b").click().run()
    assert len(at.warning) == 1 and not at.subheader
    at.run()                                                      # chạy lại trang không tự tìm lần nữa
    assert not at.warning and not at.subheader


def test_truy_van_trinh_dien_lay_tu_cau_cham_tay_hoac_script_chon():
    """Mỗi câu trình diễn phải có trong danh sách chấm tay đã khoá hoặc trong ``CAU_TU_VIET`` của script chọn. Không đọc file
    truy vấn kiểm thử, nên test này không tự so với tập đó."""
    import csv
    with open("configs/truy_van_cham_tay.csv", encoding="utf8", newline="") as g:
        cham_tay = {x["truy_van"] for x in csv.DictReader(g)}
    with open("results/demo/_chon_truy_van.py", encoding="utf8") as g:
        tu_viet = g.read()
    assert len(dm.TRUY_VAN_TRINH_DIEN) == 3 and len({x["ma"] for x in dm.TRUY_VAN_TRINH_DIEN}) == 3
    for x in dm.TRUY_VAN_TRINH_DIEN:
        assert x["cau"] in cham_tay or f'("{x["cau"]}",' in tu_viet


# --- ngày 19, sửa sau review: meta.json chỉ có sau khi đối chiếu đạt ------------------------------


def _khoa_mo_rong(**kho):
    k = json.loads(json.dumps(KHOA_THU))
    k["cau_hinh"] = {"mo_rong": {**k["cau_hinh"]["thu"], "kho": kho}}
    k["svd"]["thuat_toan"] = "S2"
    k["du_lieu"] = {"sha256": {}}
    return k


@pytest.fixture()
def chay_main(tmp_path, monkeypatch, mo_hinh):
    """Chạy ``dm.main`` thật trên kho nhỏ, cho cả đường tính sẵn (SVD S2 thật) và đường chuyển từ bản 1. Chỉ thay ``doc_kho``
    (đọc /data) và ``kiem_tra`` (cần số của tập thật); ``kiem_tra`` giả ghi lại các file meta có mặt lúc nó chạy."""
    from types import SimpleNamespace
    van_ban = [v + " laser" for v in VAN_BAN]                     # từ chung để đồ thị tài liệu – từ của CA liên thông
    bai = {d: SimpleNamespace(tieu_de=v, tap_chi="J", nam="2000") for d, v in zip(DOI, van_ban)}
    p = pp.TienXuLy("tieu_de_tom_tat", df_toi_thieu=1, ti_le_df_toi_da=1.0, so_tu_toi_thieu=1)
    p.hoc(van_ban, [""] * len(van_ban))
    monkeypatch.setattr(dm, "doc_kho", lambda khoa, tap: (p, bai, list(DOI), {}, []))
    khoa = _khoa_mo_rong(so_tai_lieu_sau_buoc_7=len(DOI), so_tu=len(p.tu_vung))
    (tmp_path / "khoa_mr.json").write_text(json.dumps(khoa), encoding="utf8")
    monkeypatch.setattr(dm, "KHOA", str(tmp_path / "khoa_mr.json"))
    _ghi_ban_1(tmp_path / "cu", mo_hinh, dm.cau_hinh_demo(khoa, "mo_rong"))
    ra, thay = tmp_path / "ra", []

    def chay(duong, dat):
        def kiem_tra_gia(mh, mh_nap, nc):
            thay.append(sorted(f for f in os.listdir(ra) if f.startswith(dm.FILE_META)))
            return {"dat": dat}
        monkeypatch.setattr(dm, "kiem_tra", kiem_tra_gia)
        them = ["--chuyen-doi", str(tmp_path / "cu")] if duong == "chuyen_doi" else []
        return dm.main(["--ra", str(ra), *them])
    return SimpleNamespace(chay=chay, ra=ra, thay=thay, khoa=khoa, cu=tmp_path / "cu")


@pytest.mark.parametrize("duong", ["tinh_san", "chuyen_doi"])
def test_main_chi_dat_meta_khi_doi_chieu_dat(chay_main, duong, capsys):
    m = chay_main
    truoc = {f: os.path.getmtime(os.path.join("results/demo", f)) for f in os.listdir("results/demo")}
    assert m.chay(duong, True) == 0
    assert m.thay == [[dm.FILE_META_CHO]]                         # lúc đối chiếu chưa có meta.json
    assert (m.ra / dm.FILE_META).exists() and not (m.ra / dm.FILE_META_CHO).exists()
    dm.nap_du_lieu(str(m.ra), kiem_sha=True, khoa=m.khoa)
    assert json.loads((m.ra / f"log_{duong}.json").read_text(encoding="utf8"))["doi_chieu_phat_trien"]["dat"]
    # Chạy lại mà đối chiếu không đạt: không còn meta.json, kể cả bản đạt của lần trước (mảng đã bị ghi đè).
    capsys.readouterr()
    assert m.chay(duong, False) == 1
    assert "LỖI: dữ liệu vừa tạo không trùng cấu hình khoá" in capsys.readouterr().err
    assert not [f for f in os.listdir(m.ra) if f.startswith(dm.FILE_META)]
    with pytest.raises(dm.LoiDuLieuDemo, match="Chưa có dữ liệu"):
        dm.nap_du_lieu(str(m.ra), khoa=m.khoa)
    # Log mặc định nằm cạnh dữ liệu, không đè số liệu đã commit.
    assert truoc == {f: os.path.getmtime(os.path.join("results/demo", f)) for f in os.listdir("results/demo")}


@pytest.mark.parametrize("duong", ["tinh_san", "chuyen_doi"])
def test_main_loi_giua_chung_khong_de_lai_meta(chay_main, duong, monkeypatch, capsys):
    m = chay_main
    that = dm.nap_du_lieu

    def hong(thu_muc, **k):                                       # một file hỏng sau khi ghi, trước khi nạp lại
        open(ns.file_mang(thu_muc, "ca_V"), "wb").close()
        return that(thu_muc, **k)
    monkeypatch.setattr(dm, "nap_du_lieu", hong)
    assert m.chay(duong, True) == 1
    loi = capsys.readouterr().err
    assert "LỖI: ca_V.npy: SHA-256" in loi and "Không có meta.json" in loi and "Traceback" not in loi
    assert not [f for f in os.listdir(m.ra) if f.startswith(dm.FILE_META)]


def test_chuyen_doi_lech_mang_khong_dat_meta(chay_main, monkeypatch, capsys):
    m = chay_main
    that = ns.doc_mang
    monkeypatch.setattr(ns, "doc_mang", lambda tm: {**(z := that(tm)), "lsa_s": z["lsa_s"] + 1e-12})
    assert m.chay("chuyen_doi", True) == 1
    assert "mảng khác bản 1 sau khi chuyển: ['lsa_s']" in capsys.readouterr().err
    assert m.thay == [] and not [f for f in os.listdir(m.ra) if f.startswith(dm.FILE_META)]


def test_chuyen_doi_thieu_ban_1_giu_du_lieu_dang_co(chay_main, capsys):
    m = chay_main
    assert m.chay("chuyen_doi", True) == 0
    os.remove(m.cu / dm.FILE_META)
    assert m.chay("chuyen_doi", True) == 1
    assert "chưa bị đổi" in capsys.readouterr().err
    dm.nap_du_lieu(str(m.ra), kiem_sha=True, khoa=m.khoa)


# --- ngày 19, sửa sau review: file hỏng, luồng nạp, hiển thị ----------------------------------------


@pytest.mark.parametrize("ten,noi_dung", [
    (dm.FILE_META, ""), (dm.FILE_META, "{hong"), (dm.FILE_META, "[]"),
    (dm.FILE_TAI_LIEU, ""), (dm.FILE_TAI_LIEU, "[{"), (dm.FILE_TAI_LIEU, "{}"), (dm.FILE_TAI_LIEU, "[]"),
    ("ca_V.npy", ""), ("lsa_U.npy", ""), ("X_data.npy", "")])
def test_file_rong_hoac_hong_bao_ro_tren_trang(thu_muc_luu, monkeypatch, ten, noi_dung):
    (thu_muc_luu / ten).write_text(noi_dung, encoding="utf8")
    with pytest.raises(dm.LoiDuLieuDemo, match="không đọc được dữ liệu tính sẵn.*python -m src.demo"):
        dm.nap_du_lieu(str(thu_muc_luu), khoa=KHOA_THU)
    at = _app(thu_muc_luu, monkeypatch)
    assert not at.exception and len(at.error) == 1
    assert "không đọc được dữ liệu tính sẵn" in at.error[0].value and "python -m src.demo" in at.error[0].value


def test_nap_npy_cut_ngan_bao_ro(thu_muc_luu):
    for ten in ("lsa_V", "lsa_U"):                                # một mảng đọc hết, một mảng ánh xạ
        f = ns.file_mang(str(thu_muc_luu), ten)
        goc = open(f, "rb").read()
        open(f, "wb").write(goc[:-16])
        with pytest.raises(dm.LoiDuLieuDemo, match="npy hỏng"):
            dm.nap_du_lieu(str(thu_muc_luu), khoa=KHOA_THU)
        open(f, "wb").write(goc)
    dm.nap_du_lieu(str(thu_muc_luu), khoa=KHOA_THU, kiem_sha=True)


def test_meta_thieu_sha_khong_duoc_coi_la_da_kiem(thu_muc_luu):
    f = thu_muc_luu / dm.FILE_META
    meta = json.loads(f.read_text(encoding="utf8"))
    del meta["sha256"]
    f.write_text(json.dumps(meta), encoding="utf8")
    with pytest.raises(dm.LoiDuLieuDemo, match="thiếu SHA-256"):
        dm.nap_du_lieu(str(thu_muc_luu), khoa=KHOA_THU, kiem_sha=True)


def test_meta_thieu_sha_cua_mot_file(thu_muc_luu):
    f = thu_muc_luu / dm.FILE_META
    meta = json.loads(f.read_text(encoding="utf8"))
    del meta["sha256"]["ca_U.npy"]
    f.write_text(json.dumps(meta), encoding="utf8")
    with pytest.raises(dm.LoiDuLieuDemo, match="thiếu SHA-256 của ca_U.npy"):
        dm.nap_du_lieu(str(thu_muc_luu), khoa=KHOA_THU, kiem_sha=True)


def test_nap_loi_in_mot_dong_log(capsys):
    def ham():
        raise ns.LoiDuLieuDemo("hỏng\nở hai dòng")
    viec = ns.NapMotLan(ham).bat_dau()                            # như lifespan: không ai gọi lay()
    assert isinstance(viec.exception(5), ns.LoiDuLieuDemo)
    assert capsys.readouterr().out == "DEMO_NAP_LOI LoiDuLieuDemo: hỏng ở hai dòng\n"


def test_khong_tao_duoc_luong_thi_bao_loi_chu_khong_treo(monkeypatch, capsys):
    bo = ns.NapMotLan(lambda: 42, han_s=5)
    with monkeypatch.context() as mp:
        mp.setattr(ns.threading.Thread, "start", lambda self: (_ for _ in ()).throw(RuntimeError("can't start new thread")))
        viec = bo.bat_dau()                                       # không ném lỗi, server vẫn khởi động được
        assert viec.done()
        with pytest.raises(ns.LoiDuLieuDemo, match="Không tạo được luồng"):
            bo.lay()
    assert "DEMO_NAP_LOI" in capsys.readouterr().out
    assert bo.lay() == 42 and bo.xong                             # phiên sau nạp lại được


def test_lay_co_thoi_han_va_khong_nap_lan_hai():
    mo = threading.Event()
    bo = ns.NapMotLan(lambda: mo.wait(10) and "xong", han_s=0.1)
    with pytest.raises(ns.LoiDuLieuDemo, match="quá 0.1 giây"):
        bo.lay()
    mo.set()
    assert bo.bat_dau().result(5) == "xong" and bo.lay() == "xong" and bo.so_lan_chay == 1
    assert ns.HAN_CHO_S == 120 and ns.NapMotLan(lambda: 1)._han_s == 120


def test_lay_nem_lai_timeout_cua_chinh_ham():
    def ham():
        raise TimeoutError("ổ đĩa không trả lời")
    with pytest.raises(TimeoutError, match="ổ đĩa"):
        ns.NapMotLan(ham).lay()


@pytest.mark.parametrize("goc,mong", [
    ("CO<sub&rt;2</sub&rt;-Ethanol", "CO2-Ethanol"),
    ("CO&lt;sub&gt;2&lt;/sub&gt; gas", "CO2 gas"),
    ("Li<SUB&rt;4</SUB&rt;Ti", "Li4Ti"),
    ("10<sup&rt;12</sup&rt; W", "10^12 W"), ("<SUP>13</SUP>C", "^13C"),
    ('<p class=""HeadingRunIn""&rt;<strong&rt;A new <em&rt;Aus bus </em&rt;Mayr</strong&rt;', "A new Aus bus Mayr"),
    ('to-<mml:math altimg="si1.gif" xmlns:xs=""http://w.org/a?b=1""><mml:mi>x</mml:mi></mml:math>', "to-x"),
    ('2.8-<tex-math notation=""LaTeX""&rt;$\\mu$ </tex-math&rt;m', "2.8-$\\mu$ m"),
    ("Abaco, <br /&rt;The Bahamas", "Abaco, The Bahamas"),
    ("LHC<newline/&rt;and", "LHC and"),
    ("Lithium &amp; Smith&E", "Lithium & Smith&E"),
    ("&amp;lt;i&amp;gt;", "&lt;i&gt;"),                           # chỉ giải mã một lượt
    # Dấu "<", ">" có nghĩa phải còn nguyên.
    ("p < 0.05", "p < 0.05"), ("p &lt; 0.05", "p < 0.05"), ("p<0.05 and q>0.1", "p<0.05 and q>0.1"),
    ("a <b and c> d", "a <b and c> d"), ("galaxies of z\u00a0<\u00a00.1", "galaxies of z\u00a0<\u00a00.1"),
    ("(<Special Issue&rt;TRANSLOG)", "(<Special Issue>TRANSLOG)"), ("along <100> axis", "along <100> axis"),
    ("60% &OV0312;O2max", "60% &OV0312;O2max"),
])
def test_tieu_de_hien(goc, mong):
    assert dm.tieu_de_hien(goc) == mong


def test_url_doi():
    from urllib.parse import unquote
    goc = "10.1002/(sici)1097-0010(20000501)80:6&lt;711::aid-jsfa593&rt;3.0.co;2-6"
    u = dm.url_doi(goc)
    assert u == ("https://doi.org/10.1002/%28sici%291097-0010%2820000501%2980%3A6%3C711%3A%3Aaid-jsfa593%3E3.0.co%3B2-6")
    assert unquote(u) == "https://doi.org/10.1002/(sici)1097-0010(20000501)80:6<711::aid-jsfa593>3.0.co;2-6"
    assert dm.url_doi("10.1016/j.x.2000.01_a-b") == "https://doi.org/10.1016/j.x.2000.01_a-b"      # DOI thường không đổi
    assert dm.url_doi("https://doi.org/10.1/a") == "https://doi.org/10.1/a"
    assert not set(dm.url_doi('10.1/a)b](javascript:x) "<script>')) & set('()[]<>" ')


def test_app_hien_doi_wiley_va_tieu_de_co_the_an_toan(tmp_path, monkeypatch):
    """Dữ liệu trên đĩa giữ nguyên; trang hiện tiêu đề đã bỏ thẻ, vẫn thoát ký tự Markdown, và liên kết đã mã hoá."""
    m1, tu_vung, lsa, ca, tai_lieu = _kho()
    doi = "10.1002/(sici)1&lt;711::aid-x&rt;3.0.co;2-6"
    tai_lieu[0].update(doi=doi, tieu_de="Quantum <i&rt;in vitro</i&rt; [x](http://a) p < 0.05 &lt;script src=x&gt;")
    dm.luu_du_lieu(str(tmp_path), m1.X, tu_vung, lsa, ca, tai_lieu, _cau_hinh(), np.arange(m1.n))
    (tmp_path / "khoa_thu.json").write_text(json.dumps(KHOA_THU), encoding="utf8")
    at = _app(tmp_path, monkeypatch)
    at.text_input(key="cau").input("quantum entanglement photon")
    at.button[0].click().run()
    assert not at.exception
    dong = next(x.value for x in at.markdown if "aid-x" in x.value)
    assert "](https://doi.org/10.1002/%28sici%291%3C711%3A%3Aaid-x%3E3.0.co%3B2-6)**" in dong
    assert "Quantum in vitro \\[x\\]\\(http://a\\) p \\< 0.05 \\<script src=x\\>" in dong
    assert not any(x.allow_html for x in at.markdown)
    assert dm.nap_du_lieu(str(tmp_path), khoa=KHOA_THU).doi[0] == doi


# --- ngày 19, sửa sau review: script đo không đè số liệu cũ, không đoán bản đang đo --------------------


@pytest.mark.parametrize("tham_so", [[], ["1"], ["1", "ghi chú"], ["1", "ghi chú", "moi_nhat"], ["x", "ghi chú", "cu"]])
def test_do_mo_demo_bat_buoc_neu_cach(tham_so):
    import subprocess
    truoc = open("results/demo/mo_demo.jsonl", "rb").read()
    kq = subprocess.run(["sh", "results/demo/_do_mo_demo.sh", *tham_so], capture_output=True, text=True)
    assert kq.returncode == 2 and "cách dùng" in kq.stderr and kq.stdout == ""
    assert open("results/demo/mo_demo.jsonl", "rb").read() == truoc


def test_do_demo_khong_de_file_co_san(tmp_path):
    import subprocess
    import sys
    f = tmp_path / "so_cu.json"
    f.write_text("{}", encoding="utf8")
    for ts in ([], ["--ra", str(f)]):
        kq = subprocess.run([sys.executable, "results/demo/_do_demo.py", *ts], capture_output=True, text=True)
        assert kq.returncode == 2 and "--ra" in kq.stderr
    assert f.read_text(encoding="utf8") == "{}"
