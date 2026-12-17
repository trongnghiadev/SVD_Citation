"""Kiểm tra các quy tắc làm sạch thêm khi rà soát ngày 3: trang không phải tóm tắt, văn bản lặp,
tên tạp chí viết tắt liền chữ.

Văn bản trong test là câu tự viết mô phỏng dạng lỗi, không chép tóm tắt thật.
"""
import json

import pytest

from src.abstracts import lam_sach, lam_sach_tat_ca, loai_tom_tat_gia, van_ban_lap

DAI = " ".join(f"word{i}" for i in range(30))


@pytest.mark.parametrize("tho, loai", [
    ("Search Bar to Enter New Query quick field: Author Year Fulltext, e.g. ApJ body of article",
     "tim_kiem_ads"),
    ("Log in or Register Subscribe to journalSubscribe Get new issue alerts Enter your Email address",
     "dang_nhap_wolters_kluwer"),
    ("HAL is a multi-disciplinary open access archive for the deposit of research documents",
     "gioi_thieu_hal"),
    ("Ce document est protégé par la loi sur le droit d'auteur. Toute reproduction est interdite.",
     "ban_quyen_khong_tieng_anh"),
    ("Presents a listing of the editorial board and staff for this issue of the publication.",
     "danh_sach_ban_bien_tap"),
    ("ChemInform is a weekly Abstracting Service, delivering concise information.", "cheminform"),
])
def test_trang_khong_phai_tom_tat(tho, loai):
    assert loai_tom_tat_gia(tho) == loai
    s, dv = lam_sach(tho, "")
    assert s == "" and dv["tom_tat_gia"] == 1 and dv["loai_gia"] == loai


def test_tom_tat_binh_thuong_khong_bi_coi_la_gia():
    t = "We search for new queries in a bar chart of the archive and register the results."
    assert loai_tom_tat_gia(t) is None
    assert lam_sach(t, "")[1]["loai_gia"] is None


@pytest.mark.parametrize("tho, ra", [
    ("The iron line was seen before (Porquet & Reeves 2003, A&A, 408, 119). It is broad.",
     "The iron line was seen before (Porquet & Reeves). It is broad."),
    ("A solver was described by Smith et al. (2005, A&A, 444, 337). We compare with it.",
     "A solver was described by Smith et al. (). We compare with it."),
    ("We follow the method of Lee et al. (1996, ApJ, 456, 217) to estimate the field.",
     "We follow the method of Lee et al. () to estimate the field."),
    ("Recent work on beams (Abe et al., 2012, JASA 132, 3018-3029) is extended here.",
     "Recent work on beams (Abe et al.,) is extended here."),
    ("Earlier work [Brown et al. (2009, JASA 125(6), 3936-3949)] used one array.",
     "Earlier work [Brown et al. ()] used one array."),
    ("An exact test [Mehta and Patel, JASA 78:427-434] is used for the tables.",
     "An exact test [Mehta and Patel, ] is used for the tables."),
    ("We study galaxies with broken discs, published in MNRAS, 2014, 441.",   # mẫu tập-số bắt trước
     "We study galaxies with broken discs, published in."),
    ("Older data are given in a report and also A. J. 62, 4. More data follow.",
     "Older data are given in a report and also. More data follow."),
    ("It was suggested in [Phys. Rev. Lett., v. 113, 254101 (2014)] to use noise.",
     "It was suggested in [ ] to use noise."),
    ("The model (Rose and Hill, Phys. Rev. Lett., vol. 80(4), 1998, p. 724) is used.",
     "The model (Rose and Hill,) is used."),
    ("A letter in Phys. Rev. Lett. reported the same effect in thin films.",
     "A letter in reported the same effect in thin films."),
    ("Our earlier paper, accepted for ApJ, shows the same trend in the outer disc.",
     "Our earlier paper,, shows the same trend in the outer disc."),
    ("These stars were listed in the PASP 112, 1450 catalogue last year.",
     "These stars were listed in the catalogue last year."),
])
def test_bo_ten_viet_tat_lien_chu(tho, ra):
    s, dv = lam_sach(tho, "")
    assert s == ra
    assert dv["doan_trich_dan"] >= 1


@pytest.mark.parametrize("cau", [
    "Prolactin (PRL) levels rose, and the PRL 2 receptor was expressed in all samples.",   # PRL = prolactin
    "Pulmonary arterial systolic pressure (PASP) was 40 mmHg in group A and 35 in group B.",
    "The enzyme came from Streptomyces sp. AJ 9463, which produces a chitinase.",          # mã chủng
    "The cohort was described by Forster AJ, Wells GA and colleagues in detail.",            # tên tác giả
    "Williams, A. J. 1980. Breeding biology of the species was studied in detail.",          # tác giả + năm
    "The A&A group of cells responded strongly, while the AJ line did not.",
    "Phage PRD 1 showed lower inactivation rates than other phages in soil.",
])
def test_khong_xoa_nham_viet_tat(cau):
    s, dv = lam_sach(cau, "")
    assert s == cau
    assert dv["doan_trich_dan"] == 0


def test_van_ban_lap_dem_theo_doi():
    vb = {"a": ["X", "X"], "b": ["X"], "c": ["Y"], "d": ["X"], "e": ["Y"], "f": [""], "g": [""], "h": [""]}
    # "X" ở 3 DOI (a đếm một lần dù có ở hai nguồn), "Y" ở 2 DOI, văn bản rỗng không tính
    assert van_ban_lap(vb) == {"X"}
    assert van_ban_lap(vb, nguong=2) == {"X", "Y"}


def test_lam_sach_tat_ca_bo_van_ban_lap_va_dung_crossref(tmp_path):
    lap = "Log in to read more. " + DAI          # cùng một trang ở 3 bài
    that = "Real abstract here. " + DAI
    (tmp_path / "openalex").mkdir()
    (tmp_path / "crossref").mkdir()
    oa = {"lo": 0, "dois": ["a", "b", "c", "d"], "tim_thay": ["a", "b", "c", "d"],
          "tom_tat": {"a": lap, "b": lap, "c": lap, "d": that}}
    cr = {"lo": 0, "dois_hoi": ["a"], "tom_tat": {"a": "<jats:p>Crossref text. " + DAI + "</jats:p>"}}
    (tmp_path / "openalex" / "lo_00000.json").write_text(json.dumps(oa), encoding="utf8")
    (tmp_path / "crossref" / "lo_00000.json").write_text(json.dumps(cr), encoding="utf8")
    ra = tmp_path / "sach.jsonl"
    can = []
    tk = lam_sach_tat_ca([(x, "t", "J") for x in "abcd"], str(tmp_path), str(ra), can)
    dong = {r["doi"]: r for r in map(json.loads, ra.read_text(encoding="utf8").splitlines())}
    assert set(dong) == {"a", "d"}                       # b, c không còn văn bản nào
    assert dong["a"]["nguon"] == "crossref" and dong["d"]["nguon"] == "openalex"
    # "a" mất văn bản lặp nhưng còn tóm tắt Crossref nên không tính; chỉ b, c mất hẳn tóm tắt
    assert tk["so_van_ban_lap"] == 1 and tk["bai_tom_tat_lap"] == 2
    assert tk["co_tom_tat_tu_20"] == 2 and tk["them_tu_crossref"] == 1
    assert tk["chua_hoi_crossref"] == 2 and sorted(can) == [(0, "b"), (0, "c")]


def test_bo_sung_crossref_chi_hoi_bai_chua_hoi(tmp_path, monkeypatch):
    import src.abstracts as ab
    lap = "Log in to read more. " + DAI
    (tmp_path / "openalex").mkdir()
    (tmp_path / "crossref").mkdir()
    oa = {"lo": 0, "dois": ["a", "b", "c", "d"], "tim_thay": ["a", "b", "c", "d"],
          "tom_tat": {"a": lap, "b": lap, "c": lap, "d": "short"}}
    cr = {"lo": 0, "dois_hoi": ["a", "d"], "tom_tat": {"a": None, "d": None}}
    (tmp_path / "openalex" / "lo_00000.json").write_text(json.dumps(oa), encoding="utf8")
    (tmp_path / "crossref" / "lo_00000.json").write_text(json.dumps(cr), encoding="utf8")
    da_hoi = []

    def gia_hoi(url):
        da_hoi.append(url)
        return {"message": {"items": [{"DOI": "B", "abstract": "<jats:p>New text. " + DAI + "</jats:p>"}]}}, {}

    monkeypatch.setattr(ab, "hoi", gia_hoi)
    tk = ab.bo_sung_crossref([(x, "t", "J") for x in "abcd"], str(tmp_path), 0, str(tmp_path / "log.txt"))
    assert tk["bai_can_hoi"] == 2 and tk["so_lan_hoi"] == 1 and tk["co_tom_tat"] == 1
    assert "doi:b" in da_hoi[0] and "doi:c" in da_hoi[0] and "doi:a" not in da_hoi[0]
    lo = json.loads((tmp_path / "crossref" / "lo_00000.json").read_text(encoding="utf8"))
    assert lo["dois_hoi"] == ["a", "d", "b", "c"] and lo["tom_tat"]["b"].startswith("<jats:p>New")
    # chạy lại: không còn bài nào cần hỏi
    tk2 = ab.bo_sung_crossref([(x, "t", "J") for x in "abcd"], str(tmp_path), 0, str(tmp_path / "log.txt"))
    assert tk2["bai_can_hoi"] == 0
