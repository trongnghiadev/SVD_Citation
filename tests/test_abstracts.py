"""Kiểm tra các hàm thuần của src/abstracts.py (không gọi mạng)."""
import urllib.parse

from src.abstracts import (
    bo_ten_tap_chi,
    cat_duoi_ban_quyen,
    chon_bai_tap_chi,
    chuan_hoa_doi_tra_ve,
    doi_de_hoi,
    dung_tu_chi_muc_nguoc,
    hoi_duoc_theo_lo,
    lam_sach,
    so_tu,
    url_lo,
)


def test_dung_tu_chi_muc_nguoc_dung_thu_tu():
    chi_muc = {"the": [0, 3], "cat": [1], "saw": [2], "dog": [4]}
    assert dung_tu_chi_muc_nguoc(chi_muc) == "the cat saw the dog"


def test_dung_tu_chi_muc_nguoc_rong_va_vi_tri_trong():
    assert dung_tu_chi_muc_nguoc(None) == ""
    assert dung_tu_chi_muc_nguoc({}) == ""
    # vị trí 1 bị thiếu: bỏ qua, không chèn gì
    assert dung_tu_chi_muc_nguoc({"a": [0], "b": [2]}) == "a b"


def test_cat_duoi_ban_quyen_wiley_khong_cat_sai_o_dau_cham():
    s = "We find a gap. (© 2007 WILEY-VCH Verlag GmbH & Co. KGaA, Weinheim)"
    con, n = cat_duoi_ban_quyen(s)
    assert n == "©" and con == "We find a gap."


def test_cat_duoi_ban_quyen_copyright_va_elsevier():
    s = "Results are shown. Copyright © 2004 Elsevier B.V. All rights reserved."
    assert cat_duoi_ban_quyen(s) == ("Results are shown.", "©")


def test_cat_duoi_ban_quyen_khong_cat_khi_khong_co_dau_hieu():
    s = "Nothing to remove here."
    assert cat_duoi_ban_quyen(s) == (s, None)


def test_lam_sach_ban_quyen_aps():
    s, dv = lam_sach("Spin waves are measured in thin films. © 1995 The American Physical Society.",
                     "Physical Review B")
    assert "©" not in s and "Physical Society" not in s
    assert s == "Spin waves are measured in thin films."
    assert dv["cau_ban_quyen"] == 1


def test_lam_sach_ban_quyen_o_dau():
    s, _ = lam_sach("© 2010 Wiley Periodicals, Inc. We studied mice. The result holds.", "")
    assert s == "We studied mice. The result holds."


def test_lam_sach_bo_the_jats_va_nhan_abstract():
    tho = "<jats:title>Abstract</jats:title><jats:p>Heat &amp; mass <jats:italic>transfer</jats:italic>.</jats:p>"
    s, _ = lam_sach(tho, "")
    assert s == "Heat & mass transfer."
    assert lam_sach("ABSTRACT: Short text here.", "")[0] == "Short text here."


def test_lam_sach_ten_tap_chi_phan_biet_hoa_thuong():
    tho = ("This review of health communication research appeared in Health Communication. "
           "HEALTH COMMUNICATION is cited.")
    s, dv = lam_sach(tho, "Health Communication")
    assert "health communication research" in s  # nội dung viết thường được giữ
    assert "Health Communication" not in s and "HEALTH COMMUNICATION" not in s
    assert dv["ten_tap_chi"] == 2


def test_bo_ten_tap_chi_bo_chu_the_o_dau():
    s, n = bo_ten_tap_chi("As reported in Journal of Urology, x.", "The Journal of Urology")
    assert n == 1 and "Journal of Urology" not in s


def test_bo_ten_tap_chi_mot_tu_khong_xoa():
    s, n = bo_ten_tap_chi("Blood pressure rose.", "Blood")
    assert n == 0 and s == "Blood pressure rose."


def test_lam_sach_tom_tat_gia_taylor_francis():
    tho = "(2004). The state of the profession. Journal of Audiovisual Media in Medicine: Vol. 27, No. 1, pp. 20-23."
    s, dv = lam_sach(tho, "Journal of Audiovisual Media in Medicine")
    assert s == "" and dv["tom_tat_gia"] == 1


def test_lam_sach_khong_xoa_noi_dung_binh_thuong():
    tho = "We propose a fast method. It reduces error by 40% (p < 0.01)."
    assert lam_sach(tho, "Physics in Medicine & Biology")[0] == tho


def test_so_tu():
    assert so_tu("a b  c\nd") == 4
    assert so_tu("") == 0


def test_doi_de_hoi_giai_ma_sici():
    d = "10.1002/(sici)1097-0142(19961115)78:10&lt;2078::aid-cncr7&rt;3.3.co;2-8"
    assert doi_de_hoi(d) == "10.1002/(sici)1097-0142(19961115)78:10<2078::aid-cncr7>3.3.co;2-8"
    assert doi_de_hoi("10.1021/JA107403P") == "10.1021/ja107403p"


def test_chuan_hoa_doi_tra_ve():
    assert chuan_hoa_doi_tra_ve("https://doi.org/10.1021/JA107403P") == "10.1021/ja107403p"
    assert chuan_hoa_doi_tra_ve(None) == ""


def test_hoi_duoc_theo_lo():
    assert hoi_duoc_theo_lo("10.1/abc(1)<2>;3")
    assert not hoi_duoc_theo_lo("10.1/a|b")
    assert not hoi_duoc_theo_lo("10.1/a,b")


def test_url_lo_khong_co_thong_tin_ca_nhan_va_ma_hoa_dung():
    u = url_lo(["10.1/a<b>", "10.2/c"], None)
    q = urllib.parse.parse_qs(urllib.parse.urlparse(u).query)
    assert q["filter"] == ["doi:10.1/a<b>|10.2/c"]
    assert "mailto" not in u and "api_key" not in u and "@" not in u
    assert "api_key=K" in url_lo(["10.1/a"], "K")


def test_chon_bai_tap_chi_theo_pheu():
    docs = {
        "d1": [3, "A study of four words", "J A", "2000", 0],
        "d2": [3, "a STUDY of four words", "J B", "2001", 0],   # trùng tiêu đề (không phân biệt hoa thường)
        "d3": [3, "Too short title", "J A", "2000", 0],          # dưới 4 từ
        "d4": [2, "Book chapter with enough words", "J A", "2000", 0],  # không phải bài tạp chí
        "d5": [3, "No journal name given here", "", "2000", 0],  # thiếu tên tạp chí
        "d6": [3, "Another valid journal article title", "J C", "1999", 0],
    }
    assert [d for d, _, _ in chon_bai_tap_chi(docs)] == ["d1", "d6"]


def test_lam_sach_bo_trich_dan_viet_tat_va_url():
    tho = ("We raise new questions on the amniotic egg. J. Morphol. 278:574-591, 2017. "
           "© 2017 Wiley Periodicals, Inc.")
    s, dv = lam_sach(tho, "Journal of Morphology")
    assert s == "We raise new questions on the amniotic egg."
    s, _ = lam_sach("Data are online at https://doi.org/10.1093/chromsci/5.4.27A now.", "")
    assert "chromsci" not in s


def test_lam_sach_bo_khoi_citation_format_aacr():
    tho = ("Tumors shrank in all mice. Citation Format: A B. Title [abstract]. In: Proceedings; "
           "Cancer Res 2018;78(13 Suppl):Abstract nr 3068.")
    assert lam_sach(tho, "Cancer Research")[0] == "Tumors shrank in all mice."


def test_lam_sach_trang_dich_khong_phai_tom_tat():
    assert lam_sach("Quaker History - Volume 79, Number 1, Spring 1990", "Quaker History")[0] == ""
    oxford = ("Letter. (March 15, 1966) Get access Journal of Chromatographic Science, Volume 5, "
              "Issue 4, April 1967, Page 27A, Published: 01 April 1967")
    assert lam_sach(oxford, "Journal of Chromatographic Science")[1]["tom_tat_gia"] == 1


def test_url_crossref():
    from src.abstracts import url_crossref
    q = urllib.parse.parse_qs(urllib.parse.urlparse(url_crossref(["10.1/a(b)", "10.2/c"])).query)
    assert q["filter"] == ["doi:10.1/a(b),doi:10.2/c"]
    assert q["select"] == ["DOI,abstract"]


def test_lam_sach_tat_ca_uu_tien_openalex_roi_crossref(tmp_path):
    import json
    from src.abstracts import lam_sach_tat_ca
    dai = " ".join(["word"] * 25)
    (tmp_path / "openalex").mkdir()
    (tmp_path / "crossref").mkdir()
    oa = {"lo": 0, "dois": ["a", "b", "c"], "tim_thay": ["a", "b"],
          "tom_tat": {"a": dai + ". © 2001 Elsevier Ltd.", "b": "too short", "c": None}}
    cr = {"lo": 0, "dois_hoi": ["b", "c"], "tom_tat": {"b": "<jats:p>" + dai + "</jats:p>", "c": None}}
    (tmp_path / "openalex" / "lo_00000.json").write_text(json.dumps(oa), encoding="utf8")
    (tmp_path / "crossref" / "lo_00000.json").write_text(json.dumps(cr), encoding="utf8")
    ra = tmp_path / "sach.jsonl"
    tk = lam_sach_tat_ca([("a", "t", "J A"), ("b", "t", "J B"), ("c", "t", "J C")], str(tmp_path), str(ra))
    dong = [json.loads(x) for x in ra.read_text(encoding="utf8").splitlines()]
    assert [(r["doi"], r["nguon"], r["so_tu"]) for r in dong] == [("a", "openalex", 25), ("b", "crossref", 25)]
    assert tk["co_tom_tat_tu_20"] == 2 and tk["them_tu_crossref"] == 1 and tk["so_bai_da_hoi"] == 3
