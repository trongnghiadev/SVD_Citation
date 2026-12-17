"""Kiểm tra các quy tắc thêm ở lần rà soát thứ ba (ngày 3, trước mọi điểm truy hồi): trang đích Atypon
có chữ dính liền, khối "Citation Information:", trích dẫn dính số, câu khuôn mẫu gắn với một tạp chí,
``bai_tom_tat_lap`` chỉ đếm bài cuối cùng không còn tóm tắt, và ``bo_sung_crossref`` bỏ qua lô lỗi 4xx.

Văn bản trong test là câu tự viết mô phỏng dạng lỗi, không chép tóm tắt thật.
"""
import json

import pytest

import src.abstracts as ab
from src.abstracts import lam_sach, lam_sach_tat_ca, loai_tom_tat_gia

DAI = " ".join(f"word{i}" for i in range(30))


# ---------------------------------------------------------------------------
# 1. Trang đích có chữ dính liền
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tho, loai", [
    # các nút bấm dính vào nhau khi dựng lại từ chỉ mục ngược
    ("Letters 1 May 1970 A Short Note A. B. Writer, M.D.Search for more papers by this authorAuthor, Article "
     "Information SectionsAboutPDF ToolsAdd to favoritesDownload CitationsTrack CitationsPermissions "
     "ShareFacebookTwitterEmail ExcerptTo the editor: we saw three cases.", "trang_dich_atypon"),
    ("Some news title here SectionsAboutPDF ToolsAdd to favoritesShare page and more text follows here.",
     "trang_dich_atypon"),
    ("A long page with buttons PermissionsfavoritesDownload CitationsReprints and other words here.",
     "trang_dich_nxb"),
    ("Page text Track CitationsPermissions ShareFacebook and the rest of the page.", "trang_dich_atypon"),
    ("Jane Roe Jane Roe More articles by this author , John Doe and the rest of the page.", "trang_dich_atypon"),
    ("Back to table of contents Previous article Next article Community NewsFull Access Title here.",
     "trang_dich_atypon"),
    ("Citation and referencesMore Options Share onFacebook Other access optionsGet e-Alerts page.",
     "trang_dich_atypon"),
    ("Some Author Some University Search for more articles by this author PDFPDF PLUS Full Text.",
     "trang_dich_atypon"),
])
def test_trang_dich_chu_dinh_lien(tho, loai):
    assert loai_tom_tat_gia(tho) == loai
    s, dv = lam_sach(tho, "")
    assert s == "" and dv["loai_gia"] == loai


@pytest.mark.parametrize("cau", [
    "We download citations from two databases and track citations of each paper over ten years.",
    "In the usability test, users add to favorites the items they want to read later.",
    "Readers can go back to the table of contents of each volume, and other access routes exist.",
])
def test_cau_thuong_khong_bi_coi_la_trang_dich(cau):
    assert loai_tom_tat_gia(cau) is None
    assert lam_sach(cau, "")[0] == cau


# ---------------------------------------------------------------------------
# 2. Khối "Citation Information:" và trích dẫn dính số
# ---------------------------------------------------------------------------


def test_bo_khoi_citation_information():
    tho = ("Tumors shrank in all treated mice. Citation Information: Cancer Res 2010;70(24 Suppl):"
           "Abstract nr P1-01-01.")
    s, dv = lam_sach(tho, "")
    assert s == "Tumors shrank in all treated mice."
    assert dv["doan_trich_dan"] >= 1


def test_citation_information_co_khoang_trang_truoc_hai_cham():
    tho = "Tumors shrank in all treated mice. Citation Information : Cancer Res 2010;70(24 Suppl):Abstract nr P1."
    assert lam_sach(tho, "")[0] == "Tumors shrank in all treated mice."


def test_citation_information_roi_citation_format():
    tho = ("Growth slowed. Citation Information: Mol Cancer Ther 2013;12(11 Suppl):C1. Citation Format: "
           "A B, C D. Title [abstract]. In: Proceedings; 2013.")
    assert lam_sach(tho, "")[0] == "Growth slowed."


def test_bo_trich_dan_dinh_so():
    tho = "I refer to an earlier article (Ann Intern Med72:419-422, 1970) on the same vaccine."
    s, dv = lam_sach(tho, "")
    assert "Med72" not in s and "419" not in s and "1970" not in s
    assert s.startswith("I refer to an earlier article (") and s.endswith(") on the same vaccine.")
    assert dv["doan_trich_dan"] == 1


@pytest.mark.parametrize("cau", [
    "Carp tolerate salinity well (direct transfer LC50: 11 715 mg per litre) in the lower reaches.",
    "The hazard ratio in NHS2: 1-14 years was 0.81 and it was higher in older women.",
    "Cyclists rode in hypoxic conditions (FiO2: 0.145) and in hot conditions as well.",
])
def test_khong_xoa_nham_chu_dinh_so(cau):
    s, dv = lam_sach(cau, "")
    assert s == cau and dv["doan_trich_dan"] == 0


# ---------------------------------------------------------------------------
# 3. Câu và khối khuôn mẫu
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tho, ra, mau", [
    ("// Anna Bell 1, Carl Dunn 1,* 1 Department of Biology, Some University, Some City, Some Country "
     "* These authors have contributed equally to this work Correspondence to: Carl Dunn, email: // "
     "Keywords: cells, growth Received: March 1, 2015 Accepted: May 2, 2015 Published: May 20, 2015 "
     "ABSTRACT We studied cell growth in culture.", "We studied cell growth in culture.", "khoi_dau_bai"),
    # chỉ mục ngược để lại khoảng trắng trước dấu hai chấm
    ("// Anna Bell 1 1 Department of Physics, Some University Correspondence to : Anna Bell , email : // "
     "Keywords : waves Received : June 19, 2014 Accepted : June 26, 2014 Published : June 29, 2014 Abstract "
     "Waves were damped in the tank.", "Waves were damped in the tank.", "khoi_dau_bai"),
    ("* These authors contributed equally to this work. We measured the flow in two pipes.",
     "We measured the flow in two pipes.", "dong_gop_nhu_nhau"),
    ("Correspondence to: Carl Dunn, e-mail: cdunn@example.org We measured the decay rate.",
     "We measured the decay rate.", "dia_chi_lien_he"),
    ("Observers adapted quickly to the new contrast. Meeting abstract presented at VSS 2016",
     "Observers adapted quickly to the new contrast.", "hoi_nghi_vss"),
    ("The array resolved two sources. [Work supported by ONR.]", "The array resolved two sources.",
     "tai_tro_ngoac_vuong"),
    ("The echo was weak. [P. Q. Author was supported in part by NSF and ONR.]", "The echo was weak.",
     "tai_tro_ngoac_vuong"),
    ("Survival improved in both arms. No significant financial relationships to disclose.",
     "Survival improved in both arms.", "khai_bao_tai_chinh"),
    ("Insight was lower in group B. Disclosure of interest The authors have not supplied their declaration of "
     "competing interest.", "Insight was lower in group B.", "khai_bao_loi_ich"),
    # thêm sau bước rà cụm 6 từ
    ("Weekly dosing was tolerated. Author Disclosure Employment or Leadership Consultant or Advisory Role Stock "
     "Ownership Honoraria Research Funding Expert Testimony Other Remuneration Acme Pharma Beta Labs",
     "Weekly dosing was tolerated.", "bang_khai_bao_jco"),
    ("Uveitis flares were rare. Disclosure statement: The authors have declared no conflicts of interest.",
     "Uveitis flares were rare.", "khai_bao_xung_dot"),
    ("Pain fell in both arms. A.B. received fees from a company. All other authors have declared no conflicts of "
     "interest.", "Pain fell in both arms. A.B. received fees from a company.", "khai_bao_xung_dot"),
    ("The tool is fast. Supplementary data are available at Bioinformatics online.", "The tool is fast.",
     "tai_lieu_bo_sung"),
    ("Deposits were seen (see Figs 2 and 3 available at Rheumatology Online). They were painless.",
     "Deposits were seen (see Figs 2 and 3). They were painless.", "tai_lieu_bo_sung"),
])
def test_bo_cau_khuon_mau(tho, ra, mau):
    s, dv = lam_sach(tho, "")
    assert s == ra
    assert mau in dv["mau_khuon_mau"] and dv["cau_khuon_mau"] >= 1


@pytest.mark.parametrize("cau", [
    "We examine the financial relationship between cost items in milk production in one region.",
    "Signals were filtered as before [12], and the claim is supported by the data in both rooms.",
    "Both groups contributed equally to the variance of the outcome in the pooled sample.",
    "Correspondence analysis was applied to the survey data from five regions.",
    "The meeting abstract presented at the workshop in 2016 was later revised by the group.",
    "The authors have not supplied enough detail on the sampling, so we repeated the study.",
    "Patients were received on March 1, 2015 and the study was published later in the year.",
    "The data are available at our website and in online repositories for reuse.",
    "Results are available at GitHub and the code runs online in a browser.",
    "Authors of the survey declared no conflict with the national guidelines.",
    "Author disclosure of employment status was voluntary in the second wave.",
])
def test_khong_xoa_nham_cau_khuon_mau(cau):
    s, dv = lam_sach(cau, "")
    assert s == cau
    assert dv["cau_khuon_mau"] == 0 and dv["mau_khuon_mau"] == {}


def test_khoi_dau_bai_chi_bo_khi_o_dau_van_ban():
    # Khối đầu bài phải kết thúc ở dòng ngày "Published:" trong 4.000 ký tự đầu; xa hơn thì không bỏ.
    rat_dai = "word " * 900 + "Received: March 1, 2015 Published: May 20, 2015 ABSTRACT More text."
    s, dv = lam_sach(rat_dai, "")
    assert "khoi_dau_bai" not in dv["mau_khuon_mau"]
    assert s == rat_dai


# ---------------------------------------------------------------------------
# 4. Thống kê bai_tom_tat_lap và bo_sung_crossref với lỗi 4xx
# ---------------------------------------------------------------------------


def test_bai_tom_tat_lap_chi_dem_bai_mat_han(tmp_path):
    lap = "Log in to read more. " + DAI
    (tmp_path / "openalex").mkdir()
    (tmp_path / "crossref").mkdir()
    oa = {"lo": 0, "dois": ["a", "b", "c"], "tim_thay": ["a", "b", "c"], "tom_tat": {"a": lap, "b": lap, "c": lap}}
    cr = {"lo": 0, "dois_hoi": ["a", "b", "c"], "tom_tat": {"a": "Crossref text. " + DAI}}
    (tmp_path / "openalex" / "lo_00000.json").write_text(json.dumps(oa), encoding="utf8")
    (tmp_path / "crossref" / "lo_00000.json").write_text(json.dumps(cr), encoding="utf8")
    tk = lam_sach_tat_ca([(x, "t", "J") for x in "abc"], str(tmp_path), None)
    # "a" mất văn bản lặp nhưng còn tóm tắt Crossref -> không tính; "b", "c" mất hẳn -> tính
    assert tk["bai_tom_tat_lap"] == 2 and tk["co_tom_tat_tu_20"] == 1


def test_bo_sung_crossref_bo_qua_lo_loi_4xx(tmp_path, monkeypatch):
    lap = "Log in to read more. " + DAI
    (tmp_path / "openalex").mkdir()
    (tmp_path / "crossref").mkdir()
    for i, ds in enumerate((["a", "b", "c"], ["d", "e", "f"])):
        oa = {"lo": i, "dois": ds, "tim_thay": ds, "tom_tat": {d: lap for d in ds}}
        cr = {"lo": i, "dois_hoi": [], "tom_tat": {}}
        (tmp_path / "openalex" / f"lo_{i:05d}.json").write_text(json.dumps(oa), encoding="utf8")
        (tmp_path / "crossref" / f"lo_{i:05d}.json").write_text(json.dumps(cr), encoding="utf8")
    bai = [(x, "t", "J") for x in "abcdef"]
    goc_lo0 = (tmp_path / "crossref" / "lo_00000.json").read_text(encoding="utf8")

    def hoi_loi_lo_0(url):
        if "doi:a" in url:
            raise ab.LoiYeuCau("HTTP 400")
        return {"message": {"items": []}}, {}

    monkeypatch.setattr(ab, "hoi", hoi_loi_lo_0)
    tk = ab.bo_sung_crossref(bai, str(tmp_path), 0, str(tmp_path / "log.txt"))
    assert tk["lo_bo_qua"] == [0] and tk["bai_can_hoi"] == 6
    assert (tmp_path / "crossref" / "lo_00000.json").read_text(encoding="utf8") == goc_lo0   # lô lỗi không ghi
    lo1 = json.loads((tmp_path / "crossref" / "lo_00001.json").read_text(encoding="utf8"))
    assert lo1["dois_hoi"] == ["d", "e", "f"]
    assert "BỎ QUA" in (tmp_path / "log.txt").read_text(encoding="utf8")
    # lô bị bỏ qua vẫn được báo là chưa hỏi, để lần chạy sau hỏi lại
    can = []
    assert lam_sach_tat_ca(bai, str(tmp_path), None, can)["chua_hoi_crossref"] == 3
    assert sorted(can) == [(0, "a"), (0, "b"), (0, "c")]
    monkeypatch.setattr(ab, "hoi", lambda url: ({"message": {"items": []}}, {}))
    tk2 = ab.bo_sung_crossref(bai, str(tmp_path), 0, str(tmp_path / "log.txt"))
    assert tk2["lo_bo_qua"] == [] and tk2["bai_can_hoi"] == 3
    assert lam_sach_tat_ca(bai, str(tmp_path), None)["chua_hoi_crossref"] == 0


# ---------------------------------------------------------------------------
# 5. Rà cụm 6 từ lặp trong một tạp chí
# ---------------------------------------------------------------------------


def test_cum_lap_theo_tap_chi():
    from src.abstracts import cum_lap_theo_tap_chi
    p = "meeting abstract presented at the annual vision meeting"          # 8 từ -> 3 cụm 6 từ
    chung = "the purpose of this study was to compare"                       # gặp ở hai tạp chí
    vb, tc = {}, {}
    for i in range(6):
        vb[f"j{i}"] = f"alpha{i} beta{i} gamma{i} {p} delta{i} eps{i}"
        tc[f"j{i}"] = "J"
    for i in range(3):
        vb[f"k{i}"] = f"one{i} two{i} {chung} three{i}"
        tc[f"k{i}"] = "K"
        vb[f"m{i}"] = f"four{i} five{i} {chung} six{i}"
        tc[f"m{i}"] = "M"
    for i in range(5):                                                       # chỉ 5 bài: dưới ngưỡng 6
        vb[f"l{i}"] = f"red{i} green{i} short boilerplate line of the society here blue{i}"
        tc[f"l{i}"] = "L"
    ra = cum_lap_theo_tap_chi(vb, tc)
    assert len(ra) == 1
    g = ra[0]
    assert g["tap_chi"] == "J" and g["so_bai"] == 6 and g["so_bai_cung_tap_chi"] == 6
    assert g["so_cum"] == 3 and g["cum_dau"] == "meeting abstract presented at the annual"
    assert g["doi"] == [f"j{i}" for i in range(6)]
    # hạ ti_le xuống 0,3 thì cụm chung của K và M (50% mỗi tạp chí) cũng bị đánh dấu
    assert len(cum_lap_theo_tap_chi(vb, tc, ti_le=0.3)) == 2
