"""Kiểm tra các quy tắc làm sạch thêm ở ngày 3 (sau khi xem tay 100 tóm tắt) và hàm chọn mẫu xem tay.

Văn bản trong test là câu tự viết mô phỏng dạng lỗi, không chép tóm tắt thật.
"""
import json

import pytest

from src.abstracts import dau_hieu_con_sot, lam_sach, mau_xem_tay, ti_le_tu_chuc_nang_anh


@pytest.mark.parametrize("tho, ra", [
    # trích dẫn viết tắt kiểu tạp chí vật lý: lộ tên tạp chí viết tắt
    ("We compare with [Smith et al., Phys. Rev. B 66, 045305 (2002)]. Agreement is good.",
     "We compare with [Smith et al., ]. Agreement is good."),
    ("The dose (Smith and Lee 2005 Phys. Med. Biol. 50 4097-109) is defined here.",
     "The dose (Smith and Lee 2005) is defined here."),
    ("A gene was cloned (Lee, A. (1998) J. Biol. Chem. 273, 13552-13562). We report more.",
     "A gene was cloned (Lee, A. (1998)). We report more."),
    # dòng số tập ở cuối
    ("A moral virtue in his work. Vol.20 No.62 2014; 29-31", "A moral virtue in his work."),
    ("Should not be generalised. Vol. 6, No. 1: January 2015, Pages 5-9", "Should not be generalised."),
    # dấu trang của bản quét
    ("Good development in the lower part. End_of_Article - Last_Page 963------------",
     "Good development in the lower part."),
    ("Text about sandstone End_Page 962----------------- and more text.", "Text about sandstone and more text."),
    # lịch sử biên tập
    ("Cost is minimised. [Received 29 November 2006; Revised 5 April 2007; Accepted 27 May 2007]",
     "Cost is minimised."),
])
def test_bo_doan_trich_dan_moi(tho, ra):
    s, dv = lam_sach(tho, "")
    assert s == ra
    assert dv["doan_trich_dan"] >= 1


@pytest.mark.parametrize("tho", [
    "Research Article| July 01 1990 Some title. Water Sci Technol (1990) 22: 283. Download citation file: Ris",
    "Get PDF Email Share. Some title, J. Opt. Soc. Am. 4, 1356 (1965) Export Citation BibTex Endnote",
    "article Free Access Share on Some title Author: A. B. Save to BinderSave to Binder Create",
    "Article Tools ONCOLOGY GRAND ROUNDS Article Tools OPTIONS & TOOLS Track Citation",
    "ChemInform is a weekly Abstracting Service, delivering concise information at a glance.",
])
def test_trang_dich_la_tom_tat_gia(tho):
    s, dv = lam_sach(tho, "")
    assert s == ""
    assert dv["tom_tat_gia"] == 1


@pytest.mark.parametrize("cau", [
    "Results by JONES, M. F. 1967 were confirmed in our study of fish.",   # chữ cái đầu của tên tác giả
    "We used E. coli 0157 strains and U.S. 2010 census data.",
    "We read Vol. 3, No. 2 of the series and found many errors in the text that were later corrected "
    "by the editors in subsequent volumes of it.",                          # "Vol." không nằm ở đuôi
    "Patients received 20 mg daily. Received doses were recorded.",
])
def test_khong_xoa_nham_noi_dung(cau):
    assert lam_sach(cau, "")[0] == cau


def test_dau_hieu_con_sot():
    assert dau_hieu_con_sot("Plain English text about the effect of heat on the growth of cells.", "") == []
    assert "ban_quyen" in dau_hieu_con_sot("Text of the work. © 2001 Someone.", "")
    assert "url_doi" in dau_hieu_con_sot("See https://x.org for the data of the study.", "")
    assert "ten_tap_chi" in dau_hieu_con_sot("As reported in health communication, the effect is the same.",
                                             "Health Communication")
    assert "trich_dan_viet_tat" in dau_hieu_con_sot("As shown in Phys. Rev. B 66, 045305 by the group.", "")
    assert "nghi_khong_tieng_anh" in dau_hieu_con_sot("Este estudo busca aproximar o conceito ao campo político.", "")


def test_ti_le_tu_chuc_nang():
    assert ti_le_tu_chuc_nang_anh("") == 0.0
    assert ti_le_tu_chuc_nang_anh("the of and") == 1.0
    assert ti_le_tu_chuc_nang_anh("본 연구의 목적은") == 0.0


def test_mau_xem_tay_co_dinh_va_khong_phu_thuoc_thu_tu():
    bg = [{"doi": f"10.1/{i:03d}", "so_tu": 10 + i % 30, "tom_tat": "x", "nguon": "openalex"} for i in range(200)]
    a = mau_xem_tay(bg, 20, seed=5)
    b = mau_xem_tay(list(reversed(bg)), 20, seed=5)
    assert [x["doi"] for x in a] == [x["doi"] for x in b]
    assert all(x["so_tu"] >= 20 for x in a)
    assert len({x["doi"] for x in a}) == 20
    assert [x["doi"] for x in mau_xem_tay(bg, 20, seed=6)] != [x["doi"] for x in a]
    json.dumps(a)  # bản ghi giữ nguyên dạng JSON
