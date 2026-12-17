"""Tải và làm sạch tóm tắt cho các bài tạp chí, theo đề cương mục 3.6.

Mỗi bước là một lệnh con (``python src/abstracts.py <lệnh>``):

``danh-sach``
    Ghi danh sách DOI bài tạp chí (chỉ DOI) vào ``results/du_lieu/doi_bai_tap_chi.txt``.
``tai``
    Lấy danh sách DOI bài tạp chí từ ``docs.json`` (cùng tiêu chí với phễu ở
    mục 3.2: loại 3, có tên tạp chí, tiêu đề từ 4 từ, khử trùng theo tiêu đề
    viết thường; ra 106.469 bài). Hỏi OpenAlex theo lô 100 DOI bằng bộ lọc
    ``doi:a|b|...``; mỗi lô lưu thành một file JSON riêng trong
    ``/data/tom_tat/openalex/`` (ghi file tạm rồi đổi tên), nên chạy lại sẽ bỏ
    qua lô đã có. Đọc header ``X-RateLimit-Remaining`` sau mỗi lần hỏi và dừng
    khi còn ít hơn ``--du-phong`` lần (mặc định 50).
``tai-crossref`` (+)
    Với các lô OpenAlex đã tải, hỏi Crossref (tuần tự, 40 DOI mỗi lần) cho
    các bài chưa có tóm tắt sạch từ 20 từ; lưu ``/data/tom_tat/crossref/``.
``bo-sung-crossref`` (+)
    Hỏi Crossref cho các bài không còn tóm tắt hợp lệ sau khi bộ lọc chặt hơn mà lô
    Crossref chưa hỏi; gộp vào file lô sẵn có.
``lam-sach``
    Dựng tóm tắt sạch cho mọi lô đã tải, bỏ văn bản lặp nguyên văn ở từ 3 DOI, ghi
    ``/data/tom_tat/tom_tat_sach.jsonl``; thống kê độ phủ (chỉ số đếm, không có nội dung)
    ghi vào ``results/du_lieu/``.

Khoá OpenAlex (nếu có) đọc từ biến môi trường ``OPENALEX_KEY`` và không bao giờ
được in ra. Không gửi email hay thông tin cá nhân nào: User-Agent là chuỗi chung.
"""
from __future__ import annotations

import argparse
import glob
import html
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DOCS = "/data/nho/docs.json"
THU_MUC = "/data/tom_tat"
USER_AGENT = "svd-citation-research/0.1"
CO_LO = 100
URL_OPENALEX = "https://api.openalex.org/works"
URL_CROSSREF = "https://api.crossref.org/works"
NGUONG_TU = 20

# ---------------------------------------------------------------------------
# Danh sách DOI
# ---------------------------------------------------------------------------


def chon_bai_tap_chi(docs: dict) -> list[tuple[str, str, str]]:
    """Trả về ``[(doi, tieu_de, tap_chi)]`` theo phễu mục 3.2, giữ thứ tự trong ``docs``.

    Điều kiện: loại tài liệu 3 (bài tạp chí), có tên tạp chí, tiêu đề có từ 4
    từ trở lên (tách theo khoảng trắng), và tiêu đề viết thường chưa gặp trước
    đó (bài đến sau có tiêu đề trùng bị bỏ).
    """
    ra, da_gap = [], set()
    for doi, (loai, tieu_de, tap_chi, *_rest) in docs.items():
        if loai != 3 or not tap_chi or len(tieu_de.split()) < 4:
            continue
        k = tieu_de.lower()
        if k in da_gap:
            continue
        da_gap.add(k)
        ra.append((doi, tieu_de, tap_chi))
    return ra


def doi_de_hoi(doi: str) -> str:
    """DOI trong GIANT có 733 mã bị mã hoá HTML (``&lt;``, ``&rt;``); đổi về ký tự thật, viết thường.

    ``&rt;`` không phải thực thể HTML chuẩn nhưng trong dữ liệu luôn đi cặp với
    ``&lt;`` ở vị trí của ``>`` (kiểu DOI SICI của Wiley), nên đổi thành ``>``.
    """
    return html.unescape(doi.replace("&rt;", ">")).lower()


def chuan_hoa_doi_tra_ve(doi: str | None) -> str:
    """``https://doi.org/10.1/ABC`` -> ``10.1/abc``."""
    if not doi:
        return ""
    doi = doi.lower()
    for tien_to in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.startswith(tien_to):
            doi = doi[len(tien_to):]
    return doi


def hoi_duoc_theo_lo(doi: str) -> bool:
    """DOI chứa ``|``, ``,`` hoặc khoảng trắng sẽ phá cú pháp bộ lọc của OpenAlex."""
    return not re.search(r"[|,\s]", doi)


# ---------------------------------------------------------------------------
# Dựng và làm sạch tóm tắt (hàm thuần, có kiểm tra trong tests/)
# ---------------------------------------------------------------------------


def dung_tu_chi_muc_nguoc(chi_muc: dict | None) -> str:
    """Dựng lại câu chữ từ ``abstract_inverted_index`` của OpenAlex.

    Chỉ mục có dạng ``{từ: [vị trí, ...]}``. Đặt mỗi từ vào các vị trí của nó
    rồi nối theo thứ tự vị trí; vị trí trống (nếu có) bị bỏ qua.
    """
    if not chi_muc:
        return ""
    vi_tri: dict[int, str] = {}
    for tu, ds in chi_muc.items():
        for i in ds:
            vi_tri[int(i)] = tu
    return " ".join(vi_tri[i] for i in sorted(vi_tri))


RE_THE = re.compile(r"<[^>]+>")
# Tiêu đề mục kiểu JATS: <jats:title>Abstract</jats:title>
RE_JATS_TITLE = re.compile(r"<(?:jats:)?title>\s*(?:abstract|summary)\s*</(?:jats:)?title>", re.I)
RE_NHAN_DAU = re.compile(r"^\s*(?:abstract|summary)\s*[:.\-–—]?\s+", re.I)
RE_CAU = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9©])")

# --- Dấu hiệu bản quyền -------------------------------------------------------
# Dấu hiệu mạnh: tự nó đủ để coi là dòng bản quyền.
DAU_HIEU_MANH = {
    "©": r"©",
    "(c) năm": r"\(c\)\s*(?:19|20)\d\d",
    "all rights reserved": r"\ball rights reserved\b",
    "creative commons": r"\bcreative commons\b",
    "protected by copyright": r"\bthis article is protected by copyright\b",
    "tên NXB kèm loại hình": r"\bwiley periodicals\b|\bwiley-liss\b|\bspringer-verlag\b",
}
# Dấu hiệu yếu: chỉ tính khi đi kèm điều kiện (năm, tên NXB, đuôi công ty) trong cùng câu.
RE_COPYRIGHT = re.compile(r"\bcopyright\b", re.I)
RE_PUBLISHED_BY = re.compile(r"\bpublished (?:by|under)\b|\blicensee\b", re.I)
RE_NAM = re.compile(r"\b(?:1[89]|20)\d\d\b")
RE_CONG_TY = re.compile(r"\b(?:Inc|Ltd|LLC|GmbH|B\.V|S\.A|KGaA|Co\. KGaA)\b\.?")
RE_MANH = re.compile("|".join(f"(?P<m{i}>{p})" for i, p in enumerate(DAU_HIEU_MANH.values())), re.I)
TEN_MANH = list(DAU_HIEU_MANH)
# Mọi điểm có thể là đầu dòng bản quyền (để cắt đuôi).
RE_MOC = re.compile(RE_MANH.pattern + r"|\bcopyright\b|\bpublished (?:by|under)\b|\blicensee\b", re.I)

# "Tóm tắt" giả của Taylor & Francis: chỉ là trích dẫn "(2004). Tên bài. Tạp chí: Vol. 27, No. 1, pp. 20-23."
RE_GIA_TOM_TAT = re.compile(r"^\(\d{4}\)\.\s.*\bVol\.\s*\d+.*\bpp\.\s*[\dA-Za-z]", re.S)
# Trang đích của Oxford Academic: "... Get access <Tạp chí>, Volume 5, Issue 4, ... Published: ..."
RE_GIA_OXFORD = re.compile(r"\bGet access\b.*\bPublished:", re.S)
# Dòng đầu số của Project MUSE: "<Tạp chí> - Volume 79, Number 1, Spring 1990" (chỉ khi văn bản ngắn)
RE_GIA_SO_TAP_CHI = re.compile(r"\bVolume\s+\S+,\s*(?:Issue|Number)\s+\S+")
# Trang đích của nhà xuất bản (Silverchair, ACM, OSA, Wolters Kluwer, AHA) và văn bản mẫu của
# ChemInform: không có tóm tắt thật, chứa tên tạp chí viết tắt cùng số tập, số trang (thêm ngày 3,
# sau khi xem tay 100 tóm tắt; đặt trước khi có điểm truy hồi nào).
#
# (ngày 3, sửa sau rà soát, trước mọi điểm truy hồi) Thêm các mẫu trang không phải tóm tắt tìm được
# khi rà lại: trang tìm kiếm của NASA ADS ("Search Bar to Enter New Query", gặp ở The Astronomical
# Journal và PASP; trang này chứa "ApJ"), trang đăng nhập Wolters Kluwer ("Subscribe to journal"),
# lời giới thiệu kho HAL, dòng bản quyền tiếng Pháp/Đan Mạch của Érudit, Numdam, tidsskrift.dk,
# và trang danh sách ban biên tập của IEEE.
#
# (ngày 3, rà soát lần 3, trước mọi điểm truy hồi) Trang đích Atypon (Annals of Internal Medicine,
# Psychiatric News, J Urol, JACS...) dựng lại từ chỉ mục ngược của OpenAlex làm các nút trên trang
# dính liền chữ: "...ToolsAdd to favoritesDownload CitationsTrack CitationsPermissions...". Vì vậy
# các mẫu nút bấm không dùng ``\b`` mà cho phép khoảng trắng tuỳ ý (``\s*``). Để không bắt nhầm câu
# thường ("we download citations from Scopus", "users add to favorites"), các mẫu này phân biệt hoa
# thường: ``(?-i:...)`` tắt cờ ``re.I`` của cả biểu thức trong phạm vi nhóm.
MAU_TRANG_DICH = {
    "trang_dich_nxb": r"(?-i:Download\s*[Cc]itations?)|\bExport Citation|\bSearch for other works by this author\b"
                      r"|\bSave to Binder|\bArticle Tools\b",
    "trang_dich_atypon": r"(?-i:Track\s*[Cc]itations?|Add\s*[Tt]o\s*[Ff]avou?rites"
                         r"|Search for more (?:papers|articles) by this author|More articles by this author"
                         r"|Back to table of contents|Other access options)",
    "cheminform": r"\bChemInform is a weekly Abstracting Service",
    "tim_kiem_ads": r"\bSearch Bar to Enter New Query\b",
    "dang_nhap_wolters_kluwer": r"\bSubscribe to journal",
    "gioi_thieu_hal": r"\bHAL is a multi-disciplinary open access archive\b",
    "ban_quyen_khong_tieng_anh": r"\bCe document est prot[ée]g[ée] par la loi sur le droit d.auteur"
                                 r"|\bimplique l.accord avec les conditions g[ée]n[ée]rales d.utilisation"
                                 r"|\bBetingelser for brug af denne artikel",
    "danh_sach_ban_bien_tap": r"\bPresents a listing of the editorial board\b",
}
RE_GIA_TRANG_DICH = re.compile("|".join(f"(?P<{k}>{p})" for k, p in MAU_TRANG_DICH.items()), re.I)
# Một văn bản sạch giống hệt nhau ở từ ngần này DOI trở lên là văn bản mẫu (trang đăng nhập, lời
# giới thiệu kho, danh sách ban biên tập...), không phải tóm tắt; xem ``van_ban_lap``.
NGUONG_LAP = 3
# Các đoạn trích dẫn lẫn trong tóm tắt, chứa tên tạp chí viết tắt hoặc mã tạp chí:
RE_DOAN_TRICH_DAN = [
    # Khối trích dẫn cuối tóm tắt AACR: "Citation Format: ..." và (rà soát lần 3) "Citation Information:
    # Cancer Res 2010;70(24 Suppl):Abstract nr P1-17-02." (Cancer Research, Mol Cancer Ther); bỏ đến hết văn bản.
    re.compile(r"\bCitation (?:Format|Information)\s*:.*$", re.S),
    # URL, tên miền, DOI có tiền tố hoặc DOI trần (mã tạp chí nằm trong DOI, ví dụ 10.1002/jmor.20654)
    re.compile(r"https?://\S+|\bwww\.\S+|\bdoi:\s*\S+|\b10\.\d{4,9}/\S+", re.I),
    # "J. Morphol. 278:574-591, 2017." (Wiley ghi trích dẫn viết tắt ở cuối)
    re.compile(r"(?:\b[A-Z][A-Za-z]*\.?\s+){1,6}\d+\s*:\s*\d+\s*[-–‐]\s*\d+,\s*(?:1[89]|20)\d\d\.?"),
    # Persée: "In: Revue des études slaves, tome 49, 1973. ... pp. 159-171."
    re.compile(r"\bIn\s*:\s[^.]*?\b(?:tome|vol\.?|n°)\s*\S+.*?\bpp\.\s*\d+\s*[-–]\s*\d+\.?", re.S),
    # (ngày 3) Trích dẫn viết tắt lẫn trong câu: "Phys. Rev. B 66, 045305 (2002)", "J. Biol. Chem. 273,
    # 13552-13562", "Phys. Med. Biol. 50 4097-109". Cần ít nhất một chữ viết tắt dài từ 2 chữ cái để
    # không bắt nhầm tên viết tắt của tác giả ("M. F. 1967").
    re.compile(r"(?<![\w.])(?=(?:[A-Z]\.\s*)*[A-Z][a-z]{1,8}\.)(?:[A-Z][a-z]{0,8}\.\s*){2,}(?:[A-Z]\s+)?"
               r"\d{1,4}\s*[,:]?\s*[A-Z]?\d+(?:\s*[-–]\s*\d+)?(?:\s*\(\d{4}\))?"),
    # (ngày 3) Dòng số tập ở cuối: "Vol.20 No.62 2014; 29-31", "Vol. 6, No. 1: January 2015, Pages 5-9"
    re.compile(r"(?:\b[A-Z][A-Za-z]*\.?\s+){0,6}\bVol\.\s*\d+\s*,?\s*(?:No|Issue)\.?\s*\d+.{0,80}$", re.S),
    # (ngày 3) Dấu trang của bản quét AAPG: "End_Page 962-----", "End_of_Article - Last_Page 963----"
    re.compile(r"\bEnd_of_Article\b\s*-?\s*|\b(?:End|Last)_Page\s*\d*\s*-*"),
    # (ngày 3) Lịch sử biên tập: "[Received 29 November 2006; Revised ...; Accepted 27 May 2007]"
    re.compile(r"\[\s*Received\b[^\]]{0,200}\]"),
    # (rà soát lần 3) Trích dẫn viết tắt có số tập dính vào chữ cuối: "Ann Intern Med72:419-422, 1970".
    # Bắt buộc đủ số tập, dải trang và năm, vì dạng "chữ+số: số" ngắn hơn khớp nhầm nội dung
    # ("LC50: 11 715 mg", "NHS2: 1-14 years", "FiO2 : 0.145").
    re.compile(r"\b(?:[A-Z][a-z]+\.?\s){1,5}[A-Z][a-z]+\.?\d{1,4}\s*:\s*\d+\s*[-–‐]\s*\d+,\s*(?:1[89]|20)\d\d\.?"),
]
# (ngày 3, rà soát lần 3, trước mọi điểm truy hồi) Câu và khối khuôn mẫu lặp lại trong một tạp chí, không
# phải nội dung khoa học. Mỗi mẫu bị bỏ (thay bằng khoảng trắng), phần còn lại của tóm tắt giữ nguyên.
# Văn bản dựng từ chỉ mục ngược có thể có khoảng trắng trước dấu hai chấm ("Received : June 19, 2014"),
# nên mọi dấu ":" trong mẫu đều cho phép khoảng trắng đứng trước.
_NGAY = r"[A-Z][a-z]+\s+\d{1,2},?\s+\d{4}"
MAU_KHUON_MAU = {
    # Khối đầu bài kiểu Oncotarget: tác giả, nơi làm việc, "* These authors have contributed equally...",
    # "Correspondence to: ..., email: ...", "Keywords: ...", "Received: ... Accepted: ... Published: <ngày>",
    # rồi nhãn "ABSTRACT". Chỉ bỏ khi khối nằm ở đầu văn bản và kết thúc bằng ngày "Published:".
    "khoi_dau_bai": re.compile(rf"^.{{0,4000}}?\bReceived\s*:\s*{_NGAY}\s*(?:Revised\s*:\s*{_NGAY}\s*)?"
                               rf"(?:Accepted\s*:\s*{_NGAY}\s*)?Published\s*:\s*{_NGAY}\s*(?:ABSTRACT\b|Abstract\b)?",
                               re.S),
    # Phần còn sót của khối trên khi không có dòng ngày: "These authors (have) contributed equally to this work"
    "dong_gop_nhu_nhau": re.compile(r"\*?\s*\b(?:These|The)\s+(?:two\s+|first\s+two\s+)?authors\s+(?:have\s+)?"
                                    r"contributed\s+equally(?:\s+to\s+this\s+(?:work|study|article|paper))?\.?"),
    # "Correspondence to: Min Soo Kim, e-mail: kimms@..." (tên ngắn, ngay sau là e-mail)
    "dia_chi_lien_he": re.compile(r"\bCorrespondence(?:\s+to)?\s*:\s*(?:[A-Z][\w.'’-]*\s*){1,5},\s*e-?mail\s*:\s*"
                                  r"(?:[\w.+-]+@[\w.-]+\w|//)?"),
    # Journal of Vision: "Meeting abstract presented at VSS 2016"
    "hoi_nghi_vss": re.compile(r"\bMeeting abstract presented at\b[^.]{0,80}?(?:19|20)\d\d\b\.?"),
    # JASA: lời cảm ơn tài trợ trong ngoặc vuông "[Work supported by ONR.]", "[P. M. was supported in part by ...]"
    "tai_tro_ngoac_vuong": re.compile(r"\[[^\[\]]{0,300}?\b(?:[Ss]upported|[Ff]unded|[Ss]ponsored)\b"
                                      r"(?:\s+in\s+part|\s+partially|\s+partly)?\s+by\b[^\[\]]{0,400}\]"),
    # Journal of Clinical Oncology: "No significant financial relationships to disclose."
    "khai_bao_tai_chinh": re.compile(r"\bNo significant financial relationships to disclose\.?"),
    # European Psychiatry: "Disclosure of interest The authors have not supplied their declaration of competing interest."
    "khai_bao_loi_ich": re.compile(r"\b(?:Disclosure of interest\s*:?\s*)?The authors? ha(?:ve|s) not supplied "
                                   r"(?:their|his|her) declaration of competing interests?\.?"),
    # Các mẫu dưới thêm sau bước rà cụm 6 từ (``cum_lap_theo_tap_chi``), cùng lần rà soát thứ ba:
    # JCO: bảng khai báo ở cuối "Author Disclosure Employment or Leadership Consultant or Advisory Role Stock
    # Ownership Honoraria Research Funding Expert Testimony Other Remuneration <tên công ty>"; bỏ đến hết văn bản.
    "bang_khai_bao_jco": re.compile(r"\bAuthor Disclosure\s+Employment or Leadership\b.*$", re.S),
    # Rheumatology, Annals of Oncology (OUP): "Disclosure statement: The authors have declared no conflicts of
    # interest.", "All other authors have declared no conflicts of interest."
    "khai_bao_xung_dot": re.compile(r"\b(?:Disclosure(?:\s+statement)?\s*:?\s*)?(?:The|All(?:\s+other)?)\s+authors\s+"
                                    r"have\s+declared\s+no\s+conflicts?\s+of\s+interests?\.?"),
    # OUP: "Supplementary data are available at Bioinformatics online.", "available at Rheumatology Online":
    # chứa tên tạp chí một từ (``bo_ten_tap_chi`` cố ý không xoá tên một từ) hoặc tên viết tắt ("IJE").
    "tai_lieu_bo_sung": re.compile(r"(?:\b[Ss]upplementary (?:data|information|materials?|figures?)\s+(?:are|is)\s+)?"
                                   r"\bavailable at\s+(?:[A-Z][\w&-]*\s+){1,5}[Oo]nline\b\.?"),
}
# (ngày 3, sửa sau rà soát) Tên tạp chí viết tắt liền chữ (ApJ, A&A, MNRAS, JASA...) trong trích dẫn.
# Các chữ này cũng là từ viết tắt thường gặp (PRL = prolactin, PASP = áp lực động mạch phổi, "AJ" trong
# tên tác giả "Forster AJ" hay mã chủng "AJ 9463"), nên chỉ bỏ khi đi kèm số tập và số trang, hoặc đứng
# sau "published in"; riêng ApJ, ApJL, ApJS, MNRAS, JASA không có nghĩa nào khác nên bỏ cả khi đứng một mình.
VIET_TAT_TAP_CHI = r"ApJL|ApJS|ApJ|A&AS|A&A|AJ|MNRAS|JASA|PASP|PRL|PRA|PRB|PRC|PRD|PRE|APL|JCP|JGR|GRL"
_NAM = r"(?:1[89]|20)\d\d[a-z]?"
_SO_TAP = r"\d{1,4}(?:\s*\(\d{1,3}\))?"
_TRANG = r"[A-Z]?\d+(?:\s*[-–]\s*[A-Z]?\d+)?"
_DUOI_TRICH = (rf"(?:\s*,?\s*(?:v(?:ol)?\.\s*)?{_SO_TAP}(?:\s*,\s*(?:p\.\s*)?{_TRANG})*"
               rf"(?:\s*\(\d{{4}}\))?)?")
RE_DOAN_TRICH_DAN += [
    # "(2005, A&A, 444, 337)", "JASA 132, 3018-3029", "JASA 78:427-434", "MNRAS, 2014, 441"
    re.compile(rf"(?:{_NAM}\s*,\s*)?(?<![\w&.])(?:{VIET_TAT_TAP_CHI})(?![\w&])\s*,?\s*(?:{_NAM}\s*,\s*)?"
               rf"{_SO_TAP}\s*[,:]\s*{_TRANG}(?:\s*\(\d{{4}}\))?"),
    # "published in MNRAS", "accepted for ApJ, 2014, 441"
    re.compile(rf"\b(?:published|accepted|submitted|appeared|to appear)\s+(?:in|to|for)\s+(?:the\s+)?"
               rf"(?:{VIET_TAT_TAP_CHI})(?![\w&])(?:\s*,\s*{_NAM})?(?:\s*,\s*{_SO_TAP}(?:\s*[,:]\s*{_TRANG})?)?"),
    # Tên viết tắt không có nghĩa khác, đứng một mình: "as in ApJ", "MNRAS"
    re.compile(r"(?<![\w&.])(?:ApJL|ApJS|ApJ|MNRAS|JASA)(?![\w&])"),
    # Viết tắt có dấu chấm chỉ gồm chữ cái đơn: "A. J. 62, 4" (cần số tập và số trang, để không bắt tên
    # tác giả "Williams, A. J. 1980")
    re.compile(r"(?<![\w.])A\.\s?J\.\s*\d{1,3}\s*,\s*\d+(?:\s*[-–]\s*\d+)?"),
    # Tên tạp chí viết tắt có dấu chấm, đứng một mình hoặc kèm phần số: "Phys. Rev. Lett.",
    # "Phys. Rev. Lett., v. 113, 254101 (2014)", "Astrophys. J.", "J. Acoust. Soc. Am."
    re.compile(r"\b(?:Phys\.\s*Rev\.\s*(?:Lett\.?|[A-EX]\b\.?)|Astrophys\.\s*J\b\.?|Ap\.\s*J\b\.?"
               r"|Astron\.\s*J\b\.?|Astron\.\s*Astrophys\.|Mon\.\s*Not\.\s*R\.\s*Astron\.\s*Soc\."
               r"|Publ\.\s*Astron\.\s*Soc\.\s*Pac\.|J\.\s*Acoust\.\s*Soc\.\s*Am\.|J\.\s*Chem\.\s*Phys\."
               r"|Appl\.\s*Phys\.\s*Lett\.|J\.\s*Appl\.\s*Phys\.)" + _DUOI_TRICH),
]
# Số từ tối đa của phần đuôi được coi là dòng bản quyền.
DUOI_TOI_DA = 40
# Tên nhà xuất bản. Không có "IEEE" vì trùng tên chuẩn kỹ thuật ("IEEE 754").
NHA_XUAT_BAN = [
    "Elsevier", "Wiley", "Springer", "Taylor & Francis", "Taylor and Francis",
    "American Physical Society", "American Chemical Society", "IOP Publishing",
    "Institute of Physics", "Oxford University Press", "Cambridge University Press",
    "Royal Society of Chemistry", "Wolters Kluwer", "Lippincott", "SAGE Publications",
    "AIP Publishing", "American Institute of Physics", "Acoustical Society of America",
    "BMJ Publishing", "Karger", "Thieme", "Mary Ann Liebert", "Nature Publishing Group",
    "Macmillan", "De Gruyter", "Hindawi", "MDPI", "Blackwell", "Pergamon",
    "Academic Press", "John Wiley", "Informa", "American Society for Microbiology",
    "American Medical Association", "Massachusetts Medical Society",
    "Optical Society of America", "American Association for the Advancement of Science",
]
RE_NXB = re.compile(r"\b(?:" + "|".join(re.escape(x) for x in NHA_XUAT_BAN) + r")\b", re.I)


def dau_hieu_ban_quyen(cau: str) -> str | None:
    """Trả về tên mẫu nếu ``cau`` là dòng bản quyền/xuất bản, ngược lại ``None``.

    - Dấu hiệu mạnh (©, "(c) 1995", "All rights reserved", "Creative Commons"...) là đủ.
    - "copyright" chỉ tính khi cùng câu có năm, tên nhà xuất bản hoặc đuôi công ty
      ("We analyse copyright infringement" không bị bỏ).
    - "published by/under", "licensee" chỉ tính khi cùng câu có tên nhà xuất bản
      hoặc đuôi công ty ("published by the WHO in 2001" không bị bỏ).
    - Tên nhà xuất bản chỉ tính khi cùng câu có năm, đuôi công ty hoặc chữ "publish"
      ("the IEEE 754 standard", "a Wiley filter" không bị bỏ).
    """
    m = RE_MANH.search(cau)
    if m:
        return TEN_MANH[int(m.lastgroup[1:])]
    co_nxb = bool(RE_NXB.search(cau))
    co_cong_ty = bool(RE_CONG_TY.search(cau))
    if RE_COPYRIGHT.search(cau) and (RE_NAM.search(cau) or co_nxb or co_cong_ty):
        return "copyright kèm năm/NXB"
    if RE_PUBLISHED_BY.search(cau) and (co_nxb or co_cong_ty):
        return "published by/licensee kèm NXB"
    if co_nxb and (RE_NAM.search(cau) or co_cong_ty or re.search(r"\bpublish", cau, re.I)):
        return "tên NXB kèm năm/công ty"
    return None


def cat_duoi_ban_quyen(s: str) -> tuple[str, str | None]:
    """Cắt dòng bản quyền ở cuối tóm tắt; trả về ``(phan_con_lai, tên mẫu | None)``.

    Chỉ mục ngược của OpenAlex làm mất dấu xuống dòng, nên dòng bản quyền dính
    vào câu cuối, ví dụ ``... band gap. (© 2007 WILEY-VCH Verlag GmbH & Co. KGaA, Weinheim)``.
    Tách câu theo dấu chấm sẽ cắt sai ở "Co." hay "B.V.". Vì vậy: tìm điểm có thể
    là đầu dòng bản quyền mà phần từ đó đến hết văn bản không quá ``DUOI_TOI_DA``
    từ, và 12 từ đầu của phần đó thoả ``dau_hieu_ban_quyen``; bỏ cả phần đuôi
    (kèm dấu "(" hoặc chữ "Copyright" ngay trước nó). Phần đứng trước phải kết
    thúc bằng dấu chấm câu, tức là dấu hiệu nằm ở đầu một câu.

    Dòng bản quyền ở **đầu** tóm tắt thì không cắt ở đây: nếu câu cuối của phần
    đứng trước tự nó đã là dòng bản quyền ("Copyright 2003 Elsevier Ltd." đứng
    trước "All rights reserved. <nội dung>"), thì mốc đang xét nằm trong một dòng
    bản quyền ở đầu, phần "đuôi" chứa nội dung thật. Bỏ qua mốc đó; nếu không còn
    mốc nào, trả lại nguyên văn để bước tách câu trong ``lam_sach`` xử lý.
    """
    for m in RE_MOC.finditer(s):
        duoi = s[m.start():]
        if len(duoi.split()) > DUOI_TOI_DA:
            continue
        mau = dau_hieu_ban_quyen(" ".join(duoi.split()[:12]))
        if mau is None:
            continue
        dau = re.sub(r"(?:\(|\bcopyright)\s*$", "", s[:m.start()].rstrip(), flags=re.I).rstrip()
        if not re.search(r"[.!?\"')\]]$", dau):
            continue
        if dau_hieu_ban_quyen(RE_CAU.split(dau)[-1]) is not None:
            continue  # mốc nằm trong dòng bản quyền ở đầu tóm tắt
        return dau, mau
    return s, None


def _bien_the_and(t: str) -> set[str]:
    """``A & B`` <-> ``A and B``."""
    ra = {t}
    if " & " in t:
        ra.add(t.replace(" & ", " and "))
    if re.search(r" and ", t, re.I):
        ra.add(re.sub(r" and ", " & ", t, flags=re.I))
    return ra


def bo_ten_tap_chi(s: str, tap_chi: str) -> tuple[str, int]:
    """Xoá tên tạp chí ``tap_chi`` khi nó xuất hiện như một tên riêng; trả về số lần xoá.

    Biến thể: có hoặc không có chữ "The" ở đầu; "&" và "and" thay cho nhau;
    cách viết trong ``docs.json`` và viết hoa toàn bộ. So khớp trọn từ.

    So khớp phân biệt hoa thường khi tên trong ``docs.json`` viết hoa kiểu tên
    riêng: tên viết hoa là tên tạp chí ("published in Health Communication"),
    cùng cụm từ viết thường là nội dung ("health communication research") và
    phải giữ. Nếu tên trong ``docs.json`` viết hoa toàn bộ hoặc viết thường toàn
    bộ thì không biết cách viết chuẩn, nên so khớp không phân biệt hoa thường.
    Tên chỉ một từ (Science, Blood, Cell...) không xoá ở bước này. Tên viết tắt
    (J. Morphol., Phys. Rev. B) chỉ được xử lý khi nằm trong trích dẫn có số trang.
    """
    tap_chi = html.unescape(tap_chi or "").strip()
    if len(tap_chi.split()) < 2:
        return s, 0
    goc = {tap_chi}
    if tap_chi.lower().startswith("the "):
        goc.add(tap_chi[4:])
    bien_the = set()
    for t in goc:
        bien_the |= _bien_the_and(t)
    khong_phan_biet = tap_chi == tap_chi.upper() or tap_chi == tap_chi.lower()
    if not khong_phan_biet:
        bien_the |= {t.upper() for t in bien_the}
    co = re.I if khong_phan_biet else 0
    tong = 0
    for t in sorted(bien_the, key=len, reverse=True):
        s, n = re.subn(r"(?<!\w)" + re.escape(t) + r"(?!\w)", " ", s, flags=co)
        tong += n
    return s, tong


def loai_tom_tat_gia(s: str) -> str | None:
    """Tên loại nếu ``s`` (đã bỏ thẻ, gộp khoảng trắng) không phải tóm tắt mà là trích dẫn hoặc trang web.

    Các loại: ``trich_dan_taylor_francis``, ``trang_oxford``, ``dong_so_tap_chi`` (chỉ khi văn
    bản không quá ``DUOI_TOI_DA`` từ) và các khoá của ``MAU_TRANG_DICH``. ``None`` nếu không thuộc loại nào.
    """
    if RE_GIA_TOM_TAT.match(s):
        return "trich_dan_taylor_francis"
    if RE_GIA_OXFORD.search(s):
        return "trang_oxford"
    m = RE_GIA_TRANG_DICH.search(s)
    if m:
        return m.lastgroup
    if RE_GIA_SO_TAP_CHI.search(s) and len(s.split()) <= DUOI_TOI_DA:
        return "dong_so_tap_chi"
    return None


def lam_sach(text: str, tap_chi: str = "") -> tuple[str, dict]:
    """Làm sạch một tóm tắt; trả về ``(van_ban, dau_vet)``.

    1. Bỏ tiêu đề mục ``<jats:title>Abstract</jats:title>``, rồi mọi thẻ JATS/HTML,
       giải mã ký tự HTML, gộp khoảng trắng; bỏ nhãn "Abstract"/"Summary" ở đầu.
       "Tóm tắt" chỉ là trích dẫn hoặc trang đích (Taylor & Francis, Oxford, Project
       MUSE; từ ngày 3 thêm Silverchair, ACM, OSA, Wolters Kluwer, văn bản mẫu
       ChemInform, trang tìm kiếm NASA ADS, lời giới thiệu HAL...; rà soát lần 3 thêm trang đích
       Atypon có chữ dính liền; xem ``loai_tom_tat_gia``)
       thì trả về rỗng, ``dau_vet["loai_gia"]`` ghi tên loại. Bỏ các đoạn trích dẫn lẫn trong tóm tắt (URL,
       tên miền, DOI, "J. Morphol. 278:574-591, 2017.", khối "Citation Format:",
       "In: ... pp. x-y"; từ ngày 3 thêm "Phys. Rev. B 66, 045305 (2002)", dòng
       "Vol. 6, No. 1 ..." ở cuối, dấu trang AAPG, "[Received ...]"; sau rà soát thêm tên
       viết tắt liền chữ kèm số "(2005, A&A, 444, 337)", "JASA 132, 3018-3029", "published
       in MNRAS", "A. J. 62, 4", "Phys. Rev. Lett."; rà soát lần 3 thêm khối "Citation Information:"
       và "Ann Intern Med72:419-422, 1970") vì chúng chứa tên hoặc mã tạp chí. Trước bước đó, bỏ
       các câu và khối khuôn mẫu của ``MAU_KHUON_MAU`` (rà soát lần 3: khối đầu bài kiểu Oncotarget,
       "Meeting abstract presented at VSS 2016", "[Work supported by ONR.]", câu khai báo tài chính,
       khai báo lợi ích): chúng lặp lại trong một tạp chí nên cũng làm lộ nhãn.
    2. Cắt dòng bản quyền ở cuối (``cat_duoi_ban_quyen``); sau đó tách câu và bỏ
       các câu còn lại thoả ``dau_hieu_ban_quyen``.
    3. Xoá tên tạp chí của chính bài (``bo_ten_tap_chi``) và đúng cụm tên nhà xuất
       bản còn sót (không bỏ cả câu).

    ``dau_vet`` đếm số câu bản quyền (tổng và theo từng mẫu trong ``mau_ban_quyen``),
    số câu khuôn mẫu (tổng và theo từng mẫu trong ``mau_khuon_mau``), số lần xoá tên tạp
    chí, tên nhà xuất bản, số tóm tắt giả, để thống kê mà không phải lưu nội dung.
    """
    dau_vet = {"cau_ban_quyen": 0, "ten_tap_chi": 0, "ten_nxb": 0, "tom_tat_gia": 0, "doan_trich_dan": 0,
               "cau_khuon_mau": 0, "mau_ban_quyen": {}, "mau_khuon_mau": {}, "loai_gia": None}
    s = RE_JATS_TITLE.sub(" ", text or "")
    s = RE_THE.sub(" ", s)
    s = html.unescape(s)
    s = re.sub(r"\s+", " ", s).strip()
    s = RE_NHAN_DAU.sub("", s)
    loai = loai_tom_tat_gia(s)
    if loai:
        dau_vet["tom_tat_gia"] = 1
        dau_vet["loai_gia"] = loai
        return "", dau_vet
    # Câu, khối khuôn mẫu (rà soát lần 3): làm trước khi bỏ trích dẫn, vì khối đầu bài được nhận ra
    # nhờ cấu trúc nguyên vẹn của nó (bắt đầu từ đầu văn bản, kết thúc ở ngày "Published:").
    for ten, mau in MAU_KHUON_MAU.items():
        s, n = mau.subn(" ", s)
        if n:
            dau_vet["cau_khuon_mau"] += n
            dau_vet["mau_khuon_mau"][ten] = n
    for mau in RE_DOAN_TRICH_DAN:
        s, n = mau.subn(" ", s)
        dau_vet["doan_trich_dan"] += n

    def _ghi(mau):
        dau_vet["cau_ban_quyen"] += 1
        dau_vet["mau_ban_quyen"][mau] = dau_vet["mau_ban_quyen"].get(mau, 0) + 1

    s, mau = cat_duoi_ban_quyen(s)
    if mau:
        _ghi(mau)
    giu = []
    for cau in RE_CAU.split(s):
        mau = dau_hieu_ban_quyen(cau)
        if mau:
            _ghi(mau)
            continue
        giu.append(cau)
    s = " ".join(giu)

    s, dau_vet["ten_tap_chi"] = bo_ten_tap_chi(s, tap_chi)
    s, dau_vet["ten_nxb"] = RE_NXB.subn(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([.,;:)])", r"\1", s)
    return s, dau_vet


def so_tu(text: str) -> int:
    """Số từ tách theo khoảng trắng (như cách đếm độ dài chỉ mục ngược khi thăm dò)."""
    return len(text.split())


# ---------------------------------------------------------------------------
# Hỏi OpenAlex
# ---------------------------------------------------------------------------


class HetHanMuc(Exception):
    """Còn ít lần hỏi hơn mức dự phòng, hoặc OpenAlex trả 429 do hết ngân sách ngày."""


def url_lo(dois: list[str], khoa: str | None) -> str:
    """URL hỏi một lô DOI. Mỗi DOI được mã hoá URL riêng, nối bằng ``|``."""
    loc = "doi:" + "|".join(urllib.parse.quote(d, safe="/") for d in dois)
    tham_so = {"filter": loc, "per-page": "200", "select": "doi,abstract_inverted_index"}
    if khoa:
        tham_so["api_key"] = khoa
    return URL_OPENALEX + "?" + urllib.parse.urlencode(tham_so, safe=":|/%")


class LoiYeuCau(Exception):
    """Lỗi 4xx (khác 429): yêu cầu của lô này sai, thử lại cũng vô ích; bỏ qua lô."""


def _so_giay_cho(gia_tri: str | None, mac_dinh: float) -> float:
    """Đọc header ``Retry-After``: số giây thì dùng (giới hạn 0–600 s); dạng ngày giờ hoặc lỗi thì dùng mặc định."""
    try:
        return min(max(float(gia_tri), 0.0), 600.0)
    except (TypeError, ValueError):
        return mac_dinh


def hoi(url: str, so_lan: int = 5, cho: float = 5.0) -> tuple[dict, dict]:
    """GET ``url``, trả về ``(json, header)``.

    Thử lại (chờ tăng dần) khi: lỗi mạng, hết thời gian, 5xx, 429 tạm thời,
    phản hồi bị cắt (``http.client.HTTPException``, ví dụ ``IncompleteRead``),
    JSON hỏng (``ValueError``, gồm ``json.JSONDecodeError``).
    429 mà header báo đã hết lượt trong ngày thì ném ``HetHanMuc`` ngay.
    4xx khác thì ném ``LoiYeuCau`` để nơi gọi bỏ qua lô đó.
    Thông báo lỗi không chứa URL (URL có thể chứa khoá).
    """
    loi = None
    for lan in range(so_lan):
        cho_lan_nay = cho * (lan + 1)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r), dict(r.headers)
        except urllib.error.HTTPError as e:
            loi = f"HTTP {e.code}"
            h = dict(e.headers or {})
            if e.code == 429:
                con = h.get("X-RateLimit-Remaining")
                try:
                    het = con is not None and int(float(con)) <= 0
                except ValueError:
                    het = False
                if het:
                    raise HetHanMuc(f"429, còn {con} lần") from None
                time.sleep(_so_giay_cho(h.get("Retry-After"), cho_lan_nay))
                continue
            if 500 <= e.code < 600:
                time.sleep(cho_lan_nay)
                continue
            raise LoiYeuCau(loi) from None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError,
                ValueError) as e:
            loi = type(e).__name__
            time.sleep(cho_lan_nay)
    raise RuntimeError(f"hỏi thất bại sau {so_lan} lần: {loi}")


def ten_file_lo(thu_muc: str, so_lo: int) -> str:
    return os.path.join(thu_muc, f"lo_{so_lo:05d}.json")


def tai_openalex(bai: list[tuple[str, str, str]], thu_muc: str, khoa: str | None, du_phong: int,
                 nghi: float, so_lo_toi_da: int, log_tien_do: str) -> dict:
    """Tải tóm tắt OpenAlex theo lô; bỏ qua lô đã có; dừng an toàn trước hạn mức.

    File một lô: ``{"lo": i, "dois": [...], "tom_tat": {doi_goc: văn bản thô | null},
    "tim_thay": [doi_goc...]}``. DOI không hỏi được theo lô ghi vào ``khong_hoi``.
    """
    os.makedirs(thu_muc, exist_ok=True)
    lo = [bai[i:i + CO_LO] for i in range(0, len(bai), CO_LO)]
    da_co = {int(os.path.basename(f)[3:8]) for f in glob.glob(os.path.join(thu_muc, "lo_*.json"))}
    con_lai = [i for i in range(len(lo)) if i not in da_co]
    if so_lo_toi_da:
        con_lai = con_lai[:so_lo_toi_da]
    tk = {"tong_lo": len(lo), "da_co_truoc": len(da_co), "tai_lan_nay": 0, "ly_do_dung": "xong", "lo_bo_qua": [],
          "con_lai_header": None}
    t0 = time.perf_counter()
    with open(log_tien_do, "a", encoding="utf8") as log:
        log.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} bắt đầu: {len(lo)} lô, đã có {len(da_co)}, "
                  f"lần này tối đa {len(con_lai)}, có khoá: {bool(khoa)}\n")
        for i in con_lai:
            goc = [b[0] for b in lo[i]]
            hoi_map = {doi_de_hoi(d): d for d in goc}
            duoc = [d for d in hoi_map if hoi_duoc_theo_lo(d)]
            try:
                j, h = hoi(url_lo(duoc, khoa))
            except HetHanMuc as e:
                tk["ly_do_dung"] = f"hết hạn mức: {e}"
                break
            except LoiYeuCau as e:
                # Lô này không ghi file, lần chạy sau sẽ hỏi lại; các lô khác vẫn chạy.
                tk["lo_bo_qua"].append(i)
                log.write(f"{time.strftime('%H:%M:%S')} lô {i}: BỎ QUA do {e}\n")
                log.flush()
                time.sleep(nghi)
                continue
            except RuntimeError as e:
                tk["ly_do_dung"] = f"lỗi mạng kéo dài ở lô {i}: {e}"
                break
            tom_tat: dict[str, str | None] = {d: None for d in goc}
            for w in j.get("results", []):
                d = hoi_map.get(chuan_hoa_doi_tra_ve(w.get("doi")))
                if d is None:
                    continue
                t = dung_tu_chi_muc_nguoc(w.get("abstract_inverted_index"))
                if t and (tom_tat[d] is None or len(t) > len(tom_tat[d])):
                    tom_tat[d] = t
                elif tom_tat[d] is None:
                    tom_tat[d] = ""  # tìm thấy bài nhưng không có tóm tắt
            ban = {"lo": i, "nguon": "openalex", "ngay": time.strftime("%Y-%m-%d"),
                   "dois": goc, "khong_hoi": [hoi_map[d] for d in hoi_map if not hoi_duoc_theo_lo(d)],
                   "tim_thay": [d for d in goc if tom_tat[d] is not None],
                   "tom_tat": tom_tat}
            f = ten_file_lo(thu_muc, i)
            with open(f + ".tam", "w", encoding="utf8") as g:
                json.dump(ban, g, ensure_ascii=False)
            os.replace(f + ".tam", f)
            tk["tai_lan_nay"] += 1
            con = h.get("X-RateLimit-Remaining")
            tk["con_lai_header"] = con
            co_tt = sum(1 for v in tom_tat.values() if v)
            log.write(f"{time.strftime('%H:%M:%S')} lô {i}: tìm thấy {len(ban['tim_thay'])}/{len(goc)}, "
                      f"có tóm tắt {co_tt}, còn {con} lần, {time.perf_counter() - t0:.0f} s\n")
            log.flush()
            if con is not None and int(float(con)) < du_phong:
                tk["ly_do_dung"] = f"dừng an toàn: header còn {con} < dự phòng {du_phong}"
                break
            time.sleep(nghi)
        da_xong = len(glob.glob(os.path.join(thu_muc, "lo_*.json")))
        tk["da_xong"] = da_xong
        tk["con_thieu"] = len(lo) - da_xong
        tk["giay"] = round(time.perf_counter() - t0, 1)
        log.write(f"# kết thúc: {json.dumps(tk, ensure_ascii=False)}\n")
    return tk


# ---------------------------------------------------------------------------
# Làm sạch và thống kê
# ---------------------------------------------------------------------------


def doc_lo(thu_muc: str) -> dict[int, dict]:
    """Đọc mọi file ``lo_*.json`` trong ``thu_muc`` thành ``{số lô: nội dung}``."""
    ra = {}
    for f in sorted(glob.glob(os.path.join(thu_muc, "lo_*.json"))):
        with open(f, encoding="utf8") as g:
            b = json.load(g)
        ra[b["lo"]] = b
    return ra


def url_crossref(dois: list[str]) -> str:
    """URL hỏi Crossref một nhóm DOI: ``filter=doi:a,doi:b,...`` (các bộ lọc cùng tên được OR)."""
    loc = ",".join("doi:" + urllib.parse.quote(d, safe="/") for d in dois)
    return (URL_CROSSREF + "?" + urllib.parse.urlencode(
        {"filter": loc, "rows": str(2 * len(dois)), "select": "DOI,abstract"}, safe=":,/%"))


def tai_crossref(bai: list[tuple[str, str, str]], thu_muc: str, nghi: float, so_lo_toi_da: int,
                 log_tien_do: str, co_nhom: int = 40) -> dict:
    """(+) Hỏi Crossref, tuần tự, cho các bài mà OpenAlex không có tóm tắt sạch từ 20 từ.

    Chỉ làm cho các lô OpenAlex đã tải; mỗi lô ra ``crossref/lo_NNNNN.json``;
    chạy lại bỏ qua lô đã có. Crossref không có hạn mức ngày, nhưng chỉ hỏi
    tuần tự, nghỉ ``nghi`` giây giữa hai lần.
    """
    tap_chi = {d: c for d, _, c in bai}
    oa = doc_lo(os.path.join(thu_muc, "openalex"))
    ra_dir = os.path.join(thu_muc, "crossref")
    os.makedirs(ra_dir, exist_ok=True)
    da_co = {int(os.path.basename(f)[3:8]) for f in glob.glob(os.path.join(ra_dir, "lo_*.json"))}
    viec = [i for i in sorted(oa) if i not in da_co]
    if so_lo_toi_da:
        viec = viec[:so_lo_toi_da]
    tk = {"lo_openalex": len(oa), "da_co_truoc": len(da_co), "tai_lan_nay": 0, "so_lan_hoi": 0}
    t0 = time.perf_counter()
    with open(log_tien_do, "a", encoding="utf8") as log:
        log.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} Crossref bắt đầu: {len(viec)} lô\n")
        for i in viec:
            b = oa[i]
            thieu = [d for d in b["dois"]
                     if so_tu(lam_sach(b["tom_tat"].get(d) or "", tap_chi.get(d, ""))[0]) < NGUONG_TU]
            hoi_map = {doi_de_hoi(d): d for d in thieu}
            tom_tat: dict[str, str | None] = {d: None for d in thieu}
            ds = list(hoi_map)
            try:
                for k in range(0, len(ds), co_nhom):
                    j, _ = hoi(url_crossref(ds[k:k + co_nhom]))
                    tk["so_lan_hoi"] += 1
                    for w in j.get("message", {}).get("items", []):
                        d = hoi_map.get((w.get("DOI") or "").lower())
                        if d is not None:
                            tom_tat[d] = w.get("abstract") or ""
                    time.sleep(nghi)
            except LoiYeuCau as e:
                # Không ghi file lô này, lần chạy sau hỏi lại.
                log.write(f"{time.strftime('%H:%M:%S')} Crossref lô {i}: BỎ QUA do {e}\n")
                log.flush()
                continue
            ban = {"lo": i, "nguon": "crossref", "ngay": time.strftime("%Y-%m-%d"), "dois_hoi": thieu,
                   "tom_tat": tom_tat}
            f = ten_file_lo(ra_dir, i)
            with open(f + ".tam", "w", encoding="utf8") as g:
                json.dump(ban, g, ensure_ascii=False)
            os.replace(f + ".tam", f)
            tk["tai_lan_nay"] += 1
            log.write(f"{time.strftime('%H:%M:%S')} Crossref lô {i}: hỏi {len(thieu)}, có tóm tắt "
                      f"{sum(1 for v in tom_tat.values() if v)}, {time.perf_counter() - t0:.0f} s\n")
            log.flush()
        tk["giay"] = round(time.perf_counter() - t0, 1)
        log.write(f"# Crossref kết thúc: {json.dumps(tk, ensure_ascii=False)}\n")
    return tk


def bo_sung_crossref(bai: list[tuple[str, str, str]], thu_muc: str, nghi: float, log_tien_do: str,
                     co_nhom: int = 40) -> dict:
    """Hỏi Crossref cho các bài không còn tóm tắt hợp lệ mà lô Crossref chưa hỏi (giữ quy tắc 1).

    Khi bộ lọc tóm tắt chặt hơn (ví dụ thêm mẫu trang tìm kiếm, quy tắc văn bản lặp), một số
    bài trước có tóm tắt OpenAlex từ 20 từ nay không còn, nhưng ``tai_crossref`` đã bỏ qua
    chúng. Hàm này tìm các bài đó bằng ``lam_sach_tat_ca(..., ra=None)``, hỏi Crossref tuần
    tự rồi gộp vào file lô Crossref sẵn có (thêm vào ``dois_hoi`` và ``tom_tat``).

    Như ``tai_crossref``: lỗi 4xx (``LoiYeuCau``) ở một lô thì ghi log, bỏ qua lô đó (không
    ghi file, ``dois_hoi`` không đổi) và chạy tiếp; ``tk["lo_bo_qua"]`` liệt kê các lô này. Các bài
    của lô bị bỏ qua vẫn được ``lam_sach_tat_ca`` báo trong ``chua_hoi_crossref``, và
    ``data.py tao-tap`` từ chối ghi truy vấn cho tới khi chạy lại lệnh này thành công.
    """
    can: list = []
    lam_sach_tat_ca(bai, thu_muc, None, can)
    ra_dir = os.path.join(thu_muc, "crossref")
    theo_lo: dict[int, list[str]] = {}
    for i, d in can:
        theo_lo.setdefault(i, []).append(d)
    tk = {"bai_can_hoi": len(can), "so_lo": len(theo_lo), "so_lan_hoi": 0, "co_tom_tat": 0, "lo_bo_qua": []}
    with open(log_tien_do, "a", encoding="utf8") as log:
        log.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} Crossref bổ sung: {len(can)} bài ở {len(theo_lo)} lô\n")
        for i, ds_doi in sorted(theo_lo.items()):
            f = ten_file_lo(ra_dir, i)
            ban = (json.load(open(f, encoding="utf8")) if os.path.exists(f)
                   else {"lo": i, "nguon": "crossref", "ngay": time.strftime("%Y-%m-%d"), "dois_hoi": [],
                         "tom_tat": {}})
            hoi_map = {doi_de_hoi(d): d for d in ds_doi}
            moi: dict[str, str | None] = {d: None for d in ds_doi}
            ds = list(hoi_map)
            try:
                for k in range(0, len(ds), co_nhom):
                    j, _ = hoi(url_crossref(ds[k:k + co_nhom]))
                    tk["so_lan_hoi"] += 1
                    for w in j.get("message", {}).get("items", []):
                        d = hoi_map.get((w.get("DOI") or "").lower())
                        if d is not None:
                            moi[d] = w.get("abstract") or ""
                    time.sleep(nghi)
            except LoiYeuCau as e:
                # Không ghi file lô này: các bài vẫn "chưa hỏi", lần chạy sau hỏi lại.
                tk["lo_bo_qua"].append(i)
                log.write(f"{time.strftime('%H:%M:%S')} Crossref bổ sung lô {i}: BỎ QUA do {e}\n")
                log.flush()
                continue
            ban["dois_hoi"] = list(ban["dois_hoi"]) + [d for d in ds_doi if d not in ban["dois_hoi"]]
            ban["tom_tat"].update(moi)
            ban["bo_sung"] = time.strftime("%Y-%m-%d")
            with open(f + ".tam", "w", encoding="utf8") as g:
                json.dump(ban, g, ensure_ascii=False)
            os.replace(f + ".tam", f)
            co = sum(1 for v in moi.values() if v)
            tk["co_tom_tat"] += co
            log.write(f"{time.strftime('%H:%M:%S')} Crossref bổ sung lô {i}: hỏi {len(ds_doi)}, có tóm tắt {co}\n")
            log.flush()
        log.write(f"# Crossref bổ sung kết thúc: {json.dumps(tk, ensure_ascii=False)}\n")
    return tk


def van_ban_lap(van_ban: dict[str, list[str]], nguong: int = NGUONG_LAP) -> set[str]:
    """Các văn bản sạch (khác rỗng) xuất hiện ở từ ``nguong`` DOI khác nhau trở lên.

    ``van_ban``: ``{doi: [văn bản sạch của từng nguồn]}``; một DOI có cùng văn bản ở cả
    OpenAlex và Crossref chỉ tính một lần. Tóm tắt thật của một bài không lặp nguyên văn ở
    ba bài khác nhau; văn bản lặp là trang đăng nhập, lời giới thiệu kho, danh sách ban biên
    tập..., và thường chỉ gặp trong một tạp chí, nên giữ lại sẽ làm lộ nhãn "cùng tạp chí".
    """
    dem: dict[str, int] = {}
    for ds in van_ban.values():
        for t in {x for x in ds if x}:
            dem[t] = dem.get(t, 0) + 1
    return {t for t, n in dem.items() if n >= nguong}


def lam_sach_tat_ca(bai: list[tuple[str, str, str]], thu_muc: str, ra: str | None,
                    doi_chua_hoi: list | None = None) -> dict:
    """Làm sạch mọi tóm tắt đã tải, ghi JSONL ``{doi, nguon, tom_tat, so_tu}``; trả về thống kê.

    Bước 1: làm sạch mọi văn bản OpenAlex và Crossref đã tải. Bước 2: tìm văn bản sạch
    lặp nguyên văn ở từ ``NGUONG_LAP`` DOI (``van_ban_lap``) và coi là không có tóm tắt.
    Bước 3: với mỗi bài, dùng tóm tắt OpenAlex nếu còn từ 20 từ và không lặp; nếu không,
    dùng Crossref (khi bài đã được hỏi Crossref) với cùng điều kiện.

    Thống kê chỉ gồm số đếm, không chứa nội dung tóm tắt. ``bai_co_*`` đếm số **bài (DOI)**
    khác nhau; ``lan_*`` đếm số **lần** trên mọi **văn bản** đã làm sạch
    (``so_van_ban_lam_sach``, gồm cả hai nguồn). ``bai_tom_tat_gia_theo_loai`` đếm số bài
    có ít nhất một văn bản thuộc từng loại của ``loai_tom_tat_gia``; ``bai_tom_tat_lap`` đếm
    số bài **cuối cùng không có** tóm tắt từ 20 từ mà có ít nhất một văn bản từ 20 từ bị bỏ vì
    quy tắc lặp (bài mất văn bản lặp ở OpenAlex nhưng vẫn lấy được tóm tắt từ Crossref thì không
    tính); ``bai_theo_mau_khuon_mau`` đếm số bài có ít nhất một văn bản bị bỏ câu theo từng mẫu
    của ``MAU_KHUON_MAU``. ``chua_hoi_crossref`` liệt kê số bài không có
    tóm tắt hợp lệ mà chưa được hỏi Crossref (phải bằng 0 để đúng quy tắc 1 của mục 3.6).
    Nếu ``ra`` là ``None`` thì chỉ tính thống kê, không ghi file. Nếu có ``doi_chua_hoi``
    (danh sách) thì thêm vào đó các cặp ``(số lô, doi)`` của những bài chưa hỏi Crossref.
    """
    tap_chi = {d: c for d, _, c in bai}
    oa = doc_lo(os.path.join(thu_muc, "openalex"))
    cr = doc_lo(os.path.join(thu_muc, "crossref"))
    tk = {"so_lo_openalex": len(oa), "so_lo_crossref": len(cr), "so_bai_da_hoi": 0, "tim_thay_openalex": 0,
          "co_tom_tat_tho_openalex": 0, "co_tom_tat_tu_20_openalex": 0, "them_tu_crossref": 0,
          "co_tom_tat_tu_20": 0, "so_van_ban_lam_sach": 0}
    LOAI = ("cau_ban_quyen", "ten_tap_chi", "ten_nxb", "tom_tat_gia", "doan_trich_dan", "cau_khuon_mau")
    lan = {k: 0 for k in LOAI}
    bai_co = {k: set() for k in LOAI}
    gia_theo_loai: dict[str, set] = {}
    khuon_mau_theo_mau: dict[str, set] = {}
    mau_ban_quyen: dict[str, int] = {}

    def _sach(tho, d):
        s, dv = lam_sach(tho, tap_chi.get(d, ""))
        tk["so_van_ban_lam_sach"] += 1
        for k in LOAI:
            lan[k] += dv[k]
            if dv[k]:
                bai_co[k].add(d)
        if dv["loai_gia"]:
            gia_theo_loai.setdefault(dv["loai_gia"], set()).add(d)
        for m, n in dv["mau_ban_quyen"].items():
            mau_ban_quyen[m] = mau_ban_quyen.get(m, 0) + n
        for m in dv["mau_khuon_mau"]:
            khuon_mau_theo_mau.setdefault(m, set()).add(d)
        return s

    # Bước 1: làm sạch mọi văn bản, giữ trong bộ nhớ (khoảng 55 nghìn văn bản).
    sach: dict[str, list[tuple[str, str]]] = {}
    thu_tu: list[tuple[int, str]] = []
    da_hoi_cr: set[str] = set()
    for i in sorted(oa):
        b = oa[i]
        tk["so_bai_da_hoi"] += len(b["dois"])
        tk["tim_thay_openalex"] += len(b["tim_thay"])
        lo_cr = cr.get(i, {})
        da_hoi_cr.update(lo_cr.get("dois_hoi", []))
        for d in b["dois"]:
            thu_tu.append((i, d))
            ung_vien = []
            tho = b["tom_tat"].get(d)
            if tho:
                tk["co_tom_tat_tho_openalex"] += 1
                ung_vien.append(("openalex", _sach(tho, d)))
            tho_cr = lo_cr.get("tom_tat", {}).get(d)
            if tho_cr:
                ung_vien.append(("crossref", _sach(tho_cr, d)))
            sach[d] = ung_vien

    # Bước 2: văn bản lặp.
    lap = van_ban_lap({d: [s for _, s in uv] for d, uv in sach.items()})
    bai_lap = set()

    # Bước 3: chọn nguồn và ghi.
    do_dai = []
    chua_hoi_cr = 0
    g = open(ra + ".tam", "w", encoding="utf8") if ra else None
    try:
        for _i, d in thu_tu:
            nguon, s, bi_lap = "openalex", "", False
            for ng, x in sach[d]:
                if so_tu(x) < NGUONG_TU:
                    continue
                if x in lap:
                    bi_lap = True
                    continue
                nguon, s = ng, x
                break
            n = so_tu(s)
            if bi_lap and n < NGUONG_TU:
                bai_lap.add(d)      # chỉ tính bài cuối cùng không còn tóm tắt từ 20 từ
            if n >= NGUONG_TU:
                tk["co_tom_tat_tu_20"] += 1
                tk["co_tom_tat_tu_20_openalex" if nguon == "openalex" else "them_tu_crossref"] += 1
                do_dai.append(n)
            else:
                if d not in da_hoi_cr:
                    chua_hoi_cr += 1
                    if doi_chua_hoi is not None:
                        doi_chua_hoi.append((_i, d))
                # văn bản ngắn (không lặp) vẫn ghi để biết bài có văn bản nhưng dưới ngưỡng
                ngan = [(ng, x) for ng, x in sach[d] if x and x not in lap]
                if ngan:
                    nguon, s = ngan[0]
                    n = so_tu(s)
            if n and g:
                g.write(json.dumps({"doi": d, "nguon": nguon, "tom_tat": s, "so_tu": n},
                                   ensure_ascii=False) + "\n")
    finally:
        if g:
            g.close()
    if ra:
        os.replace(ra + ".tam", ra)
    do_dai.sort()
    tk["do_dai_trung_vi"] = do_dai[len(do_dai) // 2] if do_dai else 0
    n = max(tk["so_bai_da_hoi"], 1)
    tk["ti_le_tim_thay_openalex"] = round(tk["tim_thay_openalex"] / n, 4)
    tk["ti_le_tu_20_openalex"] = round(tk["co_tom_tat_tu_20_openalex"] / n, 4)
    tk["ti_le_tu_20"] = round(tk["co_tom_tat_tu_20"] / n, 4)
    for k in LOAI:
        tk[f"lan_{k}"] = lan[k]
        tk[f"bai_co_{k}"] = len(bai_co[k])
    tk["bai_tom_tat_gia_theo_loai"] = {k: len(v) for k, v in sorted(gia_theo_loai.items())}
    tk["bai_theo_mau_khuon_mau"] = {k: len(v) for k, v in sorted(khuon_mau_theo_mau.items())}
    tk["nguong_lap"] = NGUONG_LAP
    tk["so_van_ban_lap"] = len(lap)
    tk["bai_tom_tat_lap"] = len(bai_lap)
    tk["chua_hoi_crossref"] = chua_hoi_cr
    tk["mau_ban_quyen_lan"] = dict(sorted(mau_ban_quyen.items()))
    return tk


# ---------------------------------------------------------------------------
# Xem tay và rà tự động phần còn sót (ngày 3)
# ---------------------------------------------------------------------------

# Từ chức năng tiếng Anh: văn bản tiếng Anh thật có khoảng 25–40% số từ thuộc nhóm này.
TU_CHUC_NANG_ANH = {"the", "of", "and", "in", "to", "a", "is", "for", "with", "that", "on", "by", "are", "this",
                    "we", "as", "from", "be", "was", "were", "an", "at", "which", "these", "it", "or", "has",
                    "have", "been", "its", "their", "between", "than", "not", "can", "also", "our"}
# Trích dẫn viết tắt trong câu: "Phys. Med. Biol. 50 4097", "J. Chem. Phys. 112, 33"
RE_TRICH_VIET_TAT = re.compile(r"\b(?:[A-Z][a-z]{0,8}\.\s*){2,}\s*(?:[A-Z]\s+)?\d{1,4}\b[,:\s]+\d")
RE_URL_DOI = re.compile(r"https?://|\bwww\.|\bdoi\s*:|\b10\.\d{4,9}/", re.I)
RE_BAN_QUYEN_SOT = re.compile(r"©|\bcopyright\b|\ball rights reserved\b|\(c\)\s*(?:19|20)\d\d", re.I)


def ti_le_tu_chuc_nang_anh(text: str) -> float:
    """Tỉ lệ số từ (chữ cái, viết thường) thuộc ``TU_CHUC_NANG_ANH``; 0 nếu không có từ nào."""
    tu = re.findall(r"[^\W\d_]+", text.lower())
    return sum(w in TU_CHUC_NANG_ANH for w in tu) / len(tu) if tu else 0.0


def dau_hieu_con_sot(text: str, tap_chi: str = "") -> list[str]:
    """Rà tự động một tóm tắt **đã làm sạch**; trả về danh sách loại dấu hiệu còn sót.

    Các loại: ``ban_quyen`` (©, copyright, all rights reserved, "(c) 1995"),
    ``url_doi``, ``ten_tap_chi`` (tên đầy đủ của chính tạp chí, không phân biệt
    hoa thường, chỉ với tên từ 2 từ), ``ten_nxb``, ``trich_dan_viet_tat``
    ("Phys. Rev. B 45, 1234"), ``nghi_khong_tieng_anh`` (tỉ lệ từ chức năng tiếng
    Anh dưới 8%). Đây chỉ là bộ lọc gợi ý để xem tay, không dùng để xoá.
    """
    ra = []
    if RE_BAN_QUYEN_SOT.search(text):
        ra.append("ban_quyen")
    if RE_URL_DOI.search(text):
        ra.append("url_doi")
    tc = html.unescape(tap_chi or "").strip()
    if len(tc.split()) >= 2:
        ten = [tc] + ([tc[4:]] if tc.lower().startswith("the ") else [])
        if any(re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", text, re.I) for t in ten):
            ra.append("ten_tap_chi")
    if RE_NXB.search(text):
        ra.append("ten_nxb")
    if RE_TRICH_VIET_TAT.search(text):
        ra.append("trich_dan_viet_tat")
    if ti_le_tu_chuc_nang_anh(text) < 0.08:
        ra.append("nghi_khong_tieng_anh")
    return ra


def cum_lap_theo_tap_chi(van_ban: dict[str, str], tap_chi: dict[str, str], n: int = 6, toi_thieu_bai: int = 6,
                         ti_le: float = 0.9) -> list[dict]:
    """Rà cụm ``n`` từ liên tiếp lặp lại gần như chỉ trong một tạp chí (dấu hiệu câu khuôn mẫu lộ nhãn).

    Từ là chuỗi ``\\w+`` viết thường. Một cụm bị đánh dấu khi xuất hiện ở từ ``toi_thieu_bai`` bài
    (mỗi bài tính một lần) và từ ``ti_le`` số bài đó thuộc cùng một tạp chí. Một câu khuôn mẫu dài
    sinh ra nhiều cụm chồng nhau, nên các cụm bị đánh dấu đứng **liền nhau** trong cùng một bài được
    gộp thành một nhóm (hợp nhất theo vị trí kề nhau).

    Trả về danh sách nhóm, sắp theo số bài giảm dần: ``{"tap_chi", "so_bai", "so_bai_cung_tap_chi",
    "so_cum", "cum_dau", "doi"}`` với ``cum_dau`` là cụm ``n`` từ đầu tiên của nhóm trong bài có DOI
    nhỏ nhất và ``doi`` là danh sách DOI đã sắp xếp. Chỉ là công cụ gợi ý để xem tay, không dùng để xoá.
    """
    from collections import Counter

    def _cum(s):
        tu = re.findall(r"\w+", s.lower())
        return [" ".join(tu[i:i + n]) for i in range(len(tu) - n + 1)]

    dem: Counter = Counter()
    for s in van_ban.values():
        dem.update(set(_cum(s)))
    ung_vien = {c for c, k in dem.items() if k >= toi_thieu_bai}
    del dem
    bai_cua: dict[str, set] = {}
    for d, s in van_ban.items():
        for c in set(_cum(s)) & ung_vien:
            bai_cua.setdefault(c, set()).add(d)
    danh_dau = {}
    for c, ds in bai_cua.items():
        tc, k = Counter(tap_chi.get(d, "") for d in ds).most_common(1)[0]
        if k / len(ds) >= ti_le:
            danh_dau[c] = (tc, k)
    # hợp nhất các cụm kề nhau trong cùng một bài
    cha = {c: c for c in danh_dau}

    def goc(c):
        while cha[c] != c:
            cha[c] = cha[cha[c]]
            c = cha[c]
        return c

    vi_tri_dau: dict[str, tuple[str, int]] = {}
    for d in sorted(van_ban):
        ds = _cum(van_ban[d])
        for i, c in enumerate(ds):
            if c not in danh_dau:
                continue
            vi_tri_dau.setdefault(c, (d, i))
            if i and ds[i - 1] in danh_dau:
                a, b = goc(ds[i - 1]), goc(c)
                if a != b:
                    cha[max(a, b)] = min(a, b)
    nhom: dict[str, list[str]] = {}
    for c in danh_dau:
        nhom.setdefault(goc(c), []).append(c)
    ra = []
    for ds_cum in nhom.values():
        doi = sorted(set().union(*(bai_cua[c] for c in ds_cum)))
        tc, _ = Counter(tap_chi.get(d, "") for d in doi).most_common(1)[0]
        dau = min(ds_cum, key=lambda c: vi_tri_dau[c])
        ra.append({"tap_chi": tc, "so_bai": len(doi), "so_bai_cung_tap_chi": sum(tap_chi.get(d) == tc for d in doi),
                   "so_cum": len(ds_cum), "cum_dau": dau, "doi": doi})
    return sorted(ra, key=lambda x: (-x["so_bai"], x["tap_chi"], x["cum_dau"]))


def doc_tom_tat_sach(duong_dan: str) -> list[dict]:
    """Đọc ``tom_tat_sach.jsonl`` (mỗi dòng ``{doi, nguon, tom_tat, so_tu}``)."""
    with open(duong_dan, encoding="utf8") as g:
        return [json.loads(x) for x in g if x.strip()]


def mau_xem_tay(ban_ghi: list[dict], n: int, seed: int, nguong: int = NGUONG_TU) -> list[dict]:
    """Chọn ngẫu nhiên ``n`` tóm tắt có từ ``nguong`` từ, theo seed cố định.

    Sắp theo DOI trước khi chọn, nên kết quả không phụ thuộc thứ tự dòng trong
    file (thứ tự lô tải). Dùng ``random.Random(seed).sample``.
    """
    import random
    du = sorted((b for b in ban_ghi if b["so_tu"] >= nguong), key=lambda b: b["doi"])
    return random.Random(seed).sample(du, min(n, len(du)))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("lenh", choices=["danh-sach", "tai", "tai-crossref", "bo-sung-crossref", "lam-sach",
                                    "xem-tay"])
    p.add_argument("--seed", type=int, default=2026, help="seed chọn mẫu xem tay")
    p.add_argument("--so-mau", type=int, default=100)
    p.add_argument("--docs", default=DOCS)
    p.add_argument("--thu-muc", default=THU_MUC)
    p.add_argument("--so-lo", type=int, default=0, help="chỉ tải tối đa N lô (thử: 2 lô = 200 DOI)")
    p.add_argument("--du-phong", type=int, default=50, help="dừng khi header còn ít hơn số lần này")
    p.add_argument("--nghi", type=float, default=1.0, help="giây nghỉ giữa hai lần hỏi")
    p.add_argument("--ket-qua", default="results/du_lieu")
    a = p.parse_args(argv)

    bai = chon_bai_tap_chi(json.load(open(a.docs, encoding="utf8")))
    os.makedirs(a.ket_qua, exist_ok=True)
    if a.lenh == "danh-sach":
        # Chỉ DOI (không có nội dung tóm tắt): được phép đưa lên repo.
        f = os.path.join(a.ket_qua, "doi_bai_tap_chi.txt")
        with open(f, "w", encoding="utf8", newline="\n") as g:
            g.writelines(d + "\n" for d, _, _ in bai)
        khong = sum(1 for d, _, _ in bai if not hoi_duoc_theo_lo(doi_de_hoi(d)))
        ma_hoa = sum(1 for d, _, _ in bai if "&" in d)
        print(json.dumps({"so_bai_tap_chi": len(bai), "so_lo": -(-len(bai) // CO_LO),
                          "doi_bi_ma_hoa_html": ma_hoa, "doi_khong_hoi_theo_lo": khong, "file": f},
                         ensure_ascii=False))
    elif a.lenh == "tai":
        khoa = os.environ.get("OPENALEX_KEY") or None
        tk = tai_openalex(bai, os.path.join(a.thu_muc, "openalex"), khoa, a.du_phong, a.nghi, a.so_lo,
                          os.path.join(a.ket_qua, "tai_openalex_tien_do.log"))
        print(json.dumps(tk, ensure_ascii=False))
    elif a.lenh == "xem-tay":
        # Mẫu có nội dung tóm tắt -> chỉ ghi ngoài repo (/data/tom_tat/xem_tay/).
        # Số đếm rà tự động trên toàn bộ (không có nội dung) -> in ra để ghi vào results/.
        bg = doc_tom_tat_sach(os.path.join(a.thu_muc, "tom_tat_sach.jsonl"))
        info = {d: (t, c) for d, t, c in bai}
        nam = {d: v[3] for d, v in json.load(open(a.docs, encoding="utf8")).items()}
        mau = mau_xem_tay(bg, a.so_mau, a.seed)
        os.makedirs(os.path.join(a.thu_muc, "xem_tay"), exist_ok=True)
        f = os.path.join(a.thu_muc, "xem_tay", f"mau_{a.so_mau}_seed{a.seed}.jsonl")
        with open(f, "w", encoding="utf8") as g:
            for i, b in enumerate(mau, 1):
                t, c = info.get(b["doi"], ("", ""))
                g.write(json.dumps({"stt": i, "doi": b["doi"], "tap_chi": c, "nam": nam.get(b["doi"], ""),
                                    "tieu_de": t, "nguon": b["nguon"], "so_tu": b["so_tu"],
                                    "tu_dong": dau_hieu_con_sot(b["tom_tat"], c),
                                    "ti_le_tu_chuc_nang": round(ti_le_tu_chuc_nang_anh(b["tom_tat"]), 3),
                                    "tom_tat": b["tom_tat"]}, ensure_ascii=False) + "\n")
        dem_mau, dem_tat_ca = {}, {}
        du = [b for b in bg if b["so_tu"] >= NGUONG_TU]
        for b in du:
            for k in dau_hieu_con_sot(b["tom_tat"], info.get(b["doi"], ("", ""))[1]):
                dem_tat_ca[k] = dem_tat_ca.get(k, 0) + 1
        for b in mau:
            for k in dau_hieu_con_sot(b["tom_tat"], info.get(b["doi"], ("", ""))[1]):
                dem_mau[k] = dem_mau.get(k, 0) + 1
        print(json.dumps({"file_mau_ngoai_repo": f, "so_mau": len(mau), "seed": a.seed,
                          "tu_dong_trong_mau": dict(sorted(dem_mau.items())),
                          "so_tom_tat_tu_20": len(du), "tu_dong_tat_ca": dict(sorted(dem_tat_ca.items())),
                          "doi_trong_mau": [b["doi"] for b in mau]}, ensure_ascii=False))
    elif a.lenh == "bo-sung-crossref":
        tk = bo_sung_crossref(bai, a.thu_muc, a.nghi, os.path.join(a.ket_qua, "tai_crossref_tien_do.log"))
        print(json.dumps(tk, ensure_ascii=False))
    elif a.lenh == "tai-crossref":
        tk = tai_crossref(bai, a.thu_muc, a.nghi, a.so_lo, os.path.join(a.ket_qua, "tai_crossref_tien_do.log"))
        print(json.dumps(tk, ensure_ascii=False))
    else:
        tk = lam_sach_tat_ca(bai, a.thu_muc, os.path.join(a.thu_muc, "tom_tat_sach.jsonl"))
        tk["tong_bai_tap_chi"] = len(bai)
        tk["ngay"] = time.strftime("%Y-%m-%d %H:%M")
        with open(os.path.join(a.ket_qua, "do_phu_tom_tat.json"), "w", encoding="utf8") as g:
            json.dump(tk, g, ensure_ascii=False, indent=1)
        print(json.dumps(tk, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
