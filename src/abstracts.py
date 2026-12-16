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
``lam-sach``
    Dựng tóm tắt sạch cho mọi lô đã tải, ghi ``/data/tom_tat/tom_tat_sach.jsonl``;
    thống kê độ phủ (chỉ số đếm, không có nội dung) ghi vào ``results/du_lieu/``.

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
# Các đoạn trích dẫn lẫn trong tóm tắt, chứa tên tạp chí viết tắt hoặc mã tạp chí:
RE_DOAN_TRICH_DAN = [
    re.compile(r"\bCitation Format:.*$", re.S),                       # khối trích dẫn cuối tóm tắt AACR
    # URL, tên miền, DOI có tiền tố hoặc DOI trần (mã tạp chí nằm trong DOI, ví dụ 10.1002/jmor.20654)
    re.compile(r"https?://\S+|\bwww\.\S+|\bdoi:\s*\S+|\b10\.\d{4,9}/\S+", re.I),
    # "J. Morphol. 278:574-591, 2017." (Wiley ghi trích dẫn viết tắt ở cuối)
    re.compile(r"(?:\b[A-Z][A-Za-z]*\.?\s+){1,6}\d+\s*:\s*\d+\s*[-–‐]\s*\d+,\s*(?:1[89]|20)\d\d\.?"),
    # Persée: "In: Revue des études slaves, tome 49, 1973. ... pp. 159-171."
    re.compile(r"\bIn\s*:\s[^.]*?\b(?:tome|vol\.?|n°)\s*\S+.*?\bpp\.\s*\d+\s*[-–]\s*\d+\.?", re.S),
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


def lam_sach(text: str, tap_chi: str = "") -> tuple[str, dict]:
    """Làm sạch một tóm tắt; trả về ``(van_ban, dau_vet)``.

    1. Bỏ tiêu đề mục ``<jats:title>Abstract</jats:title>``, rồi mọi thẻ JATS/HTML,
       giải mã ký tự HTML, gộp khoảng trắng; bỏ nhãn "Abstract"/"Summary" ở đầu.
       "Tóm tắt" chỉ là trích dẫn hoặc trang đích (Taylor & Francis, Oxford, Project
       MUSE) thì trả về rỗng. Bỏ các đoạn trích dẫn lẫn trong tóm tắt (URL, tên
       miền, DOI, "J. Morphol. 278:574-591, 2017.", khối "Citation Format:",
       "In: ... pp. x-y") vì chúng chứa tên hoặc mã tạp chí.
    2. Cắt dòng bản quyền ở cuối (``cat_duoi_ban_quyen``); sau đó tách câu và bỏ
       các câu còn lại thoả ``dau_hieu_ban_quyen``.
    3. Xoá tên tạp chí của chính bài (``bo_ten_tap_chi``) và đúng cụm tên nhà xuất
       bản còn sót (không bỏ cả câu).

    ``dau_vet`` đếm số câu bản quyền (tổng và theo từng mẫu trong ``mau_ban_quyen``),
    số lần xoá tên tạp chí, tên nhà xuất bản, số tóm tắt giả, để thống kê mà
    không phải lưu nội dung.
    """
    dau_vet = {"cau_ban_quyen": 0, "ten_tap_chi": 0, "ten_nxb": 0, "tom_tat_gia": 0, "doan_trich_dan": 0,
               "mau_ban_quyen": {}}
    s = RE_JATS_TITLE.sub(" ", text or "")
    s = RE_THE.sub(" ", s)
    s = html.unescape(s)
    s = re.sub(r"\s+", " ", s).strip()
    s = RE_NHAN_DAU.sub("", s)
    if (RE_GIA_TOM_TAT.match(s) or RE_GIA_OXFORD.search(s)
            or (RE_GIA_SO_TAP_CHI.search(s) and len(s.split()) <= DUOI_TOI_DA)):
        dau_vet["tom_tat_gia"] = 1
        return "", dau_vet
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


def lam_sach_tat_ca(bai: list[tuple[str, str, str]], thu_muc: str, ra: str) -> dict:
    """Làm sạch mọi tóm tắt đã tải, ghi JSONL ``{doi, nguon, tom_tat, so_tu}``; trả về thống kê.

    Với mỗi bài trong các lô OpenAlex đã tải: dùng tóm tắt OpenAlex nếu sau khi
    làm sạch còn từ 20 từ; nếu không, dùng Crossref (khi lô đó đã hỏi Crossref).
    Thống kê chỉ gồm số đếm, không chứa nội dung tóm tắt. Có hai loại số đếm:
    ``bai_co_*`` đếm số **bài (DOI)** khác nhau (một bài làm sạch cả bản OpenAlex
    lẫn Crossref vẫn chỉ tính một lần); ``lan_*`` đếm số **lần** trên mọi
    **văn bản** đã làm sạch (``so_van_ban_lam_sach``, gồm cả hai nguồn).
    """
    tap_chi = {d: c for d, _, c in bai}
    oa = doc_lo(os.path.join(thu_muc, "openalex"))
    cr = doc_lo(os.path.join(thu_muc, "crossref"))
    tk = {"so_lo_openalex": len(oa), "so_lo_crossref": len(cr), "so_bai_da_hoi": 0, "tim_thay_openalex": 0,
          "co_tom_tat_tho_openalex": 0, "co_tom_tat_tu_20_openalex": 0, "them_tu_crossref": 0,
          "co_tom_tat_tu_20": 0, "so_van_ban_lam_sach": 0}
    LOAI = ("cau_ban_quyen", "ten_tap_chi", "ten_nxb", "tom_tat_gia", "doan_trich_dan")
    lan = {k: 0 for k in LOAI}
    bai_co = {k: set() for k in LOAI}
    mau_ban_quyen: dict[str, int] = {}
    do_dai = []

    def _sach(tho, d):
        s, dv = lam_sach(tho, tap_chi.get(d, ""))
        tk["so_van_ban_lam_sach"] += 1
        for k in LOAI:
            lan[k] += dv[k]
            if dv[k]:
                bai_co[k].add(d)
        for m, n in dv["mau_ban_quyen"].items():
            mau_ban_quyen[m] = mau_ban_quyen.get(m, 0) + n
        return s

    with open(ra + ".tam", "w", encoding="utf8") as g:
        for i in sorted(oa):
            b = oa[i]
            tk["so_bai_da_hoi"] += len(b["dois"])
            tk["tim_thay_openalex"] += len(b["tim_thay"])
            for d in b["dois"]:
                nguon, s = "openalex", ""
                tho = b["tom_tat"].get(d)
                if tho:
                    tk["co_tom_tat_tho_openalex"] += 1
                    s = _sach(tho, d)
                if so_tu(s) >= NGUONG_TU:
                    tk["co_tom_tat_tu_20_openalex"] += 1
                else:
                    tho_cr = cr.get(i, {}).get("tom_tat", {}).get(d)
                    if tho_cr:
                        s_cr = _sach(tho_cr, d)
                        if so_tu(s_cr) >= NGUONG_TU:
                            nguon, s = "crossref", s_cr
                            tk["them_tu_crossref"] += 1
                n = so_tu(s)
                if n >= NGUONG_TU:
                    tk["co_tom_tat_tu_20"] += 1
                    do_dai.append(n)
                if n:
                    g.write(json.dumps({"doi": d, "nguon": nguon, "tom_tat": s, "so_tu": n},
                                       ensure_ascii=False) + "\n")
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
    tk["mau_ban_quyen_lan"] = dict(sorted(mau_ban_quyen.items()))
    return tk


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("lenh", choices=["danh-sach", "tai", "tai-crossref", "lam-sach"])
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
