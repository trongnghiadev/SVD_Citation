"""Tiền xử lý văn bản theo đề cương mục 3.4 (7 bước).

=====  =========================================================================================
Bước   Thao tác
=====  =========================================================================================
1      Làm sạch (``lam_sach``): bỏ thẻ HTML/XML, giải mã ký tự HTML; bỏ lệnh LaTeX dạng ``\\chữ``
       nhưng giữ nội dung (``\\mathrm{Cu}`` → ``Cu``), bỏ ``$ { } ^ _``; bỏ email, URL và chuỗi mã có
       từ 2 dấu ``_`` trở lên (``A_B_C``); bỏ tiền tố cố định đầu văn bản ("ChemInform Abstract:",
       "Cover Picture:"...), dấu "[ITAL]", "N. MITT.", câu khuôn mẫu của Angewandte ("siehe Schema").
2      Chữ thường, tách từ (``tach_tu``).
3      Chỉ giữ chuỗi chữ cái Unicode dài từ 3 ký tự: số và từ 1–2 chữ cái ("Bi", "TM") bị bỏ.
4      Bỏ stop word của scikit-learn, trừ 20 từ chuyên ngành ``GIU_LAI`` ("system", "thin"...), và stop
       word tiếng Đức của NLTK, trừ các từ trùng từ tiếng Anh có nghĩa ``KHONG_BO_DUC`` ("man", "war"...).
5      Stemming Snowball tiếng Anh, có nhớ đệm (``goc_tu``, ``functools.lru_cache``).
6      Từ vựng: bỏ từ chỉ có trong 1 tài liệu hoặc trong hơn 10% tài liệu. **df chỉ đếm trên kho**.
7      Bỏ tài liệu của kho còn dưới 2 từ (khác nhau) thuộc từ vựng. **Truy vấn không bao giờ bị bỏ**.
=====  =========================================================================================

Bước 1–5 xử lý từng văn bản độc lập (``tien_xu_ly``). Bước 6–7 cần cả kho nên nằm trong lớp
``TienXuLy``: ``hoc`` chỉ nhận văn bản của kho tài liệu và là nơi duy nhất tính df;
``bien_doi_truy_van`` chỉ lọc truy vấn theo từ vựng đã có, không đổi df, không bỏ truy vấn nào
(truy vấn rỗng được giữ, đề cương mục 3.6).

Hai chế độ văn bản của tài liệu (``CHE_DO``): ``"tieu_de"`` (chỉ tiêu đề) và
``"tieu_de_tom_tat"`` (tiêu đề kèm tóm tắt). Truy vấn luôn chỉ là tiêu đề. Tên tạp chí không
bao giờ là đầu vào của mô-đun này: nó chỉ là nhãn liên quan.

Chạy thử: ``python src/preprocess.py "Scaling of the insulator-to-superconductor transition"``.
"""
from __future__ import annotations

import html
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from functools import lru_cache

import numpy as np
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

CHE_DO = ("tieu_de", "tieu_de_tom_tat")
DF_TOI_THIEU = 2          # bước 6: bỏ từ chỉ có trong 1 tài liệu
TI_LE_DF_TOI_DA = 0.1     # bước 6: bỏ từ có trong hơn 10% tài liệu của kho
# Cấu hình khoá cho dữ liệu tiêu đề kèm tóm tắt (sinh viên quyết định 18/12/2026, theo so sánh 10%/50%
# trên truy vấn phát triển ở results/l1/l1_phat_trien.json): bỏ từ có trong hơn 50% tài liệu của kho.
# Giá trị mặc định TI_LE_DF_TOI_DA giữ 0.1 để các script của ngày 5–12 chạy lại cho đúng số đã ghi;
# từ ngày 13, mọi script trên dữ liệu có tóm tắt truyền ti_le_df_toi_da=TI_LE_DF_TOI_DA_TOM_TAT.
TI_LE_DF_TOI_DA_TOM_TAT = 0.5
SO_TU_TOI_THIEU = 2       # bước 7: bỏ tài liệu còn dưới 2 từ

# Bước 4. Từ có nghĩa chuyên ngành nằm trong danh sách stop word của scikit-learn, giữ lại như mã
# thăm dò (8_khoa_giao_thuc.py). Mã thăm dò viết 21 từ rồi lấy giao với danh sách scikit-learn;
# "computer" không có trong danh sách đó nên chỉ 20 từ thật sự được giữ lại. Ở đây ghi đúng 20 từ.
GIU_LAI = frozenset({
    "amount", "back", "bill", "bottom", "cry", "detail", "empty", "fill", "fire", "front",
    "full", "interest", "mill", "mine", "move", "side", "system", "thick", "thin", "top"})
TU_DUNG_ANH = frozenset(ENGLISH_STOP_WORDS) - GIU_LAI   # đúng như mã thăm dò có giữ 20 từ


def doc_stop_word_duc(duong_dan: str | None = None) -> frozenset[str]:
    """Đọc danh sách stop word tiếng Đức của NLTK đã chép vào repo (bỏ dòng ``#`` và dòng trống)."""
    duong_dan = duong_dan or os.path.join(os.path.dirname(os.path.abspath(__file__)), "stop_word_duc.txt")
    with open(duong_dan, encoding="utf8") as g:
        return frozenset(x.strip().lower() for x in g if x.strip() and not x.startswith("#"))


# Stop word tiếng Đức (chốt 17/12/2026): khoảng 2% bài trong tập mở rộng viết bằng tiếng Đức (Angewandte
# Chemie, DMW, RöFo, Chemische Berichte...), nên "und", "mit", "für" thành từ chỉ có ở vài tạp chí. Các từ
# dưới đây vừa là stop word tiếng Đức vừa là từ (hoặc viết tắt) tiếng Anh có nghĩa và gặp ở bài tiếng Anh
# nhiều hơn hoặc bằng ở bài tiếng Đức (đếm trên tập mở rộng): KHÔNG bỏ.
#   man ("in man", Isle of Man), war (lịch sử), bis (tiền tố hoá học bis-), bin (energy bin),
#   mir (miR, microRNA), ins (gen INS), dir, mich, mein, allen (tên riêng Allen).
# "der", "den", "des", "von", "oder" vẫn bị bỏ: ở bài tiếng Anh chúng chủ yếu là một phần tên riêng
# ("van der Waals", "von Willebrand"). "die" cũng bị bỏ, dù ở bài tiếng Anh nó là động từ "chết": có ở 13
# bài không phải tiếng Đức trong kho tập chính và 30 bài ở tập mở rộng (so với 206 bài tiếng Đức); dạng
# "died", "dying" không bị bỏ vì bước 4 so sánh nguyên dạng trước khi stemming. Hệ quả đã biết: truy vấn
# "To die or not to die" thành rỗng. Số đếm: results/tien_xu_ly/tien_xu_ly.json.
KHONG_BO_DUC = frozenset({"man", "war", "bis", "bin", "mir", "ins", "dir", "mich", "mein", "allen"})
TU_DUNG_DUC = doc_stop_word_duc() - KHONG_BO_DUC - GIU_LAI
TU_DUNG = TU_DUNG_ANH | TU_DUNG_DUC

# ---------------------------------------------------------------------------
# Bước 1: làm sạch
# ---------------------------------------------------------------------------

# Trong tiêu đề của GIANT, dấu ">" của thẻ bị ghi thành "&rt;" (không phải thực thể HTML hợp lệ,
# nên html.unescape bỏ qua): "<italic&rt;...</italic&rt;", "TiO<sub&rt;2</sub&rt;". Nếu không
# sửa, tên thẻ "italic", "sub", "sup" thành từ; "italic" gần như chỉ gặp ở một tạp chí (lộ nhãn).
RE_RT = re.compile(r"&rt;")
# Thẻ: "<" hoặc "</" rồi một chữ cái. "p < 0.05" và "x<2" không bị coi là thẻ.
RE_THE = re.compile(r"</?[A-Za-z][^<>]*>")

# Chuỗi định danh có từ 2 dấu "_" trở lên (mã phân loại của nhà xuất bản, ví dụ mã dạng
# "Journal_CODE_Xyz_1AB" ở cuối tóm tắt của một tạp chí, chứa tên tạp chí). Chốt 17/12/2026.
# Chỉ khớp khi hai bên mỗi "_" là chữ/số liền nhau, nên chỉ số dưới LaTeX như "\mathrm{YBa}_{2}"
# (có ngoặc) hay "x_1" (một dấu "_") không bị đụng. Chạy trước bước LaTeX, vì bước LaTeX bỏ "_".
RE_MA_GACH_DUOI = re.compile(r"(?<![\w\\])[^\W_]+(?:_[^\W_]+){2,}\b")
# Tiền tố cố định ở đầu văn bản (đầu tiêu đề) chỉ một vài tạp chí dùng, chốt 17/12/2026: mục tóm tắt của
# ChemInform, các trang bìa và trang mở đầu của nhà xuất bản Wiley (Angewandte, Chemistry – A European Journal,
# Eur. J. Org. Chem.), mục "Cutting Edge" của J. Immunology, "Note:"/"Research Note:". Chỉ bỏ tiền tố, giữ phần sau.
TIEN_TO = ["ChemInform Abstract", "Cover Picture", "Inside Cover", "Back Cover", "Frontispiz", "Frontispiece",
           "Titelbild", "Innentitelbild", "Rücktitelbild", "Cutting Edge", "Research Note", "Note"]
# "Abstract 3068:", "Abstract LB-111:", "Abstract P1-17-02:": mã tóm tắt hội nghị ở đầu tiêu đề (Cancer
# Research, Stroke, AAPG Bulletin...). Tìm thấy khi rà từ tập trung ở một tạp chí; cùng loại tiền tố cố định.
RE_TIEN_TO = re.compile(r"^\s*(?:(?:" + "|".join(re.escape(x) for x in TIEN_TO) + r")\s*:"
                        r"|Abstract\b[^:\n]{0,15}:)\s*", re.IGNORECASE)
# Trích dẫn tạp chí kèm số/năm trong tiêu đề trang bìa: "(Angew. Chem. Int. Ed. 18/2010)", "Eur. J. Org. Chem. 15/2002".
RE_TRICH_BIA = re.compile(r"\(?\s*(?:Angew\.\s*Chem\.(?:\s*Int\.\s*Ed\.)?|Eur\.\s*J\.\s*(?:In)?[Oo]rg\.\s*Chem\."
                          r"|Chem\.\s*Eur\.\s*J\.)\s*\d+\s*/\s*\d{4}\s*\)?")
# Dấu in nghiêng kiểu "[ITAL]...[/ITAL]" (The Astronomical Journal): bỏ dấu, giữ nội dung.
RE_ITAL = re.compile(r"\[/?ITAL\]", re.IGNORECASE)
# "1. MITT." (Mitteilung, phần thứ N của một loạt bài) trong tiêu đề tiếng Đức của ChemInform.
# "Mitteilung" viết đủ (Helvetica Chimica Acta, "118. Mitteilung") là cùng khuôn mẫu.
RE_MITT = re.compile(r"\b(?:\d+|[IVX]+)\s*\.\s*Mitt(?:\.|eilung\b)", re.IGNORECASE)
# Câu khuôn mẫu của Angewandte Chemie (bản tiếng Đức): "(siehe Schema)", "(siehe Bild)",
# "in ihrer Zuschrift auf S. 16062 ff.".
RE_ANGEWANDTE = re.compile(r"\(?\s*\bsiehe\s+(?:Bild|Schema|Abbildung|Tabelle)\s*\)?"
                           r"|\bin\s+(?:ihrer|seiner)\s+Zuschrift\s+auf\s+S\.\s*\d+\s*(?:ff?\.)?", re.IGNORECASE)
RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
RE_URL = re.compile(r"(?:\b(?:https?|ftp)://|\bwww\.|\b(?:dx\.)?doi\.org/)\S*", re.IGNORECASE)

# Lệnh LaTeX có đối số là tham số định dạng (tên môi trường, lớp tài liệu, kích thước, nhãn),
# không phải nội dung: bỏ cả lệnh lẫn đối số. Giá trị: số đối số {...} tối đa.
LENH_BO_CA_DOI_SO = {"begin": 1, "end": 1, "documentclass": 1, "usepackage": 1, "pagestyle": 1,
                     "label": 1, "ref": 1, "eqref": 1, "cite": 1, "rule": 2, "hspace": 1, "vspace": 1,
                     "setlength": 2}
_BO_CA = "|".join(
    rf"{ten}(?![A-Za-z])\*?\s*(?:\[[^\[\]]*\]\s*)?(?:\{{[^{{}}]*\}}\s*){{0,{n}}}"
    for ten, n in sorted(LENH_BO_CA_DOI_SO.items()))
# Một lượt quét từ trái sang phải; mỗi dấu "\" mở đầu đúng một trong các nhóm:
#   bo_ca   lệnh trong LENH_BO_CA_DOI_SO cùng đối số               -> " "
#   boc     lệnh chữ ngay trước "{" (\mathrm{Cu}, \text{...})      -> ""  (nội dung giữ, dính như khi in)
#   lenh    lệnh chữ không có đối số (\times, \alpha, \ifmmode)    -> " " (khi in là một ký hiệu riêng)
#   dau     dấu thanh, gạch nối mềm (\"o, \'e, \-, \/)             -> ""  (nằm giữa một từ)
#   ky_hieu ký hiệu điều khiển khác (\, \; \\ \% \{ \( ...)        -> " "
RE_LATEX = re.compile(
    rf"\\(?:(?P<bo_ca>{_BO_CA})|(?P<boc>[A-Za-z]+)(?=\s*\{{)|(?P<lenh>[A-Za-z]+)"
    r"|(?P<dau>[\"'`^~=.\-/])|(?P<ky_hieu>[^A-Za-z]|$))")
RE_KY_TU_LATEX = re.compile(r"[${}^_]")


def _thay_latex(m: re.Match) -> str:
    return "" if (m.group("boc") is not None or m.group("dau") is not None) else " "


def bo_the_html(s: str) -> str:
    """Bỏ thẻ HTML/XML và giải mã ký tự HTML (bước 1, phần thẻ).

    Sửa ``&rt;`` thành ``>`` (lỗi của GIANT), giải mã thực thể (``&amp;`` → ``&``), rồi thay mỗi thẻ
    bằng một dấu cách để hai từ hai bên thẻ không dính nhau (``word<br>next``).
    """
    # "&dquo;" (dấu ngoặc kép của SAGE) cũng không phải thực thể chuẩn.
    s = html.unescape(RE_RT.sub(">", s).replace("&dquo;", '"'))
    return RE_THE.sub(" ", s)


def bo_khuon_mau(s: str) -> str:
    """Bỏ tiền tố cố định đầu văn bản, dấu ``[ITAL]``, ``N. MITT.`` và câu khuôn mẫu Angewandte.

    Các chuỗi này chỉ gặp ở một vài tạp chí, nên nếu để lại sẽ thành từ làm lộ nhãn ("cheminform" có
    df 31 trong kho tập mở rộng, gần như chỉ ở một tạp chí). Tiền tố chỉ bị bỏ khi đứng đầu văn bản.
    """
    s = RE_TIEN_TO.sub("", s)
    s = RE_TRICH_BIA.sub(" ", s)
    s = RE_ITAL.sub(" ", s)
    s = RE_MITT.sub(" ", s)
    return RE_ANGEWANDTE.sub(" ", s)


def bo_email_url(s: str) -> str:
    """Bỏ địa chỉ email và URL (``http(s)://``, ``ftp://``, ``www.``, ``doi.org/``), thay bằng dấu cách.

    Email và URL chứa tên miền của nhà xuất bản hoặc cơ quan ("com", "org", "elsevier"), làm lộ
    nguồn của bài mà không mang nội dung khoa học.
    """
    return RE_URL.sub(" ", RE_EMAIL.sub(" ", s))


def bo_ma_gach_duoi(s: str) -> str:
    """Bỏ chuỗi định danh có từ 2 dấu ``_`` trở lên (``A_B_C``), thay bằng dấu cách.

    Đây là mã kỹ thuật của nhà xuất bản, không phải văn bản; nếu để bước LaTeX bỏ ``_`` thì các phần
    ghép thành một "từ" chỉ có ở một tạp chí (lộ nhãn). Không đụng chỉ số dưới LaTeX (``x_{2}``, ``x_1``).
    """
    return RE_MA_GACH_DUOI.sub(" ", s)


def bo_latex(s: str) -> str:
    """Bỏ lệnh LaTeX nhưng giữ nội dung; bỏ ``$ { } ^ _``.

    - ``\\mathrm{Cu}`` → ``Cu``; ``\\mathrm{YBa}_{2}\\mathrm{Cu}_{3}`` → ``YBa2Cu3``, giống công thức
      viết bằng chữ thường (``YBa2Cu3O7``), nên hai cách viết cho cùng từ.
    - Lệnh ký hiệu không đối số (``\\times``, ``\\alpha``, ``\\ifmmode``, ``\\else``, ``\\fi``) được
      thay bằng dấu cách: ``3\\ifmmode\\times\\else\\texttimes\\fi{}3`` → ``3 ... 3``, không còn chữ
      "ifmmode", "texttimes". Chữ cái Hy Lạp viết bằng lệnh (``\\alpha``) bị bỏ, cũng như chữ
      ``α`` Unicode bị bỏ ở bước 3 vì ngắn hơn 3 ký tự.
    - ``\\begin{equation}``, ``\\rule{0.2em}{0ex}``... bỏ cả đối số (``LENH_BO_CA_DOI_SO``).
    - Dấu thanh ``Schr\\"{o}dinger`` → ``Schrodinger``.

    Lý do: lệnh LaTeX gần như chỉ có trong tóm tắt của các tạp chí APS (Physical Review), nên tên
    lệnh ("mathrm", "ensuremath") là dấu hiệu nhận ra nhà xuất bản, không phải nội dung.
    """
    return RE_KY_TU_LATEX.sub("", RE_LATEX.sub(_thay_latex, s))


def lam_sach(s: str | None, latex_email_url: bool = True) -> str:
    """Bước 1. Thứ tự: thẻ và ký tự HTML → khuôn mẫu, tiền tố → email, URL → mã "A_B_C" → LaTeX.

    URL và mã "A_B_C" được bỏ trước LaTeX vì bước LaTeX xoá dấu ``_``, làm vỡ mẫu nhận diện.
    ``latex_email_url=False`` chỉ dùng để đối chiếu với cách làm trước ngày 17/12/2026
    (chỉ bỏ thẻ và giải mã HTML); ``True`` bật mọi quy tắc chốt ngày 17/12/2026 (khuôn mẫu, email, URL,
    mã có dấu "_", LaTeX). Quy trình chính thức luôn để ``True``.
    """
    if not s:
        return ""
    s = bo_the_html(s)
    if latex_email_url:
        s = bo_latex(bo_ma_gach_duoi(bo_email_url(bo_khuon_mau(s))))
    return s


# ---------------------------------------------------------------------------
# Bước 2–5
# ---------------------------------------------------------------------------

RE_TU = re.compile(r"[^\W\d_]{3,}")   # chuỗi chữ cái Unicode (không số, không "_") dài từ 3
_STEMMER = SnowballStemmer("english")


def tach_tu(s: str) -> list[str]:
    """Bước 2–3: chữ thường, lấy các chuỗi chữ cái dài từ 3 ký tự (số, từ ngắn, dấu câu bị bỏ)."""
    return RE_TU.findall(s.lower())


@lru_cache(maxsize=None)
def goc_tu(tu: str) -> str:
    """Bước 5: gốc từ Snowball tiếng Anh. Nhớ đệm vì mỗi từ lặp lại rất nhiều lần trong kho."""
    return _STEMMER.stem(tu)


def tien_xu_ly(s: str | None, tu_dung: frozenset[str] | set[str] = TU_DUNG, stem: bool = True,
               latex_email_url: bool = True) -> list[str]:
    """Bước 1–5 cho một văn bản; trả về danh sách từ (giữ thứ tự và số lần lặp, để đếm tf).

    ``stem=False`` là đối chứng không stemming (mục 3.4, bước 5). ``tu_dung`` chỉ đổi khi đối chiếu
    với mã thăm dò (ví dụ dùng nguyên danh sách scikit-learn, không giữ lại 20 từ).
    """
    tu = [w for w in tach_tu(lam_sach(s, latex_email_url)) if w not in tu_dung]
    return [goc_tu(w) for w in tu] if stem else tu


def van_ban_tai_lieu(tieu_de: str | None, tom_tat: str | None, che_do: str) -> list[str]:
    """Danh sách văn bản của một tài liệu theo chế độ: ``[tiêu đề]`` hoặc ``[tiêu đề, tóm tắt]``.

    Trả về danh sách để bước 1 chạy riêng trên từng phần: một thẻ hay URL bị cắt dở ở cuối tiêu
    đề không được "nuốt" phần đầu của tóm tắt.
    """
    if che_do not in CHE_DO:
        raise ValueError(f"chế độ không hợp lệ: {che_do!r}; chỉ có {CHE_DO}")
    return [tieu_de or ""] if che_do == "tieu_de" else [tieu_de or "", tom_tat or ""]


def tien_xu_ly_tai_lieu(tieu_de: str | None, tom_tat: str | None, che_do: str, **kw) -> list[str]:
    """Bước 1–5 cho một tài liệu: nối danh sách từ của tiêu đề và (nếu có) tóm tắt."""
    ra = []
    for phan in van_ban_tai_lieu(tieu_de, tom_tat, che_do):
        ra.extend(tien_xu_ly(phan, **kw))
    return ra


# ---------------------------------------------------------------------------
# Bước 6–7
# ---------------------------------------------------------------------------


def dem_df(tai_lieu: Iterable[Sequence[str]]) -> Counter:
    """df(t) = số tài liệu chứa từ t (mỗi tài liệu đếm một lần dù từ lặp lại)."""
    df = Counter()
    for tu in tai_lieu:
        df.update(set(tu))
    return df


def chon_tu_vung(df: Counter, so_tai_lieu: int, df_toi_thieu: int = DF_TOI_THIEU,
                 ti_le_df_toi_da: float = TI_LE_DF_TOI_DA) -> list[str]:
    """Bước 6: giữ từ có ``df_toi_thieu <= df <= ti_le_df_toi_da * so_tai_lieu``; sắp theo chữ cái.

    Giống ``CountVectorizer(min_df=2, max_df=0.1)`` của scikit-learn (biên 10% được giữ lại).
    Sắp xếp để chỉ số cột của ma trận không phụ thuộc thứ tự đọc dữ liệu.
    """
    tran = ti_le_df_toi_da * so_tai_lieu
    return sorted(w for w, c in df.items() if df_toi_thieu <= c <= tran)


def so_tu_trong_tu_vung(tu: Sequence[str], tu_vung: set[str] | dict) -> int:
    """Số từ **khác nhau** của văn bản có trong từ vựng (số phần tử khác 0 của hàng ma trận)."""
    return len({w for w in tu if w in tu_vung})


class TienXuLy:
    """Quy trình 7 bước. ``hoc`` trên kho (tính df, từ vựng, bỏ tài liệu), rồi ``bien_doi_truy_van``.

    Thuộc tính sau ``hoc``:

    - ``tu_vung``: danh sách từ đã sắp xếp; ``chi_so``: ``{từ: cột}``.
    - ``df``: ``Counter`` df trên **mọi** tài liệu của kho (trước bước 7); ``so_tai_lieu_kho``.
    - ``giu``: mảng bool, tài liệu nào của kho còn sau bước 7.
    - ``tu_kho``: danh sách từ (đã lọc theo từ vựng) của các tài liệu được giữ.
    - ``so_tu_truoc_buoc_6``: số từ khác nhau trong kho sau bước 5.

    df và từ vựng không đổi sau bước 7 (như mã thăm dò: ma trận ``n × |từ vựng|`` với ``n`` là số
    tài liệu còn lại). Trọng số tf×idf, BM25 do ``src/weighting.py`` tính lại trên kho đã lọc.
    """

    def __init__(self, che_do: str = "tieu_de_tom_tat", tu_dung=TU_DUNG, stem: bool = True,
                 latex_email_url: bool = True, df_toi_thieu: int = DF_TOI_THIEU,
                 ti_le_df_toi_da: float = TI_LE_DF_TOI_DA, so_tu_toi_thieu: int = SO_TU_TOI_THIEU):
        if che_do not in CHE_DO:
            raise ValueError(f"chế độ không hợp lệ: {che_do!r}; chỉ có {CHE_DO}")
        self.che_do = che_do
        self.tham_so = dict(tu_dung=tu_dung, stem=stem, latex_email_url=latex_email_url)
        self.df_toi_thieu, self.ti_le_df_toi_da = df_toi_thieu, ti_le_df_toi_da
        self.so_tu_toi_thieu = so_tu_toi_thieu
        self.tu_vung: list[str] | None = None

    def hoc(self, tieu_de: Sequence[str], tom_tat: Sequence[str] | None = None) -> "TienXuLy":
        """Bước 1–7 trên **kho tài liệu**. Không bao giờ truyền truy vấn vào đây.

        ``tom_tat`` bắt buộc ở chế độ ``tieu_de_tom_tat`` và bị bỏ qua ở chế độ ``tieu_de``.
        """
        if self.che_do == "tieu_de_tom_tat":
            if tom_tat is None or len(tom_tat) != len(tieu_de):
                raise ValueError("chế độ tieu_de_tom_tat cần một tóm tắt cho mỗi tiêu đề")
        else:
            tom_tat = [None] * len(tieu_de)
        tu = [tien_xu_ly_tai_lieu(a, b, self.che_do, **self.tham_so) for a, b in zip(tieu_de, tom_tat)]
        self.so_tai_lieu_kho = len(tu)
        self.df = dem_df(tu)
        self.so_tu_truoc_buoc_6 = len(self.df)
        self.tu_vung = chon_tu_vung(self.df, len(tu), self.df_toi_thieu, self.ti_le_df_toi_da)
        self.chi_so = {w: i for i, w in enumerate(self.tu_vung)}
        loc = [[w for w in x if w in self.chi_so] for x in tu]
        self.giu = np.array([len(set(x)) >= self.so_tu_toi_thieu for x in loc], dtype=bool)
        self.tu_kho = [x for x, g in zip(loc, self.giu) if g]
        return self

    def bien_doi_truy_van(self, tieu_de: Iterable[str]) -> list[list[str]]:
        """Bước 1–5 rồi giữ từ thuộc từ vựng của kho. Truy vấn luôn chỉ là tiêu đề.

        Không tính lại df, không bỏ truy vấn nào: truy vấn không còn từ nào cho danh sách rỗng
        (vector 0, cosine 0, nDCG@10 = R@100 = 0 theo quy tắc ở đề cương mục 3.6).
        """
        if self.tu_vung is None:
            raise RuntimeError("phải gọi hoc() trên kho trước")
        return [[w for w in tien_xu_ly(t, **self.tham_so) if w in self.chi_so] for t in tieu_de]


def main(argv=None) -> int:
    """In từng bước tiền xử lý của các văn bản đưa vào dòng lệnh (để minh hoạ, không đọc dữ liệu)."""
    for s in (argv if argv is not None else sys.argv[1:]):
        print("gốc     :", s)
        print("bước 1  :", lam_sach(s))
        print("bước 2-3:", tach_tu(lam_sach(s)))
        print("bước 4-5:", tien_xu_ly(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
