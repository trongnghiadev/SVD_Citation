"""Kiểm tra src/preprocess.py (đề cương mục 3.4). Mọi câu ví dụ đều tự viết, không lấy từ tóm tắt thật."""
import numpy as np
import pytest
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

import src.preprocess as pp
from src.preprocess import (GIU_LAI, TU_DUNG, TienXuLy, bo_email_url, bo_latex, bo_the_html, chon_tu_vung, dem_df,
                            goc_tu, lam_sach, tach_tu, tien_xu_ly, tien_xu_ly_tai_lieu, van_ban_tai_lieu)

VI_DU = "Scaling of the insulator-to-superconductor transition in ultrathin amorphous Bi films"


# ---------------------------------------------------------------------------
# Ví dụ xuyên suốt và bước 2–5
# ---------------------------------------------------------------------------


def test_vi_du_xuyen_suot_dung_7_tu():
    assert tien_xu_ly(VI_DU) == ["scale", "insul", "superconductor", "transit", "ultrathin", "amorph", "film"]


def test_tach_tu_chu_thuong_va_tu_3_ky_tu():
    # "Bi", "of", "in" ngắn hơn 3 ký tự; số và dấu câu bị bỏ; chữ có dấu Unicode được giữ.
    assert tach_tu("Bi-2212 of Ni3Al in Γ-phase: Café 42") == ["phase", "café"]


def test_chuoi_rong_va_chuoi_so_khong_loi():
    for s in ("", None, "   ", "123 456", "3.14 2,718 -1e9", "$$ {} ^_ \\"):
        assert tien_xu_ly(s) == []
    assert tien_xu_ly_tai_lieu(None, None, "tieu_de_tom_tat") == []


def test_giu_lai_dung_20_tu_trong_danh_sach_scikit_learn():
    assert len(GIU_LAI) == 20
    assert GIU_LAI <= ENGLISH_STOP_WORDS
    # Mã thăm dò ghi thêm "computer", nhưng từ này không có trong danh sách của scikit-learn.
    assert "computer" not in ENGLISH_STOP_WORDS
    assert pp.TU_DUNG_ANH == ENGLISH_STOP_WORDS - GIU_LAI and len(pp.TU_DUNG_ANH) == len(ENGLISH_STOP_WORDS) - 20
    assert GIU_LAI.isdisjoint(TU_DUNG)


@pytest.mark.parametrize("tu", sorted(GIU_LAI))
def test_tu_giu_lai_khong_bi_xoa(tu):
    assert tien_xu_ly(f"the {tu} and", stem=False) == [tu]
    assert tien_xu_ly(f"the {tu} and") == [goc_tu(tu)]
    # Dùng nguyên danh sách scikit-learn thì từ đó bị xoá (đúng như mã thăm dò).
    assert tien_xu_ly(f"the {tu} and", tu_dung=ENGLISH_STOP_WORDS) == []


def test_truy_van_thin_films_giu_thin():
    assert tien_xu_ly("Superconductivity in thin films") == ["superconduct", "thin", "film"]


def test_stop_word_thong_thuong_van_bi_bo():
    assert tien_xu_ly("the and of with between however") == []


def test_stemming_co_nho_dem():
    goc_tu.cache_clear()
    assert goc_tu("transitions") == "transit"
    assert goc_tu("transitions") == "transit"
    info = goc_tu.cache_info()
    assert info.hits >= 1 and info.misses == 1


def test_khong_stemming():
    assert tien_xu_ly(VI_DU, stem=False)[:2] == ["scaling", "insulator"]


# ---------------------------------------------------------------------------
# Bước 1: thẻ HTML, LaTeX, email, URL
# ---------------------------------------------------------------------------


def test_bo_the_va_giai_ma_html():
    assert bo_the_html("CO<sub>2</sub> &amp; <i>E. coli</i>").split() == ["CO", "2", "&", "E.", "coli"]
    # "&rt;" thay cho ">" trong tiêu đề GIANT: tên thẻ không được thành từ.
    assert tien_xu_ly("<italic&rt;Studies of TiO<sub&rt;2</sub&rt; layers</italic&rt;") == ["studi", "tio", "layer"]
    # Dấu "<" không mở thẻ thì giữ nguyên.
    assert bo_the_html("p < 0.05 and x<2") == "p < 0.05 and x<2"
    # Thẻ thay bằng dấu cách: hai từ hai bên thẻ không dính nhau.
    assert tach_tu(bo_the_html("first<br>second")) == ["first", "second"]


def test_latex_mathrm_giu_noi_dung():
    assert bo_latex(r"\mathrm{Cu}") == "Cu"
    assert bo_latex(r"\mathrm {Mod}(S)") == " Mod(S)"
    assert bo_latex(r"$\mathrm{YBa}_{2}\mathrm{Cu}_{3}\mathrm{O}_{7}$") == "YBa2Cu3O7"


def test_latex_ensuremath_va_ifmmode_khong_de_lai_ten_lenh():
    s = r"Layers of $\ensuremath{\mathrm{Fe}}$ grown on a 4\ifmmode\times\else\texttimes\fi{}4 grid at 30\textdegree{}C"
    sach = lam_sach(s)
    for ten in ("ensuremath", "mathrm", "ifmmode", "times", "else", "texttimes", "fi{", "textdegree", "\\", "$"):
        assert ten not in sach
    tu = tien_xu_ly(s)
    assert tu == ["layer", "grown", "grid"]
    for ten in ("ensuremath", "mathrm", "ifmmod", "texttim", "textdegre", "els"):
        assert ten not in tu
    # Có dấu cách quanh lệnh thì kết quả như nhau.
    assert tien_xu_ly(r"a 2 \ifmmode \times \else \texttimes \fi 2 grid") == ["grid"]


def test_latex_cac_dang_khac():
    assert tien_xu_ly(r"\textit{in situ} growth") == ["situ", "growth"]
    assert tien_xu_ly(r"the Schr\"{o}dinger equation") == ["schroding", "equat"]
    assert tien_xu_ly(r"\begin{equation} E = mc^2 \end{equation} energy") == ["energi"]
    assert tien_xu_ly(r"spacing\phantom{\rule{0.2em}{0ex}}width") == ["space", "width"]
    assert tien_xu_ly(r"$\alpha$ and $\beta$ decay") == ["decay"]
    assert tien_xu_ly(r"line\\break and 5\,K") == ["line", "break"]
    # Mọi dấu "\" đều được xử lý, kể cả ở cuối chuỗi.
    assert "\\" not in bo_latex("trailing \\")


def test_bo_ky_tu_latex():
    assert bo_latex("a$b{c}d^e_f") == "abcdef"


def test_bo_email_url():
    s = ("Write to jane.doe@example.org or visit https://www.example.com/a_b, http://lab.example.net/x, "
         "www.sample.edu and doi.org/10.1000/xyz123 for data")
    sach = bo_email_url(s)
    for ten in ("@", "http", "www", "example", "doi.org", "jane"):
        assert ten not in sach
    assert tien_xu_ly(s) == ["write", "visit", "data"]
    # Không có email, URL thì văn bản giữ nguyên.
    assert bo_email_url("plain text 3.5 nm") == "plain text 3.5 nm"


def test_bo_ma_co_tu_2_dau_gach_duoi():
    s = "Stent removal was easier in this cohort. Journal_CODE_Abc_1XY_2ZZ"
    assert pp.bo_ma_gach_duoi(s).split() == ["Stent", "removal", "was", "easier", "in", "this", "cohort."]
    assert tien_xu_ly(s) == ["stent", "remov", "easier", "cohort"]
    # Không có từ nào ghép từ các phần của mã.
    assert not any("journal" in w or "code" in w for w in tien_xu_ly(s))
    # Chỉ số dưới LaTeX và một dấu "_" không bị đụng.
    assert bo_latex(pp.bo_ma_gach_duoi(r"$\mathrm{YBa}_{2}\mathrm{Cu}_{3}\mathrm{O}_{7}$")) == "YBa2Cu3O7"
    assert tien_xu_ly(r"$T_{c}$ of $\mathrm{Nb}_{3}\mathrm{Sn}_{x}$ wires") == ["snx", "wire"]
    assert pp.bo_ma_gach_duoi("x_1 and snake_case") == "x_1 and snake_case"
    assert pp.bo_ma_gach_duoi(r"\alpha_a_b") == r"\alpha_a_b"


def test_bo_tien_to_dau_van_ban():
    assert tien_xu_ly("ChemInform Abstract: Synthesis of Pyridines") == ["synthesi", "pyridin"]
    for tt in ("Cover Picture", "Inside Cover", "Frontispiz", "Frontispiece", "Titelbild", "Cutting Edge",
               "Note", "Research Note", "cover picture"):
        assert tien_xu_ly(f"{tt}: Crystal Growth") == ["crystal", "growth"], tt
    for tt in ("Abstract 3068", "Abstract LB-111", "Abstract P1-17-02", "Abstract"):
        assert tien_xu_ly(f"{tt}: Tumor Growth") == ["tumor", "growth"], tt
    assert tien_xu_ly("Cover Picture: Helical Polymers (Angew. Chem. Int. Ed. 18/2010)") == ["helic", "polym"]
    assert tien_xu_ly("Cover Picture: Eur. J. Org. Chem. 15/2002") == []
    assert tien_xu_ly('He said &dquo;quiet&dquo; twice') == ["said", "quiet", "twice"]
    # Chỉ bỏ khi đứng đầu văn bản.
    assert tien_xu_ly("Crystal growth note: cutting edge") == ["crystal", "growth", "note", "cut", "edg"]
    assert tien_xu_ly("Crystal growth. Cover picture: a lattice") == ["crystal", "growth", "cover", "pictur", "lattic"]


def test_bo_ital_mitt_va_khuon_mau_angewandte():
    assert tien_xu_ly("Radio Maps of [ITAL]Nearby[/ITAL] Galaxies") == ["radio", "map", "nearbi", "galaxi"]
    assert tien_xu_ly("CHEMIE DER PYRIDINE 3. MITT. SYNTHESE") == ["chemi", "pyridin", "synthes"]
    assert tien_xu_ly("Studien der Azulene. 118. Mitteilung. Synthese") == ["studien", "azulen", "synthes"]
    s = ("Ein neuer Katalysator wurde entwickelt (siehe Schema). Wie A. Autor et al. in ihrer Zuschrift auf "
         "S. 1234 ff. zeigen, gelingt die Reaktion (siehe Bild).")
    tu = tien_xu_ly(s)
    assert not any(w in tu for w in ("sieh", "schema", "bild", "zuschrift", "ihrer"))
    assert "katalys" in tu and "reaktion" in tu


def test_stop_word_duc():
    assert pp.TU_DUNG_DUC <= pp.TU_DUNG and pp.TU_DUNG_ANH <= pp.TU_DUNG
    assert len(pp.doc_stop_word_duc()) == 232
    tu = tien_xu_ly("Synthese und Struktur von Komplexen mit Liganden für die Katalyse")
    assert tu == ["synthes", "struktur", "komplexen", "liganden", "katalys"]
    # Từ trùng tiếng Anh có nghĩa không bị bỏ.
    for w in ("man", "war", "bis", "mir"):
        assert w in tien_xu_ly(f"{w} effect", stem=False)
    # "died", "dying" (động từ tiếng Anh) vẫn còn; chỉ dạng nguyên "die" bị bỏ.
    assert tien_xu_ly("cells died and dying cells") == ["cell", "die", "die", "cell"]
    # Hệ quả đã ghi nhận: "die" dạng nguyên bị bỏ (chỉ stop word tiếng Anh thì còn).
    assert tien_xu_ly("To die or not to die") == []
    assert tien_xu_ly("To die or not to die", tu_dung=pp.TU_DUNG_ANH) == ["die", "die"]
    # Ví dụ xuyên suốt không đổi.
    assert tien_xu_ly(VI_DU) == ["scale", "insul", "superconductor", "transit", "ultrathin", "amorph", "film"]


def test_tat_buoc_moi_de_doi_chieu():
    s = r"$\mathrm{Cu}$ layers http://www.example.com"
    assert tien_xu_ly(s, latex_email_url=False) == ["mathrm", "layer", "http", "www", "exampl", "com"]
    assert tien_xu_ly(s) == ["layer"]


# ---------------------------------------------------------------------------
# Hai chế độ và bước 6–7
# ---------------------------------------------------------------------------


def test_hai_che_do():
    assert van_ban_tai_lieu("T", "A", "tieu_de") == ["T"]
    assert van_ban_tai_lieu("T", "A", "tieu_de_tom_tat") == ["T", "A"]
    with pytest.raises(ValueError):
        van_ban_tai_lieu("T", "A", "tom_tat")
    assert tien_xu_ly_tai_lieu("Thin films", "Crystal growth", "tieu_de") == ["thin", "film"]
    assert tien_xu_ly_tai_lieu("Thin films", "Crystal growth", "tieu_de_tom_tat") == ["thin", "film", "crystal", "growth"]


def test_buoc_1_chay_rieng_tieu_de_va_tom_tat():
    # Thẻ mở dở ở cuối tiêu đề không được nuốt phần đầu tóm tắt.
    assert tien_xu_ly_tai_lieu("Thin films <i", "Crystal> growth", "tieu_de_tom_tat") == ["thin", "film", "crystal",
                                                                                          "growth"]


def _kho(n_moi=10):
    """Kho giả: ``alpha`` có ở mọi tài liệu; ``beta`` ở 1 tài liệu; ``gamma``... ở đúng 2 tài liệu."""
    tieu_de = [f"alpha word{chr(97 + i)}{chr(97 + i)}{chr(97 + i)} gamma" if i < 2 else
               f"alpha word{chr(97 + i)}{chr(97 + i)}{chr(97 + i)} delta delta" for i in range(n_moi)]
    tieu_de[0] += " beta"
    return tieu_de


def test_buoc_6_df_tren_kho():
    m = TienXuLy("tieu_de", stem=False).hoc(_kho())
    assert m.df["alpha"] == 10 and m.df["beta"] == 1 and m.df["gamma"] == 2 and m.df["delta"] == 8
    # alpha: 100% > 10% -> bỏ; beta: df 1 -> bỏ; gamma: df 2 = 20% > 10% -> bỏ (n = 10).
    assert m.tu_vung == []
    m = TienXuLy("tieu_de", stem=False).hoc(_kho() + [f"filler{chr(97 + i)}xx" for i in range(10)])
    # n = 20: gamma có df 2 = 10% đúng biên -> giữ; delta 8 > 2 -> bỏ.
    assert m.tu_vung == ["gamma"]


def test_chon_tu_vung_trung_countvectorizer():
    van_ban = ["red apple pie", "green apple tart", "red wine", "blue sky", "red sky", "green tea", "apple tea",
               "black tea", "red tea", "pie chart", "tart cherry", "cherry wine", "wine list", "sky blue"]
    tu = [tien_xu_ly(s, stem=False) for s in van_ban]
    for ti_le in (0.2, 0.3, 0.5):
        cv = CountVectorizer(tokenizer=lambda s: tien_xu_ly(s, stem=False), token_pattern=None, lowercase=False,
                             min_df=2, max_df=ti_le).fit(van_ban)
        assert chon_tu_vung(dem_df(tu), len(tu), 2, ti_le) == sorted(cv.vocabulary_)


def test_buoc_7_bo_tai_lieu_duoi_2_tu_khac_nhau():
    kho = ["apple pie", "apple tart", "pie tart", "apple apple", "cherry", "plum plum plum"] + \
          [f"filler{c}{c}{c}" for c in "abcdefghijklmnopqrstu"]
    m = TienXuLy("tieu_de", stem=False, ti_le_df_toi_da=0.5).hoc(kho)
    assert m.tu_vung == ["apple", "pie", "tart"]   # cherry, plum: df 1
    # "apple apple": một từ khác nhau -> bỏ; "cherry", "plum plum plum": 0 từ trong từ vựng -> bỏ.
    assert m.giu[:6].tolist() == [True, True, True, False, False, False]
    assert len(m.tu_kho) == int(m.giu.sum()) == 3
    # Từ vựng và df không tính lại sau bước 7.
    assert m.df["apple"] == 3


def test_truy_van_khong_doi_df_va_khong_bi_bo():
    kho = _kho() + [f"filler{chr(97 + i)}xx" for i in range(10)]
    m = TienXuLy("tieu_de", stem=False).hoc(kho)
    df_truoc, tv_truoc = dict(m.df), list(m.tu_vung)
    q = m.bien_doi_truy_van(["gamma gamma newword", "nothing known here", "", "gamma"])
    assert q == [["gamma", "gamma"], [], [], ["gamma"]]   # đủ 4 truy vấn, kể cả truy vấn rỗng
    assert dict(m.df) == df_truoc and m.tu_vung == tv_truoc
    assert "newword" not in m.df


def test_che_do_tieu_de_tom_tat_can_tom_tat():
    with pytest.raises(ValueError):
        TienXuLy("tieu_de_tom_tat").hoc(["a b c"])
    with pytest.raises(ValueError):
        TienXuLy("ca_hai")
    with pytest.raises(RuntimeError):
        TienXuLy().bien_doi_truy_van(["x"])


def test_che_do_tieu_de_bo_qua_tom_tat():
    a = TienXuLy("tieu_de", stem=False).hoc(_kho(), ["zzz yyy"] * 10)
    b = TienXuLy("tieu_de", stem=False).hoc(_kho())
    assert a.tu_vung == b.tu_vung and dict(a.df) == dict(b.df)


def test_tu_vung_sap_xep_va_chi_so():
    kho = [f"{a} {b}" for a in ("kiwi", "lime", "mango", "nectar") for b in ("one", "two", "six")] + \
          [f"pad{c}{c}{c}" for c in "abcdefghijklmnopqrstuvwxyz"] * 2
    m = TienXuLy("tieu_de", stem=False, ti_le_df_toi_da=0.2).hoc(kho)
    assert m.tu_vung == sorted(m.tu_vung)
    assert all(m.chi_so[w] == i for i, w in enumerate(m.tu_vung))
    assert isinstance(m.giu, np.ndarray) and m.giu.dtype == bool


def test_khong_co_tham_so_tap_chi():
    # Tên tạp chí chỉ là nhãn: không hàm công khai nào nhận tạp chí làm đầu vào.
    import inspect
    for f in (pp.tien_xu_ly, pp.tien_xu_ly_tai_lieu, pp.van_ban_tai_lieu, TienXuLy.hoc, TienXuLy.__init__):
        assert not any("tap_chi" in p for p in inspect.signature(f).parameters)


def test_nguong_df_khoa_cho_tom_tat():
    """Ngưỡng bỏ từ phổ biến đã khoá cho dữ liệu có tóm tắt là 50%; mặc định lịch sử vẫn 10%."""
    import src.preprocess as pp
    assert pp.TI_LE_DF_TOI_DA_TOM_TAT == 0.5
    assert pp.TI_LE_DF_TOI_DA == 0.1
