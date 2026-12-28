"""Kiểm bộ sinh bảng của báo cáo cuối (report/tong_hop/_sinh_bang.py).

Phần đầu dùng dữ liệu nhỏ, không cần json. Phần cuối chạy đúng phép ``--kiem`` trên báo cáo thật.
"""

import importlib.util
import json
from pathlib import Path

import pytest

GOC = Path(__file__).resolve().parents[1]


def nap(ten):
    spec = importlib.util.spec_from_file_location(ten.strip("_"), GOC / f"report/tong_hop/{ten}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def sb():
    return nap("_sinh_bang")


@pytest.fixture
def ban_sao(sb, tmp_path, monkeypatch):
    """Bản sao chuong/ và bang/ trong thư mục tạm; bộ kiểm đọc bản sao này."""
    for con in ("chuong", "bang"):
        (tmp_path / con).mkdir()
        for p in (sb.DAY / con).glob("*.tex"):
            (tmp_path / con / p.name).write_text(p.read_text(encoding="utf8"), encoding="utf8", newline="\n")
    (tmp_path / "bao_cao.tex").write_text((sb.DAY / "bao_cao.tex").read_text(encoding="utf8"), encoding="utf8", newline="\n")
    monkeypatch.setattr(sb, "DAY", tmp_path)
    return tmp_path


def doi(p, a, b):
    s = p.read_text(encoding="utf8")
    assert a in s
    p.write_text(s.replace(a, b, 1), encoding="utf8", newline="\n")


@pytest.fixture(scope="module")
def du_lieu(sb):
    d = sb.nguon()
    return d, {k: f(d) for k, f in sb.BANG.items()}


def test_dinh_dang_so_kieu_viet(sb):
    assert sb.so(0.03734, 4) == "0,0373"
    assert sb.nguyen(232005846) == "232.005.846"
    assert "+" in sb.so(0.0373, 4, True)


def test_cac_so_nhan_so_thap_phan_va_so_co_phan_nhom(sb):
    s = r"tăng 0,0373 và $0{,}5$; 5.496 bài, 36 lần, mục~\ref{sec:a1,2} \cite{x}"
    assert sb.cac_so(s) == {"0,0373", "0,5", "5.496"}


def test_cac_so_bo_chu_thich_hinh_va_ma_nguon(sb):
    s = "% 9,99\n" + r"\hinh[width=0,7]{a/b1,5.png}" + "\n" + r"\begin{verbatim}7,77\end{verbatim} 95\% 1,25"
    assert sb.cac_so(s) == {"1,25"}


def test_cac_so_co_dau_phan_biet_dau_voi_phep_tru(sb):
    s = r"tăng +0,0373, CI [−0,0088; +0,0173], ngưỡng $-0{,}005$, BM25 − 0,002, từ 0,1--0,5 và $1-0{,}5$"
    assert sb.cac_so_co_dau(s) == {"+0,0373", "−0,0088", "+0,0173", "−0,005"}


def test_kiem_bat_duoc_so_la_va_bang_sua_tay(sb, du_lieu, ban_sao):
    assert sb.kiem(*du_lieu) == []
    doi(ban_sao / "bang/cap.tex", "0,0373", "0,0374")
    q = ban_sao / "chuong/11_ket_luan.tex"
    q.write_text(q.read_text(encoding="utf8") + "\nTăng 0,98761.\n", encoding="utf8", newline="\n")
    loi = sb.kiem(*du_lieu)
    assert any("cap.tex" in x for x in loi) and any("0,98761" in x for x in loi) and len(loi) == 2


@pytest.mark.parametrize("dung, sai", [("+0,0373", "−0,0373"), ("−0,0088", "+0,0088"), ("+0,0158", "$-0{,}0158$")])
def test_kiem_bat_duoc_sai_dau_trong_loi_van(sb, du_lieu, ban_sao, dung, sai):
    doi(ban_sao / "chuong/06_ket_qua.tex", dung, sai)
    loi = sb.kiem(*du_lieu)
    assert len(loi) == 1 and "dấu" in loi[0]


def test_hang_so_khong_chua_so_do(sb):
    """Số đo phải lấy từ json hoặc báo cáo chương trong ``so_loi_van``, không gõ tay vào ``HANG_SO``."""
    hang = {x for v in sb.HANG_SO.values() for x in v}
    assert not hang & {"0,0006", "1.074"}


def vn(x, n=4, dau=True):
    s = f"{abs(x):.{n}f}".replace(".", ",")
    return s if not dau else ("+" if x > 0 else "−") + s


def test_bang_cap_khop_json_kiem_thu(du_lieu):
    """Tách bảng thành hàng rồi so từng ô với json: tập, cặp, chỉ số, vai trò, chênh, CI, p Holm, kết luận."""
    kt = json.loads((GOC / "results/kiem_thu/tong_hop_kiem_thu.json").read_text(encoding="utf8"))["kiem_thu"]
    hang, tap = [], None
    for h in du_lieu[1]["cap"].split("\\midrule", 1)[1].split("\\bottomrule")[0].replace("\\midrule", "").strip().split("\n"):
        if h.strip():
            o = [x.strip() for x in h.strip().removesuffix("\\\\").split("&")]
            tap = {"Chính": "chinh", "Mở rộng": "mo_rong", "": tap}[o[0]]
            hang.append((tap, *o[1:]))
    mong = []
    for t in ("chinh", "mo_rong"):
        assert len(kt[t]["cap"]) == 6
        for cap, c in kt[t]["cap"].items():
            s = c["so_sanh"][c["chi_so"]]
            dat = c["p_holm"] <= 0.05 and s["chenh"] > 0
            assert (c["ket_luan"] == "đạt") == dat, (t, cap)
            mong.append((t, cap, c["chi_so"], "bổ trợ" if cap.startswith("CA") else "chính",
                         f"{vn(s['chenh'])} [{vn(s['ci'][0])}; {vn(s['ci'][1])}]", vn(c["p_holm"], 4, False), "\\textbf{đạt}" if dat else "chưa đủ bằng chứng"))
    assert hang == mong


def test_bao_cao_that_dat(sb, du_lieu):
    assert sb.kiem(*du_lieu) == []


def test_khong_co_cum_tu_cam(sb):
    """Quét chương, bảng và bao_cao.tex: không đường dẫn máy, email, khoá, lời gán cho giảng viên, không nói đã chứng minh N9."""
    tep = [sb.DAY / "bao_cao.tex", *(sb.DAY / "chuong").glob("*.tex"), *(sb.DAY / "bang").glob("*.tex")]
    assert len(tep) > 40
    for p in tep:
        chu = p.read_text(encoding="utf8").lower()
        for x in ("c:/", "c:\\", "/users/", "giảng viên duyệt", "giảng viên chọn", "chatgpt", "claude", "đã chứng minh", "@gmail", "openalex_key"):
            assert x not in chu, (p.name, x)


def test_pdf_bien_dich_tu_nguon_hien_tai(sb):
    """So mã băm nội dung (không dùng giờ sửa file, vì git không giữ) với mã đã ghi khi biên dịch."""
    assert sb.kiem_pdf() == []


def test_pdf_cu_bi_bao(sb, ban_sao):
    (ban_sao / "hinh").mkdir()
    for p in (GOC / "report/tong_hop/hinh").glob("*.png"):
        (ban_sao / "hinh" / p.name).write_bytes(p.read_bytes())
    for f in ("bao_cao.pdf", "bao_cao.nguon.json"):
        (ban_sao / f).write_bytes((GOC / "report/tong_hop" / f).read_bytes())
    assert sb.kiem_pdf() == []
    p = ban_sao / "chuong/10_han_che.tex"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))       # chỉ đổi kiểu xuống dòng: không tính là đổi
    assert sb.kiem_pdf() == []
    doi(ban_sao / "bang/cap.tex", "0,0373", "0,0374")
    (ban_sao / "hinh/n1.png").write_bytes(b"x")
    loi = sb.kiem_pdf()
    assert len(loi) == 2 and any("bang/cap.tex" in x for x in loi) and any("hinh/n1.png" in x for x in loi)


def test_hinh_ve_lai_trung_du_lieu_hinh_goc():
    """Tám hình của báo cáo có cùng dữ liệu với hình trong results/ (chạy hàm vẽ gốc nhưng chặn ghi file)."""
    truoc = {p: p.stat().st_mtime_ns for p in (GOC / "results").rglob("*.png")}
    vh = nap("_ve_hinh")
    with vh.plt.rc_context(vh.KIEU):
        assert vh.kiem() == []
    assert {p: p.stat().st_mtime_ns for p in (GOC / "results").rglob("*.png")} == truoc
