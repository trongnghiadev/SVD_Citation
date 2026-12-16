"""Kiểm tra bổ sung sau review ngày 2: xoá nhầm, rò rỉ nhãn, thử lại khi hỏi mạng, tải theo lô.

Không gọi mạng: ``urlopen`` và ``hoi`` được giả lập.
"""
import email.message
import http.client
import io
import json
import urllib.error

import pytest

import src.abstracts as ab
from src.abstracts import bo_ten_tap_chi, dau_hieu_ban_quyen, lam_sach

# ---------------------------------------------------------------------------
# Mục 1–2: không xoá nhầm nội dung
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cau", [
    "We implement the IEEE 754 standard in hardware. Results are good and fast.",
    "We analyse copyright infringement in music sampling. Courts disagree.",
    "Our data were published by the WHO in 2001. We reanalysed them.",
    "The licensee model of drug development is reviewed. Costs fell.",
])
def test_khong_xoa_nham_cau_noi_dung(cau):
    assert lam_sach(cau, "")[0] == cau


def test_van_bo_dong_ban_quyen_that():
    for tho, mau in [
        ("Text here. Copyright 2004 Elsevier Ltd.", "copyright kèm năm/NXB"),
        ("Text here. Published by Elsevier Ltd.", "published by/licensee kèm NXB"),
        ("Text here. Licensee MDPI, Basel, Switzerland.", "published by/licensee kèm NXB"),
        ("Text here. (c) 1999 Academic Press.", "(c) năm"),
        ("Text here. All rights reserved.", "all rights reserved"),
    ]:
        s, dv = lam_sach(tho, "")
        assert s == "Text here.", tho
        assert dv["mau_ban_quyen"] == {mau: 1}, tho


def test_dau_hieu_ban_quyen_ten_nxb_can_dau_hieu_xuat_ban():
    assert dau_hieu_ban_quyen("We used Elsevier's Scopus database.") is None
    assert dau_hieu_ban_quyen("Elsevier B.V. 2010.") == "tên NXB kèm năm/công ty"


def test_ten_nxb_le_chi_xoa_dung_cum_ten():
    s, dv = lam_sach("Data were taken from Springer journals and other sources.", "")
    assert s == "Data were taken from journals and other sources."
    assert dv["cau_ban_quyen"] == 0 and dv["ten_nxb"] == 1


def test_ban_quyen_dau_tom_tat_kieu_wiley_periodicals():
    s, dv = lam_sach("© 2010 Wiley Periodicals, Inc. We studied mice. The result holds.", "")
    assert s == "We studied mice. The result holds."
    assert dv["mau_ban_quyen"] == {"©": 1}


# ---------------------------------------------------------------------------
# Mục 3: DOI trần và tên miền
# ---------------------------------------------------------------------------


def test_bo_doi_tran_va_ten_mien():
    assert lam_sach("See 10.1002/jmor.20654 for details.", "")[0] == "See for details."
    s = lam_sach("Visit www.jmorphol.org or https://x.org/a for code.", "")[0]
    assert "jmorphol" not in s and "x.org" not in s
    # Số thập phân thường không bị coi là DOI
    assert lam_sach("The ratio was 10.5 in all cases.", "")[0] == "The ratio was 10.5 in all cases."


# ---------------------------------------------------------------------------
# Mục 4: biến thể tên tạp chí
# ---------------------------------------------------------------------------


def test_ten_tap_chi_bien_the_and_va_dau_va():
    s, n = bo_ten_tap_chi("Reported in Physics in Medicine and Biology.", "Physics in Medicine & Biology")
    assert n == 1 and "Medicine" not in s
    s, n = bo_ten_tap_chi("Reported in Journal of Bone & Joint Surgery.", "Journal of Bone and Joint Surgery")
    assert n == 1 and "Bone" not in s


def test_ten_tap_chi_viet_hoa_toan_bo_trong_docs():
    s, n = bo_ten_tap_chi("Published in Journal of Hepatology in 1990.", "JOURNAL OF HEPATOLOGY")
    assert n == 1 and "Hepatology" not in s


def test_ten_tap_chi_viet_thuong_toan_bo_trong_docs():
    s, n = bo_ten_tap_chi("See Physica Status Solidi for more.", "physica status solidi")
    assert n == 1 and "Solidi" not in s


def test_ten_tap_chi_kieu_ten_rieng_van_giu_noi_dung_viet_thuong():
    s, n = bo_ten_tap_chi("health communication research grows.", "Health Communication")
    assert n == 0


# ---------------------------------------------------------------------------
# Mục 5: hoi() thử lại
# ---------------------------------------------------------------------------


class _PhanHoi(io.BytesIO):
    def __init__(self, du_lieu: bytes, header=None):
        super().__init__(du_lieu)
        self.headers = header or {"X-RateLimit-Remaining": "900"}


def _loi_http(ma, header=None):
    h = email.message.Message()
    for k, v in (header or {}).items():
        h[k] = v
    return urllib.error.HTTPError("http://x", ma, "loi", h, None)


def _gia_lap(monkeypatch, chuoi):
    """``urlopen`` lần lượt trả/ném các phần tử của ``chuoi``; ghi lại các lần ngủ."""
    it = iter(chuoi)
    ngu = []

    def urlopen(req, timeout=None):
        x = next(it)
        if isinstance(x, BaseException):
            raise x
        return x

    monkeypatch.setattr(ab.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(ab.time, "sleep", lambda s: ngu.append(s))
    return ngu


def test_hoi_thu_lai_khi_429_5xx_va_phan_hoi_bi_cat(monkeypatch):
    class _Cat(_PhanHoi):
        def read(self, *a):
            raise http.client.IncompleteRead(b"{")

    ngu = _gia_lap(monkeypatch, [
        _loi_http(429, {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT", "X-RateLimit-Remaining": "5"}),
        _loi_http(503),
        _Cat(b""),
        _PhanHoi(b"{not json"),
        _PhanHoi(b'{"results": []}'),
    ])
    j, h = ab.hoi("http://x", so_lan=5, cho=1.0)
    assert j == {"results": []}
    # Retry-After dạng ngày giờ -> dùng thời gian chờ mặc định (1 s ở lần 1)
    assert ngu == [1.0, 2.0, 3.0, 4.0]


def test_hoi_retry_after_so_giay(monkeypatch):
    ngu = _gia_lap(monkeypatch, [_loi_http(429, {"Retry-After": "7"}), _PhanHoi(b"{}")])
    ab.hoi("http://x", cho=1.0)
    assert ngu == [7.0]


def test_hoi_het_han_muc_va_loi_4xx(monkeypatch):
    _gia_lap(monkeypatch, [_loi_http(429, {"X-RateLimit-Remaining": "0"})])
    with pytest.raises(ab.HetHanMuc):
        ab.hoi("http://x")
    _gia_lap(monkeypatch, [_loi_http(400)])
    with pytest.raises(ab.LoiYeuCau):
        ab.hoi("http://x")


def test_hoi_that_bai_sau_so_lan(monkeypatch):
    _gia_lap(monkeypatch, [_loi_http(500)] * 3)
    with pytest.raises(RuntimeError):
        ab.hoi("http://x", so_lan=3)


# ---------------------------------------------------------------------------
# tai_openalex: bỏ qua lô đã có, dừng ở mức dự phòng, bỏ qua lô lỗi 4xx
# ---------------------------------------------------------------------------


def _bai(n):
    return [(f"10.1/{i}", f"title {i}", "J") for i in range(n)]


def test_tai_openalex_bo_qua_lo_da_co_va_dung_o_du_phong(tmp_path, monkeypatch):
    monkeypatch.setattr(ab, "CO_LO", 2)
    monkeypatch.setattr(ab.time, "sleep", lambda s: None)
    tm = tmp_path / "oa"
    tm.mkdir()
    (tm / "lo_00000.json").write_text("{}", encoding="utf8")  # lô 0 đã có
    con = iter([60, 49, 48])
    da_hoi = []

    def hoi_gia(url, **kw):
        da_hoi.append(url)
        return {"results": [{"doi": "https://doi.org/10.1/2", "abstract_inverted_index": {"x": [0]}}]}, \
            {"X-RateLimit-Remaining": str(next(con))}

    monkeypatch.setattr(ab, "hoi", hoi_gia)
    tk = ab.tai_openalex(_bai(10), str(tm), None, du_phong=50, nghi=0, so_lo_toi_da=0,
                         log_tien_do=str(tmp_path / "log.txt"))
    assert len(da_hoi) == 2                       # lô 1 (còn 60), lô 2 (còn 49 < 50 -> dừng)
    assert "10.1%2F0" not in da_hoi[0] and "10.1/2" in da_hoi[0]
    assert tk["tai_lan_nay"] == 2 and tk["da_xong"] == 3 and tk["con_thieu"] == 2
    assert tk["ly_do_dung"].startswith("dừng an toàn")
    lo1 = json.loads((tm / "lo_00001.json").read_text(encoding="utf8"))
    assert lo1["tom_tat"] == {"10.1/2": "x", "10.1/3": None}


def test_tai_openalex_bo_qua_lo_loi_4xx(tmp_path, monkeypatch):
    monkeypatch.setattr(ab, "CO_LO", 2)
    monkeypatch.setattr(ab.time, "sleep", lambda s: None)
    lan = iter([ab.LoiYeuCau("HTTP 400"), None])

    def hoi_gia(url, **kw):
        x = next(lan)
        if x:
            raise x
        return {"results": []}, {"X-RateLimit-Remaining": "900"}

    monkeypatch.setattr(ab, "hoi", hoi_gia)
    log = tmp_path / "log.txt"
    tk = ab.tai_openalex(_bai(4), str(tmp_path / "oa"), None, 50, 0, 0, str(log))
    assert tk["lo_bo_qua"] == [0] and tk["tai_lan_nay"] == 1 and tk["con_thieu"] == 1
    assert "lô 0: BỎ QUA" in log.read_text(encoding="utf8")


# ---------------------------------------------------------------------------
# Dòng bản quyền ở đầu tóm tắt không được làm mất nội dung phía sau
# ---------------------------------------------------------------------------

NOI_DUNG_NGAN = ("We study the thermal conductivity of thin silicon films using a new laser method "
                 "and compare with theory across many samples.")
NOI_DUNG_DAI = " ".join([NOI_DUNG_NGAN] * 4)


@pytest.mark.parametrize("noi_dung", [NOI_DUNG_NGAN, NOI_DUNG_DAI])
def test_ban_quyen_o_dau_giu_noi_dung(noi_dung):
    s, dv = lam_sach("Copyright 2003 Elsevier Ltd. All rights reserved. " + noi_dung, "")
    assert s == noi_dung
    assert dv["cau_ban_quyen"] == 2


@pytest.mark.parametrize("noi_dung", [NOI_DUNG_NGAN, NOI_DUNG_DAI])
def test_ban_quyen_o_cuoi_van_cat_dung(noi_dung):
    s, dv = lam_sach(noi_dung + " (© 2007 WILEY-VCH Verlag GmbH & Co. KGaA, Weinheim)", "")
    assert s == noi_dung and dv["cau_ban_quyen"] == 1


@pytest.mark.parametrize("noi_dung", [NOI_DUNG_NGAN, NOI_DUNG_DAI])
def test_ban_quyen_o_ca_dau_va_cuoi(noi_dung):
    tho = ("© 2004 Elsevier B.V. All rights reserved. " + noi_dung
           + " Copyright © 2004 John Wiley & Sons, Ltd.")
    s, dv = lam_sach(tho, "")
    assert s == noi_dung
    assert dv["cau_ban_quyen"] >= 2
