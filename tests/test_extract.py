"""Kiểm tra src/extract.py: tách khối giữ dòng cắt dở, regex lấy tiêu đề, chuẩn hoá, ghi Parquet."""
from collections import Counter

import pyarrow.parquet as pq

from src import extract
from src.extract import (
    RE_DAU_BAN_GHI,
    RE_TIEU_DE,
    chuan_hoa_tieu_de,
    chuyen_mot_file,
    dem_khoi,
    liet_ke_csv,
    tach_khoi,
    ten_parquet,
)

CSV = (
    b'"10.1/a","3","0","A. Author. <title>Heat &amp; <i>Mass</i></title>. <container-title>J</container-title>"\n'
    b'"10.1/a","3","1","<author>B</author> <title>Heat &amp; Mass</title>"\n'
    b'"10.1/b","2","0","No title in this style"\n'
    b'"10.1/c","3","0","<title>Second paper</title>"\n'
)


def test_tach_khoi_giu_dong_cat_do():
    phan, du = tach_khoi(b"", b"dong1\ndong2\ndo", het=False)
    assert phan == b"dong1\ndong2\n" and du == b"do"
    phan, du = tach_khoi(du, b"ng3\n", het=False)
    assert phan == b"dong3\n" and du == b""


def test_tach_khoi_khong_co_xuong_dong_va_het_file():
    assert tach_khoi(b"ab", b"cd", het=False) == (b"", b"abcd")
    assert tach_khoi(b"cuoi", b"", het=True) == (b"cuoi", b"")


def test_tach_khoi_moi_cach_cat_cho_cung_ket_qua():
    """Cắt dữ liệu ở mọi vị trí, nối lại: đếm dòng và tiêu đề phải như đọc một lần."""
    dem_mot_lan: Counter = Counter()
    n_mot_lan = dem_khoi(CSV, dem_mot_lan)
    for co in range(1, len(CSV) + 1):
        dem: Counter = Counter()
        du, n, i = b"", 0, 0
        while True:
            khoi = CSV[i:i + co]
            i += co
            het = not khoi
            phan, du = tach_khoi(du, khoi, het)
            n += dem_khoi(phan, dem)
            if het:
                break
        assert n == n_mot_lan == 4
        assert dem == dem_mot_lan


def test_regex_tieu_de():
    kq = RE_TIEU_DE.findall(CSV)
    assert kq == [(b"10.1/a", b"3", b"Heat &amp; <i>Mass</i>"), (b"10.1/a", b"3", b"Heat &amp; Mass"),
                  (b"10.1/c", b"3", b"Second paper")]
    # Không nhận dòng không bắt đầu bằng đầu bản ghi
    assert RE_TIEU_DE.findall(b'xx"10.1/a","3","0","<title>T</title>"\n') == []
    assert len(RE_DAU_BAN_GHI.findall(CSV)) == 4


def test_chuan_hoa_tieu_de():
    assert chuan_hoa_tieu_de(b"Heat &amp; <i>Mass</i>  Transfer!") == "heat mass transfer"
    assert chuan_hoa_tieu_de(b"Caf\xc3\xa9 au lait") == "café au lait"
    assert chuan_hoa_tieu_de(b"<sup>13</sup>C NMR") == "13c nmr"


def test_ten_parquet_va_liet_ke(tmp_path):
    assert ten_parquet("/x/p/1 Billion Citation Dataset, v1 (7).csv", "/o") == "/o/phan_007.parquet"
    (tmp_path / "part1").mkdir()
    (tmp_path / "part1" / "1 Billion Citation Dataset, v1 (7).csv").write_bytes(b"")
    (tmp_path / "part1" / "Lookup IDs and Summary Stats -- Article Types.csv").write_bytes(b"")
    assert [p.split("/")[-1].split("\\")[-1] for p in liet_ke_csv(str(tmp_path))] == [
        "1 Billion Citation Dataset, v1 (7).csv"]


def test_chuyen_mot_file_gop_va_bo_qua(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "KICH_THUOC_KHOI", 7)  # khối rất nhỏ để thử phần cắt dở
    csv = tmp_path / "1 Billion Citation Dataset, v1 (3).csv"
    csv.write_bytes(CSV)
    ra = str(tmp_path / "phan_003.parquet")
    kq = chuyen_mot_file(str(csv), ra)
    assert kq["so_dong"] == 4 and kq["so_dong_co_tieu_de"] == 3 and not kq["bo_qua"]
    rows = pq.read_table(ra).to_pylist()
    assert rows == [
        {"doi": "10.1/a", "loai": 3, "title": "heat mass", "so_ban_sao": 2},
        {"doi": "10.1/c", "loai": 3, "title": "second paper", "so_ban_sao": 1},
    ]
    assert not (tmp_path / "phan_003.parquet.tam").exists()
    assert chuyen_mot_file(str(csv), ra)["bo_qua"]
