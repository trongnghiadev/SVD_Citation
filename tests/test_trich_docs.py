"""Kiểm ``src/trich_docs.py`` trên CSV nhỏ tự viết (không cần dữ liệu GIANT)."""
import hashlib
import json
import os

import pytest

from src import trich_docs as td


def dong(doi, loai, kieu, chuoi):
    return f'"{doi}","{loai}","{kieu}","{chuoi}",\n'


def ghi_csv(goc, phan, ten, noi_dung):
    d = goc / phan
    d.mkdir(exist_ok=True)
    (d / f"1 Billion Citation Dataset, v1 ({ten}).csv").write_bytes(noi_dung.encode("utf8"))


def test_noi_dung_the_bo_the_con_ky_tu_html_va_dau_cau():
    assert td.noi_dung_the("<title>“A <i>B</i> &amp; C.”</title>", "title") == "A B & C"
    assert td.noi_dung_the("<year>2001</year>", "title") == ""


def test_moi_truong_lay_gia_tri_khac_rong_dau_tien():
    docs = {}
    td.gop_ban_ghi(docs, dong("10.1/a", 3, 7, "<title>Mot</title>")
                   + dong("10.1/a", 3, 8, "<title>Hai</title><container-title>Tap chi</container-title><year>1999</year>"))
    assert docs == {"10.1/a": [3, "Mot", "Tap chi", "1999", 7]}


def test_trich_bo_dong_cat_do_va_doc_file_theo_thu_tu_duong_dan(tmp_path):
    a = dong("10.1/a", 3, 0, "<title>Tu file dau</title>")
    ghi_csv(tmp_path, "part002", 2, dong("10.1/a", 3, 0, "<title>Tu file sau</title>"))
    ghi_csv(tmp_path, "part001", 1, a + dong("10.1/b", 3, 0, "<title>Bi cat</title>"))
    docs, n = td.trich(str(tmp_path), so_byte=len(a.encode()) + 10)
    assert n == 2 and list(docs) == ["10.1/a"] and docs["10.1/a"][1] == "Tu file dau"


def test_main_khong_ghi_de_ban_khac_va_bao_loi_khi_khong_co_du_lieu(tmp_path, capsys):
    ghi_csv(tmp_path, "part001", 1, dong("10.1/a", 3, 0, "<title>Đề tài</title>"))
    ra = tmp_path / "docs.json"
    assert td.main(["--goc", str(tmp_path), "--ra", str(ra)]) == 0
    assert json.loads(capsys.readouterr().out)["trung_ban_khoa"] is False
    assert json.loads(ra.read_text(encoding="utf8"))["10.1/a"][1] == "Đề tài"
    assert td.main(["--goc", str(tmp_path), "--ra", str(ra)]) == 0      # chạy lại, cùng nội dung
    ra.write_text("{}", encoding="utf8")
    assert td.main(["--goc", str(tmp_path), "--ra", str(ra)]) == 1 and ra.read_text(encoding="utf8") == "{}"
    assert td.main(["--goc", str(tmp_path / "trong"), "--ra", str(tmp_path / "x.json")]) == 1


@pytest.mark.skipif(not os.path.exists("/data/nho/docs.json"), reason="không có docs.json")
def test_docs_dang_dung_la_ban_da_khoa():
    khoa = json.load(open(td.KHOA, encoding="utf8"))["du_lieu"]["sha256"]["/data/nho/docs.json"]
    with open("/data/nho/docs.json", "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == khoa
