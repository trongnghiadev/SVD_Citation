"""Trích bản ghi bài báo từ 55 file CSV của GIANT ra ``docs.json`` (đầu vào của ``abstracts.py`` và ``data.py``).

``docs.json`` là ``{doi: [loai, tieu_de, tap_chi, nam, kieu_trich_dan]}``, 159.141 DOI. Các bản sao của một bài nằm
rải khắp mỗi file, nên 12 MB đầu của mỗi file đã chứa đủ mọi DOI của file đó; lần quét toàn bộ 103 GB trong giai
đoạn thăm dò không thấy DOI nào bị sót. Với mỗi DOI, mỗi trường lấy giá trị khác rỗng gặp đầu tiên, nên thứ tự đọc
file ảnh hưởng kết quả: file được xếp theo đường dẫn.

Script không ghi đè file đã có nội dung khác, vì tập dữ liệu và ``configs/khoa.json`` gắn với đúng một bản.

Cách chạy (``/data/nho`` gắn chỉ đọc, nên ghi ra thư mục khác rồi chép vào ``../du_lieu_nho``)::

    python src/trich_docs.py --ra /data/tom_tat/docs.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import html
import json
import os
import re

# Một bản ghi trọn dòng: "doi","loại","kiểu trích dẫn","chuỗi có thẻ",
RE_BAN_GHI = re.compile(r'^"([^"\n]*)","(\d+)","(\d+)","(.*)",\s*$', re.M)
RE_THE = re.compile(r"<[^>]+>")
SO_BYTE = 12 << 20
KHOA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "khoa.json")


def noi_dung_the(chuoi: str, ten: str) -> str:
    """Nội dung thẻ ``<ten>`` đầu tiên: bỏ thẻ con, giải mã ký tự HTML, bỏ dấu câu ở hai đầu; không có thì rỗng."""
    m = re.search(rf"<{ten}>(.*?)</{ten}>", chuoi, re.S)
    return html.unescape(RE_THE.sub("", m.group(1))).strip(" “”\"'.,") if m else ""


def gop_ban_ghi(docs: dict, van_ban: str) -> None:
    """Thêm các bản ghi trong ``van_ban`` vào ``docs`` (tại chỗ); trường đã có giá trị thì giữ nguyên."""
    for doi, loai, kieu, chuoi in RE_BAN_GHI.findall(van_ban):
        b = docs.setdefault(doi, [int(loai), "", "", "", int(kieu)])
        for i, ten in ((1, "title"), (2, "container-title"), (3, "year")):
            if not b[i]:
                b[i] = noi_dung_the(chuoi, ten)


def trich(goc: str, so_byte: int = SO_BYTE) -> tuple[dict, int]:
    """Đọc ``so_byte`` đầu của mỗi file CSV dưới ``goc``; dòng cuối bị cắt dở thì bỏ. Trả về (docs, số file)."""
    file = sorted(glob.glob(os.path.join(goc, "*", "1 Billion*.csv")))
    docs: dict = {}
    for f in file:
        with open(f, "rb") as g:
            b = g.read(so_byte)
        gop_ban_ghi(docs, b[:b.rfind(b"\n") + 1].decode("utf8", "replace"))
    return docs, len(file)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--goc", default="/data/goc")
    p.add_argument("--ra", required=True, help="đường dẫn file docs.json sẽ ghi")
    a = p.parse_args(argv)
    docs, so_file = trich(a.goc)
    if not docs:
        print(f"LỖI: không đọc được bản ghi nào dưới {a.goc}")
        return 1
    b = json.dumps(docs, ensure_ascii=False).encode("utf8")
    ma = hashlib.sha256(b).hexdigest()
    if os.path.exists(a.ra) and hashlib.sha256(open(a.ra, "rb").read()).hexdigest() != ma:
        print(f"LỖI: {a.ra} đã có và khác nội dung; không ghi đè")
        return 1
    with open(a.ra, "wb") as g:
        g.write(b)
    khoa = json.load(open(KHOA, encoding="utf8"))["du_lieu"]["sha256"]["/data/nho/docs.json"]
    print(json.dumps({"so_file": so_file, "so_doi": len(docs), "sha256": ma, "trung_ban_khoa": ma == khoa},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
