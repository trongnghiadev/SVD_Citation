"""Đọc đủ 55 file CSV của GIANT (khoảng 103 GB) thành 55 file Parquet nhỏ.

Mỗi dòng CSV có 4 cột: ``doi``, ``articleType``, ``citationStyle``,
``citationStringAnnotated``. Ma trận tiêu đề (đề cương mục 3.7) chỉ cần
``doi``, loại tài liệu và nội dung thẻ ``<title>``. Cùng một bài lặp lại ở
khoảng 1.500 kiểu trích dẫn với cùng tiêu đề, nên ta gộp các dòng có cùng
(doi, loai, title) thành một hàng kèm ``so_ban_sao`` = số dòng gốc. Bung ngược
lại (lặp mỗi hàng ``so_ban_sao`` lần) được đúng các dòng có tiêu đề ban đầu.

Cách đọc:
  * đọc nhị phân theo khối 32 MB; phần sau ký tự xuống dòng cuối cùng của
    khối là dòng bị cắt dở, được giữ lại và nối vào đầu khối sau;
  * đếm số dòng bằng biểu thức nhận diện đầu bản ghi ``"doi","n","n","``;
  * lấy tiêu đề bằng biểu thức chính quy trên cùng dòng với đầu bản ghi;
  * tiêu đề được chuẩn hoá: bỏ thẻ, giải mã ký tự HTML, chữ thường, chỉ giữ
    các từ ``\\w+`` nối bằng một dấu cách (giống bản thăm dò để đối chiếu).

Mỗi CSV ra một Parquet ``phan_NNN.parquet``; ghi vào ``*.tam`` rồi mới đổi
tên, nên file Parquet đã tồn tại luôn là file hoàn chỉnh và lần chạy sau bỏ
qua nó.

Cách chạy (trong container)::

    python src/extract.py --tien-trinh 4               # đủ 55 file
    python src/extract.py --so-file 1                  # thử 1 file
    python src/extract.py --doi-chieu /data/tham_do/day_du   # so với bản thăm dò
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import os
import re
import resource
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

KICH_THUOC_KHOI = 32 << 20  # 32 MB

# Đầu một bản ghi: "doi","loại","kiểu trích dẫn"," ở đầu dòng.
RE_DAU_BAN_GHI = re.compile(rb'^"[^"\n]*","\d+","\d+","', re.M)
# Bản ghi có thẻ <title> trên cùng dòng: lấy doi, loại, nội dung thẻ.
RE_TIEU_DE = re.compile(rb'^"([^"\n]*)","(\d+)","\d+","[^\n]*?<title>(.*?)</title>', re.M)
RE_THE = re.compile(r"<[^>]+>")
RE_TU = re.compile(r"\w+")
RE_SO_FILE = re.compile(r"\((\d+)\)\.csv$")
MAU_TEN_CSV = "1 Billion Citation Dataset, v1 (*).csv"


def tach_khoi(du: bytes, khoi: bytes, het: bool) -> tuple[bytes, bytes]:
    """Nối phần dư của khối trước vào khối mới, tách ra phần gồm các dòng đầy đủ.

    Trả về ``(phan_day_du, du_moi)``. Nếu chưa hết file, ``phan_day_du`` kết
    thúc ngay sau ký tự ``\\n`` cuối cùng và ``du_moi`` là dòng bị cắt dở.
    Khi ``het`` là True (đã đọc hết file), mọi byte còn lại là phần đầy đủ.
    """
    b = du + khoi
    if het:
        return b, b""
    cat = b.rfind(b"\n") + 1  # 0 nếu khối không có dấu xuống dòng nào
    return b[:cat], b[cat:]


def chuan_hoa_tieu_de(b: bytes) -> str:
    """Chuẩn hoá nội dung thẻ <title>: bỏ thẻ con, giải mã HTML, chữ thường, chỉ giữ từ."""
    s = html.unescape(RE_THE.sub("", b.decode("utf8", "replace")))
    return " ".join(RE_TU.findall(s.lower()))


def dem_khoi(b: bytes, dem: Counter) -> int:
    """Đếm số bản ghi trong ``b`` và cộng các bộ (doi, loại, title thô) vào ``dem``."""
    dem.update(RE_TIEU_DE.findall(b))
    return len(RE_DAU_BAN_GHI.findall(b))


def ten_parquet(csv: str, thu_muc_ra: str) -> str:
    """``.../1 Billion Citation Dataset, v1 (7).csv`` -> ``<ra>/phan_007.parquet``."""
    so = RE_SO_FILE.search(csv)[1]
    return os.path.join(thu_muc_ra, f"phan_{int(so):03d}.parquet")


def liet_ke_csv(goc: str) -> list[str]:
    """55 file dữ liệu trong các thư mục con của ``goc``; bỏ 2 bảng tra cứu ``Lookup IDs...``."""
    return sorted(glob.glob(os.path.join(goc, "*", MAU_TEN_CSV)))


def chuyen_mot_file(csv: str, ra: str) -> dict:
    """Đọc một CSV, gộp và ghi Parquet ``ra``. Bỏ qua nếu ``ra`` đã có."""
    if os.path.exists(ra):
        m = pq.read_schema(ra).metadata
        return {"csv": os.path.basename(csv), "parquet": os.path.basename(ra), "bo_qua": True,
                "so_dong": int(m[b"so_dong"]), "so_dong_co_tieu_de": int(m[b"so_dong_co_tieu_de"]),
                "so_byte": int(m[b"so_byte"]), "giay": float(m[b"giay"])}
    t0 = time.perf_counter()
    dem: Counter = Counter()
    du, so_dong, so_byte = b"", 0, 0
    with open(csv, "rb", buffering=0) as f:
        while True:
            khoi = f.read(KICH_THUOC_KHOI)
            het = not khoi
            so_byte += len(khoi)
            phan, du = tach_khoi(du, khoi, het)
            so_dong += dem_khoi(phan, dem)
            if het:
                break
    gop: Counter = Counter()
    for (doi, loai, tieu_de), n in dem.items():
        gop[doi.decode("utf8", "replace"), int(loai), chuan_hoa_tieu_de(tieu_de)] += n
    khoa = sorted(gop)
    bang = pa.table({
        "doi": pa.array([k[0] for k in khoa], pa.string()),
        "loai": pa.array([k[1] for k in khoa], pa.int8()),
        "title": pa.array([k[2] for k in khoa], pa.string()),
        "so_ban_sao": pa.array([gop[k] for k in khoa], pa.int32()),
    })
    so_co_td = sum(gop.values())
    giay = time.perf_counter() - t0
    meta = {"so_dong": str(so_dong), "so_dong_co_tieu_de": str(so_co_td), "so_byte": str(so_byte),
            "giay": f"{giay:.1f}", "nguon": os.path.basename(csv)}
    tam = ra + ".tam"
    pq.write_table(bang.replace_schema_metadata(meta), tam, compression="zstd")
    os.replace(tam, ra)
    ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # MB (Linux: KB)
    return {"csv": os.path.basename(csv), "parquet": os.path.basename(ra), "bo_qua": False,
            "so_dong": so_dong, "so_dong_co_tieu_de": so_co_td, "so_hang": len(khoa),
            "so_byte": so_byte, "giay": round(giay, 1), "ram_dinh_mb": round(ram)}


def doi_chieu(thu_muc: str, tham_do: str) -> dict:
    """So từng file Parquet trong ``thu_muc`` với file cùng tên ở ``tham_do``; trả về tổng kết."""
    F = sorted(glob.glob(os.path.join(thu_muc, "phan_*.parquet")))
    khac, dois, tong = [], set(), Counter()
    for f in F:
        a = pq.read_table(f)
        g = os.path.join(tham_do, os.path.basename(f))
        so_dong = int(pq.read_schema(f).metadata[b"so_dong"])
        tong["so_dong"] += so_dong
        tong["so_dong_co_tieu_de"] += pc.sum(a["so_ban_sao"]).as_py()
        tong["so_hang"] += a.num_rows
        dois.update(a["doi"].to_pylist())
        if not os.path.exists(g):
            khac.append((os.path.basename(f), "khong co ban tham do"))
            continue
        b = pq.read_table(g)
        cot = ["doi", "loai", "title", "so_ban_sao"]
        dong_tham_do = int(pq.read_schema(g).metadata[b"so_dong"])
        if not a.select(cot).equals(b.select(cot)) or so_dong != dong_tham_do:
            khac.append((os.path.basename(f), f"hang {a.num_rows}/{b.num_rows}, dong {so_dong}/{dong_tham_do}"))
    tong["so_doi_co_tieu_de"] = len(dois)
    tong["so_file"] = len(F)
    return {"tong": dict(tong), "file_khac": khac}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--goc", default="/data/goc")
    p.add_argument("--ra", default="/data/day_du")
    p.add_argument("--tien-trinh", type=int, default=4)
    p.add_argument("--so-file", type=int, default=0, help="chỉ làm N file đầu (thử)")
    p.add_argument("--log", default="results/du_lieu/extract_tung_file.jsonl")
    p.add_argument("--doi-chieu", default="", help="chỉ so Parquet đã có với thư mục thăm dò này")
    a = p.parse_args(argv)

    if a.doi_chieu:
        kq = doi_chieu(a.ra, a.doi_chieu)
        print(json.dumps(kq, ensure_ascii=False, indent=1))
        return 0 if not kq["file_khac"] else 1

    F = liet_ke_csv(a.goc)
    if a.so_file:
        F = F[: a.so_file]
    os.makedirs(a.ra, exist_ok=True)
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    viec = [(f, ten_parquet(f, a.ra)) for f in F]
    assert len({v[1] for v in viec}) == len(viec), "hai CSV trùng tên Parquet"
    print(f"{len(F)} file CSV, {a.tien_trinh} tiến trình", flush=True)
    t0, tong_dong, tong_byte = time.perf_counter(), 0, 0
    with ProcessPoolExecutor(a.tien_trinh) as ex, open(a.log, "a", encoding="utf8") as log:
        tuong_lai = [ex.submit(chuyen_mot_file, f, r) for f, r in viec]
        for i, tl in enumerate(as_completed(tuong_lai), 1):
            kq = tl.result()
            tong_dong += kq["so_dong"]
            tong_byte += 0 if kq["bo_qua"] else kq["so_byte"]
            if not kq["bo_qua"]:
                log.write(json.dumps(kq, ensure_ascii=False) + "\n")
                log.flush()
            chi_tiet = " (đã có)" if kq["bo_qua"] else f", {kq['giay']} s, RAM đỉnh {kq['ram_dinh_mb']} MB"
            print(f"{i}/{len(F)} {kq['csv']}: {kq['so_dong']:,} dòng{chi_tiet}"
                  f" | đã đọc {tong_byte / 1e9:.1f} GB, {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"XONG: {len(F)} file, {tong_dong:,} dòng, {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
