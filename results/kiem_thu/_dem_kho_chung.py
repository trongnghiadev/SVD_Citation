"""Đếm phần chung giữa hai tập: tài liệu trong kho, truy vấn, tạp chí của truy vấn. Không nạp ma trận, không tính điểm.

Hai tập dựng lại bằng đúng hàm của quy trình (``src.data``); kho của một tập là các bài của tập đó trừ mọi truy vấn
(phát triển và kiểm thử) của chính tập đó. Tạp chí đếm theo nhãn đánh giá (``src.evaluation.nhan_danh_gia``, gộp các
cách viết của cùng một tạp chí), như trong csv của lượt chấm. Script chỉ đọc danh sách bài và ``configs/truy_van_*_v2.csv``.

Chạy: ``docker compose run --rm lab python results/kiem_thu/_dem_kho_chung.py`` (ghi ``results/kiem_thu/kho_chung.json``;
``_tong_hop_kiem_thu.py`` đọc file này).
"""
import json
import sys
from pathlib import Path

GOC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GOC))
DOCS, TOM_TAT = "/data/nho/docs.json", "/data/tom_tat/tom_tat_sach.jsonl"
RA = GOC / "results/kiem_thu/kho_chung.json"


def dem(tap, truy_van):
    """``tap``: {tên: {doi: nhãn tạp chí}}; ``truy_van``: {tên: {"phat_trien": {doi}, "kiem_thu": {doi}}}."""
    kho = {t: set(b) - truy_van[t]["phat_trien"] - truy_van[t]["kiem_thu"] for t, b in tap.items()}
    tc_kho = {t: {tap[t][d] for d in kho[t]} for t in tap}
    ra = {"so_bai_kho": {t: len(k) for t, k in kho.items()}, "so_bai_kho_chung": len(kho["chinh"] & kho["mo_rong"])}
    for phan in ("kiem_thu", "phat_trien"):
        q = {t: truy_van[t][phan] for t in tap}
        tc = {t: {tap[t][d] for d in q[t]} for t in tap}
        ra[phan] = {"so_truy_van_chung": len(q["chinh"] & q["mo_rong"])}
        for t, kia in (("chinh", "mo_rong"), ("mo_rong", "chinh")):
            ra[phan][t] = {"so_truy_van": len(q[t]), "so_tap_chi_truy_van": len(tc[t]),
                           "tap_chi_truy_van_co_trong_kho_tap_kia": len(tc[t] & tc_kho[kia]),
                           "tap_chi_truy_van_la_tap_chi_truy_van_tap_kia": len(tc[t] & tc[kia]),
                           "truy_van_la_tai_lieu_trong_kho_tap_kia": len(q[t] & kho[kia])}
    return ra


if __name__ == "__main__":
    from src import data as dt
    from src.abstracts import doc_tom_tat_sach
    from src.evaluation import nhan_danh_gia

    _, co, _ = dt.pheu_loc(dt.doc_ban_ghi(DOCS), {b["doi"]: b["so_tu"] for b in doc_tom_tat_sach(TOM_TAT)})
    D = dem({t: dict(zip([b.doi for b in x["bai"]], nhan_danh_gia([b.tap_chi for b in x["bai"]])))
             for t, x in dt.tao_hai_tap(co).items()},
            {t: dt.doc_truy_van_csv(str(GOC / f"configs/truy_van_{t}_v2.csv")) for t in ("chinh", "mo_rong")})
    with open(RA, "w", encoding="utf8", newline="\n") as g:
        json.dump(D, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print(json.dumps(D, ensure_ascii=False, indent=1))
