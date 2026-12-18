"""Độ nhạy của P@10, R@100, nDCG@10 (T1, T2) với luật phá hoà điểm. Chỉ truy vấn phát triển.

So 10 hoán vị phá hoà ngẫu nhiên (seed 0–9) với phá hoà theo thứ tự kho (DOI tăng dần), trên:
dữ liệu cũ chỉ tiêu đề (tiền xử lý thăm dò, ``/data/tham_do/ma/truy_van_chinh.csv`` ngoài repo) và hai tập v2
tiêu đề kèm tóm tắt (phần phát triển). Câu hỏi: giá trị khi phá hoà theo DOI có nằm ngoài khoảng dao động
của các seed ngẫu nhiên không.

Chạy: ``docker compose run --rm lab python results/danh_gia/_nhay_pha_hoa.py``.
Ghi ``results/danh_gia/nhay_pha_hoa.json``.
"""
import importlib.util
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402
from src.retrieval import diem_bm25, diem_tf_idf, truy_van_rong  # noqa: E402
from src.weighting import BM25, TfIdf  # noqa: E402

_spec = importlib.util.spec_from_file_location("_dg", "results/danh_gia/_danh_gia_t1_t2.py")
_dg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dg)

SEEDS = range(10)


def do(tu_kho, tv, tu_q, nhan_kho, nhan_q):
    m1 = TfIdf().hoc(tu_kho, tv)
    m2 = BM25.tu_tf_idf(m1)
    ra = {}
    for ma, f, mh in (("T1", diem_tf_idf, m1), ("T2", diem_bm25, m2)):
        S = f(mh, tu_q)
        rong = truy_van_rong(mh, tu_q)
        ngau = {s: ev.trung_binh(ev.danh_gia(S, nhan_q, nhan_kho, truy_van_rong=rong,
                                             khoa_hoa=ev.khoa_hoa_ngau_nhien(m1.n, s))) for s in SEEDS}
        theo_doi = ev.trung_binh(ev.danh_gia(S, nhan_q, nhan_kho, truy_van_rong=rong, khoa_hoa=np.arange(m1.n)))
        ra[ma] = {}
        for t in ev.TEN_CHI_SO:
            v = np.array([ngau[s][t] for s in SEEDS])
            ra[ma][t] = {"seed_min": round(float(v.min()), 4), "seed_max": round(float(v.max()), 4),
                         "seed_tb": round(float(v.mean()), 4), "seed_do_lech_chuan": round(float(v.std(ddof=1)), 5),
                         "theo_doi": round(theo_doi[t], 4),
                         "theo_doi_ngoai_khoang_seed": bool(theo_doi[t] > v.max() or theo_doi[t] < v.min())}
        print(ma, json.dumps(ra[ma], ensure_ascii=False), flush=True)
    return ra


def main():
    docs = dt.doc_ban_ghi(dt.DOCS)
    ra = {"seeds": list(SEEDS)}
    bai, _, _ = dt.pheu_loc(docs, {})
    cu = dt.loc_theo_nguong(bai, dt.NGUONG_CHINH)
    q = dt.doc_truy_van_csv(_dg.TRUY_VAN_CU)
    kho = sorted((b for b in cu if b.doi not in q["phat_trien"] | q["kiem_thu"]), key=lambda b: b.doi)
    pt = sorted(q["phat_trien"])
    tv, tk, giu = _dg.buoc_6_7([_dg.tu_tho(b.tieu_de) for b in kho])
    s = set(tv)
    print("cu/tieu_de/tham_do")
    ra["cu_tieu_de_tham_do"] = do(tk, tv, [[w for w in _dg.tu_tho(docs[d][1]) if w in s] for d in pt],
                                  [b.tap_chi for b, g in zip(kho, giu) if g], [docs[d][2] for d in pt])
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, {b["doi"]: b["so_tu"] for b in bg})
    hai = dt.tao_hai_tap(co)
    for t in ("chinh", "mo_rong"):
        duong = f"configs/truy_van_{t}_v2.csv"
        if _dg.sha16(duong) != _dg.SHA_KHOA[t]:
            raise SystemExit(f"{duong}: SHA-256 khác bản đã khoá")
        q = dt.doc_truy_van_csv(duong)
        b = {x.doi: x for x in hai[t]["bai"]}
        kho = sorted(set(b) - q["phat_trien"] - q["kiem_thu"])
        dq = sorted(q["phat_trien"])
        p = pp.TienXuLy("tieu_de_tom_tat").hoc([b[d].tieu_de for d in kho], [tt[d] for d in kho])
        print(f"{t}/tieu_de_tom_tat/phat_trien")
        ra[f"{t}_tieu_de_tom_tat_phat_trien"] = do(
            p.tu_kho, p.tu_vung, p.bien_doi_truy_van([b[d].tieu_de for d in dq]),
            [b[d].tap_chi for d, g in zip(kho, p.giu) if g], [b[d].tap_chi for d in dq])
    with open("results/danh_gia/nhay_pha_hoa.json", "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")


if __name__ == "__main__":
    main()
