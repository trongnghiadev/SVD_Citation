"""Chẩn đoán L1: các thành phần LSA đầu tiên có bị kéo bởi từ khuôn mẫu (bản quyền, nhà xuất bản) không?

Lý do: trên dữ liệu có tóm tắt, L1 ở *k* nhỏ vượt T2 (``results/l1/l1_phat_trien.json``). Nếu tóm tắt còn
sót câu khuôn mẫu riêng của từng nhà xuất bản, các thành phần đầu của SVD có thể gom tài liệu theo tạp chí
qua những từ này (rò rỉ nhãn, đề cương mục 3.6). Script lấy 30 thành phần đầu (S2, seed 0; *k* bộ ba đầu của
SVD hạng 800 cũng là SVD hạng 30) trên kho của hai tập (ngưỡng 10%), ghi 10 từ có trọng số dương lớn nhất và
10 từ âm lớn nhất của mỗi :math:`u_i`, và df của một danh sách từ khuôn mẫu đã biết (sau stem).

Chỉ dùng kho (không dùng truy vấn hay nhãn). Ghi ``results/l1/chan_doan_thanh_phan.json`` (từ gốc sau stem,
không có văn bản tóm tắt).
Chạy: ``docker compose run --rm lab python results/l1/_chan_doan_thanh_phan.py``.
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402
from src.retrieval import LSA  # noqa: E402
from src.weighting import TfIdf  # noqa: E402

K = 30
TU_KHUON_MAU = ["copyright", "right", "reserv", "publish", "publica", "societi", "american", "elsevi", "wiley",
                "springer", "journal", "licens", "permiss", "press", "inc", "ltd", "verlag", "associ", "institut",
                "abstract", "articl", "paper", "studi", "author"]


def main():
    docs = dt.doc_ban_ghi(dt.DOCS)
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, {b["doi"]: b["so_tu"] for b in bg})
    hai = dt.tao_hai_tap(co)
    ra = {"k": K, "ghi_chu": "từ sau stem; 'duong'/'am' là hai đầu của vector kỳ dị trái u_i (dấu tuỳ ý)"}
    for t in ("chinh", "mo_rong"):
        q = dt.doc_truy_van_csv(f"configs/truy_van_{t}_v2.csv")
        bai = {b.doi: b for b in hai[t]["bai"]}
        kho = sorted(set(bai) - q["phat_trien"] - q["kiem_thu"])
        p = pp.TienXuLy("tieu_de_tom_tat").hoc([bai[d].tieu_de for d in kho], [tt[d] for d in kho])
        m = TfIdf().hoc(p.tu_kho, p.tu_vung)
        lsa = LSA.hoc(m.A, K, thuat_toan="S2", seed=0)
        tv = np.array(m.tu_vung)
        tp = []
        for i in range(K):
            u = lsa.U[:, i]
            o = np.argsort(u)
            tp.append({"i": i + 1, "sigma": round(float(lsa.s[i]), 4),
                       "duong": tv[o[::-1][:10]].tolist(), "am": tv[o[:10]].tolist()})
        df = {w: int(m.df[m.chi_so[w]]) if w in m.chi_so else None for w in TU_KHUON_MAU}
        xuat_hien = sorted({w for x in tp for w in x["duong"] + x["am"]} & set(TU_KHUON_MAU))
        ra[t] = {"n": m.n, "so_tu": len(tv), "thanh_phan": tp, "df_tu_khuon_mau": df,
                 "tu_khuon_mau_trong_top10_cua_30_thanh_phan": xuat_hien}
        print(t, "từ khuôn mẫu xuất hiện trong top 10 của 30 thành phần đầu:", xuat_hien, flush=True)
        for x in tp[:12]:
            print(" ", x["i"], x["sigma"], "+", " ".join(x["duong"][:7]), "| -", " ".join(x["am"][:7]))
    with open("results/l1/chan_doan_thanh_phan.json", "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")


if __name__ == "__main__":
    main()
