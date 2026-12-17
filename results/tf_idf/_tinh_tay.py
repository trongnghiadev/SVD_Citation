"""Ví dụ tính tay tf×idf (checklist ngày 5): kho mini gồm 3 tiêu đề ngắn của kho tập chính.

Ba tiêu đề được chọn bằng ``_tim_vi_du.py`` (bộ đầu tiên theo thứ tự DOI thoả tiêu chí) và đều thuộc
**kho** của tập chính, không phải truy vấn phát triển hay kiểm thử (script kiểm tra lại điều này).
Để ma trận đủ nhỏ để tính trên giấy, kho mini chỉ gồm 3 tài liệu này: n = 3, df và idf tính trên 3
tài liệu, từ vựng là **mọi** từ sau bước 1–5 (không áp bước 6, vì với n = 3 ngưỡng 10% loại hết).

Chạy: ``docker compose run --rm lab python results/tf_idf/_tinh_tay.py``.
Ghi ``results/tf_idf/tinh_tay.json``.
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.weighting import TfIdf, do_dai_cot  # noqa: E402

DOI = ["10.1063/1.1722952", "10.1121/1.385170", "10.1121/1.414105"]
RA = "results/tf_idf/tinh_tay.json"


def main():
    docs = dt.doc_ban_ghi(dt.DOCS)
    so_tu = dt.doc_so_tu_tom_tat(dt.TOM_TAT)
    _, co, _ = dt.pheu_loc(docs, so_tu)
    bai = {b.doi: b for b in dt.tao_hai_tap(co)["chinh"]["bai"]}
    q = dt.doc_truy_van_csv("configs/truy_van_chinh_v2.csv")
    for d in DOI:
        assert d in bai and d not in q["phat_trien"] and d not in q["kiem_thu"], d
    tieu_de = [bai[d].tieu_de for d in DOI]
    tu = [pp.tien_xu_ly(s) for s in tieu_de]
    tu_vung = sorted({w for x in tu for w in x})
    m = TfIdf().hoc(tu, tu_vung)
    L = m.X.copy()
    L.data = 1 + np.log(L.data)
    W = (m.A.toarray(), m.X.toarray(), L.toarray())
    truoc_chuan_hoa = np.diag(m.idf) @ W[2]
    bang = []
    for i, w in enumerate(m.tu_vung):
        bang.append({"tu": w, "tf": W[1][i].astype(int).tolist(), "df": int(m.df[i]), "idf": round(float(m.idf[i]), 6),
                     "1_cong_log_tf": [round(float(x), 6) for x in W[2][i]],
                     "truoc_chuan_hoa": [round(float(x), 6) for x in truoc_chuan_hoa[i]],
                     "sau_chuan_hoa": [round(float(x), 6) for x in W[0][i]]})
    ra = {"mo_ta": "Kho mini 3 tài liệu (n = 3), từ vựng = mọi từ sau bước 1-5, idf = ln(n/df), "
                   "a_ij = (1 + ln tf) * idf, chuẩn hoá mỗi cột (tài liệu) về độ dài 1.",
          "tai_lieu": [{"doi": d, "tieu_de": s, "tu_sau_buoc_5": x} for d, s, x in zip(DOI, tieu_de, tu)],
          "n": m.n, "so_tu": len(m.tu_vung), "bang": bang,
          "do_dai_cot_truoc_chuan_hoa": [round(float(x), 6) for x in np.linalg.norm(truoc_chuan_hoa, axis=0)],
          "do_dai_cot_sau": [round(float(x), 12) for x in do_dai_cot(m.A)],
          "phan_tu_khac_0_X": int(m.X.nnz), "phan_tu_khac_0_A": int(m.A.nnz),
          "cosine_giua_tai_lieu": np.round(W[0].T @ W[0], 6).tolist()}
    with open(RA, "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print(json.dumps(ra, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
