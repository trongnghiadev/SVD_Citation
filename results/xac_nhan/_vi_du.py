"""Một ví dụ của tập chính: hạng của một bài liên quan dưới BM25, LSA và bản kết hợp, với idf và idf².

    python results/xac_nhan/_vi_du.py      # ghi vi_du.json

Cặp này **chọn để minh hoạ** (truy vấn phát triển; hai bài khác tạp chí, có 2 tài liệu tham khảo chung), không đại diện cho trung bình.
"""
import importlib.util
import sys

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k  # noqa: E402
from src.weighting import dem_tf, trong_so_tf_idf  # noqa: E402

T, Q, D = "chinh", "10.1103/physrevb.85.205418", "10.1063/1.3397985"


def tu_hiem(xn, ck, docs):
    """Giới hạn của idf²: câu có một từ quyết định, ở tập mở rộng; đếm bài chứa từ đó trong 10 kết quả đầu của LSA."""
    d = xn.nap(ck, docs, "mo_rong", "phat_trien")
    cau = {"malaria vaccine": "malaria", "graphene electronic properties": "graphen"}
    tu_q = d["p"].bien_doi_truy_van(list(cau))
    kh, _, m1, _ = ck.chuan_bi(d["p"].tu_kho, d["p"].tu_vung, tu_q, d["nhan_kho"], d["nhan_q"][:2], (d["c"]["T2"]["k1"], d["c"]["T2"]["b"]))
    Xq, X, ra = dem_tf(tu_q, m1.chi_so, len(m1.tu_vung)), m1.X.tocsr(), {c: {"tu": w, "so_bai_chua": int(m1.df[m1.chi_so[w]])} for c, w in cau.items()}
    for p, ten in ((1, "idf_h2"), (2, "idf2")):
        lsa = LSA(*xn.khong_gian("mo_rong", ten, xn.K_COT, lambda p=p: LSA.hoc(trong_so_tf_idf(m1.X, m1.idf ** p), xn.K_COT)))
        top = top_k(lsa.diem(trong_so_tf_idf(Xq, m1.idf ** p)), 10, kh)
        for i, (c, w) in enumerate(cau.items()):
            co = np.asarray(X[m1.chi_so[w]].todense()).ravel() > 0
            ra[c][str(p)] = {"do_dai_trong_U_k": round(float(np.linalg.norm(lsa.U[m1.chi_so[w]])), 3), "so_bai_chua_trong_10": int(co[top[i]].sum())}
    return ra


def main():
    spec = importlib.util.spec_from_file_location("xn", "results/xac_nhan/_xac_nhan.py")
    xn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xn)
    docs, ck = dt.doc_ban_ghi(dt.DOCS), xn.nap_ma_khoa()
    d = xn.nap(ck, docs, T, "phat_trien")
    tu_q = d["p"].bien_doi_truy_van([docs[Q][1]])
    _, _, m1, m2 = ck.chuan_bi(d["p"].tu_kho, d["p"].tu_vung, tu_q, d["nhan_kho"], d["nhan_q"][:1], (d["c"]["T2"]["k1"], d["c"]["T2"]["b"]))
    j, Xq, S = d["kho"].index(D), dem_tf(tu_q, m1.chi_so, len(m1.tu_vung)), m2.diem(m2.bien_doi_truy_van(tu_q))

    def hang(x):
        return int((np.asarray(x)[0] > np.asarray(x)[0, j]).sum()) + 1
    cap = [(a, b) for i, k, a, b in xn.doc_cap("phat_trien", T, d["dq"], d["kho"]) if d["dq"][i] == Q and d["kho"][k] == D]
    ra = {"mo_ta": "Ví dụ chọn để minh hoạ, truy vấn phát triển, tập chính", "truy_van": {"doi": Q, "tieu_de": docs[Q][1]}, "tai_lieu": {"doi": D, "tieu_de": docs[D][1]},
          "tham_khao_chung": cap[0][0], "tu_chung": sorted(set(tu_q[0]) & set(d["p"].tu_kho[j])), "hang": {"T2": hang(S)}, "ti_le_trong_so_truy_van": {}, "do_dai_trong_U_k": {}}
    for p, ten, a, b in ((1, "idf_h2", "L1", "H2"), (2, "idf2", "L3", "H4")):
        lsa = LSA(*xn.khong_gian(T, ten, xn.K_COT, lambda p=p: LSA.hoc(trong_so_tf_idf(m1.X, m1.idf ** p), xn.K_COT)))
        Aq = trong_so_tf_idf(Xq, m1.idf ** p)
        ra["do_dai_trong_U_k"][str(p)] = {w: round(float(np.linalg.norm(lsa.U[m1.chi_so[w]])), 3) for w in sorted(set(tu_q[0]))}   # 1 = từ nằm trọn trong không gian con
        L = lsa.diem(Aq)
        ra["hang"][a], ra["hang"][b] = hang(L), hang(ket_hop_tuyen_tinh(chuan_hoa_min_max(L), chuan_hoa_min_max(S), xn.ALPHA, da_chuan_hoa=True))
        w = np.asarray(Aq.todense()).ravel() ** 2
        ra["ti_le_trong_so_truy_van"][str(p)] = {m1.tu_vung[i]: round(float(w[i]), 3) for i in np.argsort(-w)[:7] if w[i] > 0}
    ra["tu_hiem"] = tu_hiem(xn, ck, docs)
    print(ra)
    xn.ghi_json("results/xac_nhan/vi_du.json", ra)


if __name__ == "__main__":
    main()
