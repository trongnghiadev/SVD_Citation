"""Xếp hạng hai tầng cho BM25 + L3: 10 kết quả đầu theo α₁, từ hạng 11 theo α₂ lớn hơn. Chỉ truy vấn phát triển, mô tả.

    python results/xac_nhan/_hai_tang.py --tap chinh      # ghi hai_tang_chinh.json

nDCG@10 chỉ phụ thuộc α₁, nên giữ nguyên theo cách xây dựng; α₂ chỉ đổi phần còn lại của 100 kết quả.
"""
import argparse
import importlib.util
import sys

import numpy as np

sys.path.insert(0, ".")
from src import evaluation as ev  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.weighting import dem_tf, trong_so_tf_idf  # noqa: E402

DAU, CAC_SAU, SO_DAU = 0.5, (0.5, 0.7, 0.8, 0.9, 1.0), 10


def ghep(dau, sau, so=100):
    """``dau`` rồi các tài liệu của ``sau`` chưa có trong ``dau``, giữ thứ tự, đủ ``so`` tài liệu."""
    ra = np.empty((len(dau), so), dtype=dau.dtype)
    for i, (a, b) in enumerate(zip(dau, sau)):
        ra[i] = np.concatenate([a, b[~np.isin(b, a)]])[:so]
    return ra


def main(t):
    spec = importlib.util.spec_from_file_location("kho_ba", "results/kho_ba/_kho_ba.py")
    kb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kb)
    ck, _, d = kb.nap(t)
    p = d["p"]
    tu_q = p.bien_doi_truy_van(d["tieu_de"])
    kh, lq, m1, m2 = ck.chuan_bi(p.tu_kho, p.tu_vung, tu_q, d["nhan_kho"], d["nhan_q"], d["k1b"])
    lsa, Aq = LSA.hoc(trong_so_tf_idf(m1.X, m1.idf ** 2), kb.K, thuat_toan="S4"), trong_so_tf_idf(dem_tf(tu_q, m1.chi_so, len(m1.tu_vung)), m1.idf ** 2)
    L, B, rong = chuan_hoa_min_max(lsa.diem(Aq)), chuan_hoa_min_max(m2.diem(m2.bien_doi_truy_van(tu_q))), lsa.truy_van_rong(Aq) & truy_van_rong(m2, tu_q)
    xep = {a: top_k(ket_hop_tuyen_tinh(L, B, a, da_chuan_hoa=True), 100, kh) for a in {DAU, *CAC_SAU}}
    goc = ev.chi_so(xep[DAU], lq, rong)
    ra = {"mo_ta": "Truy vấn phát triển, mô tả; chênh so với H4, CI 95% bootstrap theo cụm tạp chí", "dau": DAU, "theo_sau": {}}
    for a in CAC_SAU:
        x = ev.chi_so(ghep(xep[DAU][:, :SO_DAU], xep[a]), lq, rong)
        mot = ev.chi_so(xep[a], lq, rong)
        q = ev.bootstrap_cum(x["R@100"] - goc["R@100"], d["nhan_q"])
        ra["theo_sau"][str(a)] = {"nDCG@10": round(float(x["nDCG@10"].mean()), 4), "R@100": round(float(x["R@100"].mean()), 4), "chenh_R@100": round(float((x["R@100"] - goc["R@100"]).mean()), 4),
                                  "ci": [round(q["duoi"], 4), round(q["tren"], 4)], "mot_tang": {s: round(float(mot[s].mean()), 4) for s in kb.CHI_SO}}
    print(t, ra["theo_sau"])
    kb.xn.ghi_json(f"results/xac_nhan/hai_tang_{t}.json", ra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", choices=("chinh", "mo_rong"), required=True)
    main(ap.parse_args().tap)
