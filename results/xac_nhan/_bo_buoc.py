"""Bỏ từng bước xử lý văn bản khi ma trận là tf×idf (p = 1) và tf×idf² (p = 2): bước nào còn cần?

    python results/xac_nhan/_bo_buoc.py --tap chinh      # ghi bo_buoc_chinh.json

Chỉ truy vấn **phát triển**, mô tả. Mỗi biến thể đổi đúng một điều so với quy trình 7 bước đã khoá, dựng lại từ vựng, ma trận và
SVD (*k* = 100, ARPACK). Kết hợp với BM25 dùng α = 0,5 và tham số BM25 đã khoá.
"""
import argparse
import importlib.util
import sys

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.weighting import dem_tf, trong_so_tf_idf  # noqa: E402

GOC = "đủ 7 bước"
BIEN_THE = {GOC: {}, "không lọc từ phổ biến": {"tu_dung": frozenset(), "ti_le_df_toi_da": 1.0}, "không stemming": {"stem": False},
            "bỏ từ có trong hơn 10% bài": {"ti_le_df_toi_da": 0.1}, "bỏ từ có trong dưới 10 bài": {"df_toi_thieu": 10}}


def main(t):
    spec = importlib.util.spec_from_file_location("xn", "results/xac_nhan/_xac_nhan.py")
    xn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xn)
    ck, bang = xn.nap_ma_khoa(), ev.doc_bang_gop_tap_chi()
    c = xn.doc_json("configs/khoa.json")["cau_hinh"][t]
    v = dict(ck.kh.doc_v2(dt.doc_ban_ghi(dt.DOCS), "phat_trien"))[t]
    nhan_q = ev.nhan_danh_gia(v["tc_q"], bang)
    x, ra = {}, {"mo_ta": "Truy vấn phát triển, mô tả", "k": xn.K_COT, "bien_the": {}}
    for ten, kw in BIEN_THE.items():
        p = pp.TienXuLy("tieu_de_tom_tat", **{"ti_le_df_toi_da": ck.kh.NGUONG_TT, **kw})
        p.hoc([v["bai"][d].tieu_de for d in v["kho"]], [v["tt"][d] for d in v["kho"]])
        tu_q = p.bien_doi_truy_van([v["bai"][d].tieu_de for d in v["dq"]])
        kh, lq, m1, m2 = ck.chuan_bi(p.tu_kho, p.tu_vung, tu_q, ck.kh.kho_sau_7(p, v, bang), nhan_q, (c["T2"]["k1"], c["T2"]["b"]))
        S, r_bm = m2.diem(m2.bien_doi_truy_van(tu_q)), truy_van_rong(m2, tu_q)
        Bn, Xq = chuan_hoa_min_max(S), dem_tf(tu_q, m1.chi_so, len(m1.tu_vung))
        x[ten] = {"T2": ev.chi_so(top_k(S, 100, kh), lq, r_bm)}
        for mu in (1, 2):
            lsa, Aq = LSA.hoc(trong_so_tf_idf(m1.X, m1.idf ** mu), xn.K_COT, thuat_toan="S4"), trong_so_tf_idf(Xq, m1.idf ** mu)
            L, rong = lsa.diem(Aq), lsa.truy_van_rong(Aq)
            x[ten][f"LSA {mu}"] = ev.chi_so(top_k(L, 100, kh), lq, rong)
            x[ten][f"H {mu}"] = ev.chi_so(top_k(ket_hop_tuyen_tinh(chuan_hoa_min_max(L), Bn, xn.ALPHA, da_chuan_hoa=True), 100, kh), lq, rong & r_bm)
        r = {"so_tu": len(p.tu_vung), "so_tai_lieu": m1.n, "trung_binh": {m: [round(float(y[s].mean()), 4) for s in xn.CHI_SO] for m, y in x[ten].items()}, "chenh": {}}
        for m in x[ten]:
            r["chenh"][m] = {}
            for s in xn.CHI_SO:
                u = x[ten][m][s] - x[GOC][m][s]
                q = ev.bootstrap_cum(u, nhan_q)
                r["chenh"][m][s] = {"chenh": round(float(u.mean()), 4), "ci": [round(q["duoi"], 4), round(q["tren"], 4)]}
        ra["bien_the"][ten] = r
        print(t, ten, r["so_tu"], r["so_tai_lieu"], r["trung_binh"], flush=True)
        if ten == GOC:
            z = np.load(f"results/xac_nhan/pt_{t}_chinh.npz")
            lech = max(abs(r["trung_binh"][a][j] - round(float(z[f"{b}|tap_chi|{s}"].mean()), 4)) for a, b in (("T2", "T2"), ("LSA 2", "LB"), ("H 1", "H2"), ("H 2", "HB"))
                       for j, s in enumerate(xn.CHI_SO))
            if lech > 1.0001e-4:
                raise SystemExit(f"bản đủ 7 bước lệch số đã có {lech}")
    xn.ghi_json(f"results/xac_nhan/bo_buoc_{t}.json", ra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", choices=("chinh", "mo_rong"), required=True)
    main(ap.parse_args().tap)
