"""Khảo sát phụ: H1, H2 với α ∈ {0,5; 0,6; …; 1,0} (ngoài lưới α ≤ 0,5 của đề cương mục 4.6).

Lý do: ở lần quét chính (``quet_phat_trien.json``), cấu hình H2 chọn được nằm ở biên α = 0,5 của lưới, và
R@100 vẫn tăng theo α. Khảo sát này chỉ mô tả xu hướng ngoài biên; **không tham gia chọn cấu hình** (lưới
và quy tắc chọn giữ nguyên như đề cương). α = 1 phải cho đúng L1 (kiểm tra kèm).

Cùng dữ liệu, tiền xử lý (tiêu đề kèm tóm tắt, ngưỡng 50%), :math:`(k_1,b)` đã chọn, SVD (S2, seed 0,
:math:`k_{\\max}` = 800) như phần ``quet`` của ``_ket_hop.py``; chỉ truy vấn phát triển; nhãn sau gộp.
So sánh (chưa Holm): H2 tốt nhất theo R@100 ở α > 0,5 (trong các cấu hình đạt ngưỡng nDCG@10) − H2 đã chọn.

Chạy: ``docker compose run --rm lab python results/ket_hop/_khao_sat_alpha.py``. Ghi
``results/ket_hop/khao_sat_alpha.json``.
"""
import importlib.util
import json
import sys
import time

sys.path.insert(0, ".")
from src import evaluation as ev  # noqa: E402
from src.retrieval import chon_cau_hinh  # noqa: E402

_spec = importlib.util.spec_from_file_location("kh", "results/ket_hop/_ket_hop.py")
kh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kh)

CAC_ALPHA_PHU = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def main():
    t0 = time.time()
    with open("results/ket_hop/quet_phat_trien.json", encoding="utf8") as g:
        quet = json.load(g)
    docs = kh.dt.doc_ban_ghi(kh.dt.DOCS)
    bang = ev.doc_bang_gop_tap_chi()
    ra = {"may": kh.d11.thong_tin_may(), "cac_alpha": list(CAC_ALPHA_PHU), "cac_k": list(kh.CAC_K),
          "ghi_chu": "khảo sát phụ, không tham gia chọn cấu hình; p chưa hiệu chỉnh Holm"}
    for t, v in kh.doc_v2(docs, "phat_trien"):
        nhan_q = ev.nhan_danh_gia(v["tc_q"], bang)
        p = kh.tien_xu_ly(v, "tieu_de_tom_tat", kh.NGUONG_TT)
        q = quet["ket_qua"][t]
        k1b = (q["chon_bm25"]["k1"], q["chon_bm25"]["b"])
        r, cs = kh.quet_kho(p.tu_kho, p.tu_vung, p.bien_doi_truy_van([v["bai"][d].tieu_de for d in v["dq"]]),
                            kh.kho_sau_7(p, v, bang), nhan_q, f"{t}/alpha_phu", chi_h2_alpha=CAC_ALPHA_PHU,
                            k1b=k1b, luoi_bm25=False, co_h1=True, co_h3=False)
        h2_chon = q["chon"]["H2"]
        # Tái lập: T2 và H2 ở α = 0,5 phải trùng lần quét chính.
        tai_lap = {"T2": {c: kh.r4(r["T2"][c] - q["T2"][c]) for c in ("nDCG@10", "R@100")},
                   "H2_a0.5": {f"k{x['k']}": kh.r4(x["R@100"] - next(y["R@100"] for y in q["luoi_H2"]
                                                                   if y["k"] == x["k"] and y["alpha"] == 0.5))
                               for x in r["luoi_H2"] if x["alpha"] == 0.5}}
        # α = 1 phải cho đúng L1.
        a1 = {f"k{k}": int(sum((cs[f"H2_k{k}_a1.0"][c] != cs[f"L1_k{k}"][c]).sum() for c in ev.TEN_CHI_SO))
              for k in kh.CAC_K}
        # Số đầy đủ (không làm tròn) cho quy tắc chọn; json chỉ ghi số đã làm tròn.
        bang_h2 = {(k, a): ev.trung_binh(cs[f"H2_k{k}_a{kh.ten_a(a)}"]) for k in kh.CAC_K
                   for a in CAC_ALPHA_PHU if a > 0.5}
        tot = chon_cau_hinh(bang_h2, ev.trung_binh(cs["T2"])["nDCG@10"])
        so = {}
        if tot["chon"] is not None:
            k, a = tot["chon"]
            ma = f"H2_k{k}_a{kh.ten_a(a)}"
            ma_chon = f"H2_k{h2_chon['k']}_a{kh.ten_a(h2_chon['alpha'])}"
            so[f"{ma}_tru_{ma_chon}"] = kh.ss(cs[ma], cs[ma_chon], nhan_q)
            so[f"{ma}_tru_T2"] = kh.ss(cs[ma], cs["T2"], nhan_q)
        ra[t] = {"k1b": list(k1b), "T2": r["T2"], "L1": {f"k{k}": r[f"L1_k{k}"] for k in kh.CAC_K},
                 "luoi_H2": r["luoi_H2"], "luoi_H1": r["luoi_H1"], "h2_da_chon": h2_chon,
                 "tot_nhat_alpha_tren_0_5": {"chon": tot["chon"], "so_cau_hinh_dat": tot["so_cau_hinh_dat"],
                                             **(kh.lam_tron(bang_h2[tot["chon"]]) if tot["chon"] else {})},
                 "tai_lap_so_voi_quet": tai_lap, "alpha_1_khac_L1_so_phan_tu": a1, "so_sanh": so,
                 "svd": r["svd"]}
        print(t, json.dumps({x: ra[t][x] for x in ("tot_nhat_alpha_tren_0_5", "tai_lap_so_voi_quet",
                                                   "alpha_1_khac_L1_so_phan_tu")}, ensure_ascii=False), flush=True)
    ra["thoi_gian_s"] = round(time.time() - t0, 1)
    kh.ghi_json("khao_sat_alpha.json", ra)
    print("xong", ra["thoi_gian_s"], "s")


if __name__ == "__main__":
    main()
