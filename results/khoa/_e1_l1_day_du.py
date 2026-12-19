"""E1, L1 theo k với trung bình đầy đủ (float64): kiểm lại lựa chọn k khi bản làm tròn 4 chữ số hoà nhau.

``results/ket_hop/e1_phat_trien.json`` ghi trung bình làm tròn 4 chữ số; ở tập chính, chế độ tiêu đề kèm tóm tắt,
L1 k = 100 và k = 300 cùng hiện 0,1946. Lựa chọn thật trong ``_ket_hop.py`` so trên số đầy đủ (nDCG@10, rồi R@100,
rồi k nhỏ hơn). Script này dựng lại đúng kho E1 (tài liệu còn lại sau bước 7 ở cả hai chế độ, như ``_ket_hop.e1``),
tính L1 ở mọi k và ghi trung bình đầy đủ cùng chênh k100 − k300 theo từng truy vấn, rồi áp lại quy tắc.
Chỉ dùng truy vấn phát triển; không chọn lại gì: chỉ kiểm lựa chọn đã khoá.

Ghi ``results/khoa/e1_l1_day_du.json`` và ``results/khoa/e1_l1_theo_truy_van_<tập>_<chế độ>.csv``.
"""
import csv
import importlib.util
import json
import sys

sys.path.insert(0, ".")
from src import evaluation as ev  # noqa: E402
from src.weighting import TfIdf  # noqa: E402


def _nap(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kh = _nap("kh13", "results/ket_hop/_ket_hop.py")
l1 = kh.l1


def main():
    docs = kh.dt.doc_ban_ghi(kh.dt.DOCS)
    bang = ev.doc_bang_gop_tap_chi()
    with open("results/ket_hop/e1_phat_trien.json", encoding="utf8") as g:
        e1 = json.load(g)["ket_qua"]
    ra = {}
    for t, v in kh.doc_v2(docs, "phat_trien"):
        nhan_q = ev.nhan_danh_gia(v["tc_q"], bang)
        p = {"tieu_de": kh.tien_xu_ly(v, "tieu_de", kh.NGUONG_TD),
             "tieu_de_tom_tat": kh.tien_xu_ly(v, "tieu_de_tom_tat", kh.NGUONG_TT)}
        chung = p["tieu_de"].giu & p["tieu_de_tom_tat"].giu
        tc_kho = ev.nhan_danh_gia([v["bai"][d].tap_chi for d, g in zip(v["kho"], chung) if g], bang)
        td_q = [v["bai"][d].tieu_de for d in v["dq"]]
        ra[t] = {"so_tai_lieu_chung": int(chung.sum())}
        for cd, pc in p.items():
            tu_kho, tu_q = kh._loc(pc, chung), pc.bien_doi_truy_van(td_q)
            k_hh = ev.khoa_hoa_ngau_nhien(len(tu_kho))
            lq = ev.ma_tran_lien_quan(nhan_q, tc_kho)
            m1 = TfIdf().hoc(tu_kho, pc.tu_vung)
            Aq = m1.bien_doi_truy_van(tu_q)
            lsa, _ = l1.svd_lsa(m1.A)
            cs = {}
            for k in l1.CAC_K:
                c = lsa.cat(k)
                cs[k] = kh.cham(c.diem(Aq), lq, c.truy_van_rong(Aq), k_hh)
            del lsa
            d = {k: kh.tbd(cs[k]) for k in l1.CAC_K}
            k_chon = max(sorted(d), key=lambda k: (d[k]["nDCG@10"], d[k]["R@100"], -k))
            xep = sorted(l1.CAC_K, key=lambda k: (-d[k]["nDCG@10"], -d[k]["R@100"], k))
            ra[t][cd] = {"L1_day_du": {str(k): d[k] for k in l1.CAC_K}, "k_chon_ap_lai": k_chon,
                         "k_chon_da_khoa": e1[t][cd]["L1_chon"]["k"], "khop": k_chon == e1[t][cd]["L1_chon"]["k"],
                         "thu_tu": xep, "chenh_nDCG@10_hang_1_tru_hang_2": d[xep[0]]["nDCG@10"] - d[xep[1]]["nDCG@10"],
                         "lam_tron_khop_json": all(kh.tb(cs[k]) == {x: e1[t][cd][f"L1_k{k}"][x] for x in ev.TEN_CHI_SO}
                                                   for k in l1.CAC_K)}
            with open(f"results/khoa/e1_l1_theo_truy_van_{t}_{cd}.csv", "w", encoding="utf8", newline="") as g:
                w = csv.writer(g, lineterminator="\n")
                w.writerow(["doi", "tap_chi"] + [f"L1_k{k}_nDCG@10" for k in l1.CAC_K])
                for i, (dd, j) in enumerate(zip(v["dq"], v["tc_q"])):
                    w.writerow([dd, j] + [repr(float(cs[k]["nDCG@10"][i])) for k in l1.CAC_K])
            print(t, cd, "k chọn", k_chon, json.dumps({k: d[k]["nDCG@10"] for k in l1.CAC_K}), flush=True)
    with open("results/khoa/e1_l1_day_du.json", "w", encoding="utf8", newline="\n") as g:
        json.dump({"ghi_chu": "trung bình đầy đủ (float64) của L1 trong E1, truy vấn phát triển; chỉ kiểm lựa chọn "
                              "đã khoá, không chọn lại", "ket_qua": ra}, g, ensure_ascii=False, indent=1)
        g.write("\n")


if __name__ == "__main__":
    main()
