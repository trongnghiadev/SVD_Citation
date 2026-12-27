"""Chọn ba truy vấn trình diễn cho demo (checklist ngày 19): LSA giúp ích, BM25 tốt hơn, LSA sai.

Chỉ dùng ba nguồn, **không nguồn nào thuộc tập kiểm thử**:

A. Sáu câu chấm tay (``configs/truy_van_cham_tay.csv``), căn cứ là nhãn 0/1/2 của lần chấm 1
   (``results/cham_tay/nhan_lan1.csv``, chỉ số ở ``chi_so_lan1.json``). CA2 không có trong lần chấm nên chỉ đếm số
   bài đã có nhãn.
B. 1.000 truy vấn phát triển của tập mở rộng, căn cứ là nDCG@10 và P@10 theo nhãn tạp chí. Chỉ để xem mỗi tình huống
   phổ biến tới đâu (số câu L1 hơn T2, T2 hơn L1, L1 bằng 0 mà T2 dương).
C. Câu tự viết (``CAU_TU_VIET``), mỗi câu kèm một biểu thức nhận chủ đề viết **trước** khi xem kết quả. Một bài tính là
   đúng chủ đề khi tiêu đề hoặc tóm tắt đầy đủ khớp biểu thức. Quy tắc này máy đếm được và ai cũng kiểm lại được, nhưng
   thiên về bài có đúng từ, nên có thêm từ đồng nghĩa trong biểu thức và phải đọc lại tiêu đề của các bài bị loại.

D. Với ba câu được chọn: df, idf của từng từ và độ dài :math:`\\|u_i\\|` của hàng tương ứng trong :math:`U_k`. Vector đơn
   vị của từ :math:`i` chiếu lên không gian LSA có độ dài đúng bằng :math:`\\|u_i\\|\\le1`; càng nhỏ thì từ càng bị mất khi
   giảm chiều.

E. Kiểm lại sau khi đã chọn (hậu kiểm) câu "malaria vaccine": biểu thức ở C chỉ đòi bài nói về sốt rét, nên đếm thêm số
   bài nói về vắc-xin và số bài nói về cả hai. Phần này không dùng để chọn, chỉ để không nói quá về ví dụ.

Ghi ``results/demo/chon_truy_van.json`` (câu, chỉ số, số bài; không có tiêu đề hay tóm tắt). Tiêu đề các bài top 10 của
nguồn C in ra ``--ra-van-ban`` (ngoài repo) để đọc kiểm.
Chạy: ``docker compose run --rm lab python results/demo/_chon_truy_van.py``.
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, ".")
from src import demo as dm  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src.retrieval import top_k  # noqa: E402

# (câu, biểu thức nhận chủ đề, tình huống dự kiến). Viết trước khi chạy.
CAU_TU_VIET = [
    ("whale song", r"\bwhale|\bcetacea|\bdolphin|\bhumpback", "LSA sai: từ hiếm"),
    ("honey bee navigation", r"\bhoney ?-?bee|\bapis\b|\bbees?\b|\bforag", "LSA sai: từ hiếm"),
    ("chess players", r"\bchess\b", "LSA sai: từ hiếm"),
    ("mercury poisoning", r"\bmercury\b|\bmethylmercury|\bHg\b", "LSA sai: từ hiếm"),
    ("volcano eruption", r"\bvolcan|\beruption|\bmagma|\blava\b", "LSA sai: từ hiếm"),
    ("wine tasting", r"\bwines?\b|\bgrapes?\b|\bvineyard", "LSA sai: từ hiếm"),
    ("malaria vaccine", r"\bmalaria|\bplasmodium", "LSA sai: từ hiếm"),
    ("coffee consumption", r"\bcoffee|\bcaffein", "LSA sai: từ hiếm"),
    ("polar bear habitat", r"\bpolar bear|\bursus", "LSA sai: từ hiếm"),
    ("computer virus", r"\bcomputer virus|\bmalware|\bcomputer security|\bworms?\b", "LSA sai: từ nhiều nghĩa"),
    ("cancer drugs", r"\bcancer|\btumou?r|\bcarcinoma|\bantineoplastic|\bchemotherap|\bleuk", "LSA giúp ích: đồng nghĩa"),
    ("kidney failure", r"\bkidney|\brenal|\bdialysis|\bneph", "LSA giúp ích: đồng nghĩa"),
]
HAU_KIEM = ("malaria vaccine", r"\bmalaria|\bplasmodium", r"vaccin|immuni[sz]ation")
MA = dm.PHUONG_PHAP


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tap", choices=("phat_trien",), default="phat_trien")
    ap.add_argument("--ra", default="results/demo/chon_truy_van.json")
    ap.add_argument("--ra-van-ban", default="/data/tom_tat/demo/chon_truy_van_tieu_de.txt")
    a = ap.parse_args()
    with open(dm.KHOA, encoding="utf8") as g:
        khoa = json.load(g)
    mh = dm.nap_du_lieu(os.path.join(dm.THU_MUC_DEMO, "mo_rong"))
    p, bai, kho, tt, dq = dm.doc_kho(khoa, "mo_rong")
    assert [d for d, g in zip(kho, p.giu) if g] == mh.doi
    ra = {"ghi_chu": "ví dụ minh hoạ được chọn có chủ ý, không phải bằng chứng thống kê", "tap": a.tap}

    # A. Sáu câu chấm tay.
    with open("results/cham_tay/nhan_lan1.csv", encoding="utf8", newline="") as g:
        nhan = {(x["ma_truy_van"], x["doi"]): int(x["nhan"]) for x in csv.DictReader(g)}
    with open("configs/truy_van_cham_tay.csv", encoding="utf8", newline="") as g:
        tv = list(csv.DictReader(g))
    with open("results/cham_tay/chi_so_lan1.json", encoding="utf8") as g:
        chi_so_ct = json.load(g)["theo_truy_van"]
    A = {}
    for x in tv:
        kq = dm.tim(mh, x["truy_van"])
        o = {"cau": x["truy_van"], "tu_dung": kq.tu_trong_tu_vung, "tu_ngoai_tu_vung": kq.tu_ngoai_tu_vung}
        for ma in MA:
            g = [nhan.get((x["ma"], mh.doi[r["chi_so"]])) for r in kq.ket_qua[ma]]
            o[ma] = {"nhan_theo_hang": g, "so_bai_lien_quan": sum(v is not None and v >= 1 for v in g),
                     "so_bai_chua_co_nhan": sum(v is None for v in g),
                     "so_bai_khong_tu_trung": sum(not r["tu_trung"] for r in kq.ket_qua[ma]),
                     "lien_quan_khong_tu_trung": sum(v is not None and v >= 1 and not r["tu_trung"]
                                                     for v, r in zip(g, kq.ket_qua[ma]))}
            if ma in chi_so_ct[x["ma"]]:
                o[ma].update({t: round(chi_so_ct[x["ma"]][ma][t], 4) for t in ("P@10", "nDCG@10")})
                assert o[ma]["so_bai_lien_quan"] == round(10 * o[ma]["P@10"]), "demo khác danh sách đã chấm tay"
        A[x["ma"]] = o
    ra["A_cham_tay"] = A

    # B. Truy vấn phát triển: tần suất của từng tình huống.
    bang = ev.doc_bang_gop_tap_chi()
    lq = ev.ma_tran_lien_quan(ev.nhan_danh_gia([bai[d].tap_chi for d in dq], bang),
                              ev.nhan_danh_gia([bai[d].tap_chi for d in mh.doi], bang))
    tu = [dm.tach_tu_truy_van(bai[d].tieu_de, mh.m1.chi_so)[1] for d in dq]
    cs = {ma: [] for ma in MA}
    for i in range(0, len(dq), 250):
        D = dm.diem_bon_phuong_phap(mh, tu[i:i + 250])
        for ma in MA:
            cs[ma].append(ev.chi_so(top_k(D[ma][0], 100, mh.khoa_hoa), lq[i:i + 250], D[ma][1])["nDCG@10"])
    cs = {ma: np.concatenate(v) for ma, v in cs.items()}
    t2, l1 = cs["T2"], cs["L1"]
    ra["B_phat_trien"] = {"so_cau": len(dq), "chi_so": "nDCG@10, nhãn tạp chí",
                          "L1_hon_T2": int((l1 > t2).sum()), "T2_hon_L1": int((t2 > l1).sum()),
                          "bang_nhau": int((t2 == l1).sum()),
                          "L1_bang_0_T2_duong": int(((l1 == 0) & (t2 > 0)).sum()),
                          "T2_bang_0_L1_duong": int(((t2 == 0) & (l1 > 0)).sum())}

    # C. Câu tự viết.
    C, vb = [], []
    for cau, bt, y in CAU_TU_VIET:
        kq = dm.tim(mh, cau)
        o = {"cau": cau, "bieu_thuc_chu_de": bt, "du_kien": y, "tu_dung": kq.tu_trong_tu_vung,
             "tu_ngoai_tu_vung": kq.tu_ngoai_tu_vung}
        mau = re.compile(bt, re.IGNORECASE)
        dung = np.array([bool(mau.search(bai[d].tieu_de + " \n " + (tt.get(d) or ""))) for d in mh.doi])
        o["so_bai_dung_chu_de_trong_kho"] = int(dung.sum())
        vb.append(f"\n##### {cau}   [{bt}]   trong kho: {int(dung.sum())}   từ: {kq.tu_trong_tu_vung}")
        for ma in MA:
            r = kq.ket_qua[ma]
            o[ma] = {"so_bai": len(r), "dung_chu_de": int(sum(dung[x["chi_so"]] for x in r)),
                     "khong_tu_trung": sum(not x["tu_trung"] for x in r)}
            vb.append(f"--- {ma}: {o[ma]}")
            for x in r:
                t = mh.tai_lieu[x["chi_so"]]
                vb.append(f"  {x['hang']:2d} {'D' if dung[x['chi_so']] else '-'} {','.join(x['tu_trung']) or '(không)'} | "
                          f"{t['tieu_de'][:110]} | {t['tap_chi'][:40]}")
        C.append(o)
    ra["C_tu_viet"] = C

    # E. Hậu kiểm: mỗi vế của câu "malaria vaccine" và cả hai vế.
    cau, bt1, bt2 = HAU_KIEM
    ve = [np.array([bool(re.search(bt, bai[d].tieu_de + " \n " + (tt.get(d) or ""), re.IGNORECASE)) for d in mh.doi])
          for bt in (bt1, bt2)]
    ve.append(ve[0] & ve[1])
    kq = dm.tim(mh, cau)
    ra["E_hau_kiem"] = {
        "cau": cau, "bieu_thuc": [bt1, bt2], "thu_tu_so": ["sốt rét", "vắc-xin", "cả hai"],
        "trong_kho": [int(v.sum()) for v in ve],
        **{ma: {"trong_top10": [int(sum(v[x["chi_so"]] for x in kq.ket_qua[ma])) for v in ve],
                "hang_ca_hai": [x["hang"] for x in kq.ket_qua[ma] if ve[2][x["chi_so"]]]} for ma in MA}}

    # D. Từ của ba câu được chọn.
    ra["D_da_chon"] = [
        {"ma": x["ma"], "cau": x["cau"],
         "tu": {w: {"df": int(mh.m1.df[i]), "idf": round(float(mh.m1.idf[i]), 3),
                    "do_dai_u_L1": round(float(np.linalg.norm(mh.lsa_l1.U[i])), 3),
                    "do_dai_u_H2": round(float(np.linalg.norm(mh.lsa_h2.U[i])), 3)}
                for w in dm.tach_tu_truy_van(x["cau"], mh.m1.chi_so)[1] for i in (mh.m1.chi_so[w],)}}
        for x in dm.TRUY_VAN_TRINH_DIEN]
    with open(a.ra, "w", encoding="utf-8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    with open(a.ra_van_ban, "w", encoding="utf-8", newline="\n") as g:
        g.write("\n".join(vb) + "\n")
    for m, o in A.items():
        print(m, o["cau"], {ma: (o[ma]["nhan_theo_hang"], o[ma]["so_bai_khong_tu_trung"],
                                 o[ma]["lien_quan_khong_tu_trung"]) for ma in MA})
    print(ra["B_phat_trien"])
    print(json.dumps(ra["D_da_chon"], ensure_ascii=False))
    print(json.dumps(ra["E_hau_kiem"], ensure_ascii=False))
    for o in C:
        print(o["cau"], o["tu_dung"], o["tu_ngoai_tu_vung"], "kho", o["so_bai_dung_chu_de_trong_kho"],
              {ma: (o[ma]["dung_chu_de"], o[ma]["so_bai"], o[ma]["khong_tu_trung"]) for ma in MA})


if __name__ == "__main__":
    main()
