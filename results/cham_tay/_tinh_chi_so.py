"""Tính nDCG@10 và P@10 của T2, L1, H2 từ nhãn chấm tay lần 1 (đề cương 5.4; ``src.cham_tay``).

Đầu vào (ngoài repo, do ``_chuan_bi_cham_tay.py`` tạo): file chấm đã điền cột ``nhan`` (0/1/2),
``an/anh_xa_lan1.csv`` (stt → mã truy vấn, DOI) và ``an/top10_lan1.json`` (top 10 của từng phương pháp; thư mục
``an/`` không mở khi chấm). File chấm có thể dùng dấu ``,`` hoặc ``;`` (Excel vùng vi-VN), phải là UTF-8. Script kiểm
file chấm khớp ánh xạ (cùng tập stt, cùng mã truy vấn), mọi cặp có nhãn hợp lệ, rồi ghi vào ``--ra``:

- ``chi_so_lan1.json``: trung bình trên đủ 6 truy vấn của ``configs/truy_van_cham_tay.csv`` (truy vấn không có kết
  quả với một phương pháp tính 0); nDCG@10 (độ lợi 0, 1, 2; IDCG từ pool của truy vấn) và P@10 (nhãn ≥ 1) theo truy vấn và
  trung bình; phân bố nhãn; số cặp mỗi phương pháp có nhãn 2.
- ``nhan_lan1.csv``: ``ma_truy_van, doi, nhan`` sắp theo (mã, DOI) – không có văn bản, đưa vào repo được.

Chỉ 6 truy vấn và một người chấm: kết quả mang tính bổ sung, không kiểm định.

Chạy (sau khi chấm xong): ``docker compose run --rm lab python results/cham_tay/_tinh_chi_so.py``.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

sys.path.insert(0, ".")
from src import cham_tay as ct  # noqa: E402

PP = ("T2", "L1", "H2")
AN = "an"                                   # thư mục con chứa file ánh xạ, không mở khi chấm
TRUY_VAN = "configs/truy_van_cham_tay.csv"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--thu-muc", default="/data/tom_tat/cham_tay")
    ap.add_argument("--nhan", default=None, help="file chấm đã điền (mặc định <thu-muc>/cham_tay_lan1.csv)")
    ap.add_argument("--ra", default="results/cham_tay")
    a = ap.parse_args()
    f_nhan = a.nhan or os.path.join(a.thu_muc, "cham_tay_lan1.csv")
    nhan_stt = ct.doc_nhan(f_nhan)
    with open(os.path.join(a.thu_muc, AN, "anh_xa_lan1.csv"), encoding="utf-8", newline="") as g:
        ax = {int(h["stt"]): h for h in csv.DictReader(g)}
    ma_file = {int(h["stt"]): h["ma_truy_van"] for h in ct.doc_csv_cham(f_nhan)}
    if set(nhan_stt) != set(ax) or any(ma_file[s] != ax[s]["ma_truy_van"] for s in ax):
        raise SystemExit("file chấm không khớp file ánh xạ (stt hoặc mã truy vấn)")
    with open(os.path.join(a.thu_muc, AN, "top10_lan1.json"), encoding="utf-8") as g:
        top = json.load(g)
    with open(TRUY_VAN, encoding="utf8", newline="") as g:
        cac_q = [h["ma"] for h in csv.DictReader(g)]
    nhan = {(ax[s]["ma_truy_van"], ax[s]["doi"]): n for s, n in nhan_stt.items()}
    r = ct.chi_so_cham_tay(top, nhan, cac_truy_van=cac_q, cac_phuong_phap=PP)
    r["phan_bo_nhan"] = {str(k): v for k, v in sorted(Counter(nhan.values()).items())}
    r["phan_bo_nhan_theo_truy_van"] = {ma: {str(k): v for k, v in sorted(Counter(
        n for (m, _), n in nhan.items() if m == ma).items())} for ma in cac_q}
    r["so_cap"] = len(nhan)
    r["ghi_chu"] = ("6 truy vấn, một người chấm, lần chấm đầu; nDCG@10 độ lợi 0/1/2, IDCG từ pool ba phương pháp; "
                    "P@10 tính nhãn ≥ 1; kết quả bổ sung, không kiểm định")
    os.makedirs(a.ra, exist_ok=True)
    with open(os.path.join(a.ra, "chi_so_lan1.json"), "w", encoding="utf8", newline="\n") as g:
        json.dump(r, g, ensure_ascii=False, indent=1)
        g.write("\n")
    with open(os.path.join(a.ra, "nhan_lan1.csv"), "w", encoding="utf8", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["ma_truy_van", "doi", "nhan"])
        w.writerows([m, d, n] for (m, d), n in sorted(nhan.items()))
    for pp in PP:
        print(pp, {k: round(x, 4) for k, x in r["trung_binh"][pp].items()})
    print("phân bố nhãn:", r["phan_bo_nhan"])


if __name__ == "__main__":
    main()
