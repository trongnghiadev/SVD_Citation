"""Lập kho thứ ba: các tạp chí có từ 10 bài, KHÔNG thuộc tập mở rộng (nên cũng không thuộc tập chính).

    python results/kho_ba/_lap_kho.py            ghi truy_van.csv, tap_chi.csv, kho.json
    python results/kho_ba/_lap_kho.py --kiem     lập lại trong bộ nhớ và so với ba file đã ghi

Cùng phễu lọc dữ liệu với hai tập cũ (``src/data.py``). Khác ở hai chỗ: ngưỡng 10 bài thay vì 20, và tên tạp chí được so
sau khi chuẩn hoá (chữ thường, bỏ dấu câu, "&" thành "and", bỏ "the" ở đầu) để hai cách viết của một tạp chí không thành
hai nhãn, và để tạp chí của tập mở rộng không lọt vào dưới tên khác. Không tính điểm tìm kiếm nào.
"""
import collections
import csv
import hashlib
import io
import json
import re
import sys
import unicodedata

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402

THU_MUC = "results/kho_ba"
SEED, IT_NHAT_BAI, SO_TRUY_VAN = 20270102, 10, 2


def khoa_ten(ten):
    """Tên tạp chí sau chuẩn hoá, chỉ để so hai tên có phải một tạp chí."""
    s = unicodedata.normalize("NFKD", ten).encode("ascii", "ignore").decode().casefold().replace("&", " and ")
    return re.sub(r"^the ", "", " ".join(re.sub(r"[^a-z0-9]+", " ", s).split()))


def lap():
    """Trả (bài của kho thứ ba {doi: Bai}, nhãn {doi: khoá tên}, truy vấn đã sắp, tên hiển thị của mỗi nhãn)."""
    docs = dt.doc_ban_ghi(dt.DOCS)
    _, co, _ = dt.pheu_loc(docs, dt.doc_so_tu_tom_tat(dt.TOM_TAT))
    bang, rong = ev.doc_bang_gop_tap_chi(), dt.tao_hai_tap(co)["mo_rong"]["bai"]
    cu = {khoa_ten(x) for b in rong for x in (b.tap_chi, bang.get(b.tap_chi, b.tap_chi))} | {khoa_ten(x) for cap in bang.items() for x in cap}
    theo = collections.defaultdict(list)
    for b in sorted(co, key=lambda b: b.doi):
        k = khoa_ten(bang.get(b.tap_chi, b.tap_chi))
        if k and k not in cu:
            theo[k].append(b)
    theo = {k: v for k, v in sorted(theo.items()) if len(v) >= IT_NHAT_BAI}
    bai, nhan = {b.doi: b for v in theo.values() for b in v}, {b.doi: k for k, v in theo.items() for b in v}
    if set(bai) & {b.doi for b in rong}:
        raise SystemExit("kho thứ ba có bài của tập mở rộng")
    r = np.random.default_rng(SEED)
    q = sorted(v[i].doi for v in theo.values() for i in r.permutation(len(v))[:SO_TRUY_VAN])
    ten = {k: collections.Counter(b.tap_chi for b in v).most_common(1)[0][0] for k, v in theo.items()}
    return bai, nhan, q, ten


def chuoi_csv(dau, hang):
    g = io.StringIO()
    w = csv.writer(g, lineterminator="\n")
    w.writerow(dau)
    w.writerows(hang)
    return g.getvalue()


def main():
    bai, nhan, q, ten = lap()
    dem = collections.Counter(nhan.values())
    so = {"so_bai": len(bai), "so_tap_chi": len(dem), "so_truy_van": len(q), "so_bai_kho": len(bai) - len(q), "bai_moi_tap_chi": [min(dem.values()), max(dem.values())],
          "sha256_danh_sach_bai": hashlib.sha256("\n".join(f"{d}\t{nhan[d]}" for d in sorted(bai)).encode()).hexdigest()}
    print(so)
    ra = {"truy_van.csv": chuoi_csv(["doi", "nam", "nhan"], [(d, bai[d].nam[:4], nhan[d]) for d in q]),
          "tap_chi.csv": chuoi_csv(["nhan", "ten", "so_bai"], [(k, ten[k], dem[k]) for k in sorted(dem)]),
          "kho.json": json.dumps(so, ensure_ascii=False, indent=1) + "\n"}
    for f, s in ra.items():
        if "--kiem" in sys.argv:
            with open(f"{THU_MUC}/{f}", encoding="utf8", newline="") as g:
                if g.read().replace("\r\n", "\n") != s:
                    raise SystemExit(f"{f} khác bản lập lại")
        else:
            with open(f"{THU_MUC}/{f}", "w", encoding="utf8", newline="") as g:
                g.write(s)
    print("khớp" if "--kiem" in sys.argv else "đã ghi")


if __name__ == "__main__":
    main()
