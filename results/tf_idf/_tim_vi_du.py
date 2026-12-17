"""Tìm 3 tiêu đề ngắn trong KHO tập chính (không lấy truy vấn phát triển hay kiểm thử) cho ví dụ tính tay.

Tiêu chí: mỗi tiêu đề còn 3–5 từ sau bước 1–5 (chế độ chỉ tiêu đề); một tiêu đề có từ lặp (tf = 2);
một từ có ở cả 3 tiêu đề (df = 3, idf = 0), một từ có ở đúng 2 tiêu đề (df = 2). Chọn theo thứ tự DOI,
lấy bộ đầu tiên thoả mãn, để kết quả tái lập được. Chỉ in tiêu đề, không đọc tóm tắt.
Chạy: docker compose run --rm lab python results/tf_idf/_tim_vi_du.py
"""
import sys
from collections import Counter, defaultdict
sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import preprocess as pp  # noqa: E402


def main():
    docs = dt.doc_ban_ghi(dt.DOCS)
    so_tu = dt.doc_so_tu_tom_tat(dt.TOM_TAT)
    _, co, _ = dt.pheu_loc(docs, so_tu)
    hai = dt.tao_hai_tap(co)
    q = dt.doc_truy_van_csv("configs/truy_van_chinh_v2.csv")
    kho = sorted((b for b in hai["chinh"]["bai"] if b.doi not in q["phat_trien"] | q["kiem_thu"]), key=lambda b: b.doi)
    tu = {b.doi: pp.tien_xu_ly(b.tieu_de) for b in kho}
    ngan = {d: x for d, x in tu.items() if 3 <= len(x) <= 5}
    co_tu = defaultdict(list)
    for d, x in ngan.items():
        for w in sorted(set(x)):
            co_tu[w].append(d)
    lap = [d for d, x in ngan.items() if max(Counter(x).values()) == 2]
    print("kho", len(kho), "ngan", len(ngan), "co tu lap", len(lap))
    tim = 0
    for d1 in lap:
        for a in sorted(set(ngan[d1])):
            for d2 in co_tu[a]:
                if d2 == d1:
                    continue
                for d3 in co_tu[a]:
                    if d3 <= d2 or d3 == d1:
                        continue
                    s1, s2, s3 = set(ngan[d1]), set(ngan[d2]), set(ngan[d3])
                    chung3 = s1 & s2 & s3
                    chung2 = ((s1 & s2) | (s1 & s3) | (s2 & s3)) - chung3
                    if len(chung3) == 1 and len(chung2) == 1:
                        for d in (d1, d2, d3):
                            print(d, "|", next(b.tieu_de for b in kho if b.doi == d), "|", ngan[d])
                        print("---")
                        tim += 1
                        if tim >= 8:
                            return


if __name__ == "__main__":
    main()
