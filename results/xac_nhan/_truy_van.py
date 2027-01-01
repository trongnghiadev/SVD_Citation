"""Lập bộ truy vấn mới từ các bài KHÔNG có tóm tắt (nên chưa từng nằm trong kho, chưa từng làm truy vấn).

    python results/xac_nhan/_truy_van.py            ghi truy_van.csv và loai_tieu_de.csv
    python results/xac_nhan/_truy_van.py --kiem     lập lại trong bộ nhớ và so với hai file đã ghi

Chỉ đọc dữ liệu thư mục; không tính điểm tìm kiếm nào. Mọi bước là quy tắc viết sẵn, không chọn tay:
1. bài của tạp chí thuộc tập mở rộng, tóm tắt dưới 20 từ hoặc không có, không thuộc truy vấn nào đã dùng;
2. bỏ tiêu đề là đính chính, thư, điểm sách, thông báo (``BO_1``); còn từ 3 từ khác nhau sau tiền xử lý; từ năm 1950;
3. bốc ngẫu nhiên tối đa 8 bài mỗi tạp chí, seed cố định;
4. bỏ tiếp các tiêu đề tự nói rõ không phải bài nghiên cứu (``BO_2``), viết sau khi đọc hết danh sách ở bước 3, trước khi
   chấm; và tiêu đề trùng nguyên văn một bài trong kho. Không bốc bù.
"""
import collections
import csv
import io
import re
import sys

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402

THU_MUC = "results/xac_nhan"
SEED, TOI_DA, NAM_TU, IT_NHAT_TU = 20270101, 8, 1950, 3
BO_1 = re.compile(
    r"\b(?:errat(?:um|a)|corrigend\w*|correction|retraction|reply|response to|letters? to the editor|in reply|book reviews?|"
    r"reviews? of books|editorial|minutes of|meeting|proceedings|obituary|news|index|contents|announcement\w*|calendar|"
    r"comment on|author'?s?' reply|discussion|readers panel|foreword|preface|introduction to|issue information|abstracts?|"
    r"acknowledg\w*|correspondence|notes?|publication information|information for authors|comments on|pp\.|verlag|hardcover|"
    r"paperback|edited by|in memoriam|announcing|table of|front matter|back matter|cover picture|volume \d+|supplement|"
    r"program)\b|\bpp\.\s*\d|\$\s?\d|£\s?\d|\bISBN\b|\bby [A-Z]\. ?[A-Z]?\.? ?[A-Z][a-z]+.*(?:19|20)\d\d", re.I)
BO_2 = re.compile(
    r"^(?:masthead|spotlights on|corrections?\b|addendum|removed:|letter by|book review|officers and|directory of|reviewers of|"
    r"schedule of|affiliate plan|special issue|opening ceremony|guest speakers|fellowships|recent books|articles of significant|"
    r"transactions of the|kolloquium|twenty-five years ago|posters \*|rpc of the month|fiscal year|professor dr|a tribute to|"
    r"ieee transactions on|shortlisting)|"
    r"\b(?:\d+(?:st|nd|rd|th) ed(?:ition|\.)?|revised edition|handbook|a colou?r atlas|atlas of|manual of|dictionary of|yearbook|"
    r"workbook|editio|herausgegeben|von volker|\(eds?\.\)|vol\. \d+|award|institutional listings|front cover|issue image|"
    r"advertisement|web quiz|education credits|international congress|congress of|seminar sponsored|one day workshop|"
    r"development workshops|summaries of papers|elects new officers|assessment group formed|conflict of interest policy|"
    r"attend scientific|in response)\b|"
    r"(?:society|societies|committee|company|company, inc|symposium on [a-z ]+)$|: a society in transition$|, et al\. ", re.I)


def chon():
    docs = dt.doc_ban_ghi(dt.DOCS)
    truoc, co, _ = dt.pheu_loc(docs, dt.doc_so_tu_tom_tat(dt.TOM_TAT))
    bang = ev.doc_bang_gop_tap_chi()
    hai = dt.tao_hai_tap(co)
    q = {t: dt.doc_truy_van_csv(f"configs/truy_van_{t}_v2.csv") for t in hai}
    cam = set(dt.doc_danh_sach_doi(dt.TRUY_VAN_CU))
    for t in q:
        cam |= q[t]["phat_trien"] | q[t]["kiem_thu"]

    def nhan(b):
        return bang.get(b.tap_chi, b.tap_chi)

    kho = dt.kho_tai_lieu(hai["mo_rong"]["bai"], q["mo_rong"])
    nhan_kho = {nhan(b) for b in kho}
    ten = {b.tap_chi for b in hai["mo_rong"]["bai"]}
    v = [b for b in truoc if b.so_tu < dt.NGUONG_TU and b.tap_chi in ten and b.doi not in cam and nhan(b) in nhan_kho]
    pheu = [("bài không có tóm tắt, thuộc tạp chí của tập mở rộng", len(v))]
    v = [b for b in v if not BO_1.search(b.tieu_de)]
    pheu.append(("bỏ đính chính, thư, điểm sách, thông báo", len(v)))
    v = [b for b in v if len(set(pp.tien_xu_ly_tai_lieu(b.tieu_de, None, "tieu_de"))) >= IT_NHAT_TU]
    pheu.append((f"còn từ {IT_NHAT_TU} từ sau tiền xử lý", len(v)))
    v = [b for b in v if b.nam[:4].isdigit() and int(b.nam[:4]) >= NAM_TU]
    pheu.append((f"từ năm {NAM_TU}", len(v)))
    theo = collections.defaultdict(list)
    for b in sorted(v, key=lambda b: b.doi):
        theo[nhan(b)].append(b)
    r = np.random.default_rng(SEED)
    for khoa in sorted(theo):       # bản nháp bốc thử mức 5 bài trước trên cùng dòng số ngẫu nhiên; giữ để ra đúng danh sách
        r.permutation(len(theo[khoa]))
    v = [theo[khoa][i] for khoa in sorted(theo) for i in sorted(r.permutation(len(theo[khoa]))[:TOI_DA])]
    pheu.append((f"tối đa {TOI_DA} bài mỗi tạp chí", len(v)))
    td_kho = {" ".join(b.tieu_de.lower().split()) for b in kho}
    giu, loai = [], []
    for b in v:
        ly_do = "không phải bài nghiên cứu" if BO_2.search(b.tieu_de) else "trùng tiêu đề trong kho" if " ".join(b.tieu_de.lower().split()) in td_kho else None
        (loai.append((b, ly_do)) if ly_do else giu.append(b))
    pheu.append(("bỏ tiêu đề không phải bài nghiên cứu, tiêu đề trùng", len(giu)))
    return giu, loai, pheu, nhan


def ghi_chuoi(dau, hang):
    g = io.StringIO()
    w = csv.writer(g, lineterminator="\n")
    w.writerow(dau)
    w.writerows(hang)
    return g.getvalue()


def main():
    giu, loai, pheu, nhan = chon()
    for a, n in pheu:
        print(f"{n:6d}  {a}")
    nam = np.array([int(b.nam[:4]) for b in giu])
    print("tạp chí", len({nhan(b) for b in giu}), "năm trung vị", np.median(nam), "lý do loại", dict(collections.Counter(x for _, x in loai)))
    ra = {"truy_van.csv": ghi_chuoi(["doi", "nam", "nhan"], [(b.doi, b.nam[:4], nhan(b)) for b in giu]),
          "loai_tieu_de.csv": ghi_chuoi(["doi", "ly_do"], [(b.doi, x) for b, x in loai]),
          "pheu.csv": ghi_chuoi(["buoc", "con_lai"], pheu)}
    if "--in-loai" in sys.argv:
        for b, x in loai:
            print("  ", x[:5], b.tieu_de[:110].replace("\n", " "))
    for ten, s in ra.items():
        f = f"{THU_MUC}/{ten}"
        if "--kiem" in sys.argv:
            with open(f, encoding="utf8", newline="") as g:
                if g.read() != s:
                    raise SystemExit(f"{f} khác bản lập lại")
        else:
            with open(f, "w", encoding="utf8", newline="") as g:
                g.write(s)
    print("khớp" if "--kiem" in sys.argv else "đã ghi")


if __name__ == "__main__":
    main()
