"""Kiểm tra độc lập hai file truy vấn v2 (sửa sau rà soát ngày 3). Không tính điểm truy hồi nào.

Đọc lại ``configs/truy_van_*_v2.csv`` (không dùng kết quả trong bộ nhớ của ``data.py``) và kiểm tra:

1. Các giao nhau phải bằng 0: kho với truy vấn; phần phát triển với phần kiểm thử; phần kiểm thử
   với 3.660 DOI thăm dò; phần kiểm thử với phần phát triển của cả hai tập; phần kiểm thử của tập
   chính với phần kiểm thử của tập mở rộng.
2. Mỗi truy vấn còn ít nhất một bài cùng tạp chí trong kho (có bài liên quan).
3. Không còn văn bản trang tìm kiếm ADS, trang đăng nhập, trang đích Atypon ("Download Citations",
   "favoritesDownload", "Track Citations"...) hay khối "Citation Information:" trong tóm tắt sạch (mọi bản
   ghi của ``tom_tat_sach.jsonl``, kể cả bài ngoài hai tập).
4. (rà soát lần 3) Rà cụm 6 từ liên tiếp (``cum_lap_theo_tap_chi``): cụm có ở từ 6 bài của một tập mà từ
   90% số bài đó thuộc cùng một tạp chí, trên cả hai tập. Các nhóm cụm còn lại đã được xem tay và phân
   loại trong ``PHAN_LOAI_CUM``; nhóm chưa phân loại, hoặc phân loại là trang giả / khuôn mẫu / tên tạp
   chí, làm kiểm tra không đạt. Bước này chạy ngay sau ``data.py tao-tap`` (đọc CSV đã ghi), không chặn
   ``tao-tap``: chỉ commit hai CSV khi kiểm tra đạt; nếu không đạt thì sửa bộ lọc rồi tạo lại.
5. Số truy vấn (tiêu đề) có 0 từ / dưới 2 từ sau tiền xử lý dự kiến (mục 3.4 đề cương):
   (a) bước 2–5: chữ thường, chuỗi chữ cái từ 3 ký tự, bỏ stop word scikit-learn trừ 21 từ giữ
   lại như mã thăm dò, stemming Snowball; (b) thêm bước 6: chỉ giữ từ có trong từ vựng của kho
   (tiêu đề + tóm tắt, xuất hiện ở từ 2 tài liệu và không quá 10% số tài liệu). Bước 6 chính thức
   sẽ do ``src/preprocess.py`` (ngày 4) làm; số ở đây là dự kiến.

Chạy: ``docker compose run --rm lab python results/tap_du_lieu/_kiem_tra_truy_van.py``.
Kết quả (chỉ số đếm) ghi vào ``results/tap_du_lieu/kiem_tra_truy_van.json``.
"""
import json
import re
import sys
from collections import Counter

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src.abstracts import cum_lap_theo_tap_chi, doc_tom_tat_sach  # noqa: E402

PHAN = ("phat_trien", "kiem_thu")
# Chuỗi không được còn trong bất kỳ tóm tắt sạch nào.
CON_SOT = ["Search Bar to Enter New Query", "Subscribe to journal", "Download Citations", "Download citations",
           "favoritesDownload", "Track Citations", "Add to favorites", "Back to table of contents",
           "Search for more papers by this author", "Citation Information:", "Citation Information :",
           "Citation Format:", "Author Disclosure Employment", "Meeting abstract presented at",
           "have not supplied their declaration of competing interest",
           "No significant financial relationships to disclose", "[Work supported by",
           "have declared no conflicts of interest", "These authors have contributed equally",
           "available at Bioinformatics online", "Received : "]
# Kết quả xem tay các nhóm cụm 6 từ còn lại (17/12/2026, sau khi sửa bộ lọc lần 3):
# khoá (tạp chí, cụm đầu) -> (loại, ghi chú). Loại "thuat_ngu_chu_de", "lenh_latex_aps" không phải sửa bộ lọc; các loại "trang_gia",
# "khuon_mau", "ten_tap_chi" nghĩa là phải sửa bộ lọc.
PHAN_LOAI_CUM = {
    ("Physical Review B", "_ 2 mathrm cu _ 3"): (
        "lenh_latex_aps", "công thức hoá học (YBa2Cu3O7-δ, CuCl3) viết bằng lệnh LaTeX của APS; lệnh LaTeX là dấu "
                          "hiệu nhà xuất bản (chung cho các tạp chí APS), xử lý ở bước tiền xử lý ngày 4, không đổi tập"),
}
LOAI_PHAI_SUA = {"trang_gia", "khuon_mau", "ten_tap_chi"}


def main():
    from nltk.stem import SnowballStemmer
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SW

    giu = {"thin", "thick", "system", "fire", "mine", "mill", "bill", "fill", "cry", "bottom", "top", "front",
           "back", "side", "empty", "full", "interest", "computer", "detail", "amount", "move"} & set(SW)
    stop = set(SW) - giu
    st, nho = SnowballStemmer("english"), {}

    def tu(s):
        ra = []
        for w in re.findall(r"[^\W\d_]{3,}", s.lower()):
            if w not in stop:
                if w not in nho:
                    nho[w] = st.stem(w)
                ra.append(nho[w])
        return ra

    docs = dt.doc_ban_ghi(dt.DOCS)
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    so_tu = {b["doi"]: b["so_tu"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, so_tu)
    hai = dt.tao_hai_tap(co)
    tham_do = dt.doc_danh_sach_doi(dt.TRUY_VAN_CU)
    q = {t: dt.doc_truy_van_csv(f"configs/truy_van_{t}_v2.csv") for t in ("chinh", "mo_rong")}
    tat_ca_pt = q["chinh"]["phat_trien"] | q["mo_rong"]["phat_trien"]

    ra = {"giao_nhau": {}, "truy_van_khong_co_bai_cung_tap_chi_trong_kho": {}, "truy_van_rong": {},
          "cum_6_tu": {"tham_so": {"n": 6, "toi_thieu_bai": 6, "ti_le_cung_tap_chi": 0.9}}}
    for t in ("chinh", "mo_rong"):
        bai = {b.doi: b for b in hai[t]["bai"]}
        pt, kt = q[t]["phat_trien"], q[t]["kiem_thu"]
        kho = set(bai) - pt - kt
        ra["giao_nhau"][t] = {
            "so_truy_van": {p: len(q[t][p]) for p in PHAN}, "so_kho": len(kho),
            "kho_va_truy_van": len(kho & (pt | kt)),
            "phat_trien_va_kiem_thu": len(pt & kt),
            "kiem_thu_va_tham_do_3660": len(kt & tham_do),
            "kiem_thu_va_phat_trien_hai_tap": len(kt & tat_ca_pt),
            "truy_van_ngoai_tap": len((pt | kt) - set(bai)),
        }
        dem_kho = Counter(bai[d].tap_chi for d in kho)
        ra["truy_van_khong_co_bai_cung_tap_chi_trong_kho"][t] = {
            p: sum(1 for d in q[t][p] if dem_kho[bai[d].tap_chi] == 0) for p in PHAN}
        ra["truy_van_khong_co_bai_cung_tap_chi_trong_kho"][t]["it_bai_nhat_trong_kho"] = min(dem_kho.values())

        # cụm 6 từ lặp gần như chỉ trong một tạp chí (trên cả tập, gồm kho và bài làm truy vấn)
        nhom = cum_lap_theo_tap_chi({d: tt[d] for d in bai}, {d: b.tap_chi for d, b in bai.items()})
        ds = []
        for g in nhom:
            loai, ghi_chu = PHAN_LOAI_CUM.get((g["tap_chi"], g["cum_dau"]), ("chua_phan_loai", ""))
            ds.append({k: g[k] for k in ("tap_chi", "so_bai", "so_bai_cung_tap_chi", "so_cum", "cum_dau")}
                      | {"phan_loai": loai, "ghi_chu": ghi_chu})
        ra["cum_6_tu"][t] = {"so_nhom": len(ds), "nhom": ds}

        # từ vựng của kho: tiêu đề + tóm tắt, df >= 2 và df <= 10% số tài liệu
        df = Counter()
        for d in kho:
            df.update(set(tu(bai[d].tieu_de + " " + tt[d])))
        tv = {w for w, n in df.items() if 2 <= n <= 0.1 * len(kho)}
        ra["truy_van_rong"][t] = {"so_tu_vung_kho": len(tv)}
        for p in PHAN:
            a = [tu(bai[d].tieu_de) for d in sorted(q[t][p])]
            b = [[w for w in x if w in tv] for x in a]
            ra["truy_van_rong"][t][p] = {
                "buoc_2_5": {"0_tu": sum(len(x) == 0 for x in a), "duoi_2_tu": sum(len(x) < 2 for x in a)},
                "them_buoc_6": {"0_tu": sum(len(x) == 0 for x in b), "duoi_2_tu": sum(len(x) < 2 for x in b)},
            }
    ra["giao_nhau"]["kiem_thu_chinh_va_kiem_thu_mo_rong"] = len(q["chinh"]["kiem_thu"] & q["mo_rong"]["kiem_thu"])
    ra["tom_tat_con_sot"] = {k: sum(k in x for x in tt.values()) for k in CON_SOT}
    ra["cum_6_tu"]["nhom_phai_sua_hoac_chua_phan_loai"] = sum(
        1 for t in ("chinh", "mo_rong") for g in ra["cum_6_tu"][t]["nhom"]
        if g["phan_loai"] in LOAI_PHAI_SUA or g["phan_loai"] == "chua_phan_loai")
    ra["sha256"] = {t: dt.sha256(f"configs/truy_van_{t}_v2.csv") for t in ("chinh", "mo_rong")}

    loi = [(t, k, v) for t in ("chinh", "mo_rong") for k, v in ra["giao_nhau"][t].items()
           if k not in ("so_truy_van", "so_kho") and v]
    loi += [(t, p, v) for t, x in ra["truy_van_khong_co_bai_cung_tap_chi_trong_kho"].items()
            for p, v in x.items() if p in PHAN and v]
    if ra["giao_nhau"]["kiem_thu_chinh_va_kiem_thu_mo_rong"]:
        loi.append(("khac", "kiem_thu_chinh_va_mo_rong", 1))
    loi += [("con_sot", k, v) for k, v in ra["tom_tat_con_sot"].items() if v]
    if ra["cum_6_tu"]["nhom_phai_sua_hoac_chua_phan_loai"]:
        loi.append(("cum_6_tu", "phai_sua_hoac_chua_phan_loai", ra["cum_6_tu"]["nhom_phai_sua_hoac_chua_phan_loai"]))
    ra["loi"] = [list(x) for x in loi]
    ra["dat"] = not loi
    with open("results/tap_du_lieu/kiem_tra_truy_van.json", "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print(json.dumps(ra, ensure_ascii=False))
    return 0 if not loi else 1


if __name__ == "__main__":
    sys.exit(main())
