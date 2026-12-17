"""Đo tiền xử lý trên hai tập chính thức (mục 3.6). Chỉ đếm từ; không dùng nhãn, không tính điểm truy hồi.

Với mỗi tập (chính, mở rộng), mỗi chế độ (tiêu đề kèm tóm tắt, chỉ tiêu đề) và hai cách làm bước 1
(``chinh_thuc``: quy trình chính thức; ``khong_latex_email_url``: như trước các quyết định ngày 17/12/2026,
tức bước 1 chỉ bỏ thẻ và giải mã HTML, bước 4 chỉ stop word tiếng Anh), đo:

- Kho (tập trừ mọi truy vấn): số từ khác nhau sau bước 5, số từ vựng sau bước 6, số tài liệu bị bỏ ở
  bước 7, số phần tử khác 0, số từ khác nhau mỗi tài liệu (trung bình, trung vị). df chỉ tính trên kho.
- Truy vấn (chỉ tiêu đề) của từng phần: số truy vấn có 0 từ / dưới 2 từ (a) sau bước 1–5, (b) sau khi
  giữ từ thuộc từ vựng của kho. Không bỏ truy vấn nào. "Dưới 2 từ" đếm từ khác nhau (như bước 7); cột
  ``dem_lap`` đếm cả từ lặp như Bảng 3.5 của ``report/03_tap_du_lieu.md``.
- Các từ không được còn trong từ vựng ("mathrm", "ensuremath", "ifmmode", "texttimes", "http", "www",
  "com", "org", xét cả dạng gốc sau stemming) và df của chúng trong kho trước bước 6.
- So hai cách làm bước 1: số tài liệu của kho và số truy vấn có danh sách từ (sau bước 5) thay đổi; số
  từ vựng bị bỏ, thêm.

Chạy: ``docker compose run --rm lab python results/tien_xu_ly/_do_tien_xu_ly.py``.
Ghi ``results/tien_xu_ly/tien_xu_ly.json`` (chỉ số đếm, không có nội dung văn bản).
"""
import json
import statistics
import sys
import time
from collections import Counter

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402

PHAN = ("phat_trien", "kiem_thu")
CAM = ["mathrm", "ensuremath", "ifmmode", "texttimes", "http", "www", "com", "org"]
# Tên lệnh LaTeX hay gặp trong tóm tắt APS: theo dõi df trước và sau khi bỏ lệnh.
LENH_THEO_DOI = CAM[:4] + ["textpm", "textdegree", "mathit", "mathbb", "mathcal", "mathfrak", "mathbf",
                           "rightarrow", "overline", "infty", "varphi", "stackrel", "phantom", "else"]
RA = "results/tien_xu_ly/tien_xu_ly.json"
KIEM_TRA = ["cheminform", "und", "mit", "für", "sieh", "zuschrift", "ital", "mitt"]
VI_DU = pp.tien_xu_ly("Scaling of the insulator-to-superconductor transition in ultrathin amorphous Bi films")


def tap_trung(m, tap_chi, df_min=3, ti_le=0.9):
    """Rà lộ nhãn (chỉ để kiểm tra, không phải đặc trưng): từ vựng có df >= 3 mà >= 90% số tài liệu chứa
    nó thuộc một tạp chí. Trả về danh sách (từ, df, tỉ lệ, tạp chí) sắp theo df giảm dần."""
    dem = {}
    for x, j in zip(m.tu_kho, [j for j, g in zip(tap_chi, m.giu) if g]):
        for w in set(x):
            dem.setdefault(w, Counter())[j] += 1
    ra = []
    for w, c in dem.items():
        n = sum(c.values())
        j, k = c.most_common(1)[0]
        if n >= df_min and k >= ti_le * n:
            ra.append([w, n, round(k / n, 3), j])
    return sorted(ra, key=lambda r: (-r[1], r[0]))


# Nhận diện thô "bài tiếng Đức" (chỉ để đếm, không dùng trong mô hình): có >= 4 từ chức năng tiếng Đức khác nhau.
LOI_DUC = {"und", "der", "die", "das", "mit", "für", "von", "ist", "ein", "eine", "nicht", "sich", "auf", "dem",
           "den", "des", "zur", "werden", "wird"}


def tu_tho(tieu_de, tom_tat):
    """Chuỗi chữ cái từ 3 ký tự, chữ thường, trên văn bản gốc (chưa qua bước 1)."""
    return set(pp.tach_tu(f"{tieu_de or ''} {tom_tat or ''}"))


def chon_tu_duc(bai, tt):
    """Số đếm dùng để chọn ``KHONG_BO_DUC`` (chốt 17/12/2026), trên mọi bài của tập mở rộng: với mỗi stop word
    tiếng Đức dài từ 3 chữ cái, số bài "tiếng Đức" và số bài còn lại chứa nó (văn bản gốc, chưa qua bước 1)."""
    W = {d: tu_tho(b.tieu_de, tt[d]) for d, b in bai.items()}
    duc = {d for d, w in W.items() if len(w & LOI_DUC) >= 4}
    bang = {}
    for w in sorted(pp.doc_stop_word_duc()):
        if len(w) < 3:
            continue
        a = sum(w in W[d] for d in duc)
        k = sum(w in W[d] for d in W if d not in duc)
        if a or k:
            bang[w] = {"bai_duc": a, "bai_khac": k, "giu_lai": w in pp.KHONG_BO_DUC,
                       "co_trong_stop_word_anh": w in pp.TU_DUNG_ANH}
    return {"so_bai": len(bai), "so_bai_duc": len(duc), "tu": bang}


def mat_tu_duc(bai, tt, kho):
    """Ảnh hưởng phụ của stop word tiếng Đức lên bài không phải tiếng Đức trong kho: số bài chứa mỗi từ chỉ
    có trong danh sách Đức (không có trong danh sách Anh), tính sau bước 1–3 của quy trình chính thức."""
    chi_duc = pp.TU_DUNG_DUC - pp.TU_DUNG_ANH
    khac = [d for d in kho if len(tu_tho(bai[d].tieu_de, tt[d]) & LOI_DUC) < 4]
    dem, mat = Counter(), 0
    for d in khac:
        w = set(pp.tach_tu(pp.lam_sach(bai[d].tieu_de)) + pp.tach_tu(pp.lam_sach(tt[d]))) & chi_duc
        dem.update(w)
        mat += bool(w)
    return {"so_bai_khong_duc_trong_kho": len(khac), "so_bai_mat_it_nhat_1_tu": mat,
            "so_bai_theo_tu": dict(dem.most_common())}


def dem_truy_van(tu_buoc_5, tu_loc):
    """Đếm truy vấn có 0 từ, dưới 2 từ trước và sau khi lọc theo từ vựng."""
    def d(ds):
        return {"0_tu": sum(len(x) == 0 for x in ds), "duoi_2_tu": sum(len(set(x)) < 2 for x in ds),
                "duoi_2_tu_dem_lap": sum(len(x) < 2 for x in ds)}
    return {"so_truy_van": len(tu_buoc_5), "a_buoc_1_5": d(tu_buoc_5), "b_sau_tu_vung": d(tu_loc)}


def main():
    t0 = time.time()
    docs = dt.doc_ban_ghi(dt.DOCS)
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    so_tu = {b["doi"]: b["so_tu"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, so_tu)
    hai = dt.tao_hai_tap(co)
    ra = {"tham_so": {"df_toi_thieu": pp.DF_TOI_THIEU, "ti_le_df_toi_da": pp.TI_LE_DF_TOI_DA,
                      "so_tu_toi_thieu": pp.SO_TU_TOI_THIEU, "so_tu_giu_lai": len(pp.GIU_LAI),
                      "so_stop_word": len(pp.TU_DUNG)},
          "sha256_truy_van": {}, "tap": {}}
    for t in ("chinh", "mo_rong"):
        f = f"configs/truy_van_{t}_v2.csv"
        ra["sha256_truy_van"][t] = dt.sha256(f)[:16]
        q = dt.doc_truy_van_csv(f)
        bai = {b.doi: b for b in hai[t]["bai"]}
        kho = sorted(set(bai) - q["phat_trien"] - q["kiem_thu"])
        tq = {p: [bai[d].tieu_de for d in sorted(q[p])] for p in PHAN}
        ra["tap"][t] = {"so_bai": len(bai), "so_kho": len(kho), "che_do": {},
                        "stop_word_duc_o_bai_khong_duc": mat_tu_duc(bai, tt, kho)}
        if t == "mo_rong":
            ra["chon_tu_duc_giu_lai"] = chon_tu_duc(bai, tt)
        for che_do in pp.CHE_DO:
            kq, mo_hinh, tu5 = {}, {}, {}
            for ten, co_moi in (("chinh_thuc", True), ("khong_latex_email_url", False)):
                td = pp.TU_DUNG if co_moi else pp.TU_DUNG_ANH
                m = pp.TienXuLy(che_do, tu_dung=td, latex_email_url=co_moi).hoc(
                    [bai[d].tieu_de for d in kho], [tt[d] for d in kho])
                mo_hinh[ten] = m
                tu5[ten] = {"kho": [pp.tien_xu_ly_tai_lieu(bai[d].tieu_de, tt[d], che_do, tu_dung=td,
                                                           latex_email_url=co_moi) for d in kho],
                            **{p: [pp.tien_xu_ly(s, tu_dung=td, latex_email_url=co_moi) for s in tq[p]] for p in PHAN}}
                so = [len(set(x)) for x in m.tu_kho]
                tv = set(m.tu_vung)
                kq[ten] = {
                    "kho": {"so_tai_lieu": m.so_tai_lieu_kho, "so_tu_truoc_buoc_6": m.so_tu_truoc_buoc_6,
                            "so_tu_vung": len(m.tu_vung), "so_bo_buoc_7": int((~m.giu).sum()),
                            "so_tai_lieu_con": int(m.giu.sum()), "phan_tu_khac_0": sum(so),
                            "tu_moi_tai_lieu_tb": round(statistics.fmean(so), 2),
                            "tu_moi_tai_lieu_trung_vi": statistics.median(so)},
                    "truy_van": {p: dem_truy_van(tu5[ten][p], m.bien_doi_truy_van(tq[p])) for p in PHAN},
                    "tu_cam_trong_tu_vung": {w: (w in tv or pp.goc_tu(w) in tv) for w in CAM},
                    "df_kho_truoc_buoc_6": {w: m.df.get(pp.goc_tu(w), 0) for w in LENH_THEO_DOI + CAM[4:]},
                    # Mã "A_B_C" (chốt 17/12/2026): từ còn chứa "uctn" (mã của Endoscopy) trong kho.
                    "tu_chua_uctn_trong_kho": sorted(w for w in m.df if "uctn" in w),
                    "tu_kiem_tra_trong_tu_vung": {w: w in tv for w in KIEM_TRA},
                    "df_vi_du": {w: m.df.get(w, 0) for w in VI_DU},
                    "tu_tap_trung_mot_tap_chi": tap_trung(m, [bai[d].tap_chi for d in kho]) if co_moi else None,
                }
            kq["ma_gach_duoi"] = {
                "so_chuoi_ma": sum(len(pp.RE_MA_GACH_DUOI.findall(x or "")) for d in bai
                                   for x in (bai[d].tieu_de, tt[d])),
                "kho_tai_lieu_co_ma": sum(any(pp.RE_MA_GACH_DUOI.search(x or "") for x in (bai[d].tieu_de, tt[d]))
                                          for d in kho),
                "truy_van_co_ma": {p: sum(bool(pp.RE_MA_GACH_DUOI.search(s)) for s in tq[p]) for p in PHAN}}
            a, b = mo_hinh["chinh_thuc"], mo_hinh["khong_latex_email_url"]
            kq["so_sanh"] = {
                "kho_tai_lieu_doi_sau_buoc_5": sum(x != y for x, y in zip(tu5["chinh_thuc"]["kho"],
                                                                         tu5["khong_latex_email_url"]["kho"])),
                "kho_tai_lieu_doi_sau_buoc_6": sum(
                    [w for w in x if w in a.chi_so] != [w for w in y if w in b.chi_so]
                    for x, y in zip(tu5["chinh_thuc"]["kho"], tu5["khong_latex_email_url"]["kho"])),
                "truy_van_doi_sau_buoc_5": {p: sum(x != y for x, y in zip(tu5["chinh_thuc"][p],
                                                                         tu5["khong_latex_email_url"][p])) for p in PHAN},
                "tu_vung_bi_bo": len(set(b.tu_vung) - set(a.tu_vung)),
                "tu_vung_them": len(set(a.tu_vung) - set(b.tu_vung)),
                "vi_du_tu_vung_bi_bo_df_cao_nhat": sorted(((w, b.df[w]) for w in set(b.tu_vung) - set(a.tu_vung)),
                                                          key=lambda x: (-x[1], x[0]))[:25],
            }
            ra["tap"][t]["che_do"][che_do] = kq
    ra["thoi_gian_s"] = round(time.time() - t0, 1)
    with open(RA, "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print(json.dumps(ra, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
