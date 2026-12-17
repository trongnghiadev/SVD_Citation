"""Đối chiếu ``src/preprocess.py`` với số thăm dò (checklist ngày 4, 🔢 8.171 bài). Không tính điểm truy hồi.

Tập chính cũ (chỉ tiêu đề, giai đoạn thăm dò): bài tạp chí sau phễu mục 3.2, bỏ 14 nguồn đa ngành,
tạp chí có từ 80 bài: 8.299 bài. Thăm dò (``7_do_bm25.py``) tách từ tiêu đề thô của ``docs.json`` bằng
``[^\\W\\d_]{3,}``, bỏ **nguyên** danh sách stop word scikit-learn, stemming Snowball, rồi
``CountVectorizer(min_df=2, max_df=0.1)`` trên cả 8.299 bài và giữ bài còn từ 2 từ: 8.171 bài,
5.607 từ, 60.478 phần tử khác 0.

Các biến thể (để tách ảnh hưởng của từng thay đổi):

- ``A_tham_do``: đúng như thăm dò (tiêu đề thô, nguyên danh sách stop word).
- ``B_giu_20``: A + giữ lại 20 từ chuyên ngành.
- ``C_buoc1_cu``: B + bước 1 phần cũ (bỏ thẻ, sửa ``&rt;``, giải mã HTML), chưa bỏ LaTeX, email, URL.
- ``D_chinh_thuc``: quy trình chính thức của ``src/preprocess.py`` (bước 1 đầy đủ, stop word Anh + Đức).
- ``E_buoc1_khong_giu``: bước 1 đầy đủ, nguyên danh sách stop word (để tách ảnh hưởng của bước 1).

Kiểm tra thêm (🔢 của ngày 5, chỉ để xác nhận ngữ nghĩa bước 6–7): kho của tập chính cũ = 8.299 bài trừ
2.000 DOI trong ``/data/tham_do/ma/truy_van_chinh.csv``; ``10_do_toan_quy_trinh.py`` (giữ 20 từ, tiêu đề
thô) cho 6.164 tài liệu × 4.679 từ. Chỉ đọc DOI của file đó để tách kho; không chấm truy vấn nào.

Chạy: ``docker compose run --rm lab python results/tien_xu_ly/_doi_chieu_tham_do.py``.
Ghi ``results/tien_xu_ly/doi_chieu_tham_do.json`` (chỉ số đếm).
"""
import csv
import json
import sys
import time
from collections import Counter

sys.path.insert(0, ".")
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SW  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402

from src import data as dt  # noqa: E402
from src import preprocess as pp  # noqa: E402

SW_DU = frozenset(SW)
RA = "results/tien_xu_ly/doi_chieu_tham_do.json"


def tu_tieu_de_tho(s, tu_dung):
    """Như mã thăm dò: không có bước 1, tách từ trực tiếp trên tiêu đề của docs.json."""
    return [pp.goc_tu(w) for w in pp.tach_tu(s) if w not in tu_dung]


BIEN_THE = {
    "A_tham_do": lambda s: tu_tieu_de_tho(s, SW_DU),
    "B_giu_20": lambda s: tu_tieu_de_tho(s, pp.TU_DUNG_ANH),
    "C_buoc1_cu": lambda s: pp.tien_xu_ly(s, tu_dung=pp.TU_DUNG_ANH, latex_email_url=False),
    "D_chinh_thuc": lambda s: pp.tien_xu_ly(s),
    "E_buoc1_khong_giu": lambda s: pp.tien_xu_ly(s, tu_dung=SW_DU),
}


def buoc_6_7(tu):
    """Bước 6–7 của src/preprocess.py trên danh sách từ đã qua bước 1–5."""
    df = pp.dem_df(tu)
    tv = set(pp.chon_tu_vung(df, len(tu)))
    so = [pp.so_tu_trong_tu_vung(x, tv) for x in tu]
    giu = [k >= pp.SO_TU_TOI_THIEU for k in so]
    return {"so_tai_lieu_vao": len(tu), "so_tai_lieu_giu": sum(giu), "so_tai_lieu_bo_buoc_7": len(tu) - sum(giu),
            "so_tu_truoc_buoc_6": len(df), "so_tu_vung": len(tv),
            "phan_tu_khac_0": sum(k for k, g in zip(so, giu) if g)}


def main():
    t0 = time.time()
    docs = dt.doc_ban_ghi(dt.DOCS)
    bai, _, _ = dt.pheu_loc(docs, {})
    cu = dt.loc_theo_nguong(bai, dt.NGUONG_CHINH)
    tieu_de = [b.tieu_de for b in cu]
    ra = {"so_bai_tap_chinh_cu": len(cu), "so_tap_chi": len({b.tap_chi for b in cu}),
          "so_tham_do": {"tai_lieu": 8171, "tu_vung": 5607, "phan_tu_khac_0": 60478,
                         "kho_tai_lieu": 6164, "kho_tu_vung": 4679},
          "giu_lai": {"so_tu": len(pp.GIU_LAI), "tat_ca_trong_stop_word_sklearn": pp.GIU_LAI <= SW_DU,
                      "computer_trong_stop_word_sklearn": "computer" in SW_DU},
          "bien_the": {}}
    tu = {k: [f(s) for s in tieu_de] for k, f in BIEN_THE.items()}
    for k in BIEN_THE:
        ra["bien_the"][k] = buoc_6_7(tu[k])
        ra["bien_the"][k]["so_bai_doi_so_voi_A"] = sum(x != y for x, y in zip(tu[k], tu["A_tham_do"]))

    # Kiểm chứng bước 6–7 tự viết bằng CountVectorizer của scikit-learn (cùng bộ tách từ của A).
    cv = CountVectorizer(tokenizer=BIEN_THE["A_tham_do"], token_pattern=None, lowercase=False, min_df=2, max_df=0.1)
    N = cv.fit_transform(tieu_de)
    g = N.getnnz(1) >= 2
    ra["countvectorizer_A"] = {"so_tai_lieu_giu": int(g.sum()), "so_tu_vung": N.shape[1], "phan_tu_khac_0": int(N[g].nnz),
                               "tu_vung_trung_A": sorted(cv.vocabulary_) == pp.chon_tu_vung(pp.dem_df(tu["A_tham_do"]),
                                                                                            len(tieu_de))}

    # Bước 1 đổi tiêu đề nào (C so với A: phần cũ; D so với C: phần LaTeX, email, URL mới).
    ra["bai_doi_vi_buoc1_cu_C_vs_B"] = sum(x != y for x, y in zip(tu["C_buoc1_cu"], tu["B_giu_20"]))
    ra["bai_doi_vi_latex_email_url_D_vs_C"] = sum(x != y for x, y in zip(tu["D_chinh_thuc"], tu["C_buoc1_cu"]))
    ra["tieu_de_co"] = {"&rt;": sum("&rt;" in s for s in tieu_de), "\\": sum("\\" in s for s in tieu_de),
                        "$": sum("$" in s for s in tieu_de), "@": sum("@" in s for s in tieu_de),
                        "http_www": sum(bool(pp.RE_URL.search(s)) for s in tieu_de)}

    # Kho của tập chính cũ (🔢 ngày 5: 6.164 × 4.679), chỉ dùng DOI để tách kho.
    with open("/data/tham_do/ma/truy_van_chinh.csv", encoding="utf8", newline="") as f:
        q = {r["doi"] for r in csv.DictReader(f)}
    kho = [i for i, b in enumerate(cu) if b.doi not in q]
    ra["kho_cu"] = {"so_doi_truy_van_cu": len(q), "so_kho_truoc_buoc_7": len(kho)}
    for k in ("B_giu_20", "D_chinh_thuc"):
        ra["kho_cu"][k] = buoc_6_7([tu[k][i] for i in kho])
    # Từ "ital" (thẻ <italic&rt;) ở biến thể thăm dò: df và tạp chí chiếm nhiều nhất.
    co_ital = [b.tap_chi for b, x in zip(cu, tu["A_tham_do"]) if "ital" in x]
    tc = Counter(co_ital).most_common(1)
    ra["tu_ital_o_A"] = {"df": len(co_ital), "tap_chi_nhieu_nhat": tc[0][0] if tc else None,
                         "so_bai_tap_chi_do": tc[0][1] if tc else 0,
                         "con_trong_D": any("ital" in x for x in tu["D_chinh_thuc"])}
    # df của 7 từ trong ví dụ xuyên suốt trên kho cũ (trước bước 7), quy trình chính thức.
    vd = pp.tien_xu_ly("Scaling of the insulator-to-superconductor transition in ultrathin amorphous Bi films")
    df_kho = pp.dem_df([tu["D_chinh_thuc"][i] for i in kho])
    ra["kho_cu"]["df_vi_du_D"] = {w: df_kho[w] for w in vd}
    ra["thoi_gian_s"] = round(time.time() - t0, 1)
    with open(RA, "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps(ra, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
