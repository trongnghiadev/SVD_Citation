"""Ghi ``configs/khoa.json``: cấu hình khoá trước khi chạy tập kiểm thử (checklist ngày 15; đề cương 3.5, 4.6, 5.3).

Nguồn của từng mục:

- Hằng của mã (tiền xử lý, trọng số, SVD, lưới, thống kê) đọc thẳng từ ``src/`` và các script đã chạy, không
  gõ lại số bằng tay.
- Cấu hình chọn của mọi phương pháp đọc từ json kết quả trên truy vấn phát triển đã commit
  (``results/ket_hop/quet_phat_trien.json``, ``e1_phat_trien.json``, ``p1_phat_trien.json``,
  ``results/ca/ca_phat_trien.json``). Các json này được tạo lại giống hệt trong một container mới
  (``results/khoa/tai_lap.json``); script dừng nếu lần tái lập chưa đạt.
- SHA-256 của bốn file cấu hình khoá (truy vấn, bảng gộp tạp chí, truy vấn chấm tay) và của hai file dữ liệu mà
  kho thực sự đọc (``docs.json``, ``tom_tat_sach.jsonl``); phiên bản thư viện, số luồng BLAS, image Docker
  (``KHOA_IMAGE_ID`` do người chạy truyền vào); mã băm blob git của mọi file mã và cấu hình ảnh hưởng tới điểm
  (``FILE_MA``), để script ngày 20 (``results/kiem_thu/_cham_khoa.py``) kiểm lại trước khi chấm.
- Cấu hình L2 từ ``results/l2/l2_phat_trien.json``; kiểm lựa chọn L1 của E1 bằng trung bình đầy đủ từ
  ``results/khoa/e1_l1_day_du.json``.

Ngoài ra ghi ``results/khoa/kiem_chon.json``: áp lại từng quy tắc chọn trên lưới **đã làm tròn 4 chữ số** của json
để (a) xác nhận cấu hình chọn, (b) đo khoảng cách giữa cấu hình chọn và cấu hình đứng sau, (c) liệt kê điểm chặn
biên lưới. Việc chọn thật dùng trung bình đầy đủ (trong các script); bản làm tròn chỉ để kiểm và để báo cáo:
khoảng cách nhỏ hơn 2e-4 được đánh dấu "sát nhau" (làm tròn có thể đổi thứ tự).

Không đọc truy vấn hay nhãn ``kiem_thu``.

Chạy: ``docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e KHOA_IMAGE_ID=<docker image inspect> lab python
results/khoa/_tao_khoa.py``.
"""
import hashlib
import importlib.util
import json
import os
import sys

sys.path.insert(0, ".")
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src import svd as sv  # noqa: E402
from src import weighting as wt  # noqa: E402
from src.do_thi import CAC_A, SO_LANG_GIENG, TOL_CG  # noqa: E402
from src.retrieval import CAC_ALPHA, DUNG_SAI_CHON, HANG_SO_RRF  # noqa: E402

FILE_KHOA = ("configs/truy_van_chinh_v2.csv", "configs/truy_van_mo_rong_v2.csv", "configs/gop_tap_chi.csv",
             "configs/truy_van_cham_tay.csv")
NGUON = {"quet": "results/ket_hop/quet_phat_trien.json", "e1": "results/ket_hop/e1_phat_trien.json",
         "p1": "results/ket_hop/p1_phat_trien.json", "ca": "results/ca/ca_phat_trien.json",
         "l1": "results/l1/l1_phat_trien.json", "danh_gia": "results/danh_gia/danh_gia_t1_t2_phat_trien.json",
         "l2": "results/l2/l2_phat_trien.json", "e1_day_du": "results/khoa/e1_l1_day_du.json",
         "tai_lap": "results/khoa/tai_lap.json"}
DU_LIEU = ("/data/nho/docs.json", "/data/tom_tat/tom_tat_sach.jsonl")
# Mã và cấu hình ảnh hưởng tới điểm của cấu hình khoá (không gồm configs/khoa.json): mô-đun src/ mà các script
# đánh giá nhập, các script ngày 11–15 mà _cham_khoa.py nạp, script ngày 20 và môi trường Docker.
FILE_MA = ("src/__init__.py", "src/abstracts.py", "src/ca.py", "src/data.py", "src/do_thi.py", "src/evaluation.py",
           "src/preprocess.py", "src/retrieval.py", "src/stop_word_duc.txt", "src/svd.py", "src/weighting.py",
           "configs/gop_tap_chi.csv", "configs/truy_van_cham_tay.csv", "configs/truy_van_chinh_v2.csv",
           "configs/truy_van_mo_rong_v2.csv",
           "results/danh_gia/_danh_gia_t1_t2.py", "results/l1/_l1.py", "results/ket_hop/_ket_hop.py",
           "results/ca/_ca.py", "results/l2/_l2.py", "results/kiem_thu/_cham_khoa.py",
           "results/kiem_thu/_chay_cham_khoa.sh", "Dockerfile", "compose.yaml", "requirements.txt")
SAT_NHAU = 2e-4
TAP = ("chinh", "mo_rong")


def sha256(duong):
    h = hashlib.sha256()
    with open(duong, "rb") as g:
        for khoi in iter(lambda: g.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


def blob_git_lf(duong):
    """Mã băm blob git của file sau khi đổi CRLF thành LF (đúng bản git lưu với ``* text=auto``)."""
    with open(duong, "rb") as g:
        b = g.read()
    if not duong.endswith(".csv"):        # .gitattributes: *.csv -text, giữ nguyên byte
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\x00" % len(b) + b).hexdigest()


def phien_ban():
    import nltk
    import numpy
    import scipy
    import sklearn
    import platform
    return {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "nltk": nltk.__version__}


def doc(duong):
    with open(duong, encoding="utf8") as g:
        return json.load(g)


# ---------------------------------------------------------------------------
# Áp lại quy tắc trên lưới đã làm tròn
# ---------------------------------------------------------------------------


def chon_theo_ndcg(bang, khoa_hoa):
    """Quy tắc 'nDCG@10 cao nhất của riêng phương pháp; hoà: R@100 cao hơn, rồi tham số nhỏ hơn'."""
    xep = sorted(bang, key=lambda x: (-x["nDCG@10"], -x["R@100"], khoa_hoa(x)))
    a, b = xep[0], xep[1]
    return {"chon": khoa_hoa(a), "nDCG@10": a["nDCG@10"], "R@100": a["R@100"], "thu_hai": khoa_hoa(b),
            "nDCG@10_thu_hai": b["nDCG@10"], "khoang_cach_nDCG@10": round(a["nDCG@10"] - b["nDCG@10"], 4),
            "sat_nhau": a["nDCG@10"] - b["nDCG@10"] < SAT_NHAU}


def chon_buoc_2(bang, ndcg_tham_chieu, khoa_hoa):
    """Bước 2 mục 4.6: R@100 cao nhất trong các cấu hình có nDCG@10 ≥ tham chiếu − 0,002; hoà: nDCG@10, rồi khoá nhỏ."""
    nguong = ndcg_tham_chieu - DUNG_SAI_CHON
    dat = [x for x in bang if x["nDCG@10"] >= nguong - 1e-12]
    xep = sorted(dat, key=lambda x: (-x["R@100"], -x["nDCG@10"], khoa_hoa(x)))
    a = xep[0]
    ra = {"chon": khoa_hoa(a), "R@100": a["R@100"], "nDCG@10": a["nDCG@10"], "so_dat": len(dat), "so_cau_hinh": len(bang),
          "nguong_ndcg": round(nguong, 4), "du_tren_nguong_nDCG@10": round(a["nDCG@10"] - nguong, 4)}
    if len(xep) > 1:
        b = xep[1]
        ra.update({"thu_hai": khoa_hoa(b), "R@100_thu_hai": b["R@100"],
                   "khoang_cach_R@100": round(a["R@100"] - b["R@100"], 4), "sat_nhau": a["R@100"] - b["R@100"] < SAT_NHAU})
    sat_nguong = [khoa_hoa(x) for x in bang if abs(x["nDCG@10"] - nguong) < SAT_NHAU]
    ra["cau_hinh_sat_nguong"] = sat_nguong
    return ra


def kiem_chon(q, c, e, l2, e1_dd):
    """Áp lại quy tắc trên số làm tròn; ``khop_script``: trùng lựa chọn của script (số đầy đủ).

    Lệch ở một vị trí ``sat_nhau`` (khoảng cách làm tròn < 2e-4, kể cả hoà ở 4 chữ số) là chuyện của làm tròn, chỉ
    cảnh báo; khi đó, nếu có trung bình đầy đủ (``e1_l1_day_du.json`` cho L1 của E1) thì ghi ``khop_day_du``.
    """
    ra = {}
    for t in TAP:
        rq, rc, rl = q["ket_qua"][t], c["ket_qua"][t], l2["ket_qua"][t]
        k_ = lambda x: x["k"]                       # noqa: E731
        ka = lambda x: (x["k"], x["alpha"])         # noqa: E731
        r = {"T2": chon_theo_ndcg(rq["luoi_bm25"], lambda x: (x["k1"], x["b"])),
             "L1": chon_theo_ndcg([{"k": k, **rq[f"L1_k{k}"]} for k in q["cac_k"]], k_),
             "H1": chon_buoc_2(rq["luoi_H1"], rq["T1"]["nDCG@10"], ka),
             "H2": chon_buoc_2(rq["luoi_H2"], rq["T2"]["nDCG@10"], ka),
             "H3": chon_buoc_2(rq["H3"], rq["T2"]["nDCG@10"], k_),
             "CA1": chon_theo_ndcg([{"k": k, **rc[f"CA1_k{k}"]} for k in c["cac_k"]], k_),
             "CA2": chon_buoc_2(rc["luoi_CA2"], rc["T2"]["nDCG@10"], ka),
             "T3": chon_theo_ndcg(rc["T3"], lambda x: x["a"]),
             "L2": chon_theo_ndcg([{"k": k, **rl[f"L2_k{k}"]} for k in l2["cac_k"]], k_)}
        for cd in ("tieu_de", "tieu_de_tom_tat"):
            x = e["ket_qua"][t][cd]
            # e1_phat_trien.json không lưu lưới BM25 của E1, nên (k1, b) chọn riêng của E1 không kiểm lại được ở đây.
            r[f"E1_{cd}_L1"] = chon_theo_ndcg([{"k": k, **x[f"L1_k{k}"]} for k in q["cac_k"]], k_)
            r[f"E1_{cd}_H2"] = chon_buoc_2(x["luoi_H2"], x["T2"]["nDCG@10"], ka)
        # Đối chiếu với lựa chọn của script (trung bình đầy đủ).
        chon_script = {"T2": (rq["chon_bm25"]["k1"], rq["chon_bm25"]["b"]), "L1": rq["L1_chon"]["k"],
                       "H1": (rq["chon"]["H1"]["k"], rq["chon"]["H1"]["alpha"]),
                       "H2": (rq["chon"]["H2"]["k"], rq["chon"]["H2"]["alpha"]), "H3": rq["chon"]["H3"]["k"],
                       "CA1": rc["chon"]["CA1"]["k"], "CA2": (rc["chon"]["CA2"]["k"], rc["chon"]["CA2"]["alpha"]),
                       "T3": rc["chon"]["T3"]["a"], "L2": rl["L2_chon"]["k"]}
        for cd in ("tieu_de", "tieu_de_tom_tat"):
            x = e["ket_qua"][t][cd]
            chon_script[f"E1_{cd}_L1"] = x["L1_chon"]["k"]
            chon_script[f"E1_{cd}_H2"] = (x["chon"]["H2"]["k"], x["chon"]["H2"]["alpha"])
        for m, v in r.items():
            v["script_chon"] = chon_script[m]
            v["khop_script"] = tuple(v["chon"]) == tuple(chon_script[m]) if isinstance(v["chon"], tuple) \
                else v["chon"] == chon_script[m]
        for cd in ("tieu_de", "tieu_de_tom_tat"):
            x = e1_dd["ket_qua"][t][cd]
            v = r[f"E1_{cd}_L1"]
            v["khop_day_du"] = x["khop"] and x["k_chon_ap_lai"] == v["script_chon"]
            v["nDCG@10_day_du"] = x["L1_day_du"]
            v["chenh_day_du_hang_1_tru_hang_2"] = x["chenh_nDCG@10_hang_1_tru_hang_2"]
        ra[t] = r
    return ra


def bien_luoi(q, c, e, l2):
    """Liệt kê cấu hình chọn nằm ở biên lưới (điểm chặn, không phải điểm tối ưu)."""
    ds = []
    kmin, kmax, amax = min(q["cac_k"]), max(q["cac_k"]), max(CAC_ALPHA)
    k1s, bs = q["luoi_k1"], q["luoi_b"]
    for t in TAP:
        rq, rc = q["ket_qua"][t], c["ket_qua"][t]
        k1, b = rq["chon_bm25"]["k1"], rq["chon_bm25"]["b"]
        if k1 in (min(k1s), max(k1s)):
            ds.append(f"{t}: T2 k1 = {k1} ở biên lưới k1")
        if b in (min(bs), max(bs)):
            ds.append(f"{t}: T2 b = {b} ở biên lưới b")
        for m, k in (("L1", rq["L1_chon"]["k"]), ("CA1", rc["chon"]["CA1"]["k"]), ("H3", rq["chon"]["H3"]["k"]),
                     ("L2", l2["ket_qua"][t]["L2_chon"]["k"])):
            if k in (kmin, kmax):
                ds.append(f"{t}: {m} k = {k} ở biên {'dưới' if k == kmin else 'trên'} của lưới k")
        for m, x in (("H1", rq["chon"]["H1"]), ("H2", rq["chon"]["H2"]), ("CA2", rc["chon"]["CA2"])):
            if x["k"] in (kmin, kmax):
                ds.append(f"{t}: {m} k = {x['k']} ở biên {'dưới' if x['k'] == kmin else 'trên'} của lưới k")
            if x["alpha"] == amax:
                ds.append(f"{t}: {m} α = {x['alpha']} ở biên trên của lưới α (điểm chặn của lưới, mục 4.6)")
        a = rc["chon"]["T3"]["a"]
        if a in (min(CAC_A), max(CAC_A)):
            ds.append(f"{t}: T3 a = {a} ở biên lưới a")
        for cd in ("tieu_de", "tieu_de_tom_tat"):
            k = e["ket_qua"][t][cd]["L1_chon"]["k"]
            if k in (kmin, kmax):
                ds.append(f"{t}: E1 ({cd}) L1 k = {k} ở biên {'dưới' if k == kmin else 'trên'} của lưới k")
    return ds


# ---------------------------------------------------------------------------
# configs/khoa.json
# ---------------------------------------------------------------------------


def cau_hinh_tap(t, q, c, e, p, l2):
    rq, rc, re_, rl = q["ket_qua"][t], c["ket_qua"][t], e["ket_qua"][t], l2["ket_qua"][t]
    if (rl["k1"], rl["b"]) != (rq["chon_bm25"]["k1"], rq["chon_bm25"]["b"]) or not all(rl["doi_chieu_ngay_13"].values()):
        raise SystemExit(f"{t}: L2 không dùng đúng (k1, b) của T2 hoặc T1/T2/L1 của L2 khác ngày 13")
    t2 = {"k1": rq["chon_bm25"]["k1"], "b": rq["chon_bm25"]["b"]}
    h2 = {"k": rq["chon"]["H2"]["k"], "alpha": rq["chon"]["H2"]["alpha"]}
    e1_rieng = {cd: {"T2": {"k1": re_[cd]["chon_bm25"]["k1"], "b": re_[cd]["chon_bm25"]["b"]},
                     "L1": {"k": re_[cd]["L1_chon"]["k"]},
                     "H2": {"k": re_[cd]["chon"]["H2"]["k"], "alpha": re_[cd]["chon"]["H2"]["alpha"]}}
                for cd in ("tieu_de", "tieu_de_tom_tat")}
    return {
        "kho": {"so_tai_lieu_sau_buoc_7": rq["kho"]["so_tai_lieu"], "so_tu": rq["kho"]["so_tu"]},
        "T1": {"mo_ta": "tf×idf, cosine; không có tham số"},
        "T2": {**t2, "quy_tac": "nDCG@10 cao nhất của riêng BM25 trên lưới k1 × b (mục 4.6 bước 1)"},
        "L1": {"k": rq["L1_chon"]["k"], "quy_tac": "nDCG@10 cao nhất của riêng L1 (hoà: R@100, rồi k nhỏ hơn); "
               "dùng cho cặp T2 − L1 (H2b) và cho L1 trong E1"},
        "L2": {"k": rl["L2_chon"]["k"], "k1": rl["k1"], "b": rl["b"],
               "ma_tran": "W của BM25 (k1, b của T2), mỗi cột chuẩn hoá về độ dài 1 (src.retrieval.ma_tran_l2)",
               "truy_van": "vector 0/1 của BM25, chiếu U_kᵀq, cosine với Σ_k v_j (src.retrieval.diem_l2)",
               "quy_tac": "nDCG@10 cao nhất của riêng L2 (hoà: R@100, rồi k nhỏ hơn); mức Bổ trợ, mô tả kèm L2 − L1, "
                          "không thuộc họ Holm nào"},
        "H1": {"k": rq["chon"]["H1"]["k"], "alpha": rq["chon"]["H1"]["alpha"], "tham_chieu": "T1",
               "quy_tac": "mục 4.6 bước 2 với T1 làm tham chiếu"},
        "H2": {**h2, "k1": t2["k1"], "b": t2["b"], "tham_chieu": "T2",
               "quy_tac": "mục 4.6 bước 2: R@100 cao nhất trong các cấu hình có nDCG@10 ≥ nDCG@10(T2) − 0,002"},
        "H3": {"k": rq["chon"]["H3"]["k"], "hang_so_rrf": HANG_SO_RRF, "tham_chieu": "T2",
               "quy_tac": "mục 4.6 bước 2 trên lưới k, BM25 làm tham chiếu (như ngày 13); nếu không k nào đạt ngưỡng "
                          "thì lấy k có nDCG@10 cao nhất và ghi chú",
               "dat_nguong": "ghi_chu" not in rq["chon"]["H3"]},
        "CA1": {"k": rc["chon"]["CA1"]["k"], "F": "số đếm thô tài liệu × từ (sau tiền xử lý)",
                "quy_tac": "nDCG@10 cao nhất của riêng CA1 (hoà: R@100, rồi k nhỏ hơn), như L1 trong H2b"},
        "CA2": {"k": rc["chon"]["CA2"]["k"], "alpha": rc["chon"]["CA2"]["alpha"], "k1": t2["k1"], "b": t2["b"],
                "tham_chieu": "T2", "quy_tac": "mục 4.6 bước 2, BM25 làm tham chiếu"},
        "T3": {"a": rc["chon"]["T3"]["a"], "so_lang_gieng": SO_LANG_GIENG, "tol_cg": TOL_CG,
               "b": "điểm BM25 của T2 (k1, b đã chọn)",
               "quy_tac": "nDCG@10 cao nhất của riêng T3 (hoà: R@100 cao hơn, rồi a nhỏ hơn), mục 4.8"},
        "E1": {"tai_lieu": "bài còn lại sau bước 7 ở cả hai chế độ (cùng tài liệu, cùng truy vấn)",
               "so_tai_lieu_chung_phat_trien": re_["so_tai_lieu_chung"],
               "T2_va_H2_co_dinh": {**t2, **h2, "ghi_chu": "cấu hình chọn ở tiêu đề kèm tóm tắt, dùng cho cả hai chế độ"},
               "L1_k_theo_che_do": {cd: re_[cd]["L1_chon"]["k"] for cd in ("tieu_de", "tieu_de_tom_tat")},
               "nguong_df_theo_che_do": {"tieu_de": pp.TI_LE_DF_TOI_DA, "tieu_de_tom_tat": pp.TI_LE_DF_TOI_DA_TOM_TAT},
               "phuong_an_chinh_H2c": re_["H2c_phuong_an_chinh"]["khoa_so_sanh"],
               "do_nhay": re_["H2c_phuong_an_chinh"]["do_nhay"],
               "cau_hinh_chon_rieng_moi_che_do_mo_ta": e1_rieng},
        "P1": {"ket_luan": "giữ stemming",
               "cau_hinh": "không stemming, cùng ngưỡng df 0,5, với cấu hình cố định của tập: T1; T2 (k1, b của tập); "
                           "L1_co_dinh ở k của H2 (không phải k chọn riêng của L1) và L1 ở k = 100; H2 (k, α của tập)",
               "L1_co_dinh_k": h2["k"],
               "so_voi": "bản có stemming cùng cấu hình: T1, T2, L1 ở k của H2, L1 k = 100, H2"},
    }


def cau_k1b(t, q):
    return q["ket_qua"][t]["chon_bm25"]["k1"], q["ket_qua"][t]["chon_bm25"]["b"]


def main():
    q, c, e, p = doc(NGUON["quet"]), doc(NGUON["ca"]), doc(NGUON["e1"]), doc(NGUON["p1"])
    l2, e1_dd = doc(NGUON["l2"]), doc(NGUON["e1_day_du"])
    tl = doc(NGUON["tai_lap"])
    # Mọi loại khác "giong_het"/"trung_byte" (khac, khong_tao_lai, chi_co_ban_moi, khac_byte của png) đều dừng.
    if tl.get("file_khong_giong") or any(b["ma_thoat"] != 0 for b in tl["buoc"]):
        raise SystemExit("Tái lập chưa đạt (results/khoa/tai_lap.json); không ghi khoa.json")
    image_id = os.environ.get("KHOA_IMAGE_ID", "")
    if not image_id.startswith("sha256:"):
        raise SystemExit("Thiếu KHOA_IMAGE_ID (docker image inspect -f '{{.Id}}' svd-citation:cpu)")
    if os.environ.get("OPENBLAS_NUM_THREADS") != "4":
        raise SystemExit("Chạy với OPENBLAS_NUM_THREADS=4 như mọi lần chạy ngày 12–15")
    kc = kiem_chon(q, c, e, l2, e1_dd)
    canh_bao = []
    for t, r in kc.items():
        for m, v in r.items():
            if v["khop_script"]:
                continue
            if not v.get("sat_nhau"):
                raise SystemExit(f"{t} {m}: áp lại quy tắc cho kết quả khác script ở chỗ không sát nhau")
            if v.get("khop_day_du") is False:
                raise SystemExit(f"{t} {m}: trung bình đầy đủ cho lựa chọn khác script")
            canh_bao.append(f"{t} {m}: bản làm tròn chọn {v['chon']}, script chọn {v['script_chon']} (sát nhau"
                            + ("; trung bình đầy đủ xác nhận lựa chọn của script)" if v.get("khop_day_du") else ")"))
    for x in canh_bao:
        print("CẢNH BÁO:", x)
    bl = bien_luoi(q, c, e, l2)
    with open("results/khoa/kiem_chon.json", "w", encoding="utf8", newline="\n") as g:
        json.dump({"ghi_chu": "áp lại quy tắc trên trung bình làm tròn 4 chữ số; chọn thật dùng số đầy đủ; "
                              f"sat_nhau: khoảng cách < {SAT_NHAU}",
                   "canh_bao_lam_tron": canh_bao, "ket_qua": kc, "diem_chan_bien_luoi": bl}, g, ensure_ascii=False,
                  indent=1, default=list)
        g.write("\n")

    dg = doc(NGUON["danh_gia"])["ket_qua_that"]
    khoa = {
        "mo_ta": "Cấu hình khoá trước khi chạy tập kiểm thử (đề cương 3.5, 4.6, 5.3; checklist ngày 15). Mọi tham số "
                 "chọn trên truy vấn phát triển, mỗi tập riêng, so trên trung bình đầy đủ. Từ tag khoa-cau-hinh không "
                 "đổi tham số hay quy tắc. Ngày 20 chạy tập kiểm thử đúng một lần với các cấu hình dưới đây, không "
                 "chọn lại tham số trên tập kiểm thử.",
        "ngay_khoa": "2026-12-19",
        "ngay_khoa_ghi_chu": "ngày chốt các lựa chọn cuối (Holm theo từng tập, L2, mức ý nghĩa và quy tắc kết luận: "
                             "19/12/2026; tham số các phương pháp khác chọn ngày 18/12/2026); tag khoa-cau-hinh gắn ở "
                             "commit chứa file này (ngày ghi trong git)",
        "ma_nguon": {"commit_tai_lap": tl["commit"],
                     "blob_git": {f: blob_git_lf(f) for f in FILE_MA},
                     "ghi_chu": "blob_git: mã băm blob git (CRLF đổi thành LF, trừ .csv) của mọi file mã và cấu hình ảnh "
                                "hưởng tới điểm, trừ chính khoa.json. Phương án worktree: sau tag, nhánh chính vẫn được commit "
                                "(ngày 16–17 có thể sửa src/); ngày 20 không chạy ở cây chính mà ở worktree "
                                "../SVD_Citation_khoa dựng ở đúng commit của tag. results/kiem_thu/_chay_cham_khoa.sh "
                                "chỉ đòi tag tồn tại, worktree ở đúng commit của tag và worktree sạch (không đòi HEAD = "
                                "tag hay cây chính sạch); container gắn worktree vào /lab, không gắn cây chính. "
                                "_cham_khoa.py từ chối chấm tập kiểm thử nếu /lab/.git không phải file worktree khoá hoặc "
                                "một file trong danh sách này khác bản khoá. tests/test_khoa.py so chặt các file configs/; "
                                "file mã lệch thì bỏ qua có lý do (đã sửa sau tag, ngày 20 vẫn chạy mã của tag)."},
        "moi_truong": {"openblas_num_threads": 4, "omp_num_threads": 4, "image_id": image_id,
                       "phien_ban": phien_ban(), "blas": tl["may"]["blas"],
                       "ghi_chu": "SVD S2 tất định với cùng BLAS và cùng số luồng; _cham_khoa.py kiểm lại các mục này"},
        "file_khoa_sha256": {f: sha256(f) for f in FILE_KHOA},
        "du_lieu": {
            "ban_ghi": "/data/nho/docs.json", "tom_tat": "/data/tom_tat/tom_tat_sach.jsonl",
            "sha256": {f: sha256(f) for f in DU_LIEU},
            "co": {"so_ban_ghi_docs": len(doc(DU_LIEU[0])),
                   "so_dong_tom_tat": sum(1 for x in open(DU_LIEU[1], encoding="utf8") if x.strip())},
            "file_doc": "kho chỉ đọc hai file trên (src.data.doc_ban_ghi, src.abstracts.doc_tom_tat_sach) và các file "
                        "configs/ ở file_khoa_sha256",
            "tom_tat_toi_thieu_tu": 20, "van_ban_tai_lieu": "tiêu đề kèm tóm tắt", "van_ban_truy_van": "chỉ tiêu đề",
            "tap": {t: {"file_truy_van": f"configs/truy_van_{t}_v2.csv", "so_truy_van_phat_trien": dg[t]["so_truy_van"],
                        "kho_truoc_buoc_7": dg[t]["kho_truoc_buoc_7"], "kho_sau_buoc_7": q["ket_qua"][t]["kho"]["so_tai_lieu"]}
                    for t in TAP},
            "quy_tac": "kho = bài của tập trừ mọi truy vấn phát triển và kiểm thử; truy vấn đưa vào bằng folding-in"},
        "tien_xu_ly": {
            "so_buoc": 7, "che_do": "tieu_de_tom_tat", "lop": "src.preprocess.TienXuLy",
            "buoc": ["1: bỏ thẻ, giải mã HTML, lệnh LaTeX (giữ nội dung), email, URL, chuỗi có từ 2 dấu _, tiền tố cố "
                     "định, trích dẫn trang bìa, [ITAL], câu khuôn mẫu",
                     "2: chữ thường, tách chuỗi chữ cái Unicode dài từ 3", "3: bỏ số và từ ngắn",
                     "4: bỏ stop word tiếng Anh và tiếng Đức", "5: stemming Snowball (english), có nhớ đệm",
                     "6: bỏ từ có df < 2 hoặc df > ngưỡng × số tài liệu của kho", "7: bỏ tài liệu còn dưới 2 từ"],
            "do_dai_tu_toi_thieu": 3, "df_toi_thieu": pp.DF_TOI_THIEU,
            "ti_le_df_toi_da": {"tieu_de_tom_tat": pp.TI_LE_DF_TOI_DA_TOM_TAT, "tieu_de": pp.TI_LE_DF_TOI_DA},
            "so_tu_toi_thieu_moi_tai_lieu": pp.SO_TU_TOI_THIEU,
            "stop_word": {"anh": "scikit-learn ENGLISH_STOP_WORDS trừ các từ giữ lại",
                          "duc": "NLTK german (src/stop_word_duc.txt) trừ các từ không bỏ",
                          "giu_lai": sorted(pp.GIU_LAI), "khong_bo_duc": sorted(pp.KHONG_BO_DUC),
                          "so_tu": len(pp.TU_DUNG),
                          "sha256_danh_sach": hashlib.sha256("\n".join(sorted(pp.TU_DUNG)).encode("utf8")).hexdigest()},
            "stemming": True, "thuat_toan_stem": "Snowball english (NLTK)",
            "df_tinh_tren": "kho tài liệu sau bước 7, không dùng truy vấn"},
        "trong_so": {
            "tf_idf": {"cong_thuc": "(1 + ln tf) · ln(n / df), chuẩn hoá mỗi cột về độ dài 1", "lop": "src.weighting.TfIdf"},
            "bm25": {"cong_thuc": "ln(1 + (n − df + 0,5)/(df + 0,5)) · tf(k1 + 1)/(tf + k1(1 − b + b·|d|/avgdl))",
                     "lop": "src.weighting.BM25", "luoi_k1": q["luoi_k1"], "luoi_b": q["luoi_b"],
                     "mac_dinh": {"k1": wt.K1_MAC_DINH, "b": wt.B_MAC_DINH},
                     "tham_so_theo_tap": {t: {"k1": q["ket_qua"][t]["chon_bm25"]["k1"], "b": q["ket_qua"][t]["chon_bm25"]["b"]}
                                          for t in TAP}},
            "kieu_so": "float64"},
        "svd": {"thuat_toan": "S2", "mo_ta": "Golub–Kahan–Lanczos, tái trực giao đầy đủ hai lần",
                "seed": q["svd"]["seed"], "tol": sv.TOL_S2_MAC_DINH, "tieu_chi_dung": "β_j |e_jᵀ x_i| ≤ tol · θ_1 với mọi i ≤ k",
                "k_max": q["svd"]["k_max"], "cach": "tính một lần ở k_max rồi cắt cho các k nhỏ hơn",
                "kiem_tra_moi": q["svd"]["kiem_tra_moi"], "so_buoc_toi_da": "min(min(m, n), 4 · k_max)",
                "ma_tran_LSA": "L1: tf×idf từ × tài liệu; L2: BM25 (k1, b của T2) từ × tài liệu, cột chuẩn hoá về "
                               "độ dài 1", "ma_tran_CA": "S = D_r^(−1/2)(P − r cᵀ)D_c^(−1/2) qua toán tử thưa",
                "khong_lien_thong": "CA: dừng chương trình nếu đồ thị tài liệu – từ có hơn một thành phần liên thông "
                                    "hoặc S2 trả σ > 0,999 (hai kho đều liên thông)",
                "truy_van": "LSA: U_kᵀq rồi cosine với Σ_k v_j; CA: (q/Σq) D_c^(−1/2) V_k rồi cosine"},
        "luoi": {"k": q["cac_k"], "alpha": list(CAC_ALPHA), "a_T3": list(CAC_A), "dung_sai_chon": DUNG_SAI_CHON,
                 "khao_sat_phu_khong_chon": {"k": 50, "alpha_tren_0_5": [0.6, 0.7, 0.8, 0.9, 1.0]}},
        "quy_tac_chon": {
            "buoc_1": "(k1, b) theo nDCG@10 cao nhất của riêng BM25 trên lưới k1 × b",
            "hoa_buoc_1": "so chính xác trên trung bình đầy đủ (không dung sai): nDCG@10 bằng nhau thì R@100 cao hơn, "
                          "rồi k1 nhỏ hơn, rồi b nhỏ hơn (max trên lưới đã sắp tăng dần với khoá (nDCG@10, R@100))",
            "buoc_2": "(k, α) có R@100 cao nhất trong các cấu hình có nDCG@10 không thấp hơn tham chiếu quá 0,002",
            "hoa_buoc_2": "R@100 bằng nhau (đến 1e-12): nDCG@10 cao hơn, rồi k nhỏ hơn, rồi α nhỏ hơn",
            "nguong_buoc_2": "đạt khi nDCG@10 ≥ nDCG@10(tham chiếu) − 0,002 − 1e-12 (src.retrieval.chon_cau_hinh)",
            "du_phong_H3": "H3 không có α = 0 nên có thể không k nào đạt ngưỡng; khi đó lấy k có nDCG@10 cao nhất (so "
                           "chính xác, hoà lấy k nhỏ hơn) và ghi chú. Ở cả hai tập trên truy vấn phát triển H3 đều đạt "
                           "ngưỡng, nên nhánh này không dùng",
            "k_rieng": "L1, L2, CA1: nDCG@10 cao nhất của riêng phương pháp; hoà (so chính xác): R@100 cao hơn, rồi k "
                       "nhỏ hơn",
            "a_T3": "nDCG@10 cao nhất của riêng T3; hoà: R@100 cao hơn, rồi a nhỏ hơn",
            "so_sanh": "trung bình đầy đủ (float64), không làm tròn; mỗi tập chọn riêng",
            "min_max": "theo từng truy vấn; max = min cho điểm 0 ở mọi tài liệu; kết hợp chỉ coi truy vấn rỗng khi "
                       "rỗng với cả hai nguồn",
            "rrf": "hạng tính trên toàn kho, tài liệu hoà điểm nhận cùng hạng, hằng số 60"},
        "cau_hinh": {t: cau_hinh_tap(t, q, c, e, p, l2) for t in TAP},
        "diem_chan_bien_luoi": bl,
        "danh_gia": {
            "chi_so": {"nDCG@10": "độ lợi nhị phân, mẫu là DCG lý tưởng với min(10, R)",
                       "P@10": "mẫu luôn là 10", "R@100": "chia cho min(100, R)"},
            "do_sau_xep_hang": ev.K_XEP_HANG, "ten_chi_so": list(ev.TEN_CHI_SO),
            "pha_hoa": {"cach": "hoán vị ngẫu nhiên cố định của kho", "seed": ev.SEED_HOA_DIEM},
            "truy_van_rong": "mọi chỉ số bằng 0, vẫn tính vào trung bình",
            "bootstrap": {"loai": "theo cụm tạp chí, phương pháp phân vị", "so_lan": ev.SO_LAN, "seed": ev.SEED,
                          "muc": 0.95, "kem": "bootstrap theo truy vấn chỉ báo kèm"},
            "hoan_vi": {"loai": "theo cặp, đổi dấu tổng chênh của từng tạp chí, hai phía, p = (1 + #)/(B + 1)",
                        "so_lan": ev.SO_LAN, "seed": ev.SEED},
            "holm": {
                "cap_chinh": [{"cap": "T2 − T1", "chi_so": "nDCG@10", "gia_thuyet": "H2a", "chieu": "> 0",
                               "nguon_chieu": "đề cương mục 2, RQ2: BM25 tốt hơn TF-IDF ở nDCG@10"},
                              {"cap": "T2 − L1", "chi_so": "nDCG@10", "gia_thuyet": "H2b", "L1": "k chọn riêng của tập",
                               "chieu": "> 0", "nguon_chieu": "đề cương mục 2, RQ2: LSA thuần kém BM25 ở nDCG@10"},
                              {"cap": "H2 − T2", "chi_so": "R@100", "gia_thuyet": "H3", "chieu": "> 0",
                               "nguon_chieu": "đề cương mục 2, RQ3: kết hợp tăng R@100 mà không làm giảm nDCG@10 quá "
                                              "0,005"},
                              {"cap": "H2 − H1", "chi_so": "nDCG@10", "gia_thuyet": "đóng góp của BM25", "chieu": "> 0",
                               "nguon_chieu": "đề cương 5.1 (H1: tách đóng góp của BM25): thay tf×idf bằng BM25 trong "
                                              "kết hợp tốt hơn"}],
                "cap_bo_tro_hieu_chinh_rieng": [
                    {"cap": "CA1 − L1", "chi_so": "nDCG@10", "chieu": "> 0",
                     "nguon_chieu": "đề cương 5.1: loại ảnh hưởng của tổng hàng và cột có giúp LSA không"},
                    {"cap": "CA2 − T2", "chi_so": "R@100", "chieu": "> 0",
                     "nguon_chieu": "đề cương 5.1: BM25 + CA có hơn BM25 không"}],
                "bao_rieng_khong_hieu_chinh": [
                    {"cap": "T3 − T2", "chi_so": ["R@100", "nDCG@10"], "cau_hoi": "tăng R@100 mà không cần SVD"},
                    {"cap": "H3 − T2", "chi_so": ["R@100", "nDCG@10"], "cau_hoi": "RRF so với BM25"},
                    {"cap": "L2 − L1", "chi_so": ["nDCG@10", "R@100"], "cau_hoi": "trọng số đầu vào của LSA"},
                    {"muc": "E1 (H2c)", "chi_so": ["nDCG@10", "R@100"],
                     "so_sanh": "(T2_co_dinh − L1_chon)_tiêu đề − (T2_co_dinh − L1_chon)_tóm tắt; kèm từng phương pháp "
                                "tóm tắt − tiêu đề và độ nhạy với L1 k = 100"},
                    {"muc": "P1", "chi_so": ["nDCG@10", "R@100"], "so_sanh": "không stemming − stemming, từng phương pháp"},
                    {"muc": "độ nhạy theo k", "chi_so": ["nDCG@10"], "so_sanh": "T2 − L1 ở mọi k, chỉ mô tả"}],
                "pham_vi_ho": "mỗi tập là một họ riêng: 4 cặp chính hiệu chỉnh với m = 4 trong tập chính và riêng m = 4 "
                              "trong tập mở rộng; 2 cặp bổ trợ hiệu chỉnh riêng với m = 2 trong từng tập (quyết định "
                              "của sinh viên, 19/12/2026). Không có quy tắc kết luận gộp hai tập; hai tập báo cạnh nhau.",
                "m": {"cap_chinh": 4, "cap_bo_tro": 2},
                "p_vao_holm": "p hoán vị hai phía của đúng chỉ số ghi ở từng cặp"},
            "dieu_kien_H3": {"cap": "H2 − T2", "chi_so": "nDCG@10", "dat_khi": "cận dưới CI 95% bootstrap cụm > −0,005",
                             "nguong": -0.005},
            "ket_luan_ci_rong": "chưa đủ bằng chứng, không phải không có khác biệt",
            "muc_y_nghia": 0.05,
            "quy_tac_ket_luan": {
                "ap_dung": "6 cặp trong hai họ Holm của mỗi tập; số đầy đủ (không làm tròn); CI là CI 95% bootstrap cụm",
                "tieu_chi": "tiêu chí quyết định duy nhất là p sau Holm; CI cụm 95% (chưa hiệu chỉnh) chỉ để ghi lý do",
                "thu_tu": "xét điều kiện H3 trước, rồi đến p sau Holm",
                "khong_dat_H3": "cặp H2 − T2 (R@100): cận dưới CI cụm nDCG@10 của H2 − T2 không > −0,005 → "
                                "\"không đạt (hỏng điều kiện nDCG@10)\"",
                "dat": "p_holm ≤ muc_y_nghia và chênh A − B > 0 (với H3: thêm điều kiện nDCG@10 đạt)",
                "nguoc_gia_thuyet": "p_holm ≤ muc_y_nghia và chênh < 0",
                "chua_du_bang_chung": "p_holm > muc_y_nghia, bất kể CI. Nếu CI cụm 95% chưa hiệu chỉnh không chứa 0 thì "
                                      "lý do ghi \"CI cụm chưa hiệu chỉnh không chứa 0 nhưng p sau Holm > 0,05; hai "
                                      "phương pháp khác nhau\"; nếu chênh < 0 thì lý do ghi chiều ngược",
                "bao_rieng": "các mục báo riêng không có kết luận đạt/không đạt; chỉ báo chênh, CI, p chưa hiệu chỉnh",
                "ham": "results/kiem_thu/_cham_khoa.py::ket_luan"}},
        "nhan": {"dinh_nghia": "cùng tạp chí sau gộp tên", "ham": "src.evaluation.nhan_danh_gia",
                 "bang_gop": "configs/gop_tap_chi.csv", "so_cap_gop": len(ev.doc_bang_gop_tap_chi()),
                 "dung_cho": "ma trận liên quan và cụm tạp chí của bootstrap, hoán vị"},
        "tai_lap": {"file": NGUON["tai_lap"], "commit": tl["commit"], "ket_qua": tl["tom_tat_so_sanh"],
                    "ghi_chu": "chạy lại từ docs.json và tóm tắt đã lưu trong một container mới; json/csv giống hệt"},
        "nguon_so_lieu": {k: v for k, v in NGUON.items() if k != "tai_lap"},
        "cham_tay": {
            "nguon": "đề cương 5.4; truy vấn ở configs/truy_van_cham_tay.csv (6 câu, viết trước khi xem kết quả)",
            "kho": "mo_rong",
            "ly_do_kho": "6 câu thuộc 6 lĩnh vực (y khoa đến lịch sử); kho mở rộng có nhiều tạp chí hơn và gấp đôi số "
                         "bài nên ít câu không có bài liên quan; kho là bài của tập mở rộng trừ mọi truy vấn phát triển "
                         "và kiểm thử của tập mở rộng, như khi chấm tự động",
            "luu_y_kho": "kho mở rộng vẫn chứa bài của các truy vấn kiểm thử TẬP CHÍNH dưới dạng tài liệu (chúng chỉ bị "
                         "bỏ khỏi kho của tập chính). Chấm tay diễn ra sau tag, với câu truy vấn tự viết, không dùng nhãn "
                         "tạp chí của các bài đó, nên không ảnh hưởng tham số đã khoá",
            "phuong_phap": {"T2": {"k1": cau_k1b("mo_rong", q)[0], "b": cau_k1b("mo_rong", q)[1]},
                            "L1": {"k": q["ket_qua"]["mo_rong"]["L1_chon"]["k"]},
                            "H2": {"k": q["ket_qua"]["mo_rong"]["chon"]["H2"]["k"],
                                   "alpha": q["ket_qua"]["mo_rong"]["chon"]["H2"]["alpha"]},
                            "ghi_chu": "đúng cấu hình khoá của tập mở rộng; tiền xử lý tiêu đề kèm tóm tắt, ngưỡng df "
                                       "0,5; câu truy vấn đi qua bien_doi_truy_van như một tiêu đề"},
            "top": 10, "so_cap_toi_da": 180,
            "gop": "hợp top 10 của ba phương pháp theo từng truy vấn, bỏ cặp (truy vấn, DOI) trùng; số cặp ≤ 180",
            "xao_tron": {"seed": 20260105, "cach": "numpy.random.default_rng(seed).permutation trên danh sách cặp đã "
                         "sắp theo (mã truy vấn, DOI); file cho người chấm không có tên phương pháp hay hạng"},
            "cham_lai": {"so_cap": 30, "seed": 20260111, "sau_it_nhat_ngay": 5, "kappa": "có trọng số bậc hai",
                         "cach_rut": "numpy.random.default_rng(20260111).choice(n, 30, replace=False) trên danh sách n "
                                     "cặp đã sắp theo (mã truy vấn, DOI); người chấm không xem nhãn lần đầu"},
            "thang": {"0": "không liên quan", "1": "liên quan một phần", "2": "rất liên quan"},
            "noi_luu": "file cặp có tiêu đề và tóm tắt chỉ lưu ở /data/tom_tat/cham_tay/; repo chỉ lưu mã truy vấn, "
                       "DOI, nhãn và bảng ánh xạ phương pháp (mở sau khi chấm xong)",
            "chi_so": "nDCG@10 (độ lợi 0, 1, 2) và P@10 (nhãn ≥ 1) trên nhãn lần chấm đầu"},
        "cau_hoi_can_xac_nhan_truoc_tag": [],
        "chay_kiem_thu": {"so_lan": 1,
                          "dieu_kien": "tag bắt buộc là khoa-cau-hinh (KHOA_TAG khác thì dừng); script vỏ trùng bản ở tag; "
                                       "worktree ../SVD_Citation_khoa ở đúng commit của tag và sạch; nhãn image "
                                       "svd-citation:khoa trùng moi_truong.image_id; container gắn worktree (không đòi "
                                       "HEAD = tag hay cây chính sạch); worktree này chỉ dùng cho tập kiểm thử; docker ps -q rỗng "
                                       "trước khi chấm (có container đang chạy thì dừng)",
                          "chay_kho": "sh results/kiem_thu/_chay_cham_khoa.sh \"<ghi chú máy>\" chay_kho (dựng worktree "
                                      "riêng ../SVD_Citation_khoa_thu, kiểm tag, worktree và image, chấm truy vấn phát "
                                      "triển, chép kết quả về results/kiem_thu/chay_kho/ rồi xoá worktree thử); chế "
                                      "độ kiem_tra chỉ kiểm, dừng trước docker",
                          "lenh": "git show khoa-cau-hinh:results/kiem_thu/_chay_cham_khoa.sh > "
                                  "../_chay_cham_khoa_tag.sh (trong Git Bash); sh ../_chay_cham_khoa_tag.sh \"<ghi chú máy>\" kiem_thu "
                                  "(chạy từ thư mục repo chính; dùng bản script vỏ lấy từ tag, script tự so blob của "
                                  "chính nó với tag)",
                          "script": "results/kiem_thu/_cham_khoa.py",
                          "vo": "results/kiem_thu/_chay_cham_khoa.sh",
                          "chay_thu_phat_trien": "results/kiem_thu/doi_chieu_phat_trien.json",
                          "chay_lai": "Lỗi kỹ thuật trước khi in số (OOM, mất điện, lỗi môi trường) thì được chạy lại "
                                      "đúng một lần trên worktree dựng mới; xoá worktree cũ bằng `git worktree remove "
                                      "--force`; ghi cả hai lần vào `_may.log`. Có file đánh dấu "
                                      "results/kiem_thu/kiem_thu/_da_bat_dau_cham mà không có file cham_khoa_kiem_thu* "
                                      "nào (ở cây chính hay trong worktree) và log không có dòng số chỉ số (dòng bắt đầu "
                                      "bằng SO_CHI_SO) thì được chạy lại một lần bằng "
                                      "--dung_lai. Có bất kỳ file số nào thì không chạy lại. Script vỏ tự kiểm các điều "
                                      "kiện này. _cham_khoa.py chấm xong cả hai tập rồi mới ghi mọi file số "
                                      "(csv, json) và in dòng SO_CHI_SO, nên hỏng giữa chừng thì không có số nào.",
                          "lenh_chay_lai": "sh ../_chay_cham_khoa_tag.sh \"<ghi chú máy>\" kiem_thu --dung_lai",
                          "image": "svd-citation:khoa: nhãn gắn lúc gắn tag (docker tag <image_id> svd-citation:khoa), "
                                   "ID phải trùng moi_truong.image_id; không xoá nhãn này trước ngày 20",
                          "service": "cham trong compose.yaml (mọi /data chỉ đọc)",
                          "du_phong_image": "lúc gắn tag: docker save svd-citation:khoa -o ../SVD_Citation_image_khoa.tar "
                                            "(ngoài repo) và ghi SHA-256 của file tar. Mất nhãn thì kiểm SHA-256 của file, "
                                            "docker load -i ../SVD_Citation_image_khoa.tar rồi docker tag <image_id> "
                                            "svd-citation:khoa; ID phải trùng moi_truong.image_id. Không build lại image",
                          "luu_y": "script chỉ đọc cấu hình trong file này, không có nhánh chọn tham số; kiểm SHA truy "
                                   "vấn, SHA dữ liệu, blob mã, môi trường và tag trước khi chấm"},
    }
    with open("configs/khoa.json", "w", encoding="utf8", newline="\n") as g:
        json.dump(khoa, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print(json.dumps({t: {m: {x: y for x, y in v.items() if x in ("k", "alpha", "k1", "b", "a")}
                          for m, v in khoa["cau_hinh"][t].items()} for t in TAP}, ensure_ascii=False))
    print("\n".join(bl))


if __name__ == "__main__":
    main()
