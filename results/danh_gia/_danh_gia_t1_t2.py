"""Đánh giá T1 (tf×idf cosine) và T2 (BM25 mặc định k1 = 1,2; b = 0,75) — checklist ngày 11.

Mỗi phương pháp chạy hai lần (checklist mục 6):

1. **Kiểm tra mã** (``kiem_tra_ma``): chỉ tiêu đề, dữ liệu và truy vấn phát triển **cũ**
   (``/data/tham_do/ma/truy_van_chinh.csv``, 1.000 truy vấn phát triển; kho = 8.299 bài của tập chính cũ trừ
   2.000 DOI của file đó). 🔢 nDCG@10: T1 0,174; T2 0,182 (thăm dò: 0,1736 / 0,1814 với 20 từ được giữ lại).
   Hai biến thể tiền xử lý: ``tham_do`` (tách từ trực tiếp trên tiêu đề thô, như mã thăm dò) và
   ``chinh_thuc`` (7 bước của ``src/preprocess.py``, chế độ ``tieu_de``).
2. **Kết quả thật** (``ket_qua_that``): tiêu đề kèm tóm tắt, tập chính và tập mở rộng mới, truy vấn của
   phần ``--tap`` (mặc định ``phat_trien``) trong ``configs/truy_van_*_v2.csv``. Kho = tập trừ **mọi** truy
   vấn (cả hai phần), như giao thức mục 3.5. Chưa có số để đối chiếu.

Với mỗi lần chạy: P@10, R@100, nDCG@10 trung bình; chênh T2 − T1 với khoảng tin cậy 95% bootstrap theo cụm
tạp chí và theo truy vấn (10.000 lần), p của kiểm định hoán vị theo cặp ở mức tạp chí (10.000 lần).
Holm áp dụng cho bốn cặp chỉ định trước ở ngày 19; ở đây chỉ có cặp T2 − T1 nên ghi p chưa hiệu chỉnh.

Phần ``kiem_thu`` bị từ chối khi repo chưa có tag ``khoa-cau-hinh`` (đề cương mục 3.5).

Chạy: ``docker compose run --rm lab python results/danh_gia/_danh_gia_t1_t2.py --tap phat_trien``.
Ghi ``results/danh_gia/danh_gia_t1_t2_<phần>.json`` (``<phần>`` = giá trị ``--tap``) và
``theo_truy_van_<tập>_<chế độ>[_<phần>].csv`` (DOI, tạp chí và chỉ
số của từng truy vấn phát triển; không có văn bản tiêu đề hay tóm tắt).
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402
from src.retrieval import diem_bm25, diem_tf_idf, truy_van_rong  # noqa: E402
from src.weighting import BM25, TfIdf  # noqa: E402

THU_MUC = "results/danh_gia"
TRUY_VAN_CU = "/data/tham_do/ma/truy_van_chinh.csv"
SHA_KHOA = {"chinh": "2ff40cb65f8dd4a0", "mo_rong": "6c04d4470bc5847c"}
SO_THAM_DO = {"T1": {"P@10": 0.1602, "R@100": 0.0979, "nDCG@10": 0.1736},
              "T2": {"P@10": 0.1659, "R@100": 0.0992, "nDCG@10": 0.1814}}


def sha16(duong_dan):
    with open(duong_dan, "rb") as g:
        return hashlib.sha256(g.read()).hexdigest()[:16]


def co_tag_khoa():
    try:
        r = subprocess.run(["git", "tag", "-l", "khoa-cau-hinh"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() == "khoa-cau-hinh"
    except Exception:
        return False


def thong_tin_may():
    try:
        from threadpoolctl import threadpool_info
        blas = [{k: x.get(k) for k in ("internal_api", "num_threads", "version")} for x in threadpool_info()]
    except Exception as e:      # noqa: BLE001
        blas = str(e)
    import scipy
    import sklearn
    return {"python": platform.python_version(), "nen_tang": platform.platform(), "so_cpu": os.cpu_count(),
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__, "blas": blas,
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}


def tu_tho(s):
    """Biến thể thăm dò: tách từ trên tiêu đề thô (không có bước 1), stop word scikit-learn giữ 20 từ."""
    return [pp.goc_tu(w) for w in pp.tach_tu(s) if w not in pp.TU_DUNG_ANH]


def buoc_6_7(tu):
    tv = pp.chon_tu_vung(pp.dem_df(tu), len(tu))
    s = set(tv)
    loc = [[w for w in x if w in s] for x in tu]
    giu = np.array([len(set(x)) >= pp.SO_TU_TOI_THIEU for x in loc])
    return tv, [x for x, g in zip(loc, giu) if g], giu


def cham(tu_kho, tu_vung, tu_truy_van, nhan_kho, nhan_truy_van, doi_truy_van, ten):
    """Dựng T1, T2 trên kho, chấm truy vấn, tính chỉ số và so sánh. Trả (kết quả json, chỉ số theo truy vấn)."""
    t0 = time.perf_counter()
    m1 = TfIdf().hoc(tu_kho, tu_vung)
    m2 = BM25.tu_tf_idf(m1)
    t_dung = time.perf_counter() - t0
    rong_ma = {"T1": truy_van_rong(m1, tu_truy_van), "T2": truy_van_rong(m2, tu_truy_van)}
    kh = ev.khoa_hoa_ngau_nhien(m1.n)
    ra = {"kho": {"so_tai_lieu": m1.n, "so_tu": len(tu_vung)}, "so_truy_van": len(tu_truy_van),
          "so_truy_van_rong": {ma: int(r.sum()) for ma, r in rong_ma.items()},
          "so_tap_chi_truy_van": len(set(nhan_truy_van)),
          "thoi_gian_dung_ma_tran_s": round(t_dung, 3)}
    cs = {}
    for ma, f, mh in (("T1", diem_tf_idf, m1), ("T2", diem_bm25, m2)):
        rong = rong_ma[ma]
        t0 = time.perf_counter()
        S = f(mh, tu_truy_van)
        t_diem = time.perf_counter() - t0
        t0 = time.perf_counter()
        cs[ma] = ev.danh_gia(S, nhan_truy_van, nhan_kho, truy_van_rong=rong, khoa_hoa=kh)
        t_xh = time.perf_counter() - t0
        # Độ nhạy với luật phá hoà: phá hoà theo thứ tự kho (DOI) thay cho hoán vị ngẫu nhiên.
        theo_doi = ev.trung_binh(ev.danh_gia(S, nhan_truy_van, nhan_kho, truy_van_rong=rong,
                                             khoa_hoa=np.arange(m1.n)))
        so_duong = (S > 0).sum(axis=1)
        ra[ma] = {**{k: round(v, 4) for k, v in ev.trung_binh(cs[ma]).items()},
                  "pha_hoa_theo_doi": {k: round(v, 4) for k, v in theo_doi.items()},
                  "so_truy_van_duoi_100_tai_lieu_diem_duong": int((so_duong < 100).sum()),
                  "so_khong_lien_quan": cs[ma]["so_khong_lien_quan"],
                  "R_trung_vi": float(np.median(cs[ma]["R"])),
                  "thoi_gian_cham_s": round(t_diem, 3), "thoi_gian_xep_hang_va_chi_so_s": round(t_xh, 3)}
        print(ten, ma, json.dumps(ra[ma], ensure_ascii=False), flush=True)
    ss = ev.so_sanh(cs["T2"], cs["T1"], nhan_truy_van)
    ra["T2_tru_T1"] = {t: {"chenh": round(v["chenh"], 4),
                           "ci_cum": [round(v["ci_cum"]["duoi"], 4), round(v["ci_cum"]["tren"], 4)],
                           "ci_truy_van": [round(v["ci_truy_van"]["duoi"], 4), round(v["ci_truy_van"]["tren"], 4)],
                           "p_hoan_vi_cum": round(v["hoan_vi"]["p"], 4)} for t, v in ss.items()}
    ra["thong_ke"] = {"so_lan": ev.SO_LAN, "seed": ev.SEED, "seed_pha_hoa": ev.SEED_HOA_DIEM,
                      "so_cum": ss["nDCG@10"]["ci_cum"]["so_cum"]}
    print(ten, "T2-T1", json.dumps(ra["T2_tru_T1"], ensure_ascii=False), flush=True)
    hang = [{"doi": d, "tap_chi": j, **{f"{ma}_{t}": round(float(cs[ma][t][i]), 6) for ma in ("T1", "T2")
                                          for t in ev.TEN_CHI_SO}, "R": int(cs["T1"]["R"][i]),
             "rong_T1": bool(rong_ma["T1"][i]), "rong_T2": bool(rong_ma["T2"][i])}
            for i, (d, j) in enumerate(zip(doi_truy_van, nhan_truy_van))]
    return ra, hang


def ghi_csv(ten, hang):
    with open(os.path.join(THU_MUC, f"theo_truy_van_{ten}.csv"), "w", encoding="utf8", newline="") as g:
        w = csv.DictWriter(g, fieldnames=list(hang[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(hang)


def kiem_tra_ma(docs):
    bai, _, _ = dt.pheu_loc(docs, {})
    cu = dt.loc_theo_nguong(bai, dt.NGUONG_CHINH)
    q = dt.doc_truy_van_csv(TRUY_VAN_CU)
    bo = q["phat_trien"] | q["kiem_thu"]           # cả hai phần ra khỏi kho; chỉ chấm phần phát triển
    kho = sorted((b for b in cu if b.doi not in bo), key=lambda b: b.doi)
    pt = sorted(q["phat_trien"])
    ra = {"so_bai_tap_chinh_cu": len(cu), "kho_truoc_buoc_7": len(kho), "so_truy_van_phat_trien": len(pt),
          "so_tham_do": SO_THAM_DO, "sha16_truy_van_cu": sha16(TRUY_VAN_CU)}
    tieu_de_q = [docs[d][1] for d in pt]
    nhan_q = [docs[d][2] for d in pt]
    # Biến thể thăm dò.
    tv, tu_kho, giu = buoc_6_7([tu_tho(b.tieu_de) for b in kho])
    nhan_kho = [b.tap_chi for b, g in zip(kho, giu) if g]
    s = set(tv)
    tu_q = [[w for w in tu_tho(t) if w in s] for t in tieu_de_q]
    ra["tham_do"], hang = cham(tu_kho, tv, tu_q, nhan_kho, nhan_q, pt, "cu/tham_do")
    ghi_csv("cu_tieu_de_tham_do", hang)
    # Quy trình chính thức, chỉ tiêu đề.
    p = pp.TienXuLy("tieu_de").hoc([b.tieu_de for b in kho])
    nhan_kho = [b.tap_chi for b, g in zip(kho, p.giu) if g]
    ra["chinh_thuc"], hang = cham(p.tu_kho, p.tu_vung, p.bien_doi_truy_van(tieu_de_q), nhan_kho, nhan_q, pt,
                                  "cu/chinh_thuc")
    ghi_csv("cu_tieu_de_chinh_thuc", hang)
    for bt in ("tham_do", "chinh_thuc"):
        ra[bt]["lech_so_voi_tham_do_nDCG@10"] = {ma: round(ra[bt][ma]["nDCG@10"] - SO_THAM_DO[ma]["nDCG@10"], 4)
                                                 for ma in ("T1", "T2")}
    return ra


def ket_qua_that(docs, tap):
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, {b["doi"]: b["so_tu"] for b in bg})
    hai = dt.tao_hai_tap(co)
    ra = {}
    for t in ("chinh", "mo_rong"):
        duong = f"configs/truy_van_{t}_v2.csv"
        if sha16(duong) != SHA_KHOA[t]:
            raise SystemExit(f"{duong}: SHA-256 khác bản đã khoá")
        q = dt.doc_truy_van_csv(duong)
        bai = {b.doi: b for b in hai[t]["bai"]}
        kho = sorted(set(bai) - q["phat_trien"] - q["kiem_thu"])
        dq = sorted(q[tap])
        p = pp.TienXuLy("tieu_de_tom_tat").hoc([bai[d].tieu_de for d in kho], [tt[d] for d in kho])
        nhan_kho = [bai[d].tap_chi for d, g in zip(kho, p.giu) if g]
        nhan_q = [bai[d].tap_chi for d in dq]
        r, hang = cham(p.tu_kho, p.tu_vung, p.bien_doi_truy_van([bai[d].tieu_de for d in dq]), nhan_kho, nhan_q,
                       dq, f"{t}/tieu_de_tom_tat/{tap}")
        r["sha16_truy_van"] = SHA_KHOA[t]
        r["kho_truoc_buoc_7"] = len(kho)
        ra[t] = r
        ghi_csv(f"{t}_tieu_de_tom_tat_{tap}", hang)
    return ra


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tap", choices=("phat_trien", "kiem_thu"), default="phat_trien")
    a = ap.parse_args()
    if a.tap != "phat_trien" and not co_tag_khoa():
        raise SystemExit("Từ chối: chưa có tag khoa-cau-hinh; chỉ chạy phần phát triển (đề cương mục 3.5).")
    os.makedirs(THU_MUC, exist_ok=True)
    t0 = time.time()
    docs = dt.doc_ban_ghi(dt.DOCS)
    ra = {"tap": a.tap, "may": thong_tin_may(), "kiem_tra_ma": kiem_tra_ma(docs)}
    ra["ket_qua_that"] = ket_qua_that(docs, a.tap)
    ra["thoi_gian_tong_s"] = round(time.time() - t0, 1)
    with open(os.path.join(THU_MUC, f"danh_gia_t1_t2_{a.tap}.json"), "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print("xong", ra["thoi_gian_tong_s"], "s")


if __name__ == "__main__":
    main()
