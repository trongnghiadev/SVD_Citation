"""Chẩn đoán: vì sao T1, T2 trên dữ liệu cũ (chỉ tiêu đề) với quy trình chính thức thấp hơn biến thể thăm dò.

Cùng kho và 1.000 truy vấn phát triển cũ (``/data/tham_do/ma/truy_van_chinh.csv``, ngoài repo) như phần kiểm
tra mã của ``_danh_gia_t1_t2.py``. Bật lần lượt từng thay đổi của quy trình chính thức so với mã thăm dò (đề
cương mục 3.4, chốt 17/12/2026 trước mọi điểm truy hồi), theo chuỗi:

    tham_do -> the_html -> khuon_mau_latex_email_url -> stop_word_duc (= chính thức đủ 7 bước)

- ``the_html``: bước 1 chỉ bỏ thẻ và giải mã ký tự HTML/XML (``lam_sach(..., latex_email_url=False)``).
- ``khuon_mau_latex_email_url``: bật phần còn lại của bước 1 chốt ngày 17/12/2026, gồm khuôn mẫu và tiền tố
  cố định (``bo_khuon_mau``: "Abstract <mã>:", "ChemInform Abstract:", trích dẫn bìa "Angew. Chem.",
  "Frontispiz", "Titelbild", "Note:"...), email, URL, mã có từ 2 dấu ``_`` và lệnh LaTeX. Cờ
  ``latex_email_url`` của ``lam_sach`` bật/tắt cả nhóm này cùng lúc.
- ``stop_word_duc``: thêm stop word tiếng Đức.

Với mỗi bước: mức đổi nDCG@10 trung bình của T1, T2; **tách theo tạp chí của truy vấn** (tổng chênh của
các truy vấn thuộc tạp chí / số truy vấn), phần do truy vấn trở thành rỗng; và để biết nguyên nhân, đếm theo
tạp chí số tiêu đề (kho + truy vấn) bị bước đó làm đổi danh sách từ, cùng các **gốc từ bị bỏ** nhiều nhất
(chỉ gốc từ và số đếm, không lưu tiêu đề). Không đổi quy trình đã chốt; chỉ để giải thích.

Chạy: ``docker compose run --rm lab python results/danh_gia/_chan_doan_tien_xu_ly.py``.
Ghi ``results/danh_gia/chan_doan_tien_xu_ly.json``.
"""
import importlib.util
import json
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.retrieval import diem_bm25, diem_tf_idf, truy_van_rong  # noqa: E402
from src.weighting import BM25, TfIdf  # noqa: E402

_spec = importlib.util.spec_from_file_location("_dg", "results/danh_gia/_danh_gia_t1_t2.py")
_dg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dg)

CHUOI = [("tham_do", None),
         ("the_html", dict(tu_dung=pp.TU_DUNG_ANH, latex_email_url=False)),
         ("khuon_mau_latex_email_url", dict(tu_dung=pp.TU_DUNG_ANH)),
         ("stop_word_duc", {})]
TOP = 6


def do(tu_kho, tv, tu_q, nhan_kho, nhan_q):
    m1 = TfIdf().hoc(tu_kho, tv)
    m2 = BM25.tu_tf_idf(m1)
    kh = ev.khoa_hoa_ngau_nhien(m1.n)
    r = {"kho": m1.n, "tu": len(tv)}
    theo_q = {}
    for ma, f, mh in (("T1", diem_tf_idf, m1), ("T2", diem_bm25, m2)):
        rong = truy_van_rong(mh, tu_q)
        cs = ev.danh_gia(f(mh, tu_q), nhan_q, nhan_kho, truy_van_rong=rong, khoa_hoa=kh)
        r[ma] = round(float(cs["nDCG@10"].mean()), 4)
        r[f"rong_{ma}"] = int(rong.sum())
        theo_q[ma] = (cs["nDCG@10"], rong)
    return r, theo_q


def tach_theo_tap_chi(truoc, sau, nhan_q):
    """Mức đổi nDCG@10 trung bình tách theo tạp chí của truy vấn và phần do truy vấn mới rỗng."""
    ra = {}
    N = len(nhan_q)
    nq = np.asarray(nhan_q)
    for ma in ("T1", "T2"):
        a, _ = truoc[ma]
        b, rong_b = sau[ma]
        rong_a = truoc[ma][1]
        d = b - a
        tong = d.sum() / N
        gop = defaultdict(float)
        for j, x in zip(nq, d):
            gop[j] += x / N
        xep = sorted(gop.items(), key=lambda kv: kv[1])
        moi_rong = rong_b & ~rong_a
        ra[ma] = {"doi": round(float(tong), 4),
                  "top_tap_chi": [{"tap_chi": j, "doi": round(v, 4),
                                   "ti_le": round(v / tong, 3) if tong else None} for j, v in xep[:TOP]],
                  "ti_le_top_4": round(sum(v for _, v in xep[:4]) / tong, 3) if tong else None,
                  "so_truy_van_moi_rong": int(moi_rong.sum()),
                  "phan_do_truy_van_moi_rong": round(float(d[moi_rong].sum() / N), 4),
                  "ti_le_do_truy_van_moi_rong": round(float(d[moi_rong].sum() / N / tong), 3) if tong else None,
                  "tap_chi_truy_van_moi_rong": dict(Counter(nq[moi_rong]).most_common())}
    return ra


def nguyen_nhan(tieu_de, nhan, f_truoc, f_sau):
    """Theo tạp chí: số tiêu đề đổi danh sách từ; tổng thể: gốc từ bị bỏ nhiều nhất (chỉ số đếm)."""
    doi = Counter()
    bo = Counter()
    bo_theo_tc = defaultdict(Counter)
    for t, j in zip(tieu_de, nhan):
        a, b = Counter(f_truoc(t)), Counter(f_sau(t))
        if a != b:
            doi[j] += 1
            mat = a - b
            bo.update(mat)
            bo_theo_tc[j].update(mat)
    return {"so_tieu_de_doi": sum(doi.values()),
            "tap_chi_nhieu_nhat": [{"tap_chi": j, "so_tieu_de": c,
                                    "goc_tu_bi_bo": dict(bo_theo_tc[j].most_common(5))}
                                   for j, c in doi.most_common(TOP)],
            "goc_tu_bi_bo_nhieu_nhat": dict(bo.most_common(15))}


def main():
    docs = dt.doc_ban_ghi(dt.DOCS)
    bai, _, _ = dt.pheu_loc(docs, {})
    cu = dt.loc_theo_nguong(bai, dt.NGUONG_CHINH)
    q = dt.doc_truy_van_csv(_dg.TRUY_VAN_CU)
    kho = sorted((b for b in cu if b.doi not in q["phat_trien"] | q["kiem_thu"]), key=lambda b: b.doi)
    pt = sorted(q["phat_trien"])
    tq = [docs[d][1] for d in pt]
    nq = [docs[d][2] for d in pt]
    ra, theo_q, ham = {}, {}, {}
    for ten, kw in CHUOI:
        if kw is None:
            tv, tk, giu = _dg.buoc_6_7([_dg.tu_tho(b.tieu_de) for b in kho])
            s = set(tv)
            ra[ten], theo_q[ten] = do(tk, tv, [[w for w in _dg.tu_tho(t) if w in s] for t in tq],
                                      [b.tap_chi for b, g in zip(kho, giu) if g], nq)
            ham[ten] = _dg.tu_tho
        else:
            p = pp.TienXuLy("tieu_de", **kw).hoc([b.tieu_de for b in kho])
            ra[ten], theo_q[ten] = do(p.tu_kho, p.tu_vung, p.bien_doi_truy_van(tq),
                                      [b.tap_chi for b, g in zip(kho, p.giu) if g], nq)
            ham[ten] = (lambda kw_: lambda t: pp.tien_xu_ly(t, **kw_))(kw)
        print(ten, ra[ten], flush=True)
    tat_ca_td = [b.tieu_de for b in kho] + tq
    tat_ca_nhan = [b.tap_chi for b in kho] + nq
    buoc = {}
    for (truoc, _), (sau, _) in zip(CHUOI, CHUOI[1:]):
        buoc[sau] = {"tach_theo_tap_chi": tach_theo_tap_chi(theo_q[truoc], theo_q[sau], nq),
                     "nguyen_nhan": nguyen_nhan(tat_ca_td, tat_ca_nhan, ham[truoc], ham[sau])}
        print(sau, json.dumps(buoc[sau]["tach_theo_tap_chi"], ensure_ascii=False), flush=True)
    tong = tach_theo_tap_chi(theo_q["tham_do"], theo_q["stop_word_duc"], nq)
    print("tong", json.dumps(tong, ensure_ascii=False), flush=True)
    out = {"bien_the": ra, "tung_buoc": buoc, "tong_tham_do_den_chinh_thuc": tong,
           "ghi_chu": "chỉ truy vấn phát triển cũ; số đếm và gốc từ, không có văn bản tiêu đề"}
    with open("results/danh_gia/chan_doan_tien_xu_ly.json", "w", encoding="utf8", newline="\n") as g:
        json.dump(out, g, ensure_ascii=False, indent=1)
        g.write("\n")


if __name__ == "__main__":
    main()
