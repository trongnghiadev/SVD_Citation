"""L2 – LSA trên ma trận BM25 đã chuẩn hoá cột (đề cương mục 5.1; quyết định của sinh viên trước khi khoá cấu hình).

Thiết lập song song với L1 (chương 13) để câu hỏi "trọng số đầu vào có quan trọng không?" chỉ còn một khác biệt:

- Cùng dữ liệu và tiền xử lý: tiêu đề kèm tóm tắt, ngưỡng df 50%, tập chính và mở rộng, truy vấn ``--tap``
  (mặc định ``phat_trien``), nhãn sau gộp.
- Ma trận: :math:`W` của BM25 với :math:`(k_1,b)` **đã chọn của T2 từng tập** (đọc từ
  ``results/ket_hop/quet_phat_trien.json``, không chọn lại), mỗi cột chuẩn hoá về độ dài 1
  (``retrieval.ma_tran_l2``), như cột của :math:`A` trong L1.
- Truy vấn: vector 0/1 của BM25 (phía truy vấn của :math:`s=W^Tq`), chiếu :math:`U_k^Tq`, cosine với
  :math:`\\Sigma_kv_j` (``retrieval.diem_l2``), như L1.
- SVD: S2, seed 0, tol 1e-8, một lần ở :math:`k_{\\max}=800` rồi cắt (``results/l1/_l1.py::svd_lsa``).
- *k* ∈ {100, 200, 300, 500, 800}; chọn *k* theo nDCG@10 cao nhất của riêng L2, hoà thì R@100 cao hơn, rồi *k*
  nhỏ hơn (trung bình đầy đủ, mỗi tập riêng).
- Mô tả kèm (không thuộc họ Holm nào): L2 − L1 (mỗi phương pháp ở *k* chọn riêng, và ở từng *k*), L2 − T2.
  CI 95% bootstrap theo cụm tạp chí, p hoán vị ở mức tạp chí, 10.000 lần.

``--ra <thư mục>``: ghi kết quả vào thư mục khác (dùng cho lần chạy thứ hai để kiểm tính tất định).
Phần ``kiem_thu`` bị từ chối: ngày 20 dùng ``results/kiem_thu/_cham_khoa.py``.

Chạy: ``sh results/l2/_chay_l2.sh "<ghi chú máy>"``.
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from src import evaluation as ev  # noqa: E402
from src.retrieval import LSA, diem_tf_idf, ma_tran_l2, top_k, truy_van_rong  # noqa: E402,F401
from src.weighting import BM25, TfIdf  # noqa: E402


def _nap(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kh = _nap("kh13", "results/ket_hop/_ket_hop.py")
l1 = kh.l1
d11 = kh.d11
CAC_K = l1.CAC_K


def cham_tap(t, v, bang, k1b):
    nhan_q = ev.nhan_danh_gia(v["tc_q"], bang)
    p = kh.tien_xu_ly(v, "tieu_de_tom_tat", kh.NGUONG_TT)
    nhan_kho = kh.kho_sau_7(p, v, bang)
    tu_q = p.bien_doi_truy_van([v["bai"][d].tieu_de for d in v["dq"]])
    k_hh = ev.khoa_hoa_ngau_nhien(len(p.tu_kho))
    lq = ev.ma_tran_lien_quan(nhan_q, nhan_kho)
    m1 = TfIdf().hoc(p.tu_kho, p.tu_vung)
    m2 = BM25.tu_tf_idf(m1)
    m2.dat_tham_so(*k1b)
    Aq, Q2 = m1.bien_doi_truy_van(tu_q), m2.bien_doi_truy_van(tu_q)
    rong_t1, rong_bm = truy_van_rong(m1, tu_q), truy_van_rong(m2, tu_q)
    cs = {"T1": kh.cham(diem_tf_idf(m1, tu_q), lq, rong_t1, k_hh), "T2": kh.cham(m2.diem(Q2), lq, rong_bm, k_hh)}
    ra = {"kho": {"so_tai_lieu": m1.n, "so_tu": len(p.tu_vung), "nnz": int(m1.A.nnz)}, "k1": k1b[0], "b": k1b[1],
          "so_truy_van": len(tu_q), "T1": kh.tb(cs["T1"]), "T2": kh.tb(cs["T2"])}
    for ma, A, Qv in (("L1", m1.A, Aq), ("L2", ma_tran_l2(m2), Q2)):
        lsa, ra[f"svd_{ma}"] = l1.svd_lsa(A)
        ra[f"so_truy_van_rong_{ma}"] = {}
        for k in CAC_K:
            c = lsa.cat(k)
            rong = c.truy_van_rong(Qv)
            ra[f"so_truy_van_rong_{ma}"][str(k)] = int(rong.sum())
            cs[f"{ma}_k{k}"] = kh.cham(c.diem(Qv), lq, rong, k_hh)
            ra[f"{ma}_k{k}"] = kh.tb(cs[f"{ma}_k{k}"])
            print(f"  {t} {ma} k={k} {ra[f'{ma}_k{k}']}", flush=True)
        del lsa
        d = {k: kh.tbd(cs[f"{ma}_k{k}"]) for k in CAC_K}
        k_chon = max(sorted(d), key=lambda k: (d[k]["nDCG@10"], d[k]["R@100"], -k))
        xep = sorted(CAC_K, key=lambda k: (-d[k]["nDCG@10"], -d[k]["R@100"], k))
        cs[f"{ma}_chon"] = cs[f"{ma}_k{k_chon}"]
        ra[f"{ma}_chon"] = {"k": k_chon, "quy_tac": "nDCG@10 cao nhất của riêng phương pháp (hoà: R@100, rồi k nhỏ hơn)",
                            "o_bien_luoi": k_chon in (min(CAC_K), max(CAC_K)),
                            "nDCG@10_day_du": d[k_chon]["nDCG@10"], "thu_hai": xep[1],
                            "khoang_cach_nDCG@10_day_du": d[k_chon]["nDCG@10"] - d[xep[1]]["nDCG@10"],
                            **ra[f"{ma}_k{k_chon}"]}
    cap = {"L2_tru_L1": ("L2_chon", "L1_chon"), "L2_tru_T2": ("L2_chon", "T2"), "L2_tru_T1": ("L2_chon", "T1")}
    cap.update({f"L2_tru_L1_k{k}": (f"L2_k{k}", f"L1_k{k}") for k in CAC_K})
    ra["so_sanh"] = {x: kh.ss(cs[a], cs[b], nhan_q) for x, (a, b) in cap.items()}
    ra["so_sanh_ghi_chu"] = "chỉ để mô tả; L2 không thuộc họ Holm nào; p chưa hiệu chỉnh"
    return ra, cs, nhan_q


def ve(ra, thu_muc, tap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ten_tap = {"chinh": "Tập chính", "mo_rong": "Tập mở rộng"}
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.4), constrained_layout=True)
    for i, t in enumerate(("chinh", "mo_rong")):
        r = ra[t]
        for j, c in enumerate(("nDCG@10", "R@100")):
            a = ax[i, j]
            for ma, mau, nhan in (("L2", "#f47230", "L2 (LSA trên BM25 chuẩn hoá)"), ("L1", "#257de0", "L1 (LSA trên tf×idf)")):
                a.plot(CAC_K, [r[f"{ma}_k{k}"][c] for k in CAC_K], marker="o", ms=5, lw=2, color=mau, label=nhan)
                kc = r[f"{ma}_chon"]["k"]
                a.plot([kc], [r[f"{ma}_k{kc}"][c]], marker="o", ms=13, mfc="none", mec=mau, mew=2.2)
            a.axhline(r["T2"][c], color="#191919", ls=":", lw=1.5, label="T2 (BM25 đã chọn)")
            a.set_xscale("log")
            a.set_xticks(CAC_K, [str(k) for k in CAC_K])
            a.minorticks_off()
            a.set_xlabel("k")
            a.set_ylabel(c)
            a.set_title(f"{ten_tap[t]}: {c}", fontsize=11)
            a.grid(alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
    hh, nn = ax[0, 0].get_legend_handles_labels()
    fig.legend(hh, nn, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("L2 và L1 theo k (vòng tròn: k chọn), tiêu đề kèm tóm tắt, truy vấn phát triển", fontsize=12)
    fig.savefig(os.path.join(thu_muc, f"l2_theo_k_{tap}.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tap", choices=("phat_trien",), default="phat_trien")
    ap.add_argument("--ra", default="results/l2")
    a = ap.parse_args()
    os.makedirs(a.ra, exist_ok=True)
    t0 = time.time()
    docs = kh.dt.doc_ban_ghi(kh.dt.DOCS)
    bang = ev.doc_bang_gop_tap_chi()
    with open("results/ket_hop/quet_phat_trien.json", encoding="utf8") as g:
        quet = json.load(g)
    ket_qua, theo_q = {}, {}
    for t, v in kh.doc_v2(docs, a.tap):
        k1b = (quet["ket_qua"][t]["chon_bm25"]["k1"], quet["ket_qua"][t]["chon_bm25"]["b"])
        r, cs, nhan_q = cham_tap(t, v, bang, k1b)
        # Đối chiếu: T1, T2, L1 phải trùng số đã commit ở ngày 13 (cùng mã, cùng dữ liệu).
        q = quet["ket_qua"][t]
        r["doi_chieu_ngay_13"] = {"T1": r["T1"] == q["T1"], "T2": r["T2"] == q["T2"],
                                  "L1": all(r[f"L1_k{k}"] == q[f"L1_k{k}"] for k in CAC_K),
                                  "L1_chon": r["L1_chon"]["k"] == q["L1_chon"]["k"]}
        ket_qua[t] = r
        theo_q[t] = (v["dq"], v["tc_q"], nhan_q, cs)
        print(t, "L2 chọn", r["L2_chon"]["k"], "đối chiếu", r["doi_chieu_ngay_13"], flush=True)
    for t, (dq, tc_q, nhan_q, cs) in theo_q.items():
        cot = ["T2", "L1_chon", "L2_chon"] + [f"L2_k{k}" for k in CAC_K]
        with open(os.path.join(a.ra, f"theo_truy_van_{t}_{a.tap}.csv"), "w", encoding="utf8", newline="") as g:
            w = csv.writer(g, lineterminator="\n")
            w.writerow(["doi", "tap_chi", "nhan"] + [f"{m}_{c}" for m in cot for c in ("nDCG@10", "R@100", "P@10")])
            for i, (d, j, n) in enumerate(zip(dq, tc_q, nhan_q)):
                w.writerow([d, j, n] + [f"{cs[m][c][i]:.6g}" for m in cot for c in ("nDCG@10", "R@100", "P@10")])
    ra = {"tap": a.tap, "may": d11.thong_tin_may(), "cac_k": list(CAC_K), "nguong_df_tom_tat": kh.NGUONG_TT,
          "ma_tran": "BM25 (k1, b đã chọn của T2) chuẩn hoá cột về độ dài 1", "truy_van": "vector 0/1 của BM25",
          "svd": {"thuat_toan": "S2", "seed": l1.SEED_SVD, "k_max": l1.K_MAX, "kiem_tra_moi": l1.KIEM_TRA_MOI},
          "thong_ke": {"so_lan": ev.SO_LAN, "seed": ev.SEED, "holm": "không thuộc họ nào"},
          "bang_gop_tap_chi": {"sha16": d11.sha16("configs/gop_tap_chi.csv")},
          "cau_hinh_chon": {t: {"L2_k": r["L2_chon"]["k"], "k1": r["k1"], "b": r["b"]} for t, r in ket_qua.items()},
          "ket_qua": ket_qua, "thoi_gian_s": round(time.time() - t0, 1)}
    with open(os.path.join(a.ra, f"l2_{a.tap}.json"), "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    ve(ket_qua, a.ra, a.tap)
    print("xong", ra["thoi_gian_s"], "s")


if __name__ == "__main__":
    main()
