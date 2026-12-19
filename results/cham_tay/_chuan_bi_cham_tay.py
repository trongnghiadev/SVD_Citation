"""Chuẩn bị chấm tay lần 1 (đề cương 5.4; ``configs/khoa.json`` → ``cham_tay``; checklist ngày 16).

Mọi tham số đọc từ ``khoa.json``: kho mở rộng (bài của tập mở rộng trừ mọi truy vấn phát triển và kiểm thử của
tập, như khi chấm tự động), tiêu đề kèm tóm tắt, ngưỡng df 0,5; T2 (k1, b) = (0,9; 0,75); L1 *k* = 800;
H2 (*k*, α) = (100; 0,5); SVD S2 seed 0, một lần ở *k* = 800 rồi cắt (``results/l1/_l1.py::svd_lsa``). Sáu câu
truy vấn ở ``configs/truy_van_cham_tay.csv`` (SHA-256 kiểm với ``khoa.json``) đi qua ``bien_doi_truy_van`` như
một tiêu đề. Phá hoà như chấm tự động (``evaluation.khoa_hoa_ngau_nhien``).

Kiểm tra cấu hình: cùng mã chấm 1.000 truy vấn phát triển của tập mở rộng; trung bình T2, L1, H2 phải trùng số
đã commit (``results/ket_hop/quet_phat_trien.json``).

Gộp top 10 của T2, L1, H2, bỏ cặp trùng, xáo trộn bằng seed 20260105 (``src.cham_tay``). Ghi **ngoài repo**,
vào ``--ra`` (mặc định ``/data/tom_tat/cham_tay``):

- ``cham_tay_lan1.csv`` (UTF-8 có BOM, mở được bằng Excel): ``stt, ma_truy_van, truy_van, tieu_de, tom_tat,
  nhan, ghi_chu``; cột ``nhan`` để trống. Không có tên phương pháp hay hạng.
- ``cham_tay_lan1.html``: cùng nội dung, để đọc (không nhập nhãn ở đây).
- ``an/anh_xa_lan1.csv``: ``stt, ma_truy_van, doi, hang_T2, hang_L1, hang_H2``; ``an/top10_lan1.json``: top 10 của
  từng phương pháp. Thư mục con ``an/`` không mở khi chấm (cả hai file cho biết phương pháp của từng bài).
- ``huong_dan.md``: thang 0/1/2 và cách nộp file nhãn.

Không ghi đè file chấm đã có (sinh viên có thể đang chấm), trừ khi ``--ghi-de``.

Trong repo chỉ ghi ``results/cham_tay/chuan_bi_lan1.json``: cấu hình, cỡ kho, thông tin SVD, số cặp, số DOI
chung giữa các phương pháp, kết quả kiểm tra cấu hình, SHA-256 của các file ngoài repo. Không có DOI, tiêu đề
hay tóm tắt.

Chạy: ``docker compose run --rm lab python results/cham_tay/_chuan_bi_cham_tay.py``.
"""
import argparse
import csv
import hashlib
import html
import importlib.util
import json
import os
import sys
import time

sys.path.insert(0, ".")
from src import cham_tay as ct  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src.retrieval import chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.weighting import BM25, TfIdf  # noqa: E402

KHOA = "configs/khoa.json"
TRUY_VAN = "configs/truy_van_cham_tay.csv"
THU_MUC = "results/cham_tay"
PP = ("T2", "L1", "H2")


def _nap(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kh = _nap("kh13", "results/ket_hop/_ket_hop.py")
l1 = kh.l1


def sha256(duong):
    h = hashlib.sha256()
    with open(duong, "rb") as g:
        for khoi in iter(lambda: g.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


def diem_ba_phuong_phap(m1, m2, lsa, tu_q, c):
    """Điểm và cờ truy vấn rỗng của T2, L1, H2 cho danh sách truy vấn ``tu_q`` (cấu hình ``c``)."""
    Aq, Q2 = m1.bien_doi_truy_van(tu_q), m2.bien_doi_truy_van(tu_q)
    S_bm, rong_bm = m2.diem(Q2), truy_van_rong(m2, tu_q)
    l_l1, l_h2 = lsa.cat(c["L1"]["k"]), lsa.cat(c["H2"]["k"])
    S_l1, rong_l1 = l_l1.diem(Aq), l_l1.truy_van_rong(Aq)
    S_lh, rong_lh = l_h2.diem(Aq), l_h2.truy_van_rong(Aq)
    S_h2 = ket_hop_tuyen_tinh(chuan_hoa_min_max(S_lh), chuan_hoa_min_max(S_bm), c["H2"]["alpha"], da_chuan_hoa=True)
    return {"T2": (S_bm, rong_bm), "L1": (S_l1, rong_l1), "H2": (S_h2, rong_lh & rong_bm)}


def ghi_html(duong, hang, thang):
    dong = ["<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><title>Chấm tay lần 1</title>",
            "<style>body{font-family:sans-serif;max-width:60em;margin:auto}div.c{border-top:1px solid #999;"
            "padding:.6em 0}p.q{color:#555;margin:0}h3{margin:.2em 0}</style></head><body>",
            "<h1>Chấm tay lần 1</h1><p>Thang: " + "; ".join(f"{k} = {html.escape(v)}" for k, v in thang.items())
            + ". Nhập nhãn vào cột <code>nhan</code> của file CSV cùng thư mục, không nhập ở đây.</p>"]
    for h in hang:
        dong.append(f"<div class='c'><p class='q'>stt {h['stt']} | {html.escape(h['ma_truy_van'])}: "
                    f"<b>{html.escape(h['truy_van'])}</b></p><h3>{html.escape(h['tieu_de'])}</h3>"
                    f"<p>{html.escape(h['tom_tat'])}</p></div>")
    dong.append("</body></html>")
    with open(duong, "w", encoding="utf-8", newline="\n") as g:
        g.write("\n".join(dong))


HUONG_DAN = """# Chấm tay lần 1 (đề cương 5.4)

File để chấm: `cham_tay_lan1.csv` (mở bằng Excel hoặc LibreOffice; `cham_tay_lan1.html` để đọc cho dễ).
Mỗi dòng là một cặp (câu truy vấn, bài báo). Thứ tự dòng đã xáo trộn, không có tên phương pháp.

Điền cột `nhan` theo thang:

- **0**: không liên quan (bài không giúp gì cho người hỏi câu truy vấn này);
- **1**: liên quan một phần (cùng lĩnh vực hoặc chỉ chạm một ý của câu truy vấn);
- **2**: rất liên quan (bài đúng chủ đề câu truy vấn, đáng đọc ngay).

Chỉ dựa vào câu truy vấn, tiêu đề và tóm tắt. Không tra tạp chí, không mở thư mục `an/` (chứa ánh xạ phương
pháp), không xem kết quả tự động khi chấm. Cột `ghi_chu` tuỳ ý. Chấm xong thì lưu lại file CSV (giữ định dạng CSV, mã UTF-8) và báo để chạy
`results/cham_tay/_tinh_chi_so.py`. Lần chấm lại 30 cặp diễn ra sau ít nhất 5 ngày, không xem nhãn lần này.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ra", default="/data/tom_tat/cham_tay")
    ap.add_argument("--ghi-de", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    with open(KHOA, encoding="utf8") as g:
        khoa = json.load(g)
    cfg = khoa["cham_tay"]
    if sha256(TRUY_VAN) != khoa["file_khoa_sha256"][TRUY_VAN]:
        raise SystemExit(f"{TRUY_VAN}: SHA-256 khác bản khoá")
    for f in ("/data/nho/docs.json", "/data/tom_tat/tom_tat_sach.jsonl"):
        if sha256(f) != khoa["du_lieu"]["sha256"][f]:
            raise SystemExit(f"{f}: SHA-256 khác bản khoá")
    f_cham = os.path.join(a.ra, "cham_tay_lan1.csv")
    if os.path.exists(f_cham) and not a.ghi_de:
        raise SystemExit(f"{f_cham} đã có (có thể đang chấm); dùng --ghi-de nếu chắc chắn")
    tap = cfg["kho"]
    c = {**khoa["cau_hinh"][tap]}
    c["T2"], c["L1"], c["H2"] = (cfg["phuong_phap"]["T2"], cfg["phuong_phap"]["L1"],
                                 {**cfg["phuong_phap"]["H2"]})
    if (c["T2"]["k1"], c["T2"]["b"], c["L1"]["k"], c["H2"]["k"], c["H2"]["alpha"]) != (
            khoa["cau_hinh"][tap]["T2"]["k1"], khoa["cau_hinh"][tap]["T2"]["b"], khoa["cau_hinh"][tap]["L1"]["k"],
            khoa["cau_hinh"][tap]["H2"]["k"], khoa["cau_hinh"][tap]["H2"]["alpha"]):
        raise SystemExit("cham_tay.phuong_phap khác cấu hình khoá của tập")
    with open(TRUY_VAN, encoding="utf8", newline="") as g:
        tv = list(csv.DictReader(g))

    docs = kh.dt.doc_ban_ghi(kh.dt.DOCS)
    bang = ev.doc_bang_gop_tap_chi()
    v = dict(kh.doc_v2(docs, "phat_trien"))[tap]          # kho không phụ thuộc phần truy vấn
    p = kh.tien_xu_ly(v, "tieu_de_tom_tat", kh.NGUONG_TT)
    doi_kho = [d for d, g in zip(v["kho"], p.giu) if g]
    m1 = TfIdf().hoc(p.tu_kho, p.tu_vung)
    if {"so_tai_lieu_sau_buoc_7": m1.n, "so_tu": len(p.tu_vung)} != c["kho"]:
        raise SystemExit("cỡ kho khác khoa.json")
    m2 = BM25.tu_tf_idf(m1)
    m2.dat_tham_so(c["T2"]["k1"], c["T2"]["b"])
    k_hh = ev.khoa_hoa_ngau_nhien(m1.n)
    lsa, tt = l1.svd_lsa(m1.A)

    # Kiểm tra: cùng mã, truy vấn phát triển của tập, phải trùng số đã commit.
    nhan_q = ev.nhan_danh_gia(v["tc_q"], bang)
    lq = ev.ma_tran_lien_quan(nhan_q, kh.kho_sau_7(p, v, bang))
    tu_dq = p.bien_doi_truy_van([v["bai"][d].tieu_de for d in v["dq"]])
    D = diem_ba_phuong_phap(m1, m2, lsa, tu_dq, c)
    moi = {ma: kh.tb(ev.chi_so(top_k(S, 100, k_hh), lq, rong)) for ma, (S, rong) in D.items()}
    with open("results/ket_hop/quet_phat_trien.json", encoding="utf8") as g:
        qp = json.load(g)["ket_qua"][tap]
    cu = {"T2": qp["T2"], "L1": qp[f"L1_k{c['L1']['k']}"],
          "H2": next({x: o[x] for x in ev.TEN_CHI_SO} for o in qp["luoi_H2"]
                     if o["k"] == c["H2"]["k"] and o["alpha"] == c["H2"]["alpha"])}
    kiem = {ma: {"moi": moi[ma], "da_commit": cu[ma], "khop": moi[ma] == cu[ma]} for ma in PP}
    print("kiểm tra cấu hình trên truy vấn phát triển:", json.dumps(kiem, ensure_ascii=False), flush=True)
    if not all(x["khop"] for x in kiem.values()):
        raise SystemExit("cấu hình không tái lập số phát triển đã commit")
    del D

    # Sáu câu truy vấn chấm tay.
    tu_q = p.bien_doi_truy_van([x["truy_van"] for x in tv])
    D = diem_ba_phuong_phap(m1, m2, lsa, tu_q, c)
    top, rong_ghi = {}, {}
    for pp, (S, rong) in D.items():
        xep = top_k(S, cfg["top"], k_hh)
        for i, x in enumerate(tv):
            if rong[i]:
                rong_ghi.setdefault(x["ma"], []).append(pp)
                continue                                    # truy vấn rỗng: không có top 10
            top.setdefault(x["ma"], {})[pp] = [doi_kho[j] for j in xep[i] if j >= 0]
    cap = ct.gop_top(top, cfg["top"])
    if len(cap) > cfg["so_cap_toi_da"]:
        raise SystemExit("số cặp vượt tối đa")
    xt = ct.xao_tron(cap, cfg["xao_tron"]["seed"])
    tv_ma = {x["ma"]: x["truy_van"] for x in tv}
    hang = [{"stt": x["stt"], "ma_truy_van": x["ma"], "truy_van": tv_ma[x["ma"]],
             "tieu_de": v["bai"][x["doi"]].tieu_de, "tom_tat": v["tt"].get(x["doi"], ""), "nhan": "", "ghi_chu": ""}
            for x in xt]
    os.makedirs(a.ra, exist_ok=True)
    with open(f_cham, "w", encoding="utf-8-sig", newline="") as g:
        w = csv.DictWriter(g, fieldnames=list(hang[0]))
        w.writeheader()
        w.writerows(hang)
    f_html = os.path.join(a.ra, "cham_tay_lan1.html")
    ghi_html(f_html, hang, cfg["thang"])
    os.makedirs(os.path.join(a.ra, "an"), exist_ok=True)
    f_ax = os.path.join(a.ra, "an", "anh_xa_lan1.csv")
    with open(f_ax, "w", encoding="utf-8", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["stt", "ma_truy_van", "doi"] + [f"hang_{pp}" for pp in PP])
        for x in xt:
            w.writerow([x["stt"], x["ma"], x["doi"]] + [x["phuong_phap"].get(pp, "") for pp in PP])
    f_top = os.path.join(a.ra, "an", "top10_lan1.json")    # để _tinh_chi_so.py dựng lại thứ hạng (ngoài repo)
    with open(f_top, "w", encoding="utf-8", newline="\n") as g:
        json.dump(top, g, ensure_ascii=False, indent=1)
    with open(os.path.join(a.ra, "huong_dan.md"), "w", encoding="utf-8", newline="\n") as g:
        g.write(HUONG_DAN)

    tk = ct.thong_ke_gop(top, cfg["top"])
    ra = {"cau_hinh": {"kho": tap, "T2": c["T2"], "L1": c["L1"], "H2": c["H2"], "top": cfg["top"],
                       "seed_xao_tron": cfg["xao_tron"]["seed"], "nguon": "configs/khoa.json → cham_tay"},
          "kho": c["kho"], "svd": {x: tt[x] for x in ("so_buoc", "hoi_tu", "ly_do_dung", "phan_du_max_tuong_doi",
                                                      "thoi_gian_s")},
          "kiem_tra_cau_hinh_phat_trien": kiem,
          "so_truy_van": len(tv), "truy_van_rong": rong_ghi,
          "so_tu_sau_tien_xu_ly": {x["ma"]: len(t) for x, t in zip(tv, tu_q)},
          "so_cap": len(cap), "so_cap_toi_da": cfg["so_cap_toi_da"], "thong_ke_gop": tk,
          "so_cap_khong_co_tom_tat": sum(1 for h in hang if not h["tom_tat"]),
          "file_ngoai_repo": {os.path.relpath(f, a.ra): sha256(f) for f in (f_cham, f_html, f_ax, f_top)},
          "thu_muc_ngoai_repo": a.ra, "may": kh.d11.thong_tin_may(), "thoi_gian_s": round(time.time() - t0, 1)}
    os.makedirs(THU_MUC, exist_ok=True)
    with open(os.path.join(THU_MUC, "chuan_bi_lan1.json"), "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print("số cặp:", len(cap), "| tổng:", json.dumps(tk["tong"], ensure_ascii=False), "| rỗng:", rong_ghi)
    print("xong", ra["thoi_gian_s"], "s")


if __name__ == "__main__":
    main()
