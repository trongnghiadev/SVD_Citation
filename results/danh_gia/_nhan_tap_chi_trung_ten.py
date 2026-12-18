"""Điều tra: nhãn tạp chí bị tách vì một tạp chí có hai tên (đổi tên, viết tắt, bản ngôn ngữ khác).

Chỉ xét **kho và truy vấn phát triển** của hai tập v2 (tiêu đề kèm tóm tắt); DOI của phần kiểm thử bị bỏ hẳn
trước khi đếm, không đọc tạp chí của chúng. Không sửa dữ liệu, quy tắc hay file truy vấn: chỉ liệt kê ứng
viên và ước lượng ảnh hưởng để sinh viên quyết định.

Ứng viên một cặp tạp chí (A, B) cùng tập, theo ba dấu hiệu (docs.json không có ISSN):

1. **Tên chuẩn hoá** trùng, hoặc tên này nằm trọn trong tên kia (ít nhất 3 từ), hoặc ``difflib`` ≥ 0,9.
   Chuẩn hoá: chữ thường, "&" → "and", bỏ dấu câu và "the".
2. **Gốc DOI chung**: gốc DOI của một bài là tiền tố + phần chữ đầu của hậu tố (``10.1001/jama``,
   ``10.1103/physrevlett``); với DOI Elsevier dạng ``S0370-2693(...)`` là ISSN trong hậu tố; ``j.xxx`` lấy
   mã sau ``j.``. Hai tạp chí là ứng viên nếu gốc DOI chiếm đa số (≥ 50% bài) của mỗi bên trùng nhau.

Ảnh hưởng: với danh sách ``GOP`` (các cặp được xem tay là cùng một tạp chí), gộp nhãn rồi tính lại nDCG@10,
R@100 của T1, T2 trên truy vấn phát triển, so với nhãn gốc.

Chạy: ``docker compose run --rm lab python results/danh_gia/_nhan_tap_chi_trung_ten.py``.
Ghi ``results/danh_gia/nhan_tap_chi_trung_ten.json`` (chỉ tên tạp chí, gốc DOI và số đếm).
"""
import difflib
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations

sys.path.insert(0, ".")
from src import data as dt  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.abstracts import doc_tom_tat_sach  # noqa: E402
from src.retrieval import diem_bm25, diem_tf_idf, truy_van_rong  # noqa: E402
from src.weighting import BM25, TfIdf  # noqa: E402

_spec = importlib.util.spec_from_file_location("_dg", "results/danh_gia/_danh_gia_t1_t2.py")
_dg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dg)

# Các cặp đã xem tay là cùng một tạp chí (điền sau lần chạy liệt kê, 18/12/2026). Chỉ để ước lượng ảnh
# hưởng; nhãn chính thức KHÔNG đổi (quy tắc mục 3.6 giữ nguyên, sinh viên quyết).
GOP: list[tuple[str, str]] = [
    ("Journal of the American Medical Association", "JAMA: The Journal of the American Medical Association"),
    ("The Journal of Neuroscience", "Journal of Neuroscience"),
    ("The Journal of Infectious Diseases", "Journal of Infectious Diseases"),
    # Đổi tên năm 1996: J. Chem. Soc., Chem. Commun. -> Chem. Commun. (cùng dòng tạp chí, khác thời kỳ).
    ("Chemical Communications", "Journal of the Chemical Society, Chemical Communications"),
]
# Liên quan nhưng không coi là cùng tạp chí (không gộp khi ước lượng): ghi để sinh viên xem.
KHONG_GOP = {
    "Physical Review | Physical Review A–E": "Physical Review tách thành A–D năm 1970 (E năm 1993): tạp chí kế thừa",
    "Journal of Geophysical Research | JGR: Atmospheres, Space Physics": "tên chung trước khi ghi phân mục; có thể chứa bài của các phân mục",
    "Atmospheric Chemistry and Physics | ... Discussions": "bản thảo thảo luận của cùng tạp chí, venue khác",
    "Các cặp chỉ cùng gốc DOI (10.1063/1, 10.1039/c, 10.1055/s, 10.4028/www, 10.1111/j.1365-2...)":
        "gốc DOI chung của nhà xuất bản, không phải cùng tạp chí",
}


def chuan_hoa(ten):
    s = ten.lower().replace("&", " and ")
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(w for w in s.split() if w != "the")


def goc_doi(doi):
    tien_to, _, hau = doi.lower().partition("/")
    seg = re.split(r"[./]", hau)
    if re.match(r"s\d{4}-?\d{3}[\dx]", seg[0]):
        return f"{tien_to}/{seg[0][:10]}"
    if seg[0] == "j" and len(seg) > 1:
        m = re.match(r"[a-z]+", seg[1])
        return f"{tien_to}/j.{m.group(0) if m else seg[1][:6]}"
    m = re.match(r"[a-z]+", seg[0])
    return f"{tien_to}/{m.group(0) if m else seg[0][:8]}"


def ung_vien(bai_tc, so_bai):
    """bai_tc: {tạp chí: [doi...]} (kho + phát triển). Trả danh sách cặp kèm lý do."""
    ten = sorted(bai_tc)
    ch = {t: chuan_hoa(t) for t in ten}
    goc = {}
    for t in ten:
        c = Counter(goc_doi(d) for d in bai_tc[t])
        g, n = c.most_common(1)[0]
        if n >= 0.5 * len(bai_tc[t]):
            goc[t] = g
    theo_goc = defaultdict(list)
    for t, g in goc.items():
        theo_goc[g].append(t)
    ra = {}
    for a, b in combinations(ten, 2):
        ly_do = []
        x, y = ch[a], ch[b]
        if x == y:
            ly_do.append("tên chuẩn hoá trùng")
        elif min(len(x.split()), len(y.split())) >= 3 and (f" {x} " in f" {y} " or f" {y} " in f" {x} "):
            ly_do.append("tên này nằm trong tên kia")
        elif difflib.SequenceMatcher(None, x, y).ratio() >= 0.9:
            ly_do.append("difflib >= 0,9")
        if ly_do:
            ra[(a, b)] = ly_do
    for g, ds in theo_goc.items():
        for a, b in combinations(sorted(ds), 2):
            ra.setdefault((a, b), []).append(f"cùng gốc DOI {g}")
    return [{"a": a, "b": b, "ly_do": v, "so_bai_a": so_bai[a], "so_bai_b": so_bai[b],
             "goc_doi_a": goc.get(a), "goc_doi_b": goc.get(b)} for (a, b), v in sorted(ra.items())]


def danh_gia_nhan(p, kho, dq, b, anh_xa):
    tu_q = p.bien_doi_truy_van([b[d].tieu_de for d in dq])
    m1 = TfIdf().hoc(p.tu_kho, p.tu_vung)
    m2 = BM25.tu_tf_idf(m1)
    nk = [anh_xa.get(b[d].tap_chi, b[d].tap_chi) for d, g in zip(kho, p.giu) if g]
    nq = [anh_xa.get(b[d].tap_chi, b[d].tap_chi) for d in dq]
    kh = ev.khoa_hoa_ngau_nhien(m1.n)
    ra = {}
    for ma, f, mh in (("T1", diem_tf_idf, m1), ("T2", diem_bm25, m2)):
        cs = ev.danh_gia(f(mh, tu_q), nq, nk, truy_van_rong=truy_van_rong(mh, tu_q), khoa_hoa=kh)
        ra[ma] = {t: round(v, 4) for t, v in ev.trung_binh(cs).items()}
    return ra


def main():
    docs = dt.doc_ban_ghi(dt.DOCS)
    bg = doc_tom_tat_sach(dt.TOM_TAT)
    tt = {x["doi"]: x["tom_tat"] for x in bg}
    _, co, _ = dt.pheu_loc(docs, {x["doi"]: x["so_tu"] for x in bg})
    hai = dt.tao_hai_tap(co)
    out = {"ghi_chu": "chỉ kho và truy vấn phát triển của tập v2; phần kiểm thử bị bỏ trước khi đếm",
           "GOP": GOP, "KHONG_GOP": KHONG_GOP}
    for t in ("chinh", "mo_rong"):
        duong = f"configs/truy_van_{t}_v2.csv"
        if _dg.sha16(duong) != _dg.SHA_KHOA[t]:
            raise SystemExit(f"{duong}: SHA-256 khác bản đã khoá")
        q = dt.doc_truy_van_csv(duong)
        b = {x.doi: x for x in hai[t]["bai"] if x.doi not in q["kiem_thu"]}
        kho = sorted(set(b) - q["phat_trien"])
        dq = sorted(q["phat_trien"])
        bai_tc = defaultdict(list)
        for d in kho + dq:
            bai_tc[b[d].tap_chi].append(d)
        so_kho = Counter(b[d].tap_chi for d in kho)
        so_q = Counter(b[d].tap_chi for d in dq)
        so_bai = {j: {"kho": so_kho[j], "phat_trien": so_q[j]} for j in bai_tc}
        uv = ung_vien(bai_tc, so_bai)
        r = {"so_tap_chi": len(bai_tc), "ung_vien": uv}
        gop = [(a, c) for a, c in GOP if a in bai_tc and c in bai_tc]
        if gop:
            anh_xa = {c: a for a, c in gop}
            p = pp.TienXuLy("tieu_de_tom_tat").hoc([b[d].tieu_de for d in kho], [tt[d] for d in kho])
            r["cap_gop"] = [{"a": a, "b": c, **{f"a_{k}": v for k, v in so_bai[a].items()},
                             **{f"b_{k}": v for k, v in so_bai[c].items()}} for a, c in gop]
            r["so_truy_van_phat_trien_anh_huong"] = sum(so_q[a] + so_q[c] for a, c in gop)
            r["nhan_goc"] = danh_gia_nhan(p, kho, dq, b, {})
            r["nhan_gop"] = danh_gia_nhan(p, kho, dq, b, anh_xa)
            r["chenh_gop_tru_goc"] = {ma: {k: round(r["nhan_gop"][ma][k] - r["nhan_goc"][ma][k], 4)
                                           for k in ev.TEN_CHI_SO} for ma in ("T1", "T2")}
        out[t] = r
        print(t, json.dumps(r, ensure_ascii=False, indent=1), flush=True)
    with open("results/danh_gia/nhan_tap_chi_trung_ten.json", "w", encoding="utf8", newline="\n") as g:
        json.dump(out, g, ensure_ascii=False, indent=1)
        g.write("\n")


if __name__ == "__main__":
    main()
