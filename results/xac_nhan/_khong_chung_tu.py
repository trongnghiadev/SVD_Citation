"""Bài không chung từ gốc nào với truy vấn: hai phép đo bổ sung cho ``_khac_tu.py``. Chỉ mô tả.

    python results/xac_nhan/_khong_chung_tu.py --tap chinh     # truy vấn phát triển: bài liên quan không chung từ
    python results/xac_nhan/_khong_chung_tu.py --tap ba        # kho thứ ba, thứ tư: H@100 như _khac_tu.py, không nhãn, không truy vấn

Ghi ``khong_chung_tu_<tap>.json``. Ở kho thứ ba và thứ tư không chấm truy vấn nào.
"""
import argparse
import importlib.util
import sys

import numpy as np

sys.path.insert(0, ".")
from src import preprocess as pp  # noqa: E402
from src.nhan_trich_dan import ma_tran_nhan  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k  # noqa: E402
from src.weighting import dem_tf, trong_so_tf_idf  # noqa: E402


def nap_mo_dun(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def dem_khong_chung(top, lq, chung):
    """(số cặp liên quan không chung từ, số cặp trong đó có mặt ở ``top``)."""
    can = lq & ~chung
    return int(can.sum()), int(np.take_along_axis(can, top, axis=1).sum())


def truy_van_that(kb, ck, d, t):
    """Hai nhãn: cùng tạp chí, và trích dẫn (trích nhau hoặc có ít nhất một tài liệu tham khảo chung)."""
    p = d["p"]
    tu_q = p.bien_doi_truy_van(d["tieu_de"])
    kh, lq, m1, m2 = ck.chuan_bi(p.tu_kho, p.tu_vung, tu_q, d["nhan_kho"], d["nhan_q"], d["k1b"])
    Xq = dem_tf(tu_q, m1.chi_so, len(m1.tu_vung))
    chung, lq = np.asarray(((Xq > 0).astype(float).T @ (m1.X > 0).astype(float)).todense()) > 0, np.asarray(lq).astype(bool)
    B = m2.diem(m2.bien_doi_truy_van(tu_q))
    diem = {"T2": B}
    for mu, l, h in ((1, "L1", "H2"), (2, "L3", "H4")):
        L = LSA.hoc(trong_so_tf_idf(m1.X, m1.idf ** mu), kb.K, thuat_toan="S4").diem(trong_so_tf_idf(Xq, m1.idf ** mu))
        diem[l], diem[h] = L, ket_hop_tuyen_tinh(chuan_hoa_min_max(L), chuan_hoa_min_max(B), kb.ALPHA, da_chuan_hoa=True)
    top = {m: top_k(S, 100, kh) for m, S in diem.items()}
    moi = np.ones_like(lq)
    ra = {"moi_bai": {"cap_khong_chung_tu": dem_khong_chung(top["T2"], moi, chung)[0], "trong_top_100": {m: dem_khong_chung(x, moi, chung)[1] for m, x in top.items()}}}
    for ten, Y in (("tap_chi", lq), ("trich_dan", ma_tran_nhan(kb.xn.doc_cap("phat_trien", t, d["dq"], d["kho"]), *lq.shape, 1))):
        dem = {m: dem_khong_chung(x, Y, chung) for m, x in top.items()}
        ra[ten] = {"cap_lien_quan": int(Y.sum()), "cap_khong_chung_tu": dem["T2"][0], "trong_top_100": {m: v[1] for m, v in dem.items()},
                   "ti_le_dung": {m: round(v[1] / max(1, ra["moi_bai"]["trong_top_100"][m]), 4) for m, v in dem.items()}, "ti_le_nen": round(dem["T2"][0] / ra["moi_bai"]["cap_khong_chung_tu"], 5)}
    return ra


def kho_moi(kb, kt, ck, docs, d):
    p = d["p"]
    m1 = ck.chuan_bi(p.tu_kho, p.tu_vung, [["a"]], d["nhan_kho"], d["nhan_kho"][:1], d["k1b"])[2]
    T = dem_tf([[w for w in pp.tien_xu_ly(docs[x][1], **p.tham_so) if w in m1.chi_so] for x in d["kho"]], m1.chi_so, len(m1.tu_vung)).tocsr()
    Y = (m1.X - T).tocsr()
    Y.eliminate_zeros()
    ra = {"so_tai_lieu": int(m1.n), "ngau_nhien": round(100 / m1.n, 4), "H@100": {}}
    gom = {mu: [] for mu in kt.CAC_P}
    for i in range(kt.SO_LAN):
        q, H, C = kt.tach(Y, kt.SEED + i)
        for mu in kt.CAC_P:
            g = kb.tl.idf_tu(C) ** mu
            gom[mu].append(kt.ti_le_tim_thay(LSA.hoc(trong_so_tf_idf(C, g), kb.K, thuat_toan="S4").diem(trong_so_tf_idf(H, g)), q))
    ra["H@100"] = {str(mu): round(float(np.mean(v)), 4) for mu, v in gom.items()}
    return ra


def main(t):
    kb = nap_mo_dun("kho_ba", "results/kho_ba/_kho_ba.py")
    nguon = nap_mo_dun("kho_tu", "results/kho_tu/_kho_tu.py") if t == "tu" else kb
    ck, docs, d = nguon.nap(t)
    ra = truy_van_that(kb, ck, d, t) if t in ("chinh", "mo_rong") else kho_moi(kb, nap_mo_dun("khac_tu", "results/xac_nhan/_khac_tu.py"), ck, docs, d)
    print(t, ra)
    kb.xn.ghi_json(f"results/xac_nhan/khong_chung_tu_{t}.json", ra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", choices=("chinh", "mo_rong", "ba", "tu"), required=True)
    main(ap.parse_args().tap)
