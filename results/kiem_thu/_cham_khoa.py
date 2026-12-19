"""Chấm các cấu hình đã khoá trong ``configs/khoa.json`` (ngày 20: tập kiểm thử, đúng một lần; đề cương 3.5, 5.3).

Script này **không có nhánh chọn tham số**: mọi tham số (k1, b, k, α, a, k của L1 trong E1...) đọc từ
``configs/khoa.json``. Nó chấm T1, T2, L1, L2, H1, H2, H3, CA1, CA2, T3 trên tiêu đề kèm tóm tắt; E1 (chỉ tiêu đề so
với tiêu đề kèm tóm tắt trên cùng tài liệu) và P1 (không stemming) với cấu hình cố định; rồi làm bootstrap theo cụm
tạp chí, hoán vị đổi dấu theo tạp chí và Holm theo ``khoa.json`` (mỗi tập là một họ riêng: m = 4 cho 4 cặp chính,
m = 2 cho 2 cặp bổ trợ; các so sánh khác báo riêng, không hiệu chỉnh).

**Kiểm tra trước khi chấm** (``kiem_tra_truoc``), dừng nếu sai khi ``--tap kiem_thu``, chỉ cảnh báo khi
``--tap phat_trien``:

- SHA-256 của bốn file cấu hình khoá và của dữ liệu đầu vào (``docs.json``, ``tom_tat_sach.jsonl``);
- mã băm blob git của mọi file mã và cấu hình ảnh hưởng tới điểm (``khoa.json`` → ``ma_nguon.blob_git``),
  bỏ CR như ``results/khoa/_tai_lap.py``;
- môi trường: số luồng OpenBLAS, phiên bản Python, NumPy, SciPy, scikit-learn, NLTK, image Docker
  (``KHOA_IMAGE_ID`` do script vỏ truyền vào);
- tag: container không có git, nên script vỏ ``_chay_cham_khoa.sh`` kiểm ``khoa-cau-hinh`` trên máy chủ, dựng một
  worktree ở đúng commit của tag (cây sạch) và truyền commit đó qua biến môi trường ``KHOA_TAG_COMMIT``. Thiếu
  biến này thì phần kiểm thử bị từ chối;
- cỡ kho sau bước 7 (số tài liệu, số từ) phải trùng ``khoa.json``.

**Chạy thử trên truy vấn phát triển** (``--tap phat_trien``): ngoài các kết quả trên, script đối chiếu từng trung
bình, từng so sánh (chênh, CI, p) và từng cột chỉ số theo truy vấn với các json/csv phát triển đã commit ở ngày
11–15 và ghi ``doi_chieu_phat_trien.json``. Đây là bằng chứng script chấm đúng cấu hình đã khoá.

Ghi vào ``--ra`` (mặc định ``results/kiem_thu``): ``cham_khoa_<tap>.json``, ``cham_khoa_<tap>_<tập>.csv`` (DOI, tạp
chí, nhãn và chỉ số; không có văn bản). Không ghi ma trận hay vector kỳ dị ra đĩa.

Chạy: ``sh results/kiem_thu/_chay_cham_khoa.sh "<ghi chú máy>" <phần>``.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import re
import sys
import time

sys.path.insert(0, ".")
from src import evaluation as ev  # noqa: E402
from src.do_thi import do_thi_lang_gieng, lam_tron_t3  # noqa: E402
from src.retrieval import (chuan_hoa_min_max, diem_tf_idf, ket_hop_rrf, ket_hop_tuyen_tinh,  # noqa: E402
                           ma_tran_l2, top_k, truy_van_rong)
from src.weighting import BM25, TfIdf, dem_tf  # noqa: E402

KHOA = "configs/khoa.json"
TAP = ("chinh", "mo_rong")
CHE_DO = ("tieu_de", "tieu_de_tom_tat")


def _nap(ten, duong):
    spec = importlib.util.spec_from_file_location(ten, duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kh = _nap("kh13", "results/ket_hop/_ket_hop.py")      # doc_v2, tien_xu_ly, kho_sau_7, _loc, cham, tb, ss
ca_mod = _nap("ca14", "results/ca/_ca.py")              # svd_ca (dừng khi đồ thị không liên thông)
l1 = kh.l1                                              # svd_lsa: S2, seed 0, k_max 800 rồi cắt


# ---------------------------------------------------------------------------
# Kiểm tra trước khi chấm
# ---------------------------------------------------------------------------


def sha256(duong):
    h = hashlib.sha256()
    with open(duong, "rb") as g:
        for khoi in iter(lambda: g.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


def blob_git(duong):
    """Mã băm blob git của file; nếu khác thì thử lại sau khi bỏ CR (checkout trên Windows)."""
    with open(duong, "rb") as g:
        b = g.read()
    tho = hashlib.sha1(b"blob %d\x00" % len(b) + b).hexdigest()
    b2 = b.replace(b"\r\n", b"\n")
    return tho, hashlib.sha1(b"blob %d\x00" % len(b2) + b2).hexdigest()


def phien_ban():
    import nltk
    import numpy
    import scipy
    import sklearn
    return {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "nltk": nltk.__version__}


def kiem_worktree(goc="/lab"):
    """Dấu hiệu đang chạy trong worktree của tag: ``/lab/.git`` là **file** ``gitdir: .../worktrees/<tên>`` (repo
    chính có ``.git`` là thư mục), và ``<tên>`` trùng ``KHOA_WORKTREE_TEN`` do script vỏ truyền vào."""
    duong = os.path.join(goc, ".git")
    ten = os.environ.get("KHOA_WORKTREE_TEN", "")
    if not os.path.isfile(duong):
        return {"dat": False, "ly_do": ".git không phải file (đang ở cây chính hoặc không có git)"}
    with open(duong, encoding="utf8") as g:
        dong = g.read().strip()
    gitdir = dong[len("gitdir:"):].strip().replace("\\", "/").rstrip("/") if dong.startswith("gitdir:") else ""
    phan = gitdir.split("/")
    dat = len(phan) >= 2 and phan[-2] == "worktrees" and bool(ten) and phan[-1] == ten
    return {"dat": dat, "gitdir_ten": phan[-1] if phan else "", "ten_mong_doi": ten or None,
            "ly_do": "" if dat else "gitdir không trỏ tới worktrees/<KHOA_WORKTREE_TEN>"}


def kiem_tra_truoc(khoa, tap):
    loi, ra = [], {}
    ra["file_khoa"] = {f: sha256(f) == h for f, h in khoa["file_khoa_sha256"].items()}
    loi += [f"SHA-256 khác: {f}" for f, ok in ra["file_khoa"].items() if not ok]
    ra["du_lieu"] = {f: (sha256(f) == h if os.path.exists(f) else None) for f, h in khoa["du_lieu"]["sha256"].items()}
    loi += [f"dữ liệu khác hoặc thiếu: {f}" for f, ok in ra["du_lieu"].items() if not ok]
    lech = []
    for f, h in khoa["ma_nguon"]["blob_git"].items():
        if not os.path.exists(f) or h not in blob_git(f):
            lech.append(f)
    ra["blob_git"] = {"so_file": len(khoa["ma_nguon"]["blob_git"]), "lech": lech}
    loi += [f"mã khác bản khoá: {f}" for f in lech]
    mt = khoa["moi_truong"]
    ra["moi_truong"] = {"OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"), **phien_ban(),
                        "image_id": os.environ.get("KHOA_IMAGE_ID")}
    if ra["moi_truong"]["OPENBLAS_NUM_THREADS"] != str(mt["openblas_num_threads"]):
        loi.append("số luồng OpenBLAS khác bản khoá")
    for x in ("python", "numpy", "scipy", "scikit-learn", "nltk"):
        if ra["moi_truong"][x] != mt["phien_ban"][x]:
            loi.append(f"phiên bản {x} khác bản khoá")
    if ra["moi_truong"]["image_id"] != mt["image_id"]:
        loi.append("image Docker khác bản khoá (hoặc thiếu KHOA_IMAGE_ID)")
    tag = os.environ.get("KHOA_TAG_COMMIT", "")
    ra["tag_commit"] = tag or None
    if tap == "kiem_thu" and not re.fullmatch(r"[0-9a-f]{40}", tag):
        loi.append("thiếu KHOA_TAG_COMMIT: chỉ chạy kiểm thử qua _chay_cham_khoa.sh ở worktree của tag")
    ra["worktree"] = kiem_worktree()
    if tap == "kiem_thu" and not ra["worktree"]["dat"]:
        loi.append("/lab không phải worktree khoá: " + ra["worktree"]["ly_do"])
    ra["loi"] = loi
    if loi and tap == "kiem_thu":
        raise SystemExit("Dừng trước khi chấm:\n" + "\n".join(loi))
    for x in loi:
        print("CẢNH BÁO:", x, flush=True)
    return ra


# ---------------------------------------------------------------------------
# Chấm một kho
# ---------------------------------------------------------------------------


def chuan_bi(tu_kho, tu_vung, tu_q, nhan_kho, nhan_q, k1b):
    k_hh = ev.khoa_hoa_ngau_nhien(len(tu_kho))
    lq = ev.ma_tran_lien_quan(nhan_q, nhan_kho)
    m1 = TfIdf().hoc(tu_kho, tu_vung)
    m2 = BM25.tu_tf_idf(m1)
    m2.dat_tham_so(*k1b)
    return k_hh, lq, m1, m2


def lsa_theo_k(A, Qv, cac_k):
    """SVD S2 một lần ở k_max = 800 rồi cắt (như ngày 12–14); trả {k: (điểm, truy vấn rỗng)} và thông tin SVD."""
    lsa, tt = l1.svd_lsa(A)
    ra = {}
    for k in sorted(set(cac_k)):
        c = lsa.cat(k)
        ra[k] = (c.diem(Qv), c.truy_van_rong(Qv))
    del lsa
    return ra, {x: tt[x] for x in ("so_buoc", "hoi_tu", "ly_do_dung", "phan_du_max_tuong_doi")}


def cham_chinh(t, v, bang, c):
    """T1, T2, L1, L2, H1, H2, H3, CA1, CA2, T3 trên tiêu đề kèm tóm tắt, cấu hình ``c`` (khoa.json, một tập)."""
    nhan_q = ev.nhan_danh_gia(v["tc_q"], bang)
    p = kh.tien_xu_ly(v, "tieu_de_tom_tat", kh.NGUONG_TT)
    nhan_kho = kh.kho_sau_7(p, v, bang)
    tu_q = p.bien_doi_truy_van([v["bai"][d].tieu_de for d in v["dq"]])
    k1b = (c["T2"]["k1"], c["T2"]["b"])
    k_hh, lq, m1, m2 = chuan_bi(p.tu_kho, p.tu_vung, tu_q, nhan_kho, nhan_q, k1b)
    ra = {"kho": {"so_tai_lieu_sau_buoc_7": m1.n, "so_tu": len(p.tu_vung)}, "so_truy_van": len(tu_q)}
    if ra["kho"] != c["kho"]:
        raise SystemExit(f"{t}: cỡ kho {ra['kho']} khác khoa.json {c['kho']}")
    cs = {}
    Aq, Q2 = m1.bien_doi_truy_van(tu_q), m2.bien_doi_truy_van(tu_q)
    rong_t1, rong_bm = truy_van_rong(m1, tu_q), truy_van_rong(m2, tu_q)
    S_t1, S_bm = diem_tf_idf(m1, tu_q), m2.diem(Q2)
    cs["T1"] = kh.cham(S_t1, lq, rong_t1, k_hh)
    cs["T2"] = kh.cham(S_bm, lq, rong_bm, k_hh)
    Tn, Bn = chuan_hoa_min_max(S_t1), chuan_hoa_min_max(S_bm)

    def ket_hop(S_g, rong_g, Sn_tu, rong_tu, a):
        return ev.chi_so(top_k(ket_hop_tuyen_tinh(chuan_hoa_min_max(S_g), Sn_tu, a, da_chuan_hoa=True), 100, k_hh),
                         lq, rong_g & rong_tu)

    L, ra["svd_L1"] = lsa_theo_k(m1.A, Aq, (c["L1"]["k"], c["H1"]["k"], c["H2"]["k"], c["H3"]["k"], 100))
    cs["L1"] = kh.cham(L[c["L1"]["k"]][0], lq, L[c["L1"]["k"]][1], k_hh)
    cs["L1_k100"] = kh.cham(L[100][0], lq, L[100][1], k_hh)
    cs["L1_kH2"] = kh.cham(L[c["H2"]["k"]][0], lq, L[c["H2"]["k"]][1], k_hh)
    cs["H1"] = ket_hop(*L[c["H1"]["k"]], Tn, rong_t1, c["H1"]["alpha"])
    cs["H2"] = ket_hop(*L[c["H2"]["k"]], Bn, rong_bm, c["H2"]["alpha"])
    S_l, rong_l = L[c["H3"]["k"]]
    cs["H3"] = kh.cham(ket_hop_rrf(S_l, S_bm), lq, rong_l & rong_bm, k_hh)
    del L, S_l
    L2, ra["svd_L2"] = lsa_theo_k(ma_tran_l2(m2), Q2, (c["L2"]["k"],))
    cs["L2"] = kh.cham(L2[c["L2"]["k"]][0], lq, L2[c["L2"]["k"]][1], k_hh)
    del L2
    F = m1.X.T.tocsr()
    Fq = dem_tf(tu_q, m1.chi_so, len(m1.tu_vung)).T.tocsr()
    ca, tt = ca_mod.svd_ca(F, ca_mod.K_MAX)
    ra["svd_CA"] = {x: tt[x] for x in ("so_buoc", "hoi_tu", "ly_do_dung", "so_thanh_phan_lien_thong")}
    for ma in ("CA1", "CA2"):
        cc = ca.cat(c[ma]["k"])
        S_c, rong_c = cc.diem(Fq), cc.truy_van_rong(Fq)
        cs[ma] = kh.cham(S_c, lq, rong_c, k_hh) if ma == "CA1" else ket_hop(S_c, rong_c, Bn, rong_bm, c["CA2"]["alpha"])
    del ca
    S_g = do_thi_lang_gieng(m1.A, c["T3"]["so_lang_gieng"])
    X, vong, pd = lam_tron_t3(S_g, S_bm, c["T3"]["a"], tol=c["T3"]["tol_cg"])
    cs["T3"] = kh.cham(X, lq, rong_bm, k_hh)
    ra["T3_cg"] = {"so_vong": vong, "phan_du_tuong_doi_max": float(f"{pd:.2e}")}
    for ma in cs:
        ra[ma] = kh.tb(cs[ma])
    return ra, cs, nhan_q


def cham_e1(t, v, bang, c, td_q, nhan_q):
    """E1: cùng tài liệu (còn lại sau bước 7 ở cả hai chế độ), T2 và H2 cố định, L1 với k khoá cho từng chế độ."""
    e = c["E1"]
    p = {"tieu_de": kh.tien_xu_ly(v, "tieu_de", e["nguong_df_theo_che_do"]["tieu_de"]),
         "tieu_de_tom_tat": kh.tien_xu_ly(v, "tieu_de_tom_tat", e["nguong_df_theo_che_do"]["tieu_de_tom_tat"])}
    chung = p["tieu_de"].giu & p["tieu_de_tom_tat"].giu
    tc_kho = ev.nhan_danh_gia([v["bai"][d].tap_chi for d, g in zip(v["kho"], chung) if g], bang)
    cd_ = e["T2_va_H2_co_dinh"]
    ra, cs = {"so_tai_lieu_chung": int(chung.sum())}, {}
    for cd in CHE_DO:
        tu_kho, tu_q = kh._loc(p[cd], chung), p[cd].bien_doi_truy_van(td_q)
        k_hh, lq, m1, m2 = chuan_bi(tu_kho, p[cd].tu_vung, tu_q, tc_kho, nhan_q, (cd_["k1"], cd_["b"]))
        Aq, Q2 = m1.bien_doi_truy_van(tu_q), m2.bien_doi_truy_van(tu_q)
        rong_bm = truy_van_rong(m2, tu_q)
        S_bm = m2.diem(Q2)
        cs[f"T2_co_dinh|{cd}"] = kh.cham(S_bm, lq, rong_bm, k_hh)
        k_l1 = e["L1_k_theo_che_do"][cd]
        L, _ = lsa_theo_k(m1.A, Aq, (k_l1, cd_["k"], 100))
        cs[f"L1_chon|{cd}"] = kh.cham(L[k_l1][0], lq, L[k_l1][1], k_hh)
        cs[f"L1_k100|{cd}"] = kh.cham(L[100][0], lq, L[100][1], k_hh)
        S_l, rong_l = L[cd_["k"]]
        xep = top_k(ket_hop_tuyen_tinh(chuan_hoa_min_max(S_l), chuan_hoa_min_max(S_bm), cd_["alpha"], da_chuan_hoa=True),
                    100, k_hh)
        cs[f"H2_co_dinh|{cd}"] = ev.chi_so(xep, lq, rong_l & rong_bm)
        del L
        ra[cd] = {ma: kh.tb(cs[f"{ma}|{cd}"]) for ma in ("T2_co_dinh", "L1_chon", "L1_k100", "H2_co_dinh")}
        ra[cd]["L1_k"] = k_l1
    return ra, cs


def cham_p1(t, v, bang, c, nhan_q):
    """P1: không stemming, cấu hình cố định: T1; T2 (k1, b của tập); L1 ở k của H2 (``L1_co_dinh``) và ở k = 100;
    H2 (k, α của tập). Đúng như ``results/ket_hop/_ket_hop.py::p1``."""
    p = kh.tien_xu_ly(v, "tieu_de_tom_tat", kh.NGUONG_TT, stem=False)
    nhan_kho = kh.kho_sau_7(p, v, bang)
    tu_q = p.bien_doi_truy_van([v["bai"][d].tieu_de for d in v["dq"]])
    k_hh, lq, m1, m2 = chuan_bi(p.tu_kho, p.tu_vung, tu_q, nhan_kho, nhan_q, (c["T2"]["k1"], c["T2"]["b"]))
    Aq, Q2 = m1.bien_doi_truy_van(tu_q), m2.bien_doi_truy_van(tu_q)
    rong_t1, rong_bm = truy_van_rong(m1, tu_q), truy_van_rong(m2, tu_q)
    S_bm = m2.diem(Q2)
    cs = {"T1": kh.cham(diem_tf_idf(m1, tu_q), lq, rong_t1, k_hh), "T2_co_dinh": kh.cham(S_bm, lq, rong_bm, k_hh)}
    L, _ = lsa_theo_k(m1.A, Aq, (c["H2"]["k"], 100))
    cs["L1_co_dinh"] = kh.cham(L[c["H2"]["k"]][0], lq, L[c["H2"]["k"]][1], k_hh)
    cs["L1_k100"] = kh.cham(L[100][0], lq, L[100][1], k_hh)
    S_l, rong_l = L[c["H2"]["k"]]
    xep = top_k(ket_hop_tuyen_tinh(chuan_hoa_min_max(S_l), chuan_hoa_min_max(S_bm), c["H2"]["alpha"], da_chuan_hoa=True),
                100, k_hh)
    cs["H2_co_dinh"] = ev.chi_so(xep, lq, rong_l & rong_bm)
    return {ma: kh.tb(x) for ma, x in cs.items()}, cs


# ---------------------------------------------------------------------------
# Thống kê
# ---------------------------------------------------------------------------


def so_sanh_day_du(a, b, nhan_q):
    """So A − B: (bản làm tròn để ghi, p hoán vị đầy đủ, chênh và CI cụm đầy đủ để kết luận)."""
    s = ev.so_sanh(a, b, nhan_q)
    day_du = {t: {"chenh": s[t]["chenh"], "ci_cum": [s[t]["ci_cum"]["duoi"], s[t]["ci_cum"]["tren"]]}
              for t in ev.TEN_CHI_SO}
    return l1.tom_tat_ss(s), {t: s[t]["hoan_vi"]["p"] for t in ev.TEN_CHI_SO}, day_du


def ket_luan(x, day_du, p_holm, alpha, dk_h3=None):
    """Kết luận của một cặp theo ``danh_gia.quy_tac_ket_luan`` (số đầy đủ, không làm tròn).

    Tiêu chí quyết định duy nhất là p sau Holm; mọi giả thuyết có chiều A − B > 0. Xét điều kiện H3 trước:
    với H2 − T2 (R@100), nếu cận dưới CI cụm nDCG@10 của H2 − T2 không > −0,005 thì "không đạt (hỏng điều kiện
    nDCG@10)". Sau đó: p_holm ≤ α và chênh > 0 → "đạt"; p_holm ≤ α và chênh < 0 → "ngược giả thuyết";
    p_holm > α → "chưa đủ bằng chứng" bất kể CI. CI cụm 95% (chưa hiệu chỉnh) chỉ để ghi lý do: nếu nó không chứa 0
    thì lý do nói rõ hai phương pháp khác nhau ở mức chưa hiệu chỉnh và theo chiều nào.
    """
    c = day_du[x["chi_so"]]
    chenh, (duoi, tren) = c["chenh"], c["ci_cum"]
    if dk_h3 is not None and not dk_h3["dat"]:
        kl, ly_do = "không đạt (hỏng điều kiện nDCG@10)", "cận dưới CI cụm nDCG@10 của H2 − T2 không > −0,005"
    elif p_holm <= alpha and chenh > 0:
        kl, ly_do = "đạt", ""
    elif p_holm <= alpha and chenh < 0:
        kl, ly_do = "ngược giả thuyết", "p_holm ≤ α nhưng chênh ngược chiều giả thuyết"
    elif p_holm <= alpha:
        kl, ly_do = "chưa đủ bằng chứng", "chênh bằng 0"
    else:
        kl = "chưa đủ bằng chứng"
        if duoi > 0 or tren < 0:
            ly_do = ("CI cụm chưa hiệu chỉnh không chứa 0 nhưng p sau Holm > 0,05; hai phương pháp khác nhau"
                     + ("" if chenh > 0 else " theo chiều ngược giả thuyết (B tốt hơn A)"))
        else:
            ly_do = "p sau Holm > 0,05; CI cụm chứa 0"
    return {"ket_luan": kl, "ly_do": ly_do, "chenh_day_du": chenh, "ci_cum_day_du": [duoi, tren],
            "alpha": alpha, **({"dieu_kien_nDCG@10": dk_h3} if dk_h3 is not None else {})}


def ho_holm(cap, cs, nhan_q, alpha, dk_h3=None):
    """Một họ Holm: ``cap`` là danh sách {"cap": "A − B", "chi_so": ...} của khoa.json; ghi kết luận từng cặp."""
    ket, p_tho, dd = [], [], []
    for x in cap:
        a, b = x["cap"].split(" − ")
        tom, p, day_du = so_sanh_day_du(cs[a], cs[b], nhan_q)
        ket.append({**x, "so_sanh": tom, "p_tho": p[x["chi_so"]]})
        p_tho.append(p[x["chi_so"]])
        dd.append(day_du)
    hc = ev.holm(p_tho)
    for k, h, day_du in zip(ket, hc, dd):
        k["p_holm"] = float(h)
        k["ket_luan"] = ket_luan(k, day_du, float(h), alpha, dk_h3 if k["cap"] == "H2 − T2" else None)
    return {"m": len(cap), "cap": ket}


def thong_ke(cs, cs_e1, cs_p1, nhan_q, khoa):
    h = khoa["danh_gia"]["holm"]
    alpha = khoa["danh_gia"]["muc_y_nghia"]
    # Điều kiện nDCG@10 của H3 trên cận dưới CI cụm ĐẦY ĐỦ (không làm tròn).
    _, _, dd_h2 = so_sanh_day_du(cs["H2"], cs["T2"], nhan_q)
    duoi = dd_h2["nDCG@10"]["ci_cum"][0]
    nguong = khoa["danh_gia"]["dieu_kien_H3"]["nguong"]
    dk_h3 = {"can_duoi_ci_H2_tru_T2_nDCG@10": duoi, "nguong": nguong, "dat": bool(duoi > nguong)}
    ra = {"muc_y_nghia": alpha, "dieu_kien_H3": dk_h3,
          "ho_chinh": ho_holm(h["cap_chinh"], cs, nhan_q, alpha, dk_h3),
          "ho_bo_tro": ho_holm(h["cap_bo_tro_hieu_chinh_rieng"], cs, nhan_q, alpha)}
    rieng = {}
    for x in khoa["danh_gia"]["holm"]["bao_rieng_khong_hieu_chinh"]:
        if " − " in x.get("cap", ""):     # các mục chỉ có "muc" (E1, P1, độ nhạy) được tính riêng ngay dưới
            a, b = x["cap"].split(" − ")
            rieng[x["cap"]] = so_sanh_day_du(cs[a], cs[b], nhan_q)[0]  # báo riêng: không có kết luận Holm
    for ma in ("T2_co_dinh", "L1_chon", "L1_k100", "H2_co_dinh"):
        rieng[f"E1 {ma}: tom_tat_tru_tieu_de"] = kh.ss(cs_e1[f"{ma}|tieu_de_tom_tat"], cs_e1[f"{ma}|tieu_de"], nhan_q)
    for l in ("L1_chon", "L1_k100"):
        g_td = kh._hieu(cs_e1, "T2_co_dinh|tieu_de", f"{l}|tieu_de")
        g_tt = kh._hieu(cs_e1, "T2_co_dinh|tieu_de_tom_tat", f"{l}|tieu_de_tom_tat")
        rieng[f"E1 H2c: (T2_co_dinh - {l})_tieu_de - (T2_co_dinh - {l})_tom_tat"] = kh.ss(g_td, g_tt, nhan_q)  # noqa: E501
    doi = {"T1": "T1", "T2_co_dinh": "T2", "L1_co_dinh": "L1_kH2", "L1_k100": "L1_k100", "H2_co_dinh": "H2"}
    rieng["P1 khong_stem_tru_stem"] = {ma: kh.ss(cs_p1[ma], cs[s], nhan_q) for ma, s in doi.items()}
    ra["bao_rieng"] = rieng
    return ra


# ---------------------------------------------------------------------------
# Đối chiếu với kết quả phát triển đã commit
# ---------------------------------------------------------------------------


def _doc(f):
    with open(f, encoding="utf8") as g:
        return json.load(g)


def _chi_so(d):
    return {x: d[x] for x in ev.TEN_CHI_SO}


def doi_chieu_phat_trien(t, c, r, cs, cs_e1, r_e1, r_p1, tk, dq):
    q = _doc("results/ket_hop/quet_phat_trien.json")["ket_qua"][t]
    ca = _doc("results/ca/ca_phat_trien.json")["ket_qua"][t]
    e1 = _doc("results/ket_hop/e1_phat_trien.json")["ket_qua"][t]
    p1 = _doc("results/ket_hop/p1_phat_trien.json")["ket_qua"][t]
    l2 = _doc("results/l2/l2_phat_trien.json")["ket_qua"][t]

    def o(luoi, **kh_):
        return _chi_so(next(x for x in luoi if all(x[a] == b for a, b in kh_.items())))

    mong = {"T1": q["T1"], "T2": q["T2"], "L1": q[f"L1_k{c['L1']['k']}"],
            "H1": o(q["luoi_H1"], k=c["H1"]["k"], alpha=c["H1"]["alpha"]),
            "H2": o(q["luoi_H2"], k=c["H2"]["k"], alpha=c["H2"]["alpha"]), "H3": o(q["H3"], k=c["H3"]["k"]),
            "CA1": ca[f"CA1_k{c['CA1']['k']}"], "CA2": o(ca["luoi_CA2"], k=c["CA2"]["k"], alpha=c["CA2"]["alpha"]),
            "T3": o(ca["T3"], a=c["T3"]["a"]), "L2": l2[f"L2_k{c['L2']['k']}"]}
    ket = {"trung_binh": {ma: {"khop": _chi_so(r[ma]) == _chi_so(m), "moi": _chi_so(r[ma]), "da_commit": _chi_so(m)}
                          for ma, m in mong.items()}}
    for cd in CHE_DO:
        for ma in ("T2_co_dinh", "H2_co_dinh", "L1_k100"):
            ket["trung_binh"][f"E1 {ma}|{cd}"] = {"khop": r_e1[cd][ma] == _chi_so(e1[cd][ma])}
        ket["trung_binh"][f"E1 L1_chon|{cd}"] = {"khop": r_e1[cd]["L1_chon"] == _chi_so(e1[cd][f"L1_k{r_e1[cd]['L1_k']}"])}
    for ma in ("T1", "T2_co_dinh", "L1_co_dinh", "H2_co_dinh", "L1_k100"):
        ket["trung_binh"][f"P1 {ma}"] = {"khop": r_p1[ma] == _chi_so(p1[ma])}
    # So sánh (chênh, CI, p) đã commit.
    hc = {x["cap"]: x["so_sanh"] for x in tk["ho_chinh"]["cap"] + tk["ho_bo_tro"]["cap"]}
    br = tk["bao_rieng"]
    cap = {"T2 − T1": q["so_sanh"]["T2_tru_T1"], "T2 − L1": q["so_sanh"]["T2_tru_L1"],
           "H2 − T2": q["so_sanh"]["H2_tru_T2"], "H2 − H1": q["so_sanh"]["H2_tru_H1"],
           "CA1 − L1": ca["so_sanh"]["CA1_tru_L1"], "CA2 − T2": ca["so_sanh"]["CA2_tru_T2"]}
    ket["so_sanh"] = {x: hc[x] == y for x, y in cap.items()}
    rieng = {"T3 − T2": ca["so_sanh"]["T3_tru_T2"], "H3 − T2": q["so_sanh"]["H3_tru_T2"],
             "L2 − L1": l2["so_sanh"]["L2_tru_L1"],
             "P1 khong_stem_tru_stem": p1["so_sanh_khong_stem_tru_stem"]}
    for ma in ("T2_co_dinh", "L1_chon", "L1_k100", "H2_co_dinh"):
        rieng[f"E1 {ma}: tom_tat_tru_tieu_de"] = e1["so_sanh"][f"{ma}: tom_tat_tru_tieu_de"]
    for l in ("L1_chon", "L1_k100"):
        x = f"H2c: (T2_co_dinh - {l})_tieu_de - (T2_co_dinh - {l})_tom_tat"
        rieng[f"E1 {x}"] = e1["so_sanh"][x]
    ket["so_sanh"].update({x: br[x] == y for x, y in rieng.items()})
    # Chỉ số theo truy vấn: so chuỗi .6g với csv đã commit.
    cot = {"results/ket_hop/theo_truy_van_{t}_phat_trien.csv": {"T1": "T1", "T2": "T2", "L1": "L1_chon", "H1": "H1_chon",
                                                                "H2": "H2_chon", "H3": "H3_chon"},
           "results/ca/theo_truy_van_{t}_phat_trien.csv": {"CA1": "CA1_chon", "CA2": "CA2_chon", "T3": "T3_chon"},
           "results/l2/theo_truy_van_{t}_phat_trien.csv": {"L2": "L2_chon"},
           "results/ket_hop/e1_theo_truy_van_{t}_phat_trien.csv": {
               f"{ma}|{cd}": f"{ma}|{cd}" for cd in CHE_DO for ma in ("T2_co_dinh", "L1_chon", "L1_k100", "H2_co_dinh")}}
    ket["theo_truy_van"] = {}
    for f, m in cot.items():
        with open(f.format(t=t), encoding="utf8") as g:
            hang = list(csv.DictReader(g))
        if [h["doi"] for h in hang] != dq:
            ket["theo_truy_van"][f.format(t=t)] = "thứ tự DOI khác"
            continue
        for ma, cot_cu in m.items():
            nguon = cs_e1 if "|" in ma else cs
            ok = all(h[f"{cot_cu}_{x}"] == f"{nguon[ma][x][i]:.6g}" for i, h in enumerate(hang) for x in ev.TEN_CHI_SO)
            ket["theo_truy_van"][f"{f.format(t=t)}:{ma}"] = ok
    ket["tat_ca_khop"] = (all(v["khop"] for v in ket["trung_binh"].values()) and all(ket["so_sanh"].values())
                          and all(v is True for v in ket["theo_truy_van"].values()))
    return ket


# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tap", choices=("phat_trien", "kiem_thu"), default="phat_trien")
    ap.add_argument("--ra", default="results/kiem_thu")
    a = ap.parse_args()
    t0 = time.time()
    khoa = _doc(KHOA)
    kiem = kiem_tra_truoc(khoa, a.tap)
    os.makedirs(a.ra, exist_ok=True)
    docs = kh.dt.doc_ban_ghi(kh.dt.DOCS)
    bang = ev.doc_bang_gop_tap_chi()
    ra = {"tap": a.tap, "kiem_tra_truoc": kiem, "may": kh.d11.thong_tin_may(), "ket_qua": {}}
    doi_chieu, bang_csv, tom_tat = {}, {}, {}
    # "Đã in số" là nguyên tử: chấm xong CẢ HAI tập rồi mới ghi csv/json và in dòng SO_CHI_SO. Hỏng giữa chừng thì
    # không có file số hay dòng số nào, và được chạy lại theo khoa.json (chay_kiem_thu.chay_lai).
    cot = ["T1", "T2", "L1", "L2", "H1", "H2", "H3", "CA1", "CA2", "T3"]
    for t, v in kh.doc_v2(docs, a.tap):
        c = khoa["cau_hinh"][t]
        r, cs, nhan_q = cham_chinh(t, v, bang, c)
        td_q = [v["bai"][d].tieu_de for d in v["dq"]]
        r_e1, cs_e1 = cham_e1(t, v, bang, c, td_q, nhan_q)
        r_p1, cs_p1 = cham_p1(t, v, bang, c, nhan_q)
        tk = thong_ke(cs, cs_e1, cs_p1, nhan_q, khoa)
        ra["ket_qua"][t] = {**r, "E1": r_e1, "P1": r_p1, "thong_ke": tk,
                            "so_tap_chi_truy_van": len(set(nhan_q))}
        ma_e1 = [f"{m}|{cd}" for cd in CHE_DO for m in ("T2_co_dinh", "L1_chon", "L1_k100", "H2_co_dinh")]
        ma_p1 = [f"P1_{m}" for m in cs_p1]
        nguon = {**cs, **cs_e1, **{f"P1_{m}": x for m, x in cs_p1.items()}}
        bang_csv[t] = ([["doi", "tap_chi", "nhan"] + [f"{m}_{x}" for m in cot + ma_e1 + ma_p1 for x in ev.TEN_CHI_SO]]
                       + [[d, j, n] + [f"{nguon[m][x][i]:.6g}" for m in cot + ma_e1 + ma_p1 for x in ev.TEN_CHI_SO]
                          for i, (d, j, n) in enumerate(zip(v["dq"], v["tc_q"], nhan_q))])
        tom_tat[t] = {m: r[m]["nDCG@10"] for m in cs}
        if a.tap == "phat_trien":
            doi_chieu[t] = doi_chieu_phat_trien(t, c, r, cs, cs_e1, r_e1, r_p1, tk, v["dq"])
    ra["thoi_gian_s"] = round(time.time() - t0, 1)
    for t, hang in bang_csv.items():
        with open(os.path.join(a.ra, f"cham_khoa_{a.tap}_{t}.csv"), "w", encoding="utf8", newline="") as g:
            csv.writer(g, lineterminator="\n").writerows(hang)
    with open(os.path.join(a.ra, f"cham_khoa_{a.tap}.json"), "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    if doi_chieu:
        with open(os.path.join(a.ra, "doi_chieu_phat_trien.json"), "w", encoding="utf8", newline="\n") as g:
            json.dump({"tat_ca_khop": all(x["tat_ca_khop"] for x in doi_chieu.values()), "ket_qua": doi_chieu}, g,
                      ensure_ascii=False, indent=1)
            g.write("\n")
    for t in tom_tat:
        print("SO_CHI_SO", t, "chính:", json.dumps(tom_tat[t], ensure_ascii=False), flush=True)
        if t in doi_chieu:
            print(t, "đối chiếu phát triển: tất cả khớp =", doi_chieu[t]["tat_ca_khop"], flush=True)
    print("xong", ra["thoi_gian_s"], "s")


if __name__ == "__main__":
    main()
