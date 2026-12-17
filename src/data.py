"""Tạo lại tập chính, tập mở rộng và tách truy vấn theo đề cương mục 3.2, 3.5 và 3.6.

Phễu lọc (mục 3.2) rồi 5 quy tắc cố định trước khi tải tóm tắt (mục 3.6):

1. Mọi bài tạp chí đã được hỏi OpenAlex, thiếu thì hỏi Crossref (``src/abstracts.py``).
2. Chỉ giữ bài có tóm tắt từ 20 từ trở lên, **rồi mới** đếm số bài của mỗi tạp chí.
3. Tập chính: tạp chí còn từ 80 bài; nếu tập còn dưới 4.000 bài hoặc dưới 30 tạp chí
   thì hạ ngưỡng xuống 50. Tập mở rộng: tạp chí còn từ 20 bài.
4. Mỗi tập 1.000 truy vấn phát triển và 1.000 truy vấn kiểm thử; tập dưới 8.000 bài
   thì mỗi phần 500. Seed cố định.
5. Loại khỏi tập kiểm thử mọi DOI từng làm truy vấn thăm dò hoặc truy vấn phát triển.
   Lưu danh sách mới và mã SHA-256.

Lệnh con (``python src/data.py <lệnh>``):

``truy-van-cu``
    Tái tạo danh sách DOI đã làm truy vấn trong giai đoạn thăm dò (đúng cách chọn của
    ``8_khoa_giao_thuc.py``: 3.660 DOI), đối chiếu với ``truy_van_*.csv`` cũ, ghi
    ``results/tap_du_lieu/doi_truy_van_tham_do.txt`` (chỉ DOI).
``tao-tap``
    Chạy phễu và 5 quy tắc, ghi thống kê (chỉ số đếm) vào ``--thong-ke``. Chỉ khi có
    ``--ghi-truy-van <thư mục>`` mới ghi ``truy_van_chinh_v2.csv``,
    ``truy_van_mo_rong_v2.csv`` kèm SHA-256; lệnh này từ chối ghi nếu còn bài tạp chí
    chưa được hỏi OpenAlex, hoặc còn bài không có tóm tắt từ 20 từ mà chưa được hỏi
    Crossref (dữ liệu chưa đủ, quy tắc 1).

Truy vấn chỉ là **tiêu đề**; tài liệu trong kho là tiêu đề kèm tóm tắt. Tên tạp chí chỉ
dùng làm nhãn và để đếm, không bao giờ là đặc trưng.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np

DOCS = "/data/nho/docs.json"
TOM_TAT = "/data/tom_tat/tom_tat_sach.jsonl"
THU_MUC_LO = "/data/tom_tat/openalex"
THU_MUC_CROSSREF = "/data/tom_tat/crossref"
TRUY_VAN_CU = "results/tap_du_lieu/doi_truy_van_tham_do.txt"
NGUONG_TU = 20
NGUONG_CHINH, NGUONG_CHINH_HA, NGUONG_MO_RONG = 80, 50, 20
TOI_THIEU_BAI, TOI_THIEU_TAP_CHI = 4000, 30
SO_TRUY_VAN, SO_TRUY_VAN_NHO, BAI_TOI_THIEU_DU = 1000, 500, 8000
SEED_PHAT_TRIEN, SEED_KIEM_THU = 0, 2026   # cùng seed với giao thức thăm dò (8_khoa_giao_thuc.py)

# 15 cách viết của 14 nguồn đa ngành hoặc tổng hợp ("PLoS ONE" và "PLOS ONE" là một nguồn).
# Danh sách giữ đúng như mã thăm dò.
NGUON_DA_NGANH = frozenset({
    "ChemInform", "The Lancet", "BMJ", "Nature", "PsycEXTRA Dataset", "Notes and Queries",
    "SSRN Electronic Journal", "Chemischer Informationsdienst", "Science", "Scientific American",
    "Choice Reviews Online", "PLoS ONE", "PLOS ONE", "Scientific Reports",
    "Proceedings of the National Academy of Sciences"})


@dataclass(frozen=True)
class Bai:
    """Một bài sau phễu lọc. ``so_tu``: số từ của tóm tắt sạch (0 nếu không có)."""
    doi: str
    tieu_de: str
    tap_chi: str
    nam: str
    so_tu: int


# ---------------------------------------------------------------------------
# Đọc dữ liệu
# ---------------------------------------------------------------------------


def doc_ban_ghi(duong_dan: str) -> dict:
    """Đọc ``docs.json``: ``{doi: [loai, tieu_de, tap_chi, nam, ...]}``."""
    with open(duong_dan, encoding="utf8") as g:
        return json.load(g)


def doc_so_tu_tom_tat(duong_dan: str) -> dict[str, int]:
    """Đọc ``tom_tat_sach.jsonl``, trả về ``{doi: số từ}``. Không giữ nội dung tóm tắt."""
    ra = {}
    with open(duong_dan, encoding="utf8") as g:
        for dong in g:
            if dong.strip():
                b = json.loads(dong)
                ra[b["doi"]] = int(b["so_tu"])
    return ra


def doc_doi_da_hoi(thu_muc_lo: str) -> set[str]:
    """DOI đã được hỏi OpenAlex (có trong một file lô), dù có tóm tắt hay không."""
    ra = set()
    for f in glob.glob(os.path.join(thu_muc_lo, "lo_*.json")):
        with open(f, encoding="utf8") as g:
            ra.update(json.load(g)["dois"])
    return ra


def doc_doi_da_hoi_crossref(thu_muc_crossref: str) -> set[str]:
    """DOI đã được hỏi Crossref: hợp các danh sách ``dois_hoi`` của mọi lô Crossref.

    ``abstracts.py tai-crossref`` ghi vào ``dois_hoi`` mọi bài của lô chưa có tóm tắt sạch
    từ 20 từ lúc hỏi; ``bo-sung-crossref`` thêm các bài mất tóm tắt khi bộ lọc chặt hơn.
    """
    ra = set()
    for f in glob.glob(os.path.join(thu_muc_crossref, "lo_*.json")):
        with open(f, encoding="utf8") as g:
            ra.update(json.load(g).get("dois_hoi", []))
    return ra


def bai_chua_hoi_crossref(bai: list[Bai], da_hoi_crossref: set[str], nguong_tu: int = NGUONG_TU) -> list[str]:
    """Quy tắc 1 theo từng DOI: các bài không có tóm tắt từ ``nguong_tu`` từ mà chưa được hỏi Crossref.

    Danh sách phải rỗng trước khi ghi truy vấn: một bài chỉ được coi là "không có tóm tắt" sau
    khi đã hỏi cả OpenAlex lẫn Crossref.
    """
    return [b.doi for b in bai if b.so_tu < nguong_tu and b.doi not in da_hoi_crossref]


def so_lo(thu_muc: str) -> set[int]:
    """Tập số thứ tự các lô đã có trong ``thu_muc`` (``lo_NNNNN.json``)."""
    return {int(os.path.basename(f)[3:8]) for f in glob.glob(os.path.join(thu_muc, "lo_*.json"))}


def doc_danh_sach_doi(duong_dan: str) -> set[str]:
    """Đọc file DOI mỗi dòng một mã; bỏ dòng trống và dòng bắt đầu bằng ``#``."""
    with open(duong_dan, encoding="utf8") as g:
        return {x.strip() for x in g if x.strip() and not x.startswith("#")}


# ---------------------------------------------------------------------------
# Phễu lọc và 5 quy tắc
# ---------------------------------------------------------------------------


def pheu_loc(docs: dict, so_tu: dict[str, int], nguon_da_nganh=NGUON_DA_NGANH,
             nguong_tu: int = NGUONG_TU) -> tuple[list[Bai], list[Bai], list[dict]]:
    """Chạy phễu mục 3.2 và quy tắc 2 của mục 3.6.

    Thứ tự: DOI khác nhau → bài tạp chí (loại 3) → có tiêu đề và tên tạp chí → tiêu đề
    từ 4 từ (tách theo khoảng trắng) → khử trùng theo tiêu đề viết thường (giữ bài gặp
    trước, theo thứ tự trong ``docs``) → bỏ nguồn đa ngành → có tóm tắt từ ``nguong_tu`` từ.

    Trả về ``(bai_truoc_tom_tat, bai_co_tom_tat, cac_buoc)``: ``bai_truoc_tom_tat`` là
    danh sách sau bước bỏ nguồn đa ngành (dùng để tính tỉ lệ có tóm tắt), ``cac_buoc``
    ghi số bài và số tạp chí sau mỗi bước.
    """
    buoc = []

    def ghi(ten, ds, tap_chi=None):
        buoc.append({"buoc": ten, "so_bai": len(ds),
                     "so_tap_chi": len({tap_chi(x) for x in ds} - {""}) if tap_chi else None})

    ds = list(docs.items())
    ghi("DOI khác nhau", ds)
    ds = [(d, v) for d, v in ds if v[0] == 3]
    ghi("Bài tạp chí", ds, lambda x: x[1][2] or "")
    ds = [(d, v) for d, v in ds if v[1] and v[2]]
    ghi("Có tiêu đề và tên tạp chí", ds, lambda x: x[1][2])
    ds = [(d, v) for d, v in ds if len(v[1].split()) >= 4]
    ghi("Tiêu đề từ 4 từ", ds, lambda x: x[1][2])
    da_gap, bai = set(), []
    for d, v in ds:
        k = v[1].lower()
        if k in da_gap:
            continue
        da_gap.add(k)
        bai.append(Bai(d, v[1], v[2], str(v[3] or ""), so_tu.get(d, 0)))
    ghi("Khử trùng theo tiêu đề", bai, lambda b: b.tap_chi)
    bai = [b for b in bai if b.tap_chi not in nguon_da_nganh]
    ghi("Bỏ nguồn đa ngành", bai, lambda b: b.tap_chi)
    co = [b for b in bai if b.so_tu >= nguong_tu]
    ghi(f"Có tóm tắt từ {nguong_tu} từ", co, lambda b: b.tap_chi)
    return bai, co, buoc


def loc_theo_nguong(bai: list[Bai], nguong: int) -> list[Bai]:
    """Giữ bài của tạp chí có từ ``nguong`` bài trở lên (đếm trên chính ``bai``)."""
    dem = Counter(b.tap_chi for b in bai)
    return [b for b in bai if dem[b.tap_chi] >= nguong]


def tao_hai_tap(bai_co_tom_tat: list[Bai]) -> dict[str, dict]:
    """Quy tắc 3: tạo tập chính (80, hạ 50 nếu thiếu) và tập mở rộng (20).

    ``bai_co_tom_tat`` phải là danh sách **đã** lọc theo tóm tắt (quy tắc 2), nên số
    bài mỗi tạp chí được đếm sau khi lọc. Trả về ``{ten: {"bai", "nguong", "ha_nguong"}}``;
    tập chính có thêm ``o_nguong_80`` (số bài, số tạp chí ở ngưỡng 80) để ghi lý do hạ ngưỡng.
    """
    chinh = loc_theo_nguong(bai_co_tom_tat, NGUONG_CHINH)
    nguong, ha = NGUONG_CHINH, False
    o_nguong_80 = {"so_bai": len(chinh), "so_tap_chi": len({b.tap_chi for b in chinh})}
    if len(chinh) < TOI_THIEU_BAI or len({b.tap_chi for b in chinh}) < TOI_THIEU_TAP_CHI:
        nguong, ha = NGUONG_CHINH_HA, True
        chinh = loc_theo_nguong(bai_co_tom_tat, NGUONG_CHINH_HA)
    mo_rong = loc_theo_nguong(bai_co_tom_tat, NGUONG_MO_RONG)
    return {"chinh": {"bai": chinh, "nguong": nguong, "ha_nguong": ha, "o_nguong_80": o_nguong_80},
            "mo_rong": {"bai": mo_rong, "nguong": NGUONG_MO_RONG, "ha_nguong": False}}


def so_truy_van(so_bai: int) -> int:
    """Quy tắc 4: 1.000 truy vấn mỗi phần; tập dưới 8.000 bài thì 500."""
    return SO_TRUY_VAN if so_bai >= BAI_TOI_THIEU_DU else SO_TRUY_VAN_NHO


def _chon(pool: list[str], k: int, seed: int) -> list[str]:
    """Chọn ``k`` DOI không lặp từ ``pool`` (đã sắp xếp) theo seed; trả về danh sách đã sắp xếp."""
    if k > len(pool):
        raise ValueError(f"cần {k} truy vấn nhưng chỉ còn {len(pool)} DOI hợp lệ")
    idx = np.random.default_rng(seed).choice(len(pool), k, replace=False)
    return sorted(pool[i] for i in idx)


def tach_truy_van(hai_tap: dict[str, dict], da_dung_tham_do: set[str],
                  seed_phat_trien: int = SEED_PHAT_TRIEN, seed_kiem_thu: int = SEED_KIEM_THU) -> dict:
    """Quy tắc 4 và 5: chọn truy vấn phát triển, rồi truy vấn kiểm thử cho từng tập.

    - Truy vấn phát triển: chọn ngẫu nhiên trong tập (DOI sắp xếp, seed cố định).
    - Truy vấn kiểm thử: chọn trong phần còn lại sau khi bỏ **mọi** DOI từng làm truy vấn
      thăm dò và **mọi** truy vấn phát triển của cả hai tập (tập chính nằm trong tập mở
      rộng, nên một DOI phát triển của tập này không được làm kiểm thử ở tập kia). Như
      giao thức thăm dò, truy vấn kiểm thử của tập mở rộng không trùng của tập chính.

    Trả về ``{ten: {"phat_trien": [...], "kiem_thu": [...]}}``.
    """
    ten = ["chinh", "mo_rong"]
    pool = {t: sorted({b.doi for b in hai_tap[t]["bai"]}) for t in ten}
    k = {t: so_truy_van(len(pool[t])) for t in ten}
    ra = {t: {"phat_trien": _chon(pool[t], k[t], seed_phat_trien)} for t in ten}
    cam = set(da_dung_tham_do) | {d for t in ten for d in ra[t]["phat_trien"]}
    for t in ten:
        con = [d for d in pool[t] if d not in cam]
        ra[t]["kiem_thu"] = _chon(con, k[t], seed_kiem_thu)
        cam |= set(ra[t]["kiem_thu"])
    return ra


def kho_tai_lieu(bai: list[Bai], truy_van: dict) -> list[Bai]:
    """Kho = tập trừ mọi truy vấn (phát triển và kiểm thử) của chính tập đó (mục 3.5, quy tắc 1)."""
    bo = set(truy_van["phat_trien"]) | set(truy_van["kiem_thu"])
    return [b for b in bai if b.doi not in bo]


def kiem_tra_giao_thuc(hai_tap: dict, truy_van: dict, da_dung_tham_do: set[str]) -> dict:
    """Các điều kiện phải bằng 0; trả về số đếm để ghi log (ném lỗi nếu vi phạm)."""
    tat_ca_phat_trien = {d for t in truy_van for d in truy_van[t]["phat_trien"]}
    ra = {}
    for t, q in truy_van.items():
        dv, ts = set(q["phat_trien"]), set(q["kiem_thu"])
        kho = {b.doi for b in kho_tai_lieu(hai_tap[t]["bai"], q)}
        tap = {b.doi for b in hai_tap[t]["bai"]}
        ra[t] = {
            "kho_giao_truy_van": len(kho & (dv | ts)),
            "phat_trien_giao_kiem_thu": len(dv & ts),
            "kiem_thu_giao_tham_do": len(ts & da_dung_tham_do),
            "kiem_thu_giao_phat_trien_moi_tap": len(ts & tat_ca_phat_trien),
            "truy_van_ngoai_tap": len((dv | ts) - tap),
            "so_kho": len(kho),
        }
        bad = {k: v for k, v in ra[t].items() if k != "so_kho" and v}
        if bad:
            raise AssertionError(f"vi phạm giao thức ở tập {t}: {bad}")
    ra["kiem_thu_chinh_giao_mo_rong"] = len(set(truy_van["chinh"]["kiem_thu"]) & set(truy_van["mo_rong"]["kiem_thu"]))
    return ra


# ---------------------------------------------------------------------------
# Thống kê
# ---------------------------------------------------------------------------


def ti_le_co_tom_tat(bai: list[Bai], khoa, da_hoi: set[str] | None = None,
                     nguong_tu: int = NGUONG_TU) -> list[dict]:
    """Tỉ lệ có tóm tắt từ ``nguong_tu`` từ theo nhóm ``khoa(b)`` (tạp chí, năm, thập kỷ).

    Nếu có ``da_hoi`` thì mẫu số chỉ gồm bài đã được hỏi (bài chưa hỏi không bị coi là
    "không có tóm tắt"). Sắp theo số bài giảm dần rồi theo tên nhóm.
    """
    nhom: dict[str, list[int]] = {}
    for b in bai:
        x = nhom.setdefault(khoa(b), [0, 0, 0])
        x[0] += 1
        if da_hoi is None or b.doi in da_hoi:
            x[1] += 1
            x[2] += b.so_tu >= nguong_tu
    ra = [{"nhom": k, "so_bai": v[0], "da_hoi": v[1], "co_tom_tat": v[2],
           "ti_le": round(v[2] / v[1], 4) if v[1] else None} for k, v in nhom.items()]
    return sorted(ra, key=lambda r: (-r["so_bai"], str(r["nhom"])))


def thap_ky(nam: str) -> str:
    """'1987' -> '1980–1989'; năm không hợp lệ -> 'không rõ'."""
    if re.fullmatch(r"\d{4}", nam or ""):
        a = int(nam) // 10 * 10
        return f"{a}–{a + 9}"
    return "không rõ"


def mo_ta_tap(bai: list[Bai]) -> dict:
    """Số bài, số tạp chí, số bài mỗi tạp chí (nhỏ nhất / trung vị / lớn nhất), độ dài tóm tắt."""
    dem = sorted(Counter(b.tap_chi for b in bai).values())
    st = sorted(b.so_tu for b in bai)
    return {"so_bai": len(bai), "so_tap_chi": len(dem),
            "bai_moi_tap_chi": [dem[0], float(np.median(dem)), dem[-1]] if dem else None,
            "so_tu_tom_tat_trung_vi": float(np.median(st)) if st else None}


# ---------------------------------------------------------------------------
# Ghi danh sách truy vấn
# ---------------------------------------------------------------------------


def ghi_truy_van(duong_dan: str, q: dict) -> str:
    """Ghi CSV ``tap,doi`` (``phat_trien`` trước, ``kiem_thu`` sau, mỗi phần sắp theo DOI),
    UTF-8, xuống dòng LF, ghi tên tạm rồi đổi tên. Trả về SHA-256 của file."""
    tam = duong_dan + ".tam"
    with open(tam, "w", encoding="utf8", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["tap", "doi"])
        w.writerows(("phat_trien", d) for d in q["phat_trien"])
        w.writerows(("kiem_thu", d) for d in q["kiem_thu"])
    os.replace(tam, duong_dan)
    return sha256(duong_dan)


def sha256(duong_dan: str) -> str:
    """SHA-256 của nội dung file (theo byte)."""
    h = hashlib.sha256()
    with open(duong_dan, "rb") as g:
        for khoi in iter(lambda: g.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Tái tạo truy vấn thăm dò (đúng cách chọn của 8_khoa_giao_thuc.py)
# ---------------------------------------------------------------------------


def tai_tao_truy_van_tham_do(docs: dict) -> set[str]:
    """Tái tạo tập DOI đã làm truy vấn khi thăm dò (chỉ tiêu đề), như ``8_khoa_giao_thuc.py``.

    Gồm 4 lần chọn 1.000 truy vấn bằng ``default_rng(0)``:

    1. Lần thăm dò đầu: mọi loại tài liệu có tiêu đề từ 4 từ, khử trùng tiêu đề; tf-idf
       với stop word tiếng Anh, ``min_df=3``, ``max_df=0.1``, giữ tiêu đề còn từ 2 từ;
       tạp chí không đa ngành và có từ 20 bài.
    2–4. Tập chính (80 bài) có stemming, tập mở rộng (20 bài) có và không có stemming:
       bài tạp chí, ``CountVectorizer(min_df=2, max_df=0.1)``, giữ tiêu đề còn từ 2 từ.

    Kết quả thăm dò: 3.660 DOI. Hàm cần scikit-learn và NLTK (có trong image Docker).
    """
    from nltk.stem import SnowballStemmer
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SW
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    st, nho = SnowballStemmer("english"), {}

    def tok(s):
        ra = []
        for w in re.findall(r"[^\W\d_]{3,}", s.lower()):
            if w not in SW:
                if w not in nho:
                    nho[w] = st.stem(w)
                ra.append(nho[w])
        return ra

    mau_tu = r"(?u)\b[^\W\d_]{3,}\b"
    da_dung = set()
    da_gap, R = set(), []
    for d, (_t, ti, c, *_r) in docs.items():
        if len(ti.split()) < 4 or ti.lower() in da_gap:
            continue
        da_gap.add(ti.lower())
        R.append((d, ti, c))
    X = TfidfVectorizer(stop_words="english", min_df=3, max_df=.1, token_pattern=mau_tu).fit_transform(
        [r[1] for r in R])
    R = [r for r, k in zip(R, np.asarray(X.getnnz(1) >= 2).ravel()) if k]
    cc = Counter(r[2] for r in R)
    ok = [i for i, r in enumerate(R) if r[2] and r[2] not in NGUON_DA_NGANH and cc[r[2]] >= 20]
    da_dung |= {R[i][0] for i in np.random.default_rng(0).choice(ok, 1000, replace=False)}

    da_gap, W = set(), []
    for d, (t, ti, c, *_r) in docs.items():
        if t != 3 or len(ti.split()) < 4 or ti.lower() in da_gap or not c:
            continue
        da_gap.add(ti.lower())
        W.append((d, ti, c))
    cc = Counter(r[2] for r in W)
    for nguong, cac_kieu in ((80, (True,)), (20, (True, False))):
        P = [r for r in W if r[2] not in NGUON_DA_NGANH and cc[r[2]] >= nguong]
        for stem in cac_kieu:
            kw = (dict(tokenizer=tok, token_pattern=None) if stem
                  else dict(token_pattern=mau_tu, stop_words="english"))
            N = CountVectorizer(min_df=2, max_df=.1, **kw).fit_transform([r[1] for r in P])
            Z = [r for r, k in zip(P, np.asarray(N.getnnz(1) >= 2).ravel()) if k]
            da_dung |= {Z[i][0] for i in np.random.default_rng(0).choice(len(Z), 1000, replace=False)}
    return da_dung


def doc_truy_van_csv(duong_dan: str) -> dict[str, set[str]]:
    """Đọc CSV ``tap,doi`` thành ``{"phat_trien": {...}, "kiem_thu": {...}}``."""
    ra = {"phat_trien": set(), "kiem_thu": set()}
    with open(duong_dan, encoding="utf8", newline="") as g:
        for r in csv.DictReader(g):
            ra[r["tap"]].add(r["doi"])
    return ra


# ---------------------------------------------------------------------------
# Chương trình
# ---------------------------------------------------------------------------


def _ghi_csv(duong_dan: str, hang: list[dict]) -> None:
    with open(duong_dan, "w", encoding="utf8", newline="") as g:
        w = csv.DictWriter(g, fieldnames=list(hang[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(hang)


def tao_tap(docs_path: str, tom_tat_path: str, truy_van_cu_path: str, thong_ke: str,
            thu_muc_lo: str | None = None, ghi_truy_van_vao: str | None = None, nhan: str = "",
            thu_muc_crossref: str | None = None) -> dict:
    """Chạy toàn bộ: phễu, 5 quy tắc, kiểm tra giao thức, thống kê; tuỳ chọn ghi truy vấn.

    Đọc mọi đầu vào từ đường dẫn, nên chạy lại cho đúng kết quả khi dữ liệu không đổi.
    ``thong_ke``: thư mục ghi số đếm (không có nội dung tóm tắt, không có danh sách truy vấn).
    ``ghi_truy_van_vao``: thư mục ghi ``truy_van_*_v2.csv``; ``None`` thì không ghi. Chỉ ghi
    khi mọi bài đã được hỏi OpenAlex, mọi lô OpenAlex đã có lô Crossref, và (kiểm tra theo
    từng DOI) mọi bài sau phễu chưa có tóm tắt từ 20 từ đều nằm trong ``dois_hoi`` của
    Crossref (quy tắc 1, ``bai_chua_hoi_crossref``).
    """
    docs = doc_ban_ghi(docs_path)
    so_tu = doc_so_tu_tom_tat(tom_tat_path)
    da_hoi = doc_doi_da_hoi(thu_muc_lo) if thu_muc_lo else None
    tham_do = doc_danh_sach_doi(truy_van_cu_path)

    bai_truoc, bai_co, buoc = pheu_loc(docs, so_tu)
    so_bai_sau_da_nganh = len(bai_truoc)
    chua_hoi = len([b for b in bai_truoc if da_hoi is not None and b.doi not in da_hoi])
    hai_tap = tao_hai_tap(bai_co)
    truy_van = tach_truy_van(hai_tap, tham_do)
    kt = kiem_tra_giao_thuc(hai_tap, truy_van, tham_do)

    os.makedirs(thong_ke, exist_ok=True)
    tk = {"nhan": nhan, "ngay": time.strftime("%Y-%m-%d %H:%M"),
          "dau_vao": {"docs": docs_path, "tom_tat": tom_tat_path, "sha256_tom_tat": sha256(tom_tat_path),
                      "truy_van_tham_do": truy_van_cu_path, "so_doi_tham_do": len(tham_do)},
          "bai_sau_bo_da_nganh": so_bai_sau_da_nganh,
          "bai_chua_hoi_openalex": chua_hoi if da_hoi is not None else None,
          "lo_openalex": len(so_lo(thu_muc_lo)) if thu_muc_lo else None,
          "lo_crossref": len(so_lo(thu_muc_crossref)) if thu_muc_crossref else None,
          "bai_khong_tom_tat_chua_hoi_crossref": (len(bai_chua_hoi_crossref(
              bai_truoc, doc_doi_da_hoi_crossref(thu_muc_crossref))) if thu_muc_crossref else None),
          "pheu": buoc, "tap": {}, "kiem_tra": kt}
    for t, v in hai_tap.items():
        q = truy_van[t]
        tk["tap"][t] = {"nguong": v["nguong"], "ha_nguong": v["ha_nguong"], **mo_ta_tap(v["bai"]),
                        **({"o_nguong_80": v["o_nguong_80"]} if "o_nguong_80" in v else {}),
                        "so_truy_van_moi_phan": len(q["phat_trien"]),
                        "so_kho": kt[t]["so_kho"],
                        "kiem_thu_bi_loai_vi_tham_do": len({b.doi for b in v["bai"]} & tham_do)}
    # Tỉ lệ có tóm tắt: trên mọi bài sau khi bỏ nguồn đa ngành (trước quy tắc 2).
    theo_tc = ti_le_co_tom_tat(bai_truoc, lambda b: b.tap_chi, da_hoi)
    theo_nam = ti_le_co_tom_tat(bai_truoc, lambda b: b.nam if re.fullmatch(r"\d{4}", b.nam) else "không rõ", da_hoi)
    theo_nam.sort(key=lambda r: r["nhom"])
    theo_tk = ti_le_co_tom_tat(bai_truoc, lambda b: thap_ky(b.nam), da_hoi)
    theo_tk.sort(key=lambda r: r["nhom"])
    _ghi_csv(os.path.join(thong_ke, "ti_le_theo_tap_chi.csv"), theo_tc)
    _ghi_csv(os.path.join(thong_ke, "ti_le_theo_nam.csv"), theo_nam)
    _ghi_csv(os.path.join(thong_ke, "ti_le_theo_thap_ky.csv"), theo_tk)
    tk["ti_le_chung"] = round(len(bai_co) / max(1, so_bai_sau_da_nganh - (chua_hoi or 0)), 4)
    tk["ti_le_theo_thap_ky"] = {r["nhom"]: r["ti_le"] for r in theo_tk}
    if ghi_truy_van_vao:
        if da_hoi is None or chua_hoi:
            raise SystemExit(f"Từ chối ghi danh sách truy vấn: còn {chua_hoi} bài chưa hỏi OpenAlex "
                             "(hoặc thiếu --thu-muc-lo). Chạy đủ 'abstracts.py tai' trước.")
        thieu_cr = so_lo(thu_muc_lo) - so_lo(thu_muc_crossref) if thu_muc_crossref else {-1}
        if thieu_cr:
            raise SystemExit(f"Từ chối ghi danh sách truy vấn: còn {len(thieu_cr)} lô chưa hỏi Crossref "
                             "(quy tắc 1). Chạy đủ 'abstracts.py tai-crossref' rồi 'lam-sach' trước.")
        if tk["bai_khong_tom_tat_chua_hoi_crossref"]:
            raise SystemExit(f"Từ chối ghi danh sách truy vấn: còn {tk['bai_khong_tom_tat_chua_hoi_crossref']} "
                             "bài sau phễu không có tóm tắt từ 20 từ mà chưa hỏi Crossref (quy tắc 1). Chạy "
                             "'abstracts.py bo-sung-crossref' rồi 'abstracts.py lam-sach' trước.")
        os.makedirs(ghi_truy_van_vao, exist_ok=True)
        tk["truy_van"] = {}
        for t in ("chinh", "mo_rong"):
            f = os.path.join(ghi_truy_van_vao, f"truy_van_{t}_v2.csv")
            tk["truy_van"][t] = {"file": f, "sha256": ghi_truy_van(f, truy_van[t])}
    with open(os.path.join(thong_ke, "tap_du_lieu.json"), "w", encoding="utf8") as g:
        json.dump(tk, g, ensure_ascii=False, indent=1)
    return tk


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("lenh", choices=["truy-van-cu", "tao-tap"])
    p.add_argument("--docs", default=DOCS)
    p.add_argument("--tom-tat", default=TOM_TAT)
    p.add_argument("--thu-muc-lo", default=THU_MUC_LO, help="thư mục lô OpenAlex, để biết bài nào đã hỏi")
    p.add_argument("--thu-muc-crossref", default=THU_MUC_CROSSREF)
    p.add_argument("--truy-van-cu", default=TRUY_VAN_CU, help="file DOI đã làm truy vấn thăm dò")
    p.add_argument("--csv-cu", nargs="*", default=["/data/tham_do/ma/truy_van_chinh.csv",
                                                     "/data/tham_do/ma/truy_van_mo_rong.csv"])
    p.add_argument("--thong-ke", default="results/tap_du_lieu")
    p.add_argument("--ghi-truy-van", default=None, help="thư mục ghi truy_van_*_v2.csv (ví dụ configs)")
    p.add_argument("--nhan", default="", help="ghi chú đưa vào tap_du_lieu.json, ví dụ 'TẠM'")
    a = p.parse_args(argv)

    if a.lenh == "truy-van-cu":
        docs = doc_ban_ghi(a.docs)
        da_dung = tai_tao_truy_van_tham_do(docs)
        doi_chieu = {}
        for f in a.csv_cu:
            q = doc_truy_van_csv(f)
            doi_chieu[os.path.basename(f)] = {
                "phat_trien_nam_trong": f"{len(q['phat_trien'] & da_dung)}/{len(q['phat_trien'])}",
                "kiem_thu_giao": len(q["kiem_thu"] & da_dung)}
        os.makedirs(os.path.dirname(a.truy_van_cu) or ".", exist_ok=True)
        with open(a.truy_van_cu, "w", encoding="utf8", newline="\n") as g:
            g.write("# DOI đã làm truy vấn thăm dò (chỉ tiêu đề), tái tạo theo 8_khoa_giao_thuc.py\n")
            g.writelines(d + "\n" for d in sorted(da_dung))
        print(json.dumps({"so_doi": len(da_dung), "doi_chieu": doi_chieu, "file": a.truy_van_cu,
                          "sha256": sha256(a.truy_van_cu)}, ensure_ascii=False))
    else:
        tk = tao_tap(a.docs, a.tom_tat, a.truy_van_cu, a.thong_ke, a.thu_muc_lo, a.ghi_truy_van, a.nhan,
                    a.thu_muc_crossref)
        print(json.dumps({k: tk.get(k) for k in ("nhan", "pheu", "tap", "kiem_tra", "ti_le_chung",
                                                 "bai_chua_hoi_openalex", "lo_openalex", "lo_crossref",
                                                 "bai_khong_tom_tat_chua_hoi_crossref", "truy_van")},
                         ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
