"""Chỉ số đánh giá truy hồi và kiểm định thống kê (đề cương mục 3.5, 3.6, 5.2, 5.3).

**Nhãn liên quan (mục 3.5).** Tài liệu :math:`d` của kho liên quan với truy vấn :math:`q` khi hai bài
cùng tạp chí. Độ lợi nhị phân: :math:`rel(q, d) \\in \\{0, 1\\}`. Tên tạp chí chỉ dùng ở đây, không bao
giờ là đầu vào của phép tính điểm. :math:`R_q` là số tài liệu liên quan **trong kho** (truy vấn nằm ngoài
kho; nếu một truy vấn lỡ có trong kho thì nó bị loại khỏi kết quả và khỏi :math:`R_q`, xem ``loai_tru``).
Một tạp chí ghi dưới hai tên (đổi tên, có hoặc không có "The") được gộp thành một nhãn theo
``configs/gop_tap_chi.csv`` (quyết định ngày 18/12/2026, 4 cặp ở tập mở rộng); ``nhan_danh_gia`` là chỗ duy
nhất áp dụng bảng này, và nhãn của nó dùng cho cả ma trận liên quan lẫn cụm tạp chí của bootstrap, hoán vị.

**Xếp hạng.** ``xep_hang`` sắp tài liệu theo điểm giảm dần. Hoà điểm được phá bằng một **hoán vị ngẫu
nhiên cố định** của kho (``khoa_hoa``, seed ``SEED_HOA_DIEM``), không theo thứ tự DOI: kho sắp theo DOI,
mà tiền tố DOI gắn với nhà xuất bản (``10.1103/`` là APS), nên phá hoà theo DOI sẽ ưu tiên có hệ thống
các tạp chí cùng nhà xuất bản và làm lệch R@100 của truy vấn có ít tài liệu điểm dương. Kết quả tất định
với cùng seed. Danh sách kết quả có thể ngắn hơn *k* (kho nhỏ, tài liệu bị loại trừ); chỗ trống ghi ``-1``
và được coi là không liên quan.

**Chỉ số (mục 5.2)**, với :math:`h_i = 1` nếu kết quả thứ :math:`i` liên quan:

.. math::

    P@10 = \\frac{1}{10}\\sum_{i=1}^{10} h_i, \\qquad
    R@100 = \\frac{\\sum_{i=1}^{100} h_i}{\\min(100, R_q)}, \\qquad
    nDCG@10 = \\frac{\\sum_{i=1}^{10} h_i / \\log_2(i+1)}{\\sum_{i=1}^{\\min(10, R_q)} 1/\\log_2(i+1)}.

Mẫu của P@10 luôn là 10, kể cả khi có ít hơn 10 kết quả. Mẫu của R@100 là :math:`\\min(100, R_q)` nên
R@100 đạt 1 khi 100 kết quả đầu đều liên quan dù tạp chí có hơn 100 bài. Mẫu của nDCG@10 là DCG lý tưởng
(mọi bài liên quan đứng đầu), nên nDCG@10 ∈ [0, 1].

**Trường hợp biên.**

- Truy vấn rỗng (vector 0 sau tiền xử lý, ``truy_van_rong``): mọi chỉ số bằng 0 (mục 3.6), vẫn tính vào
  trung bình; không để điểm 0 của mọi tài liệu và luật phá hoà sinh ra "trúng" ngẫu nhiên.
- :math:`R_q = 0` (tạp chí không còn bài nào trong kho): mọi chỉ số bằng 0, vẫn tính vào trung bình;
  số truy vấn như vậy được đếm trong ``so_khong_lien_quan`` để ghi log. Với hai tập của đề tài (tạp chí
  có từ 20 hoặc 50 bài) trường hợp này không xảy ra.
- Điểm NaN là lỗi lập trình: ``xep_hang`` ném ``ValueError`` thay vì xếp hạng ngầm.

**Lọc trùng DOI (mục 3.7).** Ở bản không gộp, một bài có nhiều hàng với cùng điểm. ``gop_theo_doi`` gộp
điểm theo DOI (lấy giá trị lớn nhất) trước khi xếp hạng; ``loc_trung`` lọc một danh sách đã xếp hạng, giữ
lần xuất hiện đầu. Hai cách cho **cùng danh sách DOI** khi (a) mọi bản sao của một DOI có cùng điểm và
(b) không có hai DOI khác nhau hoà điểm (nếu hoà, thứ tự giữa chúng phụ thuộc khoá phá hoà của từng cách).
**Chỉ số chỉ được tính sau ``gop_theo_doi``**: ma trận liên quan và :math:`R_q` phải đếm trên DOI duy
nhất, nếu không một bài có 1.500 bản sao sẽ được đếm 1.500 lần trong :math:`R_q`. ``loc_trung`` chỉ dùng
để so hai danh sách top *k* (N9), không đưa vào ``chi_so``.

**Thống kê (mục 5.3).** Truy vấn cùng tạp chí dùng chung tập liên quan nên không độc lập; đơn vị lấy mẫu
là **tạp chí** (cụm).

- ``bootstrap_cum``: lấy lại :math:`G` tạp chí có hoàn lại, ghép mọi truy vấn của các tạp chí được chọn
  (một tạp chí chọn hai lần thì góp hai lần), tính trung bình theo truy vấn. Khoảng tin cậy 95% là phân vị
  2,5% và 97,5% của :math:`B` giá trị (phương pháp phân vị). ``bootstrap_truy_van`` lấy lại từng truy vấn,
  chỉ báo cáo kèm.
- ``hoan_vi_cum``: kiểm định hoán vị theo cặp ở mức tạp chí. Dưới :math:`H_0` (hai phương pháp hoán đổi
  được), đổi nhãn A/B **cho mọi truy vấn của một tạp chí cùng lúc**, tức nhân tổng chênh lệch
  :math:`s_g` của tạp chí :math:`g` với dấu ngẫu nhiên :math:`\\varepsilon_g = \\pm 1`. Thống kê
  :math:`T = \\frac{1}{N}\\sum_g \\varepsilon_g s_g`; p hai phía
  :math:`= (1 + \\#\\{|T^*| \\ge |T_{obs}|\\}) / (B + 1)` (cộng 1 để p không bao giờ bằng 0, Phipson –
  Smyth 2010). ``hoan_vi_cum_chinh_xac`` duyệt đủ :math:`2^G` tổ hợp dấu, dùng để kiểm tra với :math:`G`
  nhỏ.
- ``holm``: hiệu chỉnh Holm (1979) cho :math:`m` p-value: sắp tăng dần
  :math:`p_{(1)} \\le \\dots \\le p_{(m)}`, :math:`\\tilde p_{(i)} = \\max_{j \\le i}\\min(1, (m - j + 1)p_{(j)})`.

Mọi hàm ngẫu nhiên nhận ``seed`` và dùng ``numpy.random.default_rng(seed)``: cùng seed cho cùng kết quả.
"""
from __future__ import annotations

import csv
import os
from collections.abc import Sequence
from itertools import product

import numpy as np

K_XEP_HANG = 100                 # độ sâu xếp hạng (R@100)
SO_LAN = 10_000                  # số lần bootstrap và số hoán vị (mục 5.3: hoán vị 10.000 lần)
SEED = 20261228                  # seed mặc định của bootstrap và hoán vị (ngày 11 theo kế hoạch)
SEED_HOA_DIEM = 0                # seed của hoán vị phá hoà
TEN_CHI_SO = ("P@10", "R@100", "nDCG@10")
BANG_GOP_TAP_CHI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "configs", "gop_tap_chi.csv")


# ---------------------------------------------------------------------------
# Xếp hạng
# ---------------------------------------------------------------------------


def khoa_hoa_ngau_nhien(n: int, seed: int = SEED_HOA_DIEM) -> np.ndarray:
    """Hạng phá hoà của ``n`` tài liệu: một hoán vị ngẫu nhiên cố định của ``0..n-1``.

    Khi hai tài liệu cùng điểm, tài liệu có ``khoa_hoa`` nhỏ hơn đứng trước.
    """
    return np.random.default_rng(seed).permutation(n)


def xep_hang(S: np.ndarray, k: int = K_XEP_HANG, khoa_hoa: np.ndarray | None = None,
             loai_tru: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
    """Chỉ số của ``k`` tài liệu điểm cao nhất cho mỗi truy vấn (``số truy vấn × k``, ``-1`` nếu thiếu).

    ``S``: điểm ``số truy vấn × số tài liệu``. Thứ tự: điểm giảm dần, hoà thì ``khoa_hoa`` tăng dần
    (mặc định ``khoa_hoa_ngau_nhien(n)``). ``loai_tru[q]``: chỉ số tài liệu không được trả về cho truy vấn
    ``q`` (bài truy vấn tự thân nếu nó có trong kho), ``-1`` nếu không có.

    Cách làm, chính xác kể cả khi hoà ở biên: lấy giá trị lớn thứ ``k`` là :math:`v` bằng
    ``np.partition`` (:math:`O(n)`), giữ mọi tài liệu có điểm :math:`\\ge v` (gồm cả các tài liệu hoà với
    :math:`v`), rồi sắp nhóm nhỏ này theo (điểm giảm, ``khoa_hoa`` tăng) bằng ``np.lexsort``.
    """
    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError("S phải là mảng 2 chiều (truy vấn × tài liệu)")
    if np.isnan(S).any():
        raise ValueError("điểm có NaN")
    nq, n = S.shape
    if khoa_hoa is None:
        khoa_hoa = khoa_hoa_ngau_nhien(n)
    khoa_hoa = np.asarray(khoa_hoa)
    if khoa_hoa.shape != (n,):
        raise ValueError("khoa_hoa phải có một giá trị cho mỗi tài liệu")
    ra = np.full((nq, k), -1, dtype=np.int64)
    for q in range(nq):
        s = S[q]
        hop_le = np.ones(n, dtype=bool)
        if loai_tru is not None and loai_tru[q] >= 0:
            hop_le[loai_tru[q]] = False
        idx = np.flatnonzero(hop_le)
        sv = s[idx]
        kk = min(k, len(idx))
        if kk == 0:
            continue
        if kk < len(idx):
            v = np.partition(sv, len(sv) - kk)[len(sv) - kk]   # giá trị lớn thứ kk
            chon = sv >= v
            idx, sv = idx[chon], sv[chon]
        thu_tu = np.lexsort((khoa_hoa[idx], -sv))[:kk]
        ra[q, :kk] = idx[thu_tu]
    return ra


def gop_theo_doi(S: np.ndarray, nhom: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Gộp các cột cùng DOI thành một cột, điểm là giá trị lớn nhất (bản không gộp, mục 3.7).

    ``nhom[j]``: DOI (hoặc mã bất kỳ) của cột ``j``. Trả ``(S_gop, doi_duy_nhat)``; cột ``t`` của
    ``S_gop`` ứng với ``doi_duy_nhat[t]`` (đã sắp xếp).
    """
    S = np.asarray(S, dtype=np.float64)
    doi, ma = np.unique(np.asarray(nhom), return_inverse=True)
    ra = np.full((S.shape[0], len(doi)), -np.inf)
    for t in range(len(doi)):
        ra[:, t] = S[:, ma == t].max(axis=1)
    return ra, doi


def loc_trung(xep: np.ndarray, nhom: Sequence, k: int | None = None) -> np.ndarray:
    """Lọc trùng một danh sách đã xếp hạng theo ``nhom`` (DOI), giữ lần xuất hiện đầu; đệm ``-1``.

    ``xep``: ``số truy vấn × K`` chỉ số cột (``-1`` = trống). Trả ``số truy vấn × k`` (mặc định ``K``).
    Muốn có đủ ``k`` bài khác nhau thì ``xep`` phải đủ sâu. Kết quả vẫn là chỉ số **hàng** của ma trận
    có bản sao, nên không đưa vào ``chi_so`` (xem ghi chú lọc trùng ở đầu mô-đun); dùng để so top *k*.
    """
    nhom = np.asarray(nhom)
    k = xep.shape[1] if k is None else k
    ra = np.full((xep.shape[0], k), -1, dtype=np.int64)
    for q in range(xep.shape[0]):
        da_gap, t = set(), 0
        for j in xep[q]:
            if j < 0 or t >= k:
                continue
            g = nhom[j]
            if g in da_gap:
                continue
            da_gap.add(g)
            ra[q, t] = j
            t += 1
    return ra


# ---------------------------------------------------------------------------
# Chỉ số
# ---------------------------------------------------------------------------


def chiet_khau(k: int) -> np.ndarray:
    """:math:`1/\\log_2(i+1)` cho :math:`i = 1..k`."""
    return 1.0 / np.log2(np.arange(2, k + 2))


def doc_bang_gop_tap_chi(duong: str = BANG_GOP_TAP_CHI) -> dict[str, str]:
    """Đọc bảng gộp nhãn ``ten_goc -> ten_chuan`` (CSV, dòng bắt đầu bằng ``#`` là ghi chú).

    Bảng phải "phẳng": một tên chuẩn không được là tên gốc của dòng khác, và một tên gốc chỉ xuất hiện
    một lần, để ánh xạ áp dụng một lần là đủ (không có chuỗi A → B → C) và không phụ thuộc thứ tự dòng.
    """
    with open(duong, encoding="utf8", newline="") as g:
        dong = [x for x in g if x.strip() and not x.lstrip().startswith("#")]
    bang: dict[str, str] = {}
    for h in csv.DictReader(dong):
        goc, chuan = h["ten_goc"].strip(), h["ten_chuan"].strip()
        if not goc or not chuan or goc == chuan:
            raise ValueError(f"dòng gộp không hợp lệ: {goc!r} -> {chuan!r}")
        if goc in bang:
            raise ValueError(f"tên gốc lặp: {goc!r}")
        bang[goc] = chuan
    if set(bang) & set(bang.values()):
        raise ValueError("tên chuẩn không được là tên gốc của dòng khác")
    return bang


def nhan_danh_gia(tap_chi: Sequence[str], bang: dict[str, str] | None = None) -> list[str]:
    """Nhãn dùng khi đánh giá: tên tạp chí sau khi gộp các tên của cùng một tạp chí.

    Đây là chỗ duy nhất đổi tên tạp chí thành nhãn. Kết quả dùng cho cả ``ma_tran_lien_quan`` (nhãn
    liên quan) lẫn ``cum`` của ``bootstrap_cum``, ``hoan_vi_cum``, ``so_sanh`` (cụm tạp chí), nên hai tên
    của một tạp chí vừa liên quan với nhau vừa thuộc cùng một cụm. Tên không có trong bảng giữ nguyên.
    ``bang`` mặc định đọc từ ``configs/gop_tap_chi.csv``; truyền ``{}`` để có nhãn gốc (không gộp).
    """
    if bang is None:
        bang = doc_bang_gop_tap_chi()
    return [bang.get(t, t) for t in tap_chi]


def ma_tran_lien_quan(nhan_truy_van: Sequence, nhan_kho: Sequence) -> np.ndarray:
    """Ma trận bool ``số truy vấn × số tài liệu``: ``True`` nếu cùng nhãn (cùng tạp chí)."""
    a = np.asarray(nhan_truy_van)
    b = np.asarray(nhan_kho)
    return a[:, None] == b[None, :]


def chi_so(xep: np.ndarray, lien_quan: np.ndarray, truy_van_rong: Sequence[bool] | np.ndarray | None = None,
           loai_tru: Sequence[int] | np.ndarray | None = None) -> dict:
    """P@10, R@100, nDCG@10 cho từng truy vấn.

    ``xep``: kết quả của ``xep_hang`` (cần ít nhất 100 cột cho R@100; thiếu thì coi như không liên quan).
    ``lien_quan``: ``ma_tran_lien_quan``. ``loai_tru``: như ``xep_hang``; tài liệu bị loại không tính vào
    :math:`R_q`. Trả ``{"P@10", "R@100", "nDCG@10"}`` (mảng độ dài số truy vấn), cùng ``"R"`` (số bài liên
    quan) và ``"so_khong_lien_quan"``.
    """
    lien_quan = np.asarray(lien_quan, dtype=bool)
    nq = lien_quan.shape[0]
    if xep.shape[0] != nq:
        raise ValueError("số hàng của xep và lien_quan khác nhau")
    K = max(xep.shape[1], 100)
    x = np.full((nq, K), -1, dtype=np.int64)
    x[:, :xep.shape[1]] = xep
    h = np.zeros((nq, K), dtype=bool)
    co = x >= 0
    h[co] = lien_quan[np.nonzero(co)[0], x[co]]
    R = lien_quan.sum(axis=1).astype(np.int64)
    if loai_tru is not None:
        lt = np.asarray(loai_tru)
        m = lt >= 0
        R[m] -= lien_quan[np.flatnonzero(m), lt[m]]
    d = chiet_khau(10)
    ly_tuong = np.array([d[:min(10, r)].sum() for r in R])
    co_lq = R > 0
    p10 = h[:, :10].sum(axis=1) / 10.0
    r100 = np.where(co_lq, h[:, :100].sum(axis=1) / np.maximum(np.minimum(100, R), 1), 0.0)
    ndcg = np.where(co_lq, (h[:, :10] * d).sum(axis=1) / np.where(co_lq, ly_tuong, 1.0), 0.0)
    p10 = np.where(co_lq, p10, 0.0)
    if truy_van_rong is not None:
        rong = np.asarray(truy_van_rong, dtype=bool)
        p10, r100, ndcg = (np.where(rong, 0.0, a) for a in (p10, r100, ndcg))
    return {"P@10": p10, "R@100": r100, "nDCG@10": ndcg, "R": R, "so_khong_lien_quan": int((~co_lq).sum())}


def danh_gia(S: np.ndarray, nhan_truy_van: Sequence, nhan_kho: Sequence, truy_van_rong=None, loai_tru=None,
             khoa_hoa: np.ndarray | None = None, k: int = K_XEP_HANG) -> dict:
    """Xếp hạng rồi tính chỉ số: ``chi_so(xep_hang(S), ma_tran_lien_quan(...))``."""
    xep = xep_hang(S, k, khoa_hoa, loai_tru)
    return chi_so(xep, ma_tran_lien_quan(nhan_truy_van, nhan_kho), truy_van_rong, loai_tru)


def trung_binh(cs: dict) -> dict:
    """Trung bình của ba chỉ số theo truy vấn."""
    return {t: float(np.mean(cs[t])) for t in TEN_CHI_SO}


# ---------------------------------------------------------------------------
# Thống kê
# ---------------------------------------------------------------------------


def _tong_theo_cum(x: np.ndarray, cum: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Tổng của ``x`` và số truy vấn trong từng cụm (tạp chí)."""
    _, ma = np.unique(np.asarray(cum), return_inverse=True)
    G = ma.max() + 1
    return np.bincount(ma, weights=x, minlength=G), np.bincount(ma, minlength=G).astype(np.float64)


def bootstrap_cum(x: Sequence[float], cum: Sequence, so_lan: int = SO_LAN, seed: int = SEED,
                  muc: float = 0.95) -> dict:
    """Khoảng tin cậy bootstrap theo cụm tạp chí cho trung bình của ``x`` (thường là chênh lệch A − B).

    Mỗi lần lấy lại :math:`G` cụm có hoàn lại; trung bình = tổng của các cụm được chọn / số truy vấn
    của chúng. Trả ``{"trung_binh", "duoi", "tren", "so_cum", "so_lan", "seed"}``.
    """
    x = np.asarray(x, dtype=np.float64)
    tong, dem = _tong_theo_cum(x, cum)
    G = len(tong)
    chon = np.random.default_rng(seed).integers(0, G, size=(so_lan, G))
    tb = tong[chon].sum(axis=1) / dem[chon].sum(axis=1)
    a = (1 - muc) / 2
    duoi, tren = np.percentile(tb, [100 * a, 100 * (1 - a)])
    return {"trung_binh": float(x.mean()), "duoi": float(duoi), "tren": float(tren), "so_cum": int(G),
            "so_lan": so_lan, "seed": seed}


def bootstrap_truy_van(x: Sequence[float], so_lan: int = SO_LAN, seed: int = SEED, muc: float = 0.95) -> dict:
    """Bootstrap theo từng truy vấn (chỉ báo cáo kèm; thường cho khoảng hẹp hơn bản theo cụm)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    tb = np.empty(so_lan)
    rng = np.random.default_rng(seed)
    for b0 in range(0, so_lan, 1000):              # theo khối để không tạo mảng so_lan × n một lần
        b1 = min(so_lan, b0 + 1000)
        tb[b0:b1] = x[rng.integers(0, n, size=(b1 - b0, n))].mean(axis=1)
    a = (1 - muc) / 2
    duoi, tren = np.percentile(tb, [100 * a, 100 * (1 - a)])
    return {"trung_binh": float(x.mean()), "duoi": float(duoi), "tren": float(tren), "so_lan": so_lan, "seed": seed}


_DUNG_SAI = 1e-12   # so |T*| >= |T_obs| có dung sai, để tổ hợp dấu cho cùng |T| không bị tính sai do làm tròn


def hoan_vi_cum(a: Sequence[float], b: Sequence[float], cum: Sequence, so_lan: int = SO_LAN,
                seed: int = SEED) -> dict:
    """Kiểm định hoán vị theo cặp ở mức tạp chí, hai phía, cho :math:`H_0`: A và B hoán đổi được.

    ``a``, ``b``: chỉ số theo truy vấn của hai phương pháp trên **cùng** các truy vấn; ``cum``: tạp chí
    của truy vấn. Trả ``{"chenh", "p", "so_cum", "so_lan", "seed"}``.
    """
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    tong, _ = _tong_theo_cum(d, cum)
    N = len(d)
    t_obs = abs(tong.sum()) / N
    rng = np.random.default_rng(seed)
    vuot = 0
    for b0 in range(0, so_lan, 1000):
        b1 = min(so_lan, b0 + 1000)
        dau = rng.integers(0, 2, size=(b1 - b0, len(tong))) * 2 - 1
        vuot += int((np.abs(dau @ tong) / N >= t_obs - _DUNG_SAI).sum())
    return {"chenh": float(d.mean()), "p": (1 + vuot) / (so_lan + 1), "so_cum": int(len(tong)),
            "so_lan": so_lan, "seed": seed}


def hoan_vi_cum_chinh_xac(a: Sequence[float], b: Sequence[float], cum: Sequence) -> float:
    """p hai phía chính xác: duyệt đủ :math:`2^G` tổ hợp dấu (chỉ dùng khi :math:`G \\le 20`).

    p = tỉ lệ tổ hợp (kể cả tổ hợp quan sát, toàn dấu +) có :math:`|T| \\ge |T_{obs}|`.
    """
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    tong, _ = _tong_theo_cum(d, cum)
    if len(tong) > 20:
        raise ValueError("quá nhiều cụm để duyệt đủ")
    t_obs = abs(tong.sum())
    dau = np.array(list(product((1, -1), repeat=len(tong))), dtype=np.float64)
    return float((np.abs(dau @ tong) >= t_obs - _DUNG_SAI * len(d)).mean())


def holm(p: Sequence[float]) -> np.ndarray:
    """p-value đã hiệu chỉnh Holm, cùng thứ tự với đầu vào.

    :math:`\\tilde p_{(i)} = \\max_{j \\le i} \\min\\{1, (m - j + 1)\\, p_{(j)}\\}`. Bác bỏ giả thuyết
    :math:`i` ở mức :math:`\\alpha` khi :math:`\\tilde p_i \\le \\alpha`; kiểm soát xác suất mắc ít nhất một
    sai lầm loại I (FWER) mà không cần giả thiết độc lập giữa các kiểm định.
    """
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError("p phải là mảng 1 chiều")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("p-value phải nằm trong [0, 1]")
    m = len(p)
    thu_tu = np.argsort(p, kind="stable")
    hc = np.minimum(1.0, (m - np.arange(m)) * p[thu_tu])
    hc = np.maximum.accumulate(hc)
    ra = np.empty(m)
    ra[thu_tu] = hc
    return ra


def so_sanh(a: dict, b: dict, cum: Sequence, so_lan: int = SO_LAN, seed: int = SEED) -> dict:
    """So hai phương pháp trên cả ba chỉ số: chênh A − B, CI theo cụm, CI theo truy vấn, p hoán vị."""
    ra = {}
    for t in TEN_CHI_SO:
        d = np.asarray(a[t]) - np.asarray(b[t])
        ra[t] = {"chenh": float(d.mean()),
                 "ci_cum": bootstrap_cum(d, cum, so_lan, seed),
                 "ci_truy_van": bootstrap_truy_van(d, so_lan, seed),
                 "hoan_vi": hoan_vi_cum(a[t], b[t], cum, so_lan, seed)}
    return ra
