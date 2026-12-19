"""Đánh giá bằng người chấm (đề cương mục 5.4; cấu hình ``cham_tay`` trong ``configs/khoa.json``).

Quy trình:

1. **Gộp** (``gop_top``): với mỗi truy vấn, lấy hợp của top 10 của các phương pháp (T2, L1, H2), bỏ cặp
   (truy vấn, DOI) trùng. Mỗi cặp nhớ phương pháp nào trả nó và ở hạng mấy (để mở sau khi chấm). Danh sách
   cặp sắp theo (mã truy vấn, DOI) nên không phụ thuộc thứ tự phương pháp.
2. **Xáo trộn** (``xao_tron``): ``numpy.random.default_rng(seed).permutation`` trên danh sách đã sắp; số thứ
   tự ``stt`` (1, 2, …) theo thứ tự sau xáo trộn. File cho người chấm chỉ có ``stt``, truy vấn, tiêu đề,
   tóm tắt và cột nhãn trống; tên phương pháp và hạng nằm trong file ánh xạ riêng.
3. **Chấm** theo thang 0 (không liên quan), 1 (liên quan một phần), 2 (rất liên quan).
4. **Chỉ số** (``chi_so_cham_tay``) trên nhãn của lần chấm đầu, cho từng phương pháp và từng truy vấn:

   .. math::

       \\mathrm{DCG@10}=\\sum_{i=1}^{10}\\frac{g_i}{\\log_2(i+1)},\\qquad
       \\mathrm{nDCG@10}=\\frac{\\mathrm{DCG@10}}{\\mathrm{IDCG@10}},\\qquad
       P@10=\\frac{1}{10}\\#\\{i\\le10: g_i\\ge1\\},

   với độ lợi :math:`g_i` là nhãn (0, 1, 2) của kết quả thứ :math:`i`. IDCG@10 là DCG của 10 nhãn cao nhất
   **trong cả tập cặp đã chấm của truy vấn đó** (pool của ba phương pháp), nên ba phương pháp chung một mẫu số.
   Truy vấn không có cặp nào nhãn ≥ 1 cho nDCG@10 = 0. Mẫu của P@10 luôn là 10.
5. **Chấm lại** (``rut_cham_lai``): rút 30 cặp bằng ``default_rng(seed).choice(n, 30, replace=False)`` trên
   danh sách đã sắp theo (mã truy vấn, DOI); độ nhất quán giữa hai lần đo bằng kappa có trọng số bậc hai
   (``kappa_bac_hai``).

Mô-đun này không đọc văn bản hay nhãn tạp chí; nó chỉ nhận danh sách DOI đã xếp hạng và nhãn số.
"""
from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence

import numpy as np

THANG = (0, 1, 2)
TOP = 10


def gop_top(top: Mapping[str, Mapping[str, Sequence[str]]], so_top: int = TOP) -> list[dict]:
    """Hợp top ``so_top`` của các phương pháp theo từng truy vấn, bỏ cặp trùng.

    ``top[ma_truy_van][phuong_phap]`` là danh sách DOI theo hạng (hạng 1 trước); chỉ ``so_top`` phần tử đầu
    được dùng. Trả danh sách ``{"ma", "doi", "phuong_phap": {tên: hạng}}`` sắp theo (mã truy vấn, DOI).
    Một DOI lặp trong cùng một danh sách là lỗi đầu vào.
    """
    cap: dict[tuple[str, str], dict[str, int]] = {}
    for ma, theo_pp in top.items():
        for pp, ds in theo_pp.items():
            ds = list(ds)[:so_top]
            if len(set(ds)) != len(ds):
                raise ValueError(f"{ma}/{pp}: DOI lặp trong danh sách xếp hạng")
            for h, doi in enumerate(ds, start=1):
                cap.setdefault((ma, doi), {})[pp] = h
    return [{"ma": ma, "doi": doi, "phuong_phap": dict(sorted(p.items()))} for (ma, doi), p in sorted(cap.items())]


def xao_tron(cap: Sequence[dict], seed: int) -> list[dict]:
    """Xáo danh sách cặp (đã sắp theo (mã, DOI)) bằng ``default_rng(seed).permutation``; gắn ``stt`` từ 1."""
    thu_tu = np.random.default_rng(seed).permutation(len(cap))
    return [{"stt": i + 1, **cap[j]} for i, j in enumerate(thu_tu)]


def thong_ke_gop(top: Mapping[str, Mapping[str, Sequence[str]]], so_top: int = TOP) -> dict:
    """Số cặp sau gộp và số DOI chung giữa từng cặp phương pháp, theo truy vấn và tổng (không có văn bản)."""
    ra, tong = {}, {"so_cap_truoc_gop": 0, "so_cap_sau_gop": 0}
    for ma, theo_pp in top.items():
        tap = {pp: set(list(ds)[:so_top]) for pp, ds in theo_pp.items()}
        ten = sorted(tap)
        x = {"so_cap_truoc_gop": sum(len(s) for s in tap.values()),
             "so_cap_sau_gop": len(set().union(*tap.values())) if tap else 0}
        for i, a in enumerate(ten):
            for b in ten[i + 1:]:
                x[f"chung_{a}_{b}"] = len(tap[a] & tap[b])
        if len(ten) >= 3:
            x["chung_ca_" + "_".join(ten)] = len(set.intersection(*tap.values()))
        ra[ma] = x
        for k_, v in x.items():
            tong[k_] = tong.get(k_, 0) + v
    return {"theo_truy_van": ra, "tong": tong}


def rut_cham_lai(cap_sap: Sequence[dict], so_cap: int, seed: int) -> list[dict]:
    """Rút ``so_cap`` cặp để chấm lại: ``default_rng(seed).choice(n, so_cap, replace=False)`` trên danh sách
    đã sắp theo (mã, DOI); giữ thứ tự rút."""
    if so_cap > len(cap_sap):
        raise ValueError("số cặp chấm lại lớn hơn số cặp có")
    chon = np.random.default_rng(seed).choice(len(cap_sap), so_cap, replace=False)
    return [cap_sap[int(i)] for i in chon]


def doc_csv_cham(duong: str) -> list[dict]:
    """Đọc file chấm dạng CSV, UTF-8 (có hoặc không có BOM), dấu phân cách ``,`` hoặc ``;``.

    Excel cài vùng vi-VN lưu CSV bằng ``;``: dòng tiêu đề được dùng để chọn dấu phân cách (dấu nào cho ra cột
    ``stt``). File không phải UTF-8 (ví dụ Excel lưu bằng Windows-1258/1252) báo lỗi rõ thay vì đọc sai chữ.
    """
    try:
        with open(duong, encoding="utf-8-sig", newline="") as g:
            noi_dung = g.read()
    except UnicodeDecodeError as e:
        raise ValueError(f"{duong}: không đọc được bằng UTF-8 ({e.reason} ở byte {e.start}); "
                         "hãy lưu lại file dưới dạng 'CSV UTF-8'") from e
    dau = noi_dung.splitlines()[0] if noi_dung else ""
    for phan_cach in (",", ";"):
        ten_cot = next(csv.reader([dau], delimiter=phan_cach), [])
        if "stt" in [c.strip() for c in ten_cot]:
            hang = list(csv.DictReader(io.StringIO(noi_dung, newline=""), delimiter=phan_cach))
            return [{(k or "").strip(): v for k, v in h.items()} for h in hang]
    raise ValueError(f"{duong}: không tìm thấy cột 'stt' với dấu phân cách ',' hay ';'")


def doc_nhan(duong: str, cot_nhan: str = "nhan", cot_stt: str = "stt") -> dict[int, int]:
    """Đọc file chấm (``doc_csv_cham``): trả ``{stt: nhãn}``. Nhãn phải là 0, 1 hoặc 2; ô trống là lỗi."""
    hang = doc_csv_cham(duong)
    ra, loi = {}, []
    for h in hang:
        s = (h.get(cot_nhan) or "").strip()
        stt = int(h[cot_stt])
        if s not in {str(x) for x in THANG}:
            loi.append(stt)
            continue
        if stt in ra:
            raise ValueError(f"stt lặp: {stt}")
        ra[stt] = int(s)
    if loi:
        raise ValueError(f"{len(loi)} cặp chưa có nhãn hợp lệ (0/1/2), ví dụ stt {loi[:5]}")
    return ra


def dcg(nhan: Sequence[float], k: int = TOP) -> float:
    """:math:`\\sum_{i\\le k} g_i/\\log_2(i+1)` với độ lợi bằng nhãn."""
    g = np.asarray(list(nhan)[:k], dtype=np.float64)
    return float((g / np.log2(np.arange(2, g.size + 2))).sum())


def chi_so_cham_tay(top: Mapping[str, Mapping[str, Sequence[str]]], nhan: Mapping[tuple[str, str], int],
                    k: int = TOP, cac_truy_van: Sequence[str] | None = None,
                    cac_phuong_phap: Sequence[str] | None = None) -> dict:
    """nDCG@10 và P@10 của từng phương pháp, từng truy vấn, và trung bình theo truy vấn.

    ``nhan[(ma, doi)]``: nhãn 0/1/2. Mọi DOI trong top ``k`` phải có nhãn (pool đủ). IDCG lấy từ mọi nhãn của
    truy vấn đó trong ``nhan``. ``cac_truy_van``, ``cac_phuong_phap``: danh sách cố định (ví dụ 6 truy vấn của
    ``configs/truy_van_cham_tay.csv`` và T2, L1, H2). Truy vấn hoặc phương pháp không có trong ``top`` (truy vấn rỗng
    với phương pháp đó) vẫn được tính, với chỉ số 0, nên mẫu của trung bình luôn là số truy vấn cố định.
    Mặc định lấy theo ``top``.
    """
    theo_q: dict[str, dict] = {}
    pp_all = list(cac_phuong_phap) if cac_phuong_phap is not None else sorted({pp for x in top.values() for pp in x})
    ds_q = list(cac_truy_van) if cac_truy_van is not None else list(top)
    la = set(top) - set(ds_q)
    if la:
        raise ValueError(f"top có truy vấn ngoài danh sách: {sorted(la)}")
    for ma in ds_q:
        theo_pp = top.get(ma, {})
        pool = sorted((v for (m, _), v in nhan.items() if m == ma), reverse=True)
        idcg = dcg(pool, k)
        theo_q[ma] = {}
        for pp in pp_all:
            ds = list(theo_pp.get(pp, []))[:k]
            thieu = [d for d in ds if (ma, d) not in nhan]
            if thieu:
                raise ValueError(f"{ma}/{pp}: {len(thieu)} DOI trong top {k} chưa có nhãn")
            g = [nhan[(ma, d)] for d in ds]
            theo_q[ma][pp] = {"nDCG@10": dcg(g, k) / idcg if idcg > 0 else 0.0,
                              "P@10": sum(x >= 1 for x in g) / k, "so_ket_qua": len(ds)}
    tb = {pp: {c: float(np.mean([theo_q[m][pp][c] for m in theo_q])) for c in ("nDCG@10", "P@10")}
          for pp in pp_all}
    return {"theo_truy_van": theo_q, "trung_binh": tb, "so_truy_van": len(theo_q)}


def kappa_bac_hai(a: Sequence[int], b: Sequence[int], so_muc: int = len(THANG)) -> float:
    """Kappa của Cohen có trọng số bậc hai giữa hai lần chấm cùng các cặp.

    :math:`\\kappa_w = 1-\\frac{\\sum_{ij}w_{ij}O_{ij}}{\\sum_{ij}w_{ij}E_{ij}}`, :math:`w_{ij}=(i-j)^2/(K-1)^2`,
    :math:`O` là bảng tần suất quan sát, :math:`E` là tích các tần suất biên (cùng tổng). Hai lần chấm giống
    hệt cho 1; khi mẫu số bằng 0 (mọi nhãn cùng một mức ở cả hai lần) trả ``nan``.
    """
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("hai lần chấm phải cùng số cặp, khác 0")
    if a.min() < 0 or b.min() < 0 or a.max() >= so_muc or b.max() >= so_muc:
        raise ValueError("nhãn ngoài thang")
    O = np.zeros((so_muc, so_muc))
    np.add.at(O, (a, b), 1.0)
    E = np.outer(O.sum(axis=1), O.sum(axis=0)) / O.sum()
    i, j = np.indices((so_muc, so_muc))
    W = (i - j) ** 2 / (so_muc - 1) ** 2
    mau = (W * E).sum()
    return float("nan") if mau == 0 else float(1.0 - (W * O).sum() / mau)
