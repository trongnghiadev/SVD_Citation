"""Nhãn liên quan thứ hai, lấy từ trích dẫn: dùng để kiểm kết luận có phụ thuộc nhãn "cùng tạp chí" hay không.

Với truy vấn :math:`q` và tài liệu :math:`d`, gọi :math:`F_x` là tập tài liệu tham khảo của bài :math:`x` (OpenAlex):

.. math::

    c_{qd}=|F_q\\cap F_d|,\\qquad t_{qd}=[\\,d\\in F_q\\ \\text{hoặc}\\ q\\in F_d\\,],\\qquad
    \\text{liên quan}_m(q,d)=[\\,t_{qd}=1\\ \\text{hoặc}\\ c_{qd}\\ge m\\,].

Nhãn không dùng tên tạp chí, tiêu đề hay tóm tắt. Bài không có danh sách tham khảo không có cặp nào, nên nhãn **thưa**:
cặp không được ghi chưa chắc là không liên quan. Chỉ tính trung bình trên truy vấn có ít nhất một bài liên quan.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp

from src.evaluation import bootstrap_cum


def cap_trich_dan(bai_q: Sequence[dict | None], bai_d: Sequence[dict | None]) -> list[tuple[int, int, int, int]]:
    """Các cặp ``(i, j, số tham khảo chung, có trích nhau)`` với ít nhất một trong hai số khác 0, xếp theo ``(i, j)``.

    Mỗi bài là ``{"id": mã OpenAlex, "ref": [mã, ...]}`` hoặc ``None`` nếu không tra được.
    """
    so = {}

    def thuoc(ds):
        r, c = [], []
        for i, o in enumerate(ds):
            for x in set(o["ref"]) if o else ():
                r.append(i)
                c.append(so.setdefault(x, len(so)))
        return r, c

    q, d = thuoc(bai_q), thuoc(bai_d)
    for o in (*bai_q, *bai_d):
        if o:
            so.setdefault(o["id"], len(so))
    n = len(so)
    Rq, Rd = (sp.csr_matrix((np.ones(len(r), np.int64), (r, c)), (len(ds), n)) for (r, c), ds in ((q, bai_q), (d, bai_d)))

    def chinh_no(ds):
        r = [i for i, o in enumerate(ds) if o]
        return sp.csr_matrix((np.ones(len(r), np.int64), (r, [so[ds[i]["id"]] for i in r])), (len(ds), n))

    chung = (Rq @ Rd.T).tocoo()
    trich = (Rq @ chinh_no(bai_d).T + chinh_no(bai_q) @ Rd.T).tocoo()
    c = {(int(i), int(j)): int(v) for i, j, v in zip(chung.row, chung.col, chung.data) if v}
    t = {(int(i), int(j)) for i, j, v in zip(trich.row, trich.col, trich.data) if v}
    return [(i, j, c.get((i, j), 0), int((i, j) in t)) for i, j in sorted(c.keys() | t)]


def ma_tran_nhan(cap: Sequence[tuple[int, int, int, int]], so_q: int, so_d: int, it_nhat: int = 1) -> np.ndarray:
    """Ma trận bool ``truy vấn × tài liệu``: trích nhau, hoặc có từ ``it_nhat`` tài liệu tham khảo chung."""
    if it_nhat < 1:
        raise ValueError("it_nhat phải ≥ 1")
    L = np.zeros((so_q, so_d), dtype=bool)
    for i, j, c, t in cap:
        L[i, j] = bool(t) or c >= it_nhat
    return L


def chenh_co_nhan(a: np.ndarray, b: np.ndarray, cum: Sequence[str], co: np.ndarray) -> dict:
    """Chênh trung bình ``a − b`` trên các truy vấn ``co`` (có bài liên quan), CI 95% bootstrap theo cụm tạp chí."""
    co = np.asarray(co, dtype=bool)
    x = (np.asarray(a) - np.asarray(b))[co]
    r = bootstrap_cum(x, [c for c, g in zip(cum, co) if g])
    return {"chenh": float(x.mean()), "ci": [r["duoi"], r["tren"]]}
