"""Đo thời gian theo số luồng BLAS (N4, hướng 7, phần CPU; đề cương 4.7).

Chỉ phục vụ đo; không đổi hàm nào đã khoá.

- :func:`dat_luong` đặt số luồng cho **mọi** bản OpenBLAS đã nạp (image có hai bản: của NumPy và của SciPy) bằng
  ``threadpoolctl`` rồi đọc lại để chắc số luồng thật đúng như yêu cầu.
- :func:`do_mot_lan` trả thời gian đồng hồ và **thời gian CPU** của cả tiến trình. Tỉ số CPU/đồng hồ xấp xỉ số nhân
  bận: phần chạy một luồng cho 1, phần BLAS chạy :math:`p` luồng cho gần :math:`p`. Tỉ số lớn chỉ nói luồng bận,
  không nói luồng có ích: luồng OpenBLAS chờ việc cũng quay vòng và tính vào thời gian CPU. Vì vậy gọi
  :func:`cho_lang` trước mỗi lần bấm giờ, để luồng chờ của phép trước không lẫn vào phép sau.
- :class:`DongHo` cộng dồn thời gian **riêng** của từng phần (phần lồng bên trong được trừ khỏi phần ngoài), dùng
  với :func:`boc_toan_tu` để tách phép nhân ma trận thưa (SciPy, một luồng) khỏi phần còn lại (BLAS/LAPACK).
- Hệ số tăng tốc :math:`S_p=T_1/T_p`, hiệu suất :math:`E_p=S_p/p`. Định luật Amdahl: nếu phần tuần tự chiếm
  :math:`f` của :math:`T_1` thì :math:`S_p\\le1/(f+(1-f)/p)` (:func:`amdahl`).
"""
from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence
from contextlib import contextmanager

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from src.svd import ToanTu, toan_tu


def luong_blas() -> list[int]:
    """Số luồng hiện tại của từng thư viện BLAS đã nạp."""
    return [int(x["num_threads"]) for x in threadpool_info() if x.get("user_api") == "blas"]


@contextmanager
def dat_luong(p: int):
    """Chạy khối ``with`` với đúng ``p`` luồng BLAS; ném ``RuntimeError`` nếu bản BLAS nào không nhận số đó."""
    with threadpool_limits(limits=p, user_api="blas"):
        thuc = luong_blas()
        if not thuc or any(x != p for x in thuc):
            raise RuntimeError(f"yêu cầu {p} luồng BLAS, thực tế {thuc}")
        yield thuc


def do_mot_lan(f: Callable[[], object]) -> tuple[float, float, object]:
    """``(giây đồng hồ, giây CPU của tiến trình, kết quả)`` của một lần gọi ``f()``."""
    c0, t0 = time.process_time(), time.perf_counter()
    kq = f()
    t, c = time.perf_counter() - t0, time.process_time() - c0
    return t, c, kq


def cho_lang(nguong: float = 0.05, cua_so: float = 0.05, tran: float = 3.0) -> float:
    """Chờ đến khi tiến trình gần như không dùng CPU, trả số giây đã chờ.

    Sau một phép nhân đa luồng, các luồng phụ của OpenBLAS còn quay vòng chờ việc một lúc. Nếu bấm giờ ngay, chúng
    chiếm nhân của phép đo kế tiếp và tính vào thời gian CPU của nó. Mỗi ``cua_so`` giây đọc thời gian CPU; dừng khi
    tỉ số CPU/đồng hồ dưới ``nguong``, hoặc sau ``tran`` giây.
    """
    t0 = time.perf_counter()
    while True:
        c, t = time.process_time(), time.perf_counter()
        time.sleep(cua_so)
        t1 = time.perf_counter()
        if (time.process_time() - c) / (t1 - t) < nguong or t1 - t0 > tran:
            return t1 - t0


class DongHo:
    """Cộng dồn thời gian riêng của từng phần có tên. ``dh.boc(ten, f)`` trả hàm cùng kết quả với ``f``."""

    def __init__(self):
        self.rieng: dict[str, float] = defaultdict(float)
        self.so_lan: dict[str, int] = defaultdict(int)
        self._ngan: list[float] = []           # thời gian của các phần con, theo tầng

    def boc(self, ten: str, f: Callable) -> Callable:
        def g(*a, **k):
            self._ngan.append(0.0)
            t0 = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                t = time.perf_counter() - t0
                con = self._ngan.pop()
                self.rieng[ten] += t - con
                self.so_lan[ten] += 1
                if self._ngan:
                    self._ngan[-1] += t
        return g


def boc_toan_tu(A, dh: DongHo, ten: str = "nhan_thua") -> ToanTu:
    """:class:`ToanTu` cho cùng kết quả với :math:`A`, mọi phép nhân được tính giờ vào ``dh`` dưới tên ``ten``."""
    op = toan_tu(A)
    return ToanTu(op.shape, dh.boc(ten, op.matvec), dh.boc(ten, op.rmatvec), op.dtype,
                  None if op.matmat is None else dh.boc(ten, op.matmat),
                  None if op.rmatmat is None else dh.boc(ten, op.rmatmat))


@contextmanager
def tam_thay(mo_dun, **thay):
    """Tạm thay các tên cấp mô-đun của ``mo_dun`` (để bọc đồng hồ), luôn trả lại khi ra khỏi khối."""
    cu = {t: getattr(mo_dun, t) for t in thay}
    try:
        for t, f in thay.items():
            setattr(mo_dun, t, f)
        yield
    finally:
        for t, f in cu.items():
            setattr(mo_dun, t, f)


def thu_tu_xao(viec: Sequence[Hashable], so_vong: int, seed: int = 0) -> list[list[Hashable]]:
    """Mỗi vòng chạy **mọi** việc đúng một lần theo một hoán vị ngẫu nhiên riêng (thiết kế khối ngẫu nhiên), để việc
    máy nóng dần hay chậm dần không dồn hết vào việc chạy sau. Chỉ **giảm** chứ không loại bỏ ảnh hưởng đó: ít vòng
    thì vị trí của các việc không cân bằng, và cùng ``seed`` thì mọi lượt đo có cùng thứ tự."""
    rng = np.random.default_rng(seed)
    return [[viec[i] for i in rng.permutation(len(viec))] for _ in range(so_vong)]


def tang_toc(t: dict[int, float]) -> dict[int, dict[str, float]]:
    """``{p: T_p}`` → ``{p: {"tang_toc": T_1/T_p, "hieu_suat": T_1/(p T_p)}}``."""
    return {p: {"tang_toc": t[1] / x, "hieu_suat": t[1] / x / p} for p, x in t.items()}


def amdahl(f_tuan_tu: float, p: int) -> float:
    """Cận trên của hệ số tăng tốc khi phần tuần tự chiếm ``f_tuan_tu`` thời gian một luồng."""
    if not 0 <= f_tuan_tu <= 1:
        raise ValueError("f_tuan_tu phải nằm trong [0, 1]")
    return 1.0 / (f_tuan_tu + (1.0 - f_tuan_tu) / p)
