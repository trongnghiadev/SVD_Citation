"""Đọc mảng tính sẵn của demo và nạp mô hình một lần cho cả server (checklist ngày 19).

**Vì sao có module này.** Mở demo phải chờ ba việc: khởi động server, import thư viện (riêng ``nltk`` kéo theo
scikit-learn, pandas và ``scipy.stats``, khoảng 2,5 s) và đọc ma trận từ ổ đĩa. Ở bản ngày 18 ba việc nối đuôi nhau,
và hai việc sau chỉ bắt đầu khi có người mở trang. Ở đây chúng chạy chồng lên nhau:

- ``NapMotLan`` chạy hàm nạp trong một luồng riêng ngay khi server khởi động (``app/app.py`` gọi ``bat_dau`` trong
  ``lifespan`` của ``st.App``). Trang mở sớm thì chờ đúng lần nạp đó, không nạp lần thứ hai.
- ``nap_song_song`` đọc file trong lúc import ``src.demo``: đọc file nhả khoá GIL nên hai việc không chặn nhau nhiều.

**Không đọc phần không dùng.** :math:`U_k` của LSA (từ × *k*) chỉ dùng trong :math:`U_k^Tq=\\sum_{i\\in q}q_iu_i`, tức
chỉ cần vài hàng ứng với từ của truy vấn. Hai mảng ``MANG_ANH_XA`` vì vậy được ánh xạ bộ nhớ (``mmap``): hệ điều hành
chỉ đọc các trang chứa hàng cần tới, lúc tìm. Số liệu vẫn là float64 đúng từng bit, nên điểm không đổi.

Module chỉ import thư viện chuẩn và numpy, để việc import nó không làm chậm lúc server khởi động.
"""
from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as HetGio
from typing import Any

# Mảng đọc hết vào bộ nhớ và mảng ánh xạ (chỉ đọc hàng cần dùng); mỗi mảng một file <tên>.npy.
MANG_DOC = ("X_data", "X_indices", "X_indptr", "X_shape", "tu_vung", "lsa_s", "lsa_V", "ca_U", "ca_s", "ca_V",
            "ca_ir", "ca_ic", "khoa_hoa")
MANG_ANH_XA = ("lsa_U", "lsa_U_h2")
MOI_MANG = MANG_DOC + MANG_ANH_XA
SO_LUONG_DOC = 4
KHOA_TUYET_DOI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "khoa.json")
THU_MUC_DEMO = "/data/tom_tat/demo/v2"             # v2: mỗi mảng một file .npy (bản 1 ở /data/tom_tat/demo/<kho>)
TAP_MAC_DINH = "mo_rong"
HAN_CHO_S = 120                                    # trang chờ lần nạp tối đa chừng này rồi báo lỗi


class LoiDuLieuDemo(RuntimeError):
    """Thiếu hoặc hỏng dữ liệu tính sẵn (thông báo nói rõ lệnh tạo lại)."""


def file_mang(thu_muc: str, ten: str) -> str:
    return os.path.join(thu_muc, ten + ".npy")


def doc_mang(thu_muc: str, so_luong: int = SO_LUONG_DOC) -> dict:
    """Đọc mọi mảng của demo: ``MANG_DOC`` đọc song song bằng ``so_luong`` luồng, ``MANG_ANH_XA`` mở bằng ``mmap``
    chỉ đọc. Trả ``{tên: mảng}`` kèm ``"thoi_gian_doc_s"``."""
    import numpy as np
    t0 = time.perf_counter()
    lon_truoc = sorted(MANG_DOC, key=lambda t: -os.path.getsize(file_mang(thu_muc, t)))
    with ThreadPoolExecutor(so_luong) as p:
        ra = dict(zip(lon_truoc, p.map(lambda t: np.load(file_mang(thu_muc, t)), lon_truoc)))
    for t in MANG_ANH_XA:
        ra[t] = np.load(file_mang(thu_muc, t), mmap_mode="r")
    ra["thoi_gian_doc_s"] = time.perf_counter() - t0
    return ra


class NapMotLan:
    """Chạy ``ham`` đúng một lần trong một luồng nền rồi giữ kết quả cho mọi phiên.

    - ``bat_dau()``: khởi chạy nếu chưa chạy, trả ``Future``. Gọi nhiều lần, từ nhiều luồng, vẫn chỉ một lần chạy.
    - ``lay()``: chờ và trả kết quả; ``ham`` ném lỗi thì ném lại đúng lỗi đó. Chờ quá ``han_s`` giây thì ném
      ``LoiDuLieuDemo``; lần nạp vẫn chạy tiếp, tải lại trang sẽ chờ tiếp đúng lần đó.
    - Lần chạy **lỗi** không được giữ: lần gọi sau chạy lại (ví dụ người dùng vừa tạo dữ liệu còn thiếu rồi tải lại
      trang). Các phiên đang chờ cùng một lần chạy lỗi đều nhận lỗi đó. Mỗi lần lỗi in một dòng ``DEMO_NAP_LOI`` ra log,
      để thấy lỗi ngay khi server khởi động dù chưa ai mở trang.
    - Không tạo được luồng cũng là một lần chạy lỗi, nên phiên sau không phải chờ một việc không bao giờ xong.

    ``so_lan_chay`` đếm số lần ``ham`` được gọi (dùng để kiểm "không nạp hai lần").
    """

    def __init__(self, ham: Callable[[], Any], han_s: float = HAN_CHO_S):
        self._ham = ham
        self._han_s = han_s
        self._khoa = threading.Lock()
        self._viec: Future | None = None
        self.so_lan_chay = 0

    def _can_chay(self) -> bool:
        v = self._viec
        return v is None or (v.done() and v.exception() is not None)

    def bat_dau(self) -> Future:
        with self._khoa:
            if self._can_chay():
                self._viec = Future()
                self.so_lan_chay += 1
                try:
                    threading.Thread(target=self._chay, args=(self._viec,), name="nap-san", daemon=True).start()
                except Exception as e:  # noqa: BLE001 - ví dụ RuntimeError khi hết luồng
                    self._bao_loi(self._viec, LoiDuLieuDemo(f"Không tạo được luồng nạp dữ liệu ({e}). Tải lại trang để thử lại."))
            return self._viec

    def _chay(self, viec: Future) -> None:
        try:
            kq = self._ham()
        except BaseException as e:  # noqa: BLE001 - chuyển nguyên lỗi cho mọi luồng đang chờ
            self._bao_loi(viec, e)
        else:
            viec.set_result(kq)

    @staticmethod
    def _bao_loi(viec: Future, e: BaseException) -> None:
        try:
            print(f"DEMO_NAP_LOI {type(e).__name__}: {' '.join(str(e).split())}", flush=True)
        finally:
            viec.set_exception(e)

    @property
    def xong(self) -> bool:
        v = self._viec
        return v is not None and v.done() and v.exception() is None

    def lay(self) -> Any:
        viec = self.bat_dau()
        try:
            return viec.result(self._han_s)
        except HetGio as e:
            if viec.done():                              # vừa xong, hoặc chính ``ham`` ném TimeoutError
                return viec.result()
            print(f"DEMO_NAP_QUA_HAN {self._han_s:g} s, lần nạp vẫn đang chạy", flush=True)
            raise LoiDuLieuDemo(f"Nạp dữ liệu quá {self._han_s:g} giây mà chưa xong. Đợi thêm rồi tải lại trang; nếu vẫn "
                                "vậy thì dừng và mở lại demo") from e


def nap_song_song(thu_muc: str, khoa: str) -> Any:
    """Import ``src.demo`` và đọc mảng cùng lúc, rồi dựng ``MoHinhDemo`` (``demo.nap_du_lieu``). In dòng
    ``DEMO_NAP_S`` ra log của container để đo thời gian mở demo."""
    t0 = time.perf_counter()
    with ThreadPoolExecutor(1) as p:
        mang = p.submit(doc_mang, thu_muc)
        from src import demo as dm
        t_import = time.perf_counter() - t0
        mh = dm.nap_du_lieu(thu_muc, khoa=khoa, mang=mang.result)
    t_nap = time.perf_counter() - t0
    mh.thong_tin.update(thoi_gian_nap_s=round(t_nap, 3), thoi_gian_import_s=round(t_import, 3))
    print(f"DEMO_NAP_S {t_nap:.3f} doc_npz_s {mh.thong_tin['thoi_gian_doc_npz_s']:.3f} import_s {t_import:.3f}",
          flush=True)
    return mh


_kho: dict[tuple[str, str], NapMotLan] = {}
_khoa_kho = threading.Lock()


def bo_nap(thu_muc: str, khoa: str) -> NapMotLan:
    """Bộ nạp dùng chung của cả tiến trình cho cặp (thư mục dữ liệu, ``khoa.json``)."""
    with _khoa_kho:
        k = (os.path.abspath(thu_muc), os.path.abspath(khoa))
        if k not in _kho:
            _kho[k] = NapMotLan(lambda: nap_song_song(*k))
        return _kho[k]
