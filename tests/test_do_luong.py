"""Kiểm tra src/do_luong.py: đặt số luồng BLAS, đồng hồ lồng nhau, thứ tự xáo, hệ số tăng tốc (N4, hướng 7)."""
import time

import numpy as np
import pytest
import scipy.sparse as sp

from src import do_luong as dl
from src import svd as sv


def test_dat_luong_va_tra_lai():
    cu = dl.luong_blas()
    assert cu                                      # có ít nhất một BLAS
    for p in (1, 2):
        with dl.dat_luong(p) as thuc:
            assert set(thuc) == {p} == set(dl.luong_blas())
    assert dl.luong_blas() == cu


class DongHoGia:
    """Thay mô-đun ``time`` trong ``do_luong``: thời gian chỉ trôi khi gọi ``sleep`` hoặc ``chay``, nên test không phụ
    thuộc máy đang bận hay rảnh. ``nen``: số nhân do luồng nền chiếm, theo thời điểm."""

    def __init__(self, nen=lambda t: 0.0):
        self.t = self.cpu = 0.0
        self.nen = nen

    def perf_counter(self):
        return self.t

    def process_time(self):
        return self.cpu

    def sleep(self, s):
        self.cpu += self.nen(self.t) * s
        self.t += s

    def chay(self, s, nhan=1):
        self.t += s
        self.cpu += nhan * s


def test_cho_lang(monkeypatch):
    # Luồng nền quay chờ (3 nhân) trong 0,18 s đầu: cửa sổ đầu tiên yên tĩnh bắt đầu ở 0,20 s.
    g = DongHoGia(lambda t: 3.0 if t < 0.18 else 0.0)
    monkeypatch.setattr(dl, "time", g)
    assert dl.cho_lang() == pytest.approx(0.25)
    assert dl.cho_lang() == pytest.approx(0.05)     # đã yên: chỉ một cửa sổ
    monkeypatch.setattr(dl, "time", DongHoGia(lambda t: 1.0))
    assert dl.cho_lang(tran=1.02) == pytest.approx(1.05)       # không bao giờ yên: dừng ở trần


def test_do_mot_lan(monkeypatch):
    g = DongHoGia()
    monkeypatch.setattr(dl, "time", g)
    t, cpu, kq = dl.do_mot_lan(lambda: g.chay(2.0, nhan=4) or 7)
    assert (t, cpu, kq) == (2.0, 8.0, 7)


def test_dong_ho_tru_phan_long(monkeypatch):
    g = DongHoGia()
    monkeypatch.setattr(dl, "time", g)
    dh = dl.DongHo()
    trong = dh.boc("trong", lambda: g.chay(3.0))

    def ngoai():
        g.chay(2.0)
        trong()
        trong()
        return 7

    t, _, kq = dl.do_mot_lan(dh.boc("ngoai", ngoai))
    assert kq == 7 and dh.so_lan == {"trong": 2, "ngoai": 1}
    assert dh.rieng == {"trong": 6.0, "ngoai": 2.0} and t == 8.0


def test_dong_ho_that():
    """Với đồng hồ thật chỉ kiểm các bất đẳng thức luôn đúng, không đặt cận trên cho thời gian."""
    t, cpu, _ = dl.do_mot_lan(lambda: time.sleep(0.02))
    assert t >= 0.015 and cpu >= 0 and dl.cho_lang(tran=0.2) > 0


def test_dong_ho_khi_loi():
    dh = dl.DongHo()

    def loi():
        raise KeyError

    with pytest.raises(KeyError):
        dh.boc("x", loi)()
    assert dh.so_lan["x"] == 1 and dh._ngan == []


def test_boc_toan_tu_khong_doi_ket_qua():
    A = sp.random(80, 50, density=0.1, random_state=0, format="csr")
    dh = dl.DongHo()
    op = dl.boc_toan_tu(A, dh)
    a = sv.golub_kahan_lanczos(A, 5, seed=0)
    b = sv.golub_kahan_lanczos(op, 5, seed=0)
    assert np.array_equal(a.s, b.s) and dh.so_lan["nhan_thua"] == b.so_lan_nhan
    x, y = sv.block_krylov(A, 5, b=5, q=3), sv.block_krylov(dl.boc_toan_tu(A, dh), 5, b=5, q=3)
    assert np.array_equal(x.s, y.s)


def test_tam_thay_tra_lai():
    cu = sv._qr
    with pytest.raises(RuntimeError):
        with dl.tam_thay(sv, _qr=None):
            assert sv._qr is None
            raise RuntimeError
    assert sv._qr is cu


def test_thu_tu_xao():
    v = dl.thu_tu_xao(["a", "b", "c", "d"], 6, seed=1)
    assert len(v) == 6 and all(sorted(x) == ["a", "b", "c", "d"] for x in v)
    assert v == dl.thu_tu_xao(["a", "b", "c", "d"], 6, seed=1) and len({tuple(x) for x in v}) > 1


def test_tang_toc_va_amdahl():
    r = dl.tang_toc({1: 8.0, 2: 5.0, 4: 4.0})
    assert r[1] == {"tang_toc": 1.0, "hieu_suat": 1.0} and r[4] == {"tang_toc": 2.0, "hieu_suat": 0.5}
    assert dl.amdahl(0, 4) == 4 and dl.amdahl(1, 8) == 1 and abs(dl.amdahl(0.5, 4) - 1.6) < 1e-12
    with pytest.raises(ValueError):
        dl.amdahl(1.5, 2)
