"""Tách phân tích tương ứng (CA1) thành bốn yếu tố so với LSA gốc (L1); khảo sát thêm, xem
``results/ca_tach/THIET_KE.md``.

Với :math:`W` là ma trận tài liệu × từ (số đếm hoặc :math:`1+\\ln tf`), :math:`R_i` tổng hàng và
:math:`\\bar c_j=\\sum_iW_{ij}/\\sum W`, mỗi biến thể phân tích

.. math::

    M=\\mathrm{diag}(h)\\,(W-e\\,R\\,\\bar c^{\\,T})\\,\\mathrm{diag}(g)\\approx U_k\\Sigma_kV_k^T,\\qquad e\\in\\{0,1\\}.

- ``dem``: ``"log"`` (:math:`1+\\ln tf`) hoặc ``"tho"`` (:math:`tf`).
- ``cot``: ``"idf"`` (:math:`g_j=\\ln(n/df_j)`) hoặc ``"tong"`` (:math:`g_j=\\bar c_j^{-1/2}`).
- ``hang``: ``"dai"`` (:math:`h_i=1/\\|W_i\\,\\mathrm{diag}(g)\\|_2`) hoặc ``"tong"``
  (:math:`h_i=(R_i/\\sum W)^{-1/2}/\\sum W`).
- ``tru``: có trừ kỳ vọng hay không (:math:`e`).

``(log, idf, dai, không)`` là L1 (``M`` bằng chuyển vị của ma trận tf×idf); ``(tho, tong, tong, có)`` là CA1
(``M`` bằng :math:`S` của ``src/ca.py``).

**Truy vấn** đi qua đúng phép biến đổi của một hàng: :math:`z_q=(w_q-e\\,R_q\\bar c^{\\,T})\\,\\mathrm{diag}(g)V_k`.
Với tài liệu :math:`i` của kho, cùng công thức cho :math:`h_i^{-1}(U_k\\Sigma_k)_i`, tức cùng hướng với toạ độ của nó;
hệ số :math:`h_i` không ảnh hưởng tới cosine, chỉ ảnh hưởng tới SVD. Với CA1, :math:`\\bar c^{\\,T}\\mathrm{diag}(g)V_k=0`
nên số hạng trừ của truy vấn tự triệt tiêu.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import scipy.sparse as sp

from src import svd as sv
from src.weighting import tf_log, tinh_idf

NGUONG_RONG = 1e-12
YEU_TO = {"D": ("dem", "log", "tho"), "C": ("cot", "idf", "tong"), "H": ("hang", "dai", "tong"), "E": ("tru", False, True)}


@dataclass(frozen=True)
class BienThe:
    """Một biến thể; ``ma`` gồm các chữ của yếu tố đang ở mức CA1 (``"0"`` là L1, ``"DCHE"`` là CA1)."""
    dem: str = "log"
    cot: str = "idf"
    hang: str = "dai"
    tru: bool = False

    def __post_init__(self):
        for ten, l1, ca in YEU_TO.values():
            if getattr(self, ten) not in (l1, ca):
                raise ValueError(f"{ten} phải là {l1!r} hoặc {ca!r}")

    @property
    def ma(self) -> str:
        return "".join(y for y, (ten, _, ca) in YEU_TO.items() if getattr(self, ten) == ca) or "0"

    @classmethod
    def tu_ma(cls, ma: str) -> "BienThe":
        if ma != "0" and (not ma or set(ma) - set(YEU_TO)):
            raise ValueError(f"mã không hợp lệ: {ma!r}")
        return cls(**{ten: ca if y in ma else l1 for y, (ten, l1, ca) in YEU_TO.items()})


CAC_MA = tuple("".join(y for y, co in zip(YEU_TO, b) if co) or "0" for b in product((False, True), repeat=4))


def cap_theo_yeu_to(y: str) -> list[tuple[str, str]]:
    """8 cặp ``(mã có y, mã không có y)`` chỉ khác nhau ở yếu tố ``y``."""
    if y not in YEU_TO:
        raise ValueError(y)
    co = [m for m in CAC_MA if y in m]
    return [(m, m.replace(y, "") or "0") for m in co]


class KhongGian:
    """Không gian ẩn của một biến thể, học trên kho.

    ``X``: ma trận đếm **tài liệu × từ** của kho, không có hàng 0. ``svd``: hàm ``(toán tử, k) → (U, s, Vt)``,
    mặc định ARPACK (S4) với seed 0.
    """

    def __init__(self, X, bt: BienThe, k: int, svd=None):
        X = sp.csr_matrix(X, dtype=np.float64)
        self.bt = bt
        W = self._bien_doi_dem(X)
        tong = float(W.sum())
        R = np.asarray(W.sum(axis=1)).ravel()
        if np.any(R <= 0):
            raise ValueError("kho có tài liệu rỗng")
        self.cb = np.asarray(W.sum(axis=0)).ravel() / tong
        if bt.cot == "idf":
            self.g = tinh_idf(np.bincount(X.indices, minlength=X.shape[1]), X.shape[0])
        else:
            self.g = np.where(self.cb > 0, 1.0 / np.sqrt(np.where(self.cb > 0, self.cb, 1.0)), 0.0)
        Wg = (W @ sp.diags(self.g)).tocsr()
        if bt.hang == "dai":
            d = np.sqrt(np.asarray(Wg.multiply(Wg).sum(axis=1)).ravel())
            h = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        else:
            h = 1.0 / np.sqrt(R / tong) / tong
        self.M = (sp.diags(h) @ Wg).tocsr()
        self.cg = self.cb * self.g                     # hàng kỳ vọng sau khi cân theo từ
        self.a = h * R if bt.tru else None
        op = self._toan_tu()
        if svd is None:
            r = sv.s4_arpack(op, k, seed=0)
            U, s, Vt = r.U, r.s, r.Vt
        else:
            U, s, Vt = svd(op, k)
        self.U, self.s, self.V = np.asarray(U), np.asarray(s), np.asarray(Vt).T

    def _bien_doi_dem(self, X):
        return tf_log(X) if self.bt.dem == "log" else X

    def _toan_tu(self):
        M, a, b = self.M, self.a, self.cg
        if a is None:
            return M
        Mt = M.T.tocsr()
        return sv.ToanTu(tuple(M.shape), lambda x: M @ np.ravel(x) - a * (b @ np.ravel(x)),
                         lambda y: Mt @ np.ravel(y) - b * (a @ np.ravel(y)), np.dtype(np.float64),
                         lambda Z: M @ Z - np.outer(a, b @ Z), lambda Z: Mt @ Z - np.outer(b, a @ Z))

    def ma_tran_dac(self) -> np.ndarray:
        """:math:`M` dạng đặc, chỉ để kiểm tra trên ma trận nhỏ."""
        D = self.M.toarray()
        return D if self.a is None else D - np.outer(self.a, self.cg)

    def diem(self, Xq, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Cosine ``truy vấn × tài liệu`` với ``k`` chiều đầu, và mảng bool truy vấn rỗng (điểm 0).

        ``Xq``: ma trận đếm **truy vấn × từ** trên cùng từ vựng.
        """
        if not 1 <= k <= self.s.size:
            raise ValueError(f"k phải nằm trong [1, {self.s.size}]")
        V = self.V[:, :k]
        Wq = self._bien_doi_dem(sp.csr_matrix(Xq, dtype=np.float64))
        Wg = (Wq @ sp.diags(self.g)).tocsr()
        Z = np.asarray(Wg @ V)
        if self.bt.tru:
            Z = Z - np.outer(np.asarray(Wq.sum(axis=1)).ravel(), self.cg @ V)
        nz = np.linalg.norm(Z, axis=1)
        rong = nz <= NGUONG_RONG * np.sqrt(np.asarray(Wg.multiply(Wg).sum(axis=1)).ravel())
        Z = np.where(rong[:, None], 0.0, Z / np.where(rong, 1.0, nz)[:, None])
        D = self.U[:, :k] * self.s[:k]
        nd = np.linalg.norm(D, axis=1)
        return Z @ (D / np.where(nd > 0, nd, 1.0)[:, None]).T, rong
