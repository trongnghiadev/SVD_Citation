"""Trọng số của ma trận từ × tài liệu: tf×idf (đề cương mục 4.1) và BM25 (mục 4.2, lớp ``BM25`` ở cuối file).

Quy ước (đề cương mục 4.1): ma trận :math:`A` có :math:`m` hàng là **từ** và :math:`n` cột là **tài
liệu** của kho. Với logarit tự nhiên,

.. math::

    a_{ij} = (1 + \\log tf_{ij}) \\cdot \\log\\frac{n}{df_i} \\quad (tf_{ij} > 0), \\qquad a_{ij} = 0 \\text{ nếu } tf_{ij} = 0,

rồi mỗi **cột** (mỗi tài liệu) được chia cho độ dài Euclid của nó, nên :math:`\\|A\\|_F^2 = n`.

Dạng ma trận (không vòng lặp trên phần tử):

1. Đếm tf: mỗi lần một từ xuất hiện trong tài liệu ghi một bộ ``(hàng = từ, cột = tài liệu, 1)`` vào
   ma trận dạng COO; khi đổi sang CSR, các bộ trùng toạ độ được **cộng dồn**, cho đúng :math:`tf_{ij}`.
2. :math:`df_i` = số phần tử khác 0 của hàng :math:`i`; :math:`idf_i = \\log(n/df_i)`.
3. Thay mỗi phần tử khác 0 :math:`tf` bằng :math:`1 + \\log tf` (chỉ đụng mảng ``data`` của CSR).
4. :math:`A = \\mathrm{diag}(idf)\\, L\\, \\mathrm{diag}(1/\\|\\ell_j\\|)` với :math:`L` là ma trận ở bước 3
   và :math:`\\ell_j` là cột thứ :math:`j` của :math:`\\mathrm{diag}(idf) L`. Nhân với ma trận đường chéo
   thưa chính là nhân từng hàng (hoặc cột) với một số.

**Ranh giới kho / truy vấn.** ``TfIdf.hoc`` là nơi duy nhất tính :math:`n`, :math:`df`, :math:`idf`, và
chỉ nhận tài liệu của kho (sau bước 7 của ``src/preprocess.py``, giống mã thăm dò). ``bien_doi_truy_van``
dùng lại :math:`idf` của kho và cùng công thức; từ ngoài từ vựng bị bỏ qua; truy vấn không còn từ nào là
vector 0 (không chia cho 0, không sinh NaN).

**Trường hợp biên.**

- Từ có :math:`df_i = 0` (từ thuộc từ vựng của bước 6 nhưng mọi tài liệu chứa nó bị bỏ ở bước 7): hàng 0
  trong :math:`A`; đặt :math:`idf_i = 0` để truy vấn chứa từ đó không nhận trọng số vô hạn.
- Từ có :math:`df_i = n`: :math:`idf_i = 0`, phần tử tương ứng bằng 0 và bị **xoá khỏi cấu trúc thưa**
  (``eliminate_zeros``), nên :math:`A` không có phần tử 0 tường minh. Trên kho thật trường hợp này không
  xảy ra vì bước 6 đã bỏ từ có :math:`df > 10\\%`; nó chỉ gặp ở ví dụ tính tay 3 tài liệu.
- Cột toàn 0 (tài liệu hoặc truy vấn không có từ nào mang trọng số khác 0) được giữ nguyên là 0.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp

KIEU = np.float64


def dem_tf(tai_lieu: Sequence[Sequence[str]], chi_so: dict[str, int], so_tu: int) -> sp.csr_matrix:
    """Ma trận tần số :math:`X` (``so_tu`` × số tài liệu, CSR) dựng qua COO.

    Mỗi từ ``w`` của tài liệu ``j`` có trong ``chi_so`` cho một bộ ``(chi_so[w], j, 1)``; từ ngoài từ
    vựng bị bỏ qua. ``tocsr`` cộng dồn các bộ trùng toạ độ, nên phần tử :math:`(i, j)` bằng số lần từ
    :math:`i` xuất hiện trong tài liệu :math:`j`. Kết quả ở dạng chuẩn: chỉ số cột trong mỗi hàng đã sắp
    xếp, không trùng, không có phần tử 0 tường minh.
    """
    hang, cot = [], []
    for j, tu in enumerate(tai_lieu):
        for w in tu:
            i = chi_so.get(w)
            if i is not None:
                hang.append(i)
                cot.append(j)
    hang = np.asarray(hang, dtype=np.int64)
    cot = np.asarray(cot, dtype=np.int64)
    X = sp.coo_matrix((np.ones(len(hang), dtype=KIEU), (hang, cot)), shape=(so_tu, len(tai_lieu))).tocsr()
    X.sum_duplicates()
    X.sort_indices()
    return X


def tinh_df(X: sp.csr_matrix) -> np.ndarray:
    """:math:`df_i` = số tài liệu (cột) chứa từ :math:`i` = số phần tử khác 0 của hàng :math:`i`."""
    return np.diff(X.tocsr().indptr).astype(np.int64)


def tinh_idf(df: np.ndarray, n: int) -> np.ndarray:
    """:math:`idf_i = \\log(n / df_i)`, logarit tự nhiên; :math:`idf_i = 0` khi :math:`df_i = 0`."""
    df = np.asarray(df, dtype=KIEU)
    idf = np.zeros_like(df)
    co = df > 0
    idf[co] = np.log(n / df[co])
    return idf


def tf_log(X: sp.csr_matrix) -> sp.csr_matrix:
    """Bản sao của :math:`X` với mỗi phần tử khác 0 :math:`tf` thay bằng :math:`1 + \\log tf`.

    Phần tử 0 của :math:`X` không được lưu nên vẫn là 0, đúng với quy ước :math:`a_{ij} = 0` khi
    :math:`tf_{ij} = 0` (không áp :math:`\\log 0`).
    """
    L = X.astype(KIEU, copy=True).tocsr()
    L.data = 1.0 + np.log(L.data)
    return L


def do_dai_cot(A: sp.spmatrix) -> np.ndarray:
    """Độ dài Euclid của từng cột: :math:`\\sqrt{\\sum_i a_{ij}^2}` (cộng theo chỉ số cột của CSR)."""
    A = A.tocsr()
    return np.sqrt(np.bincount(A.indices, weights=A.data * A.data, minlength=A.shape[1]))


def chuan_hoa_cot(A: sp.csr_matrix) -> sp.csr_matrix:
    """:math:`A\\,\\mathrm{diag}(1/\\|a_j\\|)`; cột có độ dài 0 giữ nguyên 0 (không chia cho 0)."""
    d = do_dai_cot(A)
    nghich = np.zeros_like(d)
    nghich[d > 0] = 1.0 / d[d > 0]
    return (A @ sp.diags(nghich, format="csr")).tocsr()


def trong_so_tf_idf(X: sp.csr_matrix, idf: np.ndarray) -> sp.csr_matrix:
    """:math:`\\mathrm{diag}(idf)\\,(1+\\log X)` rồi chuẩn hoá từng cột; trả về CSR dạng chuẩn.

    Phần tử bằng 0 sau khi nhân (từ có :math:`idf = 0`) bị xoá khỏi cấu trúc thưa.
    """
    A = sp.diags(np.asarray(idf, dtype=KIEU), format="csr") @ tf_log(X)
    A = A.tocsr()
    A.eliminate_zeros()
    A = chuan_hoa_cot(A)
    A.eliminate_zeros()
    A.sort_indices()
    return A


class TfIdf:
    """Ma trận tf×idf từ × tài liệu của một kho (đề cương mục 4.1).

    Thuộc tính sau ``hoc``:

    - ``tu_vung`` (danh sách, thứ tự = chỉ số hàng), ``chi_so`` (``{từ: hàng}``), ``n`` (số tài liệu).
    - ``X``: tần số (CSR, ``m × n``); ``df``, ``idf``: mảng độ dài ``m``.
    - ``A``: tf×idf đã chuẩn hoá cột (CSR, ``m × n``); ``A.T`` là ma trận tài liệu × từ.
    """

    def __init__(self):
        self.A: sp.csr_matrix | None = None

    def hoc(self, tai_lieu: Sequence[Sequence[str]], tu_vung: Sequence[str]) -> "TfIdf":
        """Tính :math:`n`, :math:`df`, :math:`idf` và :math:`A` trên **kho**. Không truyền truy vấn vào đây.

        ``tai_lieu``: danh sách từ (đã qua tiền xử lý) của từng tài liệu trong kho; ``tu_vung``: danh sách
        từ đã chọn ở bước 6. Từ không thuộc ``tu_vung`` bị bỏ qua.
        """
        self.tu_vung = list(tu_vung)
        self.chi_so = {w: i for i, w in enumerate(self.tu_vung)}
        if len(self.chi_so) != len(self.tu_vung):
            raise ValueError("từ vựng có từ trùng")
        self.n = len(tai_lieu)
        self.X = dem_tf(tai_lieu, self.chi_so, len(self.tu_vung))
        self.df = tinh_df(self.X)
        self.idf = tinh_idf(self.df, self.n)
        self.A = trong_so_tf_idf(self.X, self.idf)
        return self

    @classmethod
    def tu_tien_xu_ly(cls, m) -> "TfIdf":
        """Dựng từ một ``preprocess.TienXuLy`` đã ``hoc``: dùng ``m.tu_kho`` (kho sau bước 7) và ``m.tu_vung``.

        df, idf được tính lại trên kho sau bước 7 (``n = m.giu.sum()``), giống mã thăm dò.
        """
        if m.tu_vung is None:
            raise RuntimeError("TienXuLy chưa hoc()")
        return cls().hoc(m.tu_kho, m.tu_vung)

    def bien_doi_truy_van(self, truy_van: Sequence[Sequence[str]]) -> sp.csr_matrix:
        """Vector tf×idf của truy vấn (``m × số truy vấn``, CSR), dùng :math:`idf` của kho.

        Cùng công thức và chuẩn hoá cột như tài liệu; từ ngoài từ vựng bị bỏ qua; truy vấn rỗng cho cột 0.
        Không đổi ``n``, ``df``, ``idf``.
        """
        if self.A is None:
            raise RuntimeError("phải gọi hoc() trên kho trước")
        Xq = dem_tf(truy_van, self.chi_so, len(self.tu_vung))
        return trong_so_tf_idf(Xq, self.idf)

    def thong_ke(self) -> dict:
        """Kích thước, số phần tử khác 0, mật độ và vài số kiểm tra của :math:`A` (để ghi log)."""
        m, n = self.A.shape
        return {"so_tu": m, "so_tai_lieu": n, "phan_tu_khac_0": int(self.A.nnz),
                "mat_do": self.A.nnz / (m * n) if m * n else 0.0,
                "do_thua": 1 - self.A.nnz / (m * n) if m * n else 1.0,
                "ti_le_tf_lon_hon_1": float((self.X.data > 1).mean()) if self.X.nnz else 0.0,
                "so_tu_df_0": int((self.df == 0).sum()), "so_cot_0": int((do_dai_cot(self.A) == 0).sum()),
                "frobenius_binh_phuong": float((self.A.data ** 2).sum()),
                "bo_nho_csr_mb": (self.A.data.nbytes + self.A.indices.nbytes + self.A.indptr.nbytes) / 2**20}


# ---------------------------------------------------------------------------
# BM25 (đề cương mục 2.3 và 4.2)
# ---------------------------------------------------------------------------

K1_MAC_DINH = 1.2
B_MAC_DINH = 0.75


def tinh_idf_bm25(df: np.ndarray, n: int) -> np.ndarray:
    """IDF của BM25, dạng không âm (đề cương mục 4.2), logarit tự nhiên:

    .. math::

        idf_i = \\log\\left(1 + \\frac{n - df_i + 0{,}5}{df_i + 0{,}5}\\right).

    Với :math:`0 < df_i \\le n` phân số luôn dương nên :math:`idf_i > 0` (dạng Robertson–Spärck Jones gốc
    :math:`\\log\\frac{n-df+0{,}5}{df+0{,}5}` thì âm khi :math:`df > n/2`; số hạng ``1 +`` loại bỏ điều đó).
    :math:`idf_i` giảm ngặt theo :math:`df_i`. Từ có :math:`df_i = 0` (có trong từ vựng bước 6 nhưng mọi
    tài liệu chứa nó bị bỏ ở bước 7) đặt :math:`idf_i = 0`, cùng quy ước với tf×idf; hàng của nó trong
    :math:`W` rỗng nên giá trị này không ảnh hưởng điểm.
    """
    df = np.asarray(df, dtype=KIEU)
    idf = np.zeros_like(df)
    co = df > 0
    idf[co] = np.log1p((n - df[co] + 0.5) / (df[co] + 0.5))
    return idf


def do_dai_tai_lieu(X: sp.csr_matrix) -> np.ndarray:
    """:math:`|d_j| = \\sum_i tf_{ij}`: tổng tần số của cột :math:`j`, chỉ tính các từ thuộc từ vựng.

    Tức độ dài đếm **sau bước 6–7** (từ đã lọc theo df), đếm cả từ lặp, giống ``dl = N.sum(1)`` của mã
    thăm dò (``7_do_bm25.py``, ``9_vi_du_minh_hoa.py``), đúng như đề cương mục 4.2 quy định.
    """
    X = X.tocsr()
    return np.bincount(X.indices, weights=X.data, minlength=X.shape[1]).astype(KIEU)


def nhi_phan(X: sp.csr_matrix) -> sp.csr_matrix:
    """Bản sao của :math:`X` với mọi phần tử khác 0 thay bằng 1 (vector 0/1 của truy vấn)."""
    Q = X.astype(KIEU, copy=True).tocsr()
    Q.data[:] = 1.0
    return Q


class BM25:
    """Ma trận BM25 :math:`W` (từ × tài liệu, CSR) của một kho (đề cương mục 4.2):

    .. math::

        w_{ij} = idf_i \\cdot \\frac{tf_{ij}(k_1+1)}{tf_{ij} + k_1\\left(1 - b + b\\,|d_j|/\\text{avgdl}\\right)},
        \\qquad s = W^T q,

    với :math:`q` là vector 0/1 của các từ trong truy vấn.

    **Dạng ma trận, tính lại nhanh.** ``hoc`` tính một lần những gì không phụ thuộc :math:`(k_1, b)`:
    :math:`X` (tf), :math:`idf_i`, :math:`|d_j|`, avgdl, và ba mảng song song với ``X.data``: tf, idf của
    hàng và :math:`|d_j|/\\text{avgdl}` của cột của từng phần tử. ``tinh_W(k1, b)`` chỉ tính lại mảng
    ``data`` bằng phép toán vector trên các mảng này (không vòng lặp Python) và dùng lại ``indices``,
    ``indptr`` của :math:`X`, nên :math:`W` có đúng cấu trúc thưa của :math:`X` (mọi :math:`w_{ij} > 0` khi
    :math:`k_1 \\ge 0`). Đổi :math:`(k_1, b)` trên lưới 20 cấu hình không phải dựng lại ma trận.

    **Ranh giới kho / truy vấn.** :math:`n`, :math:`df`, :math:`idf`, :math:`|d_j|`, avgdl chỉ tính trong
    ``hoc`` trên kho (sau bước 7). Truy vấn chỉ được chiếu lên từ vựng thành vector 0/1; không đổi gì
    của kho. Truy vấn rỗng (hoặc chỉ có từ ngoài từ vựng) cho điểm 0 ở mọi tài liệu.
    """

    def __init__(self, k1: float = K1_MAC_DINH, b: float = B_MAC_DINH):
        self.k1, self.b = float(k1), float(b)
        self.W: sp.csr_matrix | None = None

    def hoc(self, tai_lieu: Sequence[Sequence[str]], tu_vung: Sequence[str]) -> "BM25":
        """Tính :math:`X`, :math:`df`, :math:`idf`, :math:`|d_j|`, avgdl và :math:`W` trên **kho**."""
        self.tu_vung = list(tu_vung)
        self.chi_so = {w: i for i, w in enumerate(self.tu_vung)}
        if len(self.chi_so) != len(self.tu_vung):
            raise ValueError("từ vựng có từ trùng")
        return self._tu_tf(dem_tf(tai_lieu, self.chi_so, len(self.tu_vung)))

    def _tu_tf(self, X: sp.csr_matrix) -> "BM25":
        self.X = X
        self.n = X.shape[1]
        self.df = tinh_df(X)
        self.idf = tinh_idf_bm25(self.df, self.n)
        self.dl = do_dai_tai_lieu(X)
        self.avgdl = float(self.dl.mean()) if self.n else 0.0
        hang = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
        self._tf = X.data.astype(KIEU)
        self._idf_pt = self.idf[hang]
        self._dl_tl = self.dl[X.indices] / self.avgdl if self.avgdl > 0 else np.zeros_like(self._tf)
        self.W = self.tinh_W(self.k1, self.b)
        return self

    @classmethod
    def tu_tien_xu_ly(cls, m, k1: float = K1_MAC_DINH, b: float = B_MAC_DINH) -> "BM25":
        """Dựng từ một ``preprocess.TienXuLy`` đã ``hoc``: kho sau bước 7 (``m.tu_kho``), từ vựng ``m.tu_vung``."""
        if m.tu_vung is None:
            raise RuntimeError("TienXuLy chưa hoc()")
        return cls(k1, b).hoc(m.tu_kho, m.tu_vung)

    @classmethod
    def tu_tf_idf(cls, m: TfIdf, k1: float = K1_MAC_DINH, b: float = B_MAC_DINH) -> "BM25":
        """Dùng lại ma trận tf :math:`X` và từ vựng của một ``TfIdf`` đã ``hoc`` (cùng kho, không đếm lại)."""
        if m.A is None:
            raise RuntimeError("TfIdf chưa hoc()")
        o = cls(k1, b)
        o.tu_vung, o.chi_so = m.tu_vung, m.chi_so
        return o._tu_tf(m.X)

    def tinh_W(self, k1: float, b: float) -> sp.csr_matrix:
        """:math:`W` cho :math:`(k_1, b)` bất kỳ, dùng tf, idf, :math:`|d_j|/\\text{avgdl}` đã lưu. Không đổi ``self.W``."""
        if not (k1 >= 0 and 0 <= b <= 1):
            raise ValueError("cần k1 >= 0 và 0 <= b <= 1")
        tf = self._tf
        data = self._idf_pt * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * self._dl_tl))
        return sp.csr_matrix((data, self.X.indices.copy(), self.X.indptr.copy()), shape=self.X.shape)

    def dat_tham_so(self, k1: float, b: float) -> "BM25":
        """Đổi :math:`(k_1, b)` và tính lại ``self.W`` (nhanh, không đếm lại tf)."""
        self.W = self.tinh_W(k1, b)
        self.k1, self.b = float(k1), float(b)
        return self

    def bien_doi_truy_van(self, truy_van: Sequence[Sequence[str]]) -> sp.csr_matrix:
        """Ma trận 0/1 ``m × số truy vấn`` (CSR): :math:`q_{iq} = 1` nếu từ :math:`i` có trong truy vấn.

        Từ lặp trong truy vấn chỉ tính một lần; từ ngoài từ vựng bị bỏ qua. Không đổi gì của kho.
        """
        if self.W is None:
            raise RuntimeError("phải gọi hoc() trên kho trước")
        return nhi_phan(dem_tf(truy_van, self.chi_so, len(self.tu_vung)))

    def diem(self, Q: sp.csr_matrix, W: sp.csr_matrix | None = None) -> np.ndarray:
        """Điểm :math:`S = Q^T W` (số truy vấn × số tài liệu, mảng đặc); hàng :math:`q` là :math:`(W^Tq)^T`.

        ``Q`` là kết quả của ``bien_doi_truy_van``; ``W`` mặc định là ``self.W``.
        """
        W = self.W if W is None else W
        return np.asarray((Q.T.tocsr() @ W).toarray())

    def thong_ke(self) -> dict:
        """Vài số đo của :math:`W` để ghi log."""
        m, n = self.W.shape
        co = self.df > 0
        return {"so_tu": m, "so_tai_lieu": n, "phan_tu_khac_0": int(self.W.nnz), "k1": self.k1, "b": self.b,
                "ti_le_tf_lon_hon_1": float((self.X.data > 1).mean()) if self.X.nnz else 0.0,
                "tf_max": float(self.X.data.max()) if self.X.nnz else 0.0,
                "avgdl": self.avgdl, "dl_min": float(self.dl.min()), "dl_trung_vi": float(np.median(self.dl)),
                "dl_max": float(self.dl.max()),
                "idf_min": float(self.idf[co].min()), "idf_max": float(self.idf[co].max()),
                "w_min": float(self.W.data.min()), "w_max": float(self.W.data.max()),
                "phan_tu_0_tuong_minh": int((self.W.data == 0).sum()),
                "co_nan_inf": bool(~np.isfinite(self.W.data).all())}
