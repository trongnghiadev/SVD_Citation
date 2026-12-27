"""Hướng 5 của N4 (đề cương 4.7): nhớ đệm stemming và feature hashing [18].

Mô-đun này **không** thay hàm nào đã khoá (``src/preprocess.py``, ``src/weighting.py``, ``src/retrieval.py``); nó
chỉ thêm biến thể để đo.

**Stemming.** ``preprocess.goc_tu`` nhớ kết quả của từng từ trong một bảng (``lru_cache`` không giới hạn): lần
đầu gọi Snowball, các lần sau tra bảng. :func:`goc_tung_token` gọi Snowball cho mọi token (đối chứng);
:func:`goc_co_dem` là đúng cách của mã khoá. :func:`khong_dem` tạm thay ``preprocess.goc_tu`` bằng bản không đệm
để đo cả bảy bước tiền xử lý mà không sửa ``preprocess.py``.

**Feature hashing** (Weinberger và cộng sự [18]). Từ điển đầy đủ gán cho mỗi từ một hàng riêng, nên phải giữ bảng
``{từ: hàng}``. Feature hashing thay bảng đó bằng một hàm: từ :math:`w` vào **ô** :math:`h(w)\\in\\{0,\\dots,D-1\\}`,
:math:`D=2^b`. Hai từ khác nhau có thể vào cùng ô (va chạm).

- *Hàm băm* (:func:`o_bam`): MurmurHash3 32 bit của chuỗi UTF-8 (``sklearn.utils.murmurhash3_32``) với ``seed``;
  coi là số nguyên có dấu :math:`g`, lấy :math:`h(w)=|g|\\bmod D`. Đúng quy tắc của ``FeatureHasher`` trong
  scikit-learn, nên ở ``seed = 0`` hai bên cho cùng ma trận (có test); scikit-learn không cho đổi seed.
- *Không dấu.* Bài [18] nhân thêm dấu ngẫu nhiên :math:`\\xi(w)=\\pm1` để tích vô hướng sau khi băm không chệch.
  Ở đây băm **số đếm** rồi mới tính trọng số, nên phải bỏ dấu: có dấu thì tf của ô bằng
  :math:`\\sum\\xi(w)tf_w`, có thể âm hoặc triệt tiêu về 0 dù từ có mặt. Khi đó :math:`1+\\log tf` không xác
  định, df (số tài liệu có ô khác 0) đếm thiếu, và phân số BM25 :math:`tf(k_1+1)/(tf+K)` âm hoặc có mẫu bằng 0;
  BM25 cần :math:`tf\\ge0` để trọng số không âm. Giá phải trả: va chạm luôn **cộng thêm** điểm, tức tích vô hướng
  bị chệch lên, không triệt tiêu nhau về trung bình.
- *Thứ tự tính.* Cộng tf vào ô **trước**: :math:`tf_{oj}=\\sum_{w:h(w)=o}tf_{wj}`; rồi df, idf, tf×idf, BM25 tính
  trên các ô bằng đúng công thức của ``src/weighting.py``. df của ô là số tài liệu có **ít nhất một** từ của ô.
  :math:`|d_j|=\\sum_otf_{oj}` không đổi so với trước khi băm.
- *Truy vấn* đi qua cùng hàm băm. Hàm băm không biết từ nào có trong kho, nên từ của truy vấn **không có** trong kho
  vẫn rơi vào một ô, và có thể khớp nhầm với từ khác; từ điển thì bỏ các từ này.

**Lọc df.** Bước 6 của tiền xử lý bỏ từ có df < 2 hoặc df quá lớn. Hàm băm không giữ df của từng từ, nên không làm
được bước này đúng nghĩa. Ba biến thể (tham số của :meth:`TfIdfBam.tu_tf`) tách hai nguyên nhân:

=============  ===========================================================================================
``loc_tu``     băm các từ **đã lọc** bằng từ điển: chỉ có ảnh hưởng của va chạm (vẫn cần từ điển, để chẩn đoán)
``khong_loc``  băm mọi từ, không lọc: bản không cần từ điển; so với *từ điển không lọc* để biết riêng va chạm
``loc_o``      băm mọi từ rồi bỏ **ô** có df < 2 hoặc quá lớn: lọc được mà không cần từ điển
=============  ===========================================================================================
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import contextmanager

import numpy as np
import scipy.sparse as sp
from sklearn.utils import murmurhash3_32

from src import preprocess as pp
from src.weighting import KIEU, TfIdf, tinh_df, tinh_idf, trong_so_tf_idf

# ============================================================================================ stemming


def goc_tung_token(token: Iterable[str]) -> list[str]:
    """Gốc từ của từng token, gọi Snowball cho **mọi** token (không nhớ đệm)."""
    f = pp._STEMMER.stem
    return [f(w) for w in token]


def goc_co_dem(token: Iterable[str], xoa_dem: bool = True) -> list[str]:
    """Gốc từ của từng token bằng ``preprocess.goc_tu``; ``xoa_dem`` xoá bảng nhớ trước (đệm lạnh)."""
    if xoa_dem:
        pp.goc_tu.cache_clear()
    f = pp.goc_tu
    return [f(w) for w in token]


@contextmanager
def khong_dem():
    """Trong khối ``with``, ``preprocess.tien_xu_ly`` và ``TienXuLy`` gọi thẳng Snowball, không nhớ đệm.

    Thay tên ``goc_tu`` ở cấp mô-đun rồi trả lại (kể cả khi có lỗi); chỉ dùng trong script đo, một luồng.
    """
    cu = pp.goc_tu
    pp.goc_tu = pp._STEMMER.stem
    try:
        yield
    finally:
        pp.goc_tu = cu


# ============================================================================================ hàm băm


def bam(tu: str, seed: int = 0) -> int:
    """MurmurHash3 32 bit có dấu của ``tu`` (UTF-8)."""
    return int(murmurhash3_32(tu, seed=seed))


def o_bam(tu: str, so_o: int, seed: int = 0) -> int:
    """Ô của từ: :math:`|g(w)|\\bmod D` (quy tắc của ``FeatureHasher``)."""
    return abs(bam(tu, seed)) % so_o


class BangBam:
    """Thay cho ``chi_so = {từ: hàng}``: ``get(w)`` tính ô bằng hàm băm, không lưu từ nào.

    Có cùng ``get`` như ``dict`` nên dùng được với ``weighting.dem_tf``. Không bao giờ trả ``None``: mọi từ đều có
    ô, kể cả từ không có trong kho.
    """

    def __init__(self, so_o: int, seed: int = 0):
        if so_o < 1:
            raise ValueError("so_o phải >= 1")
        self.so_o, self.seed = int(so_o), int(seed)

    def get(self, tu: str, mac_dinh=None) -> int:
        return o_bam(tu, self.so_o, self.seed)

    def __len__(self) -> int:
        return self.so_o


def dem_tf_bam(tai_lieu: Sequence[Sequence[str]], so_o: int, seed: int = 0) -> sp.csr_matrix:
    """Ma trận tf theo ô (:math:`D\\times n`), băm từng **token** khi đọc, không lưu từ nào. Cùng kết quả với
    ``dem_tf(tai_lieu, BangBam(so_o, seed), so_o)`` nhưng gọi thẳng hàm băm, để thời gian đo không gồm hai lớp gọi
    hàm Python."""
    h = murmurhash3_32
    hang = [abs(h(w, seed)) % so_o for tu in tai_lieu for w in tu]
    cot = np.repeat(np.arange(len(tai_lieu)), [len(tu) for tu in tai_lieu])
    X = sp.coo_matrix((np.ones(len(hang), dtype=KIEU), (np.asarray(hang, dtype=np.int64), cot)),
                      shape=(so_o, len(tai_lieu))).tocsr()
    X.sum_duplicates()
    X.sort_indices()
    return X


def ma_tran_bam(tu_vung: Sequence[str], so_o: int, seed: int = 0) -> sp.csr_matrix:
    """:math:`P\\in\\{0,1\\}^{D\\times m}`, :math:`P_{o,i}=1` khi :math:`h(w_i)=o`. Băm số đếm là :math:`X_h=PX`:
    cộng các hàng của những từ cùng ô. Dùng để đổi seed mà không đọc lại văn bản."""
    o = np.fromiter((o_bam(w, so_o, seed) for w in tu_vung), dtype=np.int64, count=len(tu_vung))
    m = len(tu_vung)
    return sp.csr_matrix((np.ones(m, dtype=KIEU), (o, np.arange(m))), shape=(so_o, m))


def thong_ke_va_cham(tu_vung: Sequence[str], so_o: int, seed: int = 0, dem: np.ndarray | None = None) -> dict:
    """Va chạm của ``tu_vung`` khi băm vào ``so_o`` ô.

    - ``ti_le_tu_va_cham``: phần **từ** có ít nhất một từ khác cùng ô; ``ky_vong``:
      :math:`1-(1-1/D)^{m-1}` nếu hàm băm phân bố đều.
    - ``ti_le_token_va_cham``: phần **lượt xuất hiện** thuộc các từ đó (``dem``: số lượt của từng từ).
    - ``so_o_dung``, ``so_tu_nhieu_nhat_mot_o``.
    """
    o = np.fromiter((o_bam(w, so_o, seed) for w in tu_vung), dtype=np.int64, count=len(tu_vung))
    c = np.bincount(o, minlength=so_o)
    va = c[o] > 1
    m = len(tu_vung)
    ra = {"so_tu": m, "so_o": int(so_o), "so_o_dung": int((c > 0).sum()), "so_tu_nhieu_nhat_mot_o": int(c.max()),
          "ti_le_tu_va_cham": float(va.mean()), "ky_vong": float(1 - (1 - 1 / so_o) ** (m - 1))}
    if dem is not None:
        dem = np.asarray(dem, dtype=np.float64)
        ra["ti_le_token_va_cham"] = float(dem[va].sum() / dem.sum())
    return ra


# ============================================================================================ ma trận trên các ô


class TfIdfBam(TfIdf):
    """tf×idf trên các ô băm: cùng công thức, cùng giao diện với ``weighting.TfIdf``, không giữ từ điển.

    ``chi_so`` là :class:`BangBam`; ``tu_vung`` chỉ là ``range(D)`` (số hiệu ô). Nhờ vậy ``bien_doi_truy_van``,
    ``retrieval.diem_tf_idf``, ``retrieval.truy_van_rong`` và ``BM25.tu_tf_idf`` dùng lại được nguyên vẹn.
    """

    def hoc(self, tai_lieu: Sequence[Sequence[str]], so_o: int, seed: int = 0,
            loc_df: tuple[int, float] | None = None) -> "TfIdfBam":
        """Đếm tf theo ô trực tiếp từ danh sách từ (một lượt đọc, không có bước lập từ điển)."""
        return self.tu_tf(dem_tf_bam(tai_lieu, so_o, seed), seed, loc_df)

    def tu_tf(self, X: sp.csr_matrix, seed: int = 0, loc_df: tuple[int, float] | None = None) -> "TfIdfBam":
        """Từ ma trận tf theo ô :math:`X` (:math:`D\\times n`, chỉ kho). ``loc_df = (df tối thiểu, tỉ lệ df tối đa)``:
        bỏ mọi phần tử của **ô** nằm ngoài khoảng (biến thể ``loc_o``); ``None``: giữ mọi ô."""
        X = X.tocsr()
        so_o, self.n = X.shape
        self.tu_vung, self.chi_so = range(so_o), BangBam(so_o, seed)
        if loc_df is not None:
            df = tinh_df(X)
            giu = (df >= loc_df[0]) & (df <= loc_df[1] * self.n)
            X = (sp.diags(giu.astype(KIEU), format="csr") @ X).tocsr()
            X.eliminate_zeros()
        X.sort_indices()
        self.X = X
        self.df = tinh_df(X)
        self.idf = tinh_idf(self.df, self.n)
        self.A = trong_so_tf_idf(X, self.idf)
        return self


def dat_nguong(chenh: Iterable[float], nguong: float) -> bool:
    """Mọi chênh lệch đều không thấp hơn ``-nguong``. Phải đưa vào số **chưa làm tròn**: −0,002004 làm tròn thành
    −0,002 thì qua nhầm ngưỡng 0,002. Dung sai 1e-12 chỉ để bù sai số dấu phẩy động của phép trừ, nên chênh đúng
    bằng ngưỡng vẫn đạt."""
    return bool(min(chenh) >= -nguong - 1e-12)


def hang_khac_0(A: sp.csr_matrix) -> np.ndarray:
    """Chỉ số các hàng có phần tử khác 0. Hàng 0 của :math:`A` cho hàng 0 của :math:`U_k`, nên SVD của
    :math:`A[\\text{hàng khác 0}]` là SVD của :math:`A` sau khi bỏ các hàng 0 của :math:`U_k`. Cần khi
    :math:`D` lớn hơn nhiều số từ: bộ nhớ của S2 tỉ lệ với số hàng."""
    return np.flatnonzero(np.diff(A.tocsr().indptr))
