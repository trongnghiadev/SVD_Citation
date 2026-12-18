"""Ma trận tiêu đề của toàn bộ 103 GB và hai cách tính SVD của nó: gộp có trọng số và không gộp (đề cương
mục 3.7, thí nghiệm N9).

**Dữ liệu.** 55 file Parquet do ``src/extract.py`` tạo (``/data/day_du``). Mỗi hàng Parquet là một bộ
(``doi``, ``loai``, ``title``) kèm ``so_ban_sao`` = số dòng CSV có đúng bộ đó; tiêu đề đã được chuẩn hoá (chữ
thường, chỉ giữ các từ ``\\w+``). :func:`doc_parquet` gộp lại các hàng trùng giữa các file (một bài có thể
nằm ở nhiều file CSV), cộng ``so_ban_sao``, và sắp xếp hàng theo (doi, loại, tiêu đề) để thứ tự không phụ
thuộc thứ tự đọc.

**Ma trận** (:func:`dung_ma_tran`), tài liệu × từ, mỗi hàng là một bộ (doi, loại, tiêu đề) và
:math:`c_i` = số dòng CSV của bộ đó:

1. Tách từ, bỏ stop word tiếng Anh (danh sách scikit-learn, giữ 20 từ chuyên ngành ``GIU_LAI``), stemming
   Snowball: bước 2–5 của ``src/preprocess.py`` với ``tu_dung=TU_DUNG_ANH``. Như bản thăm dò
   ``19_ma_tran_103gb.py``, N9 không bỏ stop word tiếng Đức (xem nhật ký ngày 10).
2. **Từ hiếm đếm theo DOI** (đề cương 3.7, điều bắt buộc 3): :math:`\\mathrm{df}_{DOI}(t)` = số DOI khác nhau
   có từ :math:`t`. Giữ từ có :math:`2 \\le \\mathrm{df}_{DOI} \\le 0{,}1\\cdot` (số DOI). Đếm theo dòng thì một
   từ chỉ có trong một bài vẫn xuất hiện ở khoảng 1.500 dòng và không bao giờ bị bỏ.
3. Bỏ hàng không còn từ nào.
4. Trọng số của **D-đủ** (mỗi dòng CSV là một tài liệu): :math:`\\mathrm{tf}=1+\\ln n`,
   :math:`\\mathrm{idf}(t)=\\ln(N/\\mathrm{df}_{dong}(t))` với :math:`N=\\sum_i c_i` (số dòng) và
   :math:`\\mathrm{df}_{dong}(t)=\\sum_{i:\\,t\\in i} c_i` (số dòng có :math:`t`); rồi chuẩn hoá mỗi hàng về độ
   dài 1. Hàng của một dòng CSV chỉ phụ thuộc tiêu đề của nó, nên ma trận D-đủ :math:`A_{đủ}` đúng bằng
   :math:`A` với hàng :math:`i` lặp :math:`c_i` lần.

Cột sắp theo thứ tự chữ cái của từ gốc.

**Hai cách tính** (đề cương 3.7). Vì các dòng giống nhau cho các hàng giống nhau,
:math:`A_{đủ}^TA_{đủ}=A^TCA` với :math:`C=\\mathrm{diag}(c)`, tức :math:`A_{đủ}` và :math:`W=C^{1/2}A` có cùng
ma trận Gram nên cùng giá trị kỳ dị và cùng vector kỳ dị phải (không gian từ). Ở đây chỉ kiểm bằng số.

- **D-gộp**: :func:`gram_gop` nhân :math:`W^T(WQ)` với :math:`W=C^{1/2}A` nạp cả vào RAM (13,4 MB).
- **D-đủ** (không gộp): :func:`gram_khong_gop` đi qua các khối dòng (:func:`cac_khoi`), bung khối
  :math:`A_b` (mỗi hàng :math:`i` lặp :math:`c_i` lần, :func:`bung_khoi`) và cộng dồn
  :math:`\\sum_b A_b^T(A_bQ)`. Không bao giờ dựng :math:`A_{đủ}` (khoảng 20,5 GB ở dạng CSR).

Cả hai dùng **cùng một thuật toán** :func:`svd_ngau_nhien_gram` (lặp không gian con trên ma trận Gram
:math:`n\\times n` của phía từ, như ``19_ma_tran_103gb.py``) với **cùng ma trận khởi tạo** (cùng seed), nên mọi
khác biệt chỉ còn do thứ tự cộng dấu phẩy động. Phía tài liệu của D-đủ có 232 triệu hàng, nên không thể phác
thảo :math:`A_{đủ}\\Omega` (232 triệu × :math:`l` số) như S3 của ``src/svd.py``; vì vậy thuật toán chỉ làm việc
trên phía từ.

**So danh sách tìm kiếm** (:func:`top10_loc_trung_doi`): lấy vài hàng của ma trận làm truy vấn, chiếu mọi
hàng lên :math:`V_k`, xếp theo cosin, lọc trùng theo DOI (đề cương 3.7, điều bắt buộc 2). Chỉ so hai cách tính
SVD với nhau; không dùng nhãn, không dùng file truy vấn, không tính chỉ số truy hồi.
"""
from __future__ import annotations

import glob
import os
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp

from src import preprocess as pp

TI_LE_DF_TOI_DA = 0.1          # bỏ từ có ở hơn 10% số DOI
DF_TOI_THIEU = 2               # bỏ từ chỉ có ở 1 DOI
SO_DONG_MOI_KHOI = 1_000_000   # số dòng CSV (sau khi bung) mỗi khối của D-đủ
CAC_COT = ["doi", "loai", "title", "so_ban_sao"]


# --------------------------------------------------------------------------- đọc Parquet

@dataclass
class DuLieuGop:
    """Các bộ (doi, loại, tiêu đề) khác nhau, đã sắp, kèm số dòng ``c``; ``thong_ke`` gồm tổng số dòng CSV,
    số dòng có tiêu đề, số DOI có tiêu đề, số bộ, số file."""
    doi: np.ndarray
    loai: np.ndarray
    tieu_de: list[str]
    c: np.ndarray
    thong_ke: dict = field(default_factory=dict)


def liet_ke_parquet(thu_muc: str, so_file: int | None = None) -> list[str]:
    """Các file ``phan_*.parquet`` sắp theo tên; ``so_file`` lấy N file đầu (chạy thử)."""
    F = sorted(glob.glob(os.path.join(thu_muc, "phan_*.parquet")))
    if not F:
        raise FileNotFoundError(f"không có phan_*.parquet trong {thu_muc}")
    return F[:so_file] if so_file else F


def doc_parquet(thu_muc: str, so_file: int | None = None) -> DuLieuGop:
    """Đọc các file Parquet, gộp bộ trùng giữa các file (cộng ``so_ban_sao``), sắp hàng theo
    (doi, str(loại), tiêu đề) – cùng thứ tự với ma trận cố định của ngày 8."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    F = liet_ke_parquet(thu_muc, so_file)
    tong_dong = sum(int(pq.read_schema(f).metadata[b"so_dong"]) for f in F)
    T = pa.concat_tables([pq.read_table(f, columns=CAC_COT).replace_schema_metadata(None) for f in F])
    T = T.group_by(["doi", "loai", "title"]).aggregate([("so_ban_sao", "sum")])
    doi = T["doi"].to_pylist()
    loai = T["loai"].to_pylist()
    tieu_de = T["title"].to_pylist()
    c = T["so_ban_sao_sum"].to_numpy().astype(np.int64)
    thu_tu = sorted(range(len(doi)), key=lambda i: (doi[i], str(loai[i]), tieu_de[i]))
    doi = np.array([doi[i] for i in thu_tu], dtype=object)
    loai = np.array([loai[i] for i in thu_tu], dtype=np.int64)
    tieu_de = [tieu_de[i] for i in thu_tu]
    c = c[thu_tu]
    tk = {"so_file": len(F), "tong_dong_csv": tong_dong, "dong_co_tieu_de": int(c.sum()),
          "doi_co_tieu_de": int(len(set(doi.tolist()))), "so_bo_doi_loai_tieu_de": len(doi)}
    return DuLieuGop(doi, loai, tieu_de, c, tk)


# --------------------------------------------------------------------------- dựng ma trận

@dataclass
class MaTran103GB:
    """Ma trận D-gộp và thông tin để bung thành D-đủ.

    ``A``: tf×idf đã chuẩn hoá hàng (CSR, tài liệu × từ, **chưa** nhân :math:`C^{1/2}`); ``N``: ma trận đếm;
    ``c``: số dòng của mỗi hàng; ``doi``: DOI của mỗi hàng; ``tu``: từ gốc của mỗi cột; ``thong_ke``.
    """
    A: sp.csr_matrix
    N: sp.csr_matrix
    c: np.ndarray
    doi: np.ndarray
    tu: np.ndarray
    thong_ke: dict = field(default_factory=dict)

    @property
    def W(self) -> sp.csr_matrix:
        """:math:`W=C^{1/2}A` (D-gộp có trọng số)."""
        return nhan_can_c(self.A, self.c)


def ma_tran_dem(tieu_de: list[str], tu_dung=pp.TU_DUNG_ANH) -> tuple[sp.csr_matrix, list[str]]:
    """Ma trận đếm (hàng × từ gốc) của các tiêu đề, cột sắp theo chữ cái; trả kèm danh sách từ."""
    dem = [Counter(pp.tien_xu_ly(s, tu_dung=tu_dung, latex_email_url=False)) for s in tieu_de]
    tu = sorted(set().union(*dem)) if dem else []
    chi_so = {w: j for j, w in enumerate(tu)}
    I, J, X = [], [], []
    for i, d in enumerate(dem):
        for w, n in d.items():
            I.append(i)
            J.append(chi_so[w])
            X.append(n)
    N = sp.csr_matrix((np.array(X, dtype=np.float64), (np.array(I, dtype=np.int64), np.array(J, dtype=np.int64))),
                      shape=(len(tieu_de), len(tu)))
    N.sort_indices()
    return N, tu


def df_theo_doi(N: sp.csr_matrix, doi: np.ndarray) -> np.ndarray:
    """Số DOI khác nhau có mỗi từ (một DOI có nhiều hàng – nhiều loại hoặc nhiều cách viết tiêu đề – chỉ
    đếm một lần)."""
    _, ma = np.unique(doi.astype(str), return_inverse=True)
    M = sp.csr_matrix((np.ones(len(ma)), (ma, np.arange(len(ma)))), shape=(ma.max() + 1, len(ma)))
    return np.asarray((M @ (N > 0).astype(np.float64)).tocsc().getnnz(axis=0)).ravel()


def trong_so_dong(N: sp.csr_matrix, c: np.ndarray) -> sp.csr_matrix:
    """tf×idf của D-đủ rồi chuẩn hoá hàng: :math:`(1+\\ln n)\\ln(N/\\mathrm{df}_{dong})`, với
    :math:`N=\\sum c_i`, :math:`\\mathrm{df}_{dong}(t)=\\sum_{i:t\\in i}c_i`. Hàng toàn 0 phải được bỏ trước."""
    c = np.asarray(c, dtype=np.float64)
    df_dong = np.asarray((N > 0).astype(np.float64).T @ c).ravel()
    A = N.copy().astype(np.float64)
    A.data = (1.0 + np.log(A.data)) * np.log(c.sum() / df_dong)[A.indices]
    do_dai = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    A = (sp.diags(1.0 / do_dai) @ A).tocsr()
    A.sort_indices()
    return A


def dung_ma_tran(du_lieu: DuLieuGop, tu_dung=pp.TU_DUNG_ANH, df_toi_thieu: int = DF_TOI_THIEU,
                 ti_le_df_toi_da: float = TI_LE_DF_TOI_DA) -> MaTran103GB:
    """Dựng ma trận D-gộp theo 4 bước ở đầu mô-đun."""
    N, tu = ma_tran_dem(du_lieu.tieu_de, tu_dung)
    so_doi = len(set(du_lieu.doi.tolist()))
    df = df_theo_doi(N, du_lieu.doi)
    giu = (df >= df_toi_thieu) & (df <= ti_le_df_toi_da * so_doi)
    N = N[:, np.flatnonzero(giu)].tocsr()
    ok = N.getnnz(axis=1) >= 1
    N = N[np.flatnonzero(ok)].tocsr()
    N.sort_indices()
    c = du_lieu.c[ok]
    A = trong_so_dong(N, c)
    nz = np.diff(A.indptr).astype(np.int64)
    tk = dict(du_lieu.thong_ke)
    tk.update(so_doi_tinh_df=so_doi, so_tu_truoc_loc=len(tu), so_hang=int(A.shape[0]), so_tu=int(A.shape[1]),
              nnz=int(A.nnz), so_hang_bi_bo=int((~ok).sum()),
              dong_khong_gop=int(c.sum()), nnz_khong_gop=int((nz * c).sum()),
              csr_gop_mb=kich_thuoc_csr(A.shape[0], A.nnz) / 1e6,
              csr_khong_gop_gb=kich_thuoc_csr(int(c.sum()), int((nz * c).sum())) / 1e9)
    return MaTran103GB(A, N, c, du_lieu.doi[ok], np.array(tu, dtype=object)[giu], tk)


def kich_thuoc_csr(so_hang: int, nnz: int, byte_gia_tri: int = 8, byte_chi_so: int = 4) -> int:
    """Số byte của CSR: ``data`` (float64) + ``indices`` (int32) + ``indptr`` (int64, :math:`m+1` phần tử)."""
    return nnz * (byte_gia_tri + byte_chi_so) + (so_hang + 1) * 8


def nhan_can_c(A: sp.csr_matrix, c: np.ndarray) -> sp.csr_matrix:
    """:math:`C^{1/2}A`: nhân hàng :math:`i` với :math:`\\sqrt{c_i}`."""
    W = (sp.diags(np.sqrt(np.asarray(c, dtype=np.float64))) @ A).tocsr()
    W.sort_indices()
    return W


# --------------------------------------------------------------------------- hai cách nhân với ma trận Gram

def gram_gop(W: sp.csr_matrix) -> Callable[[np.ndarray], np.ndarray]:
    """Hàm :math:`Q\\mapsto W^T(WQ)` của D-gộp; :math:`W^T` CSR dựng một lần."""
    Wt = W.T.tocsr()
    return lambda Q: Wt @ (W @ Q)


def cac_khoi(c: np.ndarray, so_dong_moi_khoi: int = SO_DONG_MOI_KHOI) -> Iterator[tuple[int, int]]:
    """Chia các hàng gộp thành đoạn ``[i, j)`` sao cho tổng :math:`c` của đoạn không quá ``so_dong_moi_khoi``
    (mỗi đoạn ít nhất một hàng, nên một hàng có :math:`c_i` lớn hơn ngưỡng vẫn thành một khối riêng)."""
    if so_dong_moi_khoi < 1:
        raise ValueError("so_dong_moi_khoi phải >= 1")
    cd = np.concatenate([[0], np.cumsum(np.asarray(c, dtype=np.int64))])
    i, m = 0, len(c)
    while i < m:
        j = int(np.searchsorted(cd, cd[i] + so_dong_moi_khoi, side="right")) - 1
        j = min(max(j, i + 1), m)
        yield i, j
        i = j


def bung_khoi(A: sp.csr_matrix, c: np.ndarray, i: int, j: int) -> sp.csr_matrix:
    """Khối :math:`A_b` của D-đủ: hàng :math:`i..j-1` của :math:`A`, hàng :math:`r` lặp :math:`c_r` lần (đúng các
    dòng CSV tương ứng)."""
    return A[np.repeat(np.arange(i, j), np.asarray(c[i:j], dtype=np.int64))]


def gram_khong_gop(A: sp.csr_matrix, c: np.ndarray, Q: np.ndarray, so_dong_moi_khoi: int = SO_DONG_MOI_KHOI,
                   theo_doi: Callable[[int, int], None] | None = None) -> np.ndarray:
    """:math:`A_{đủ}^T(A_{đủ}Q)=\\sum_b A_b^T(A_bQ)`, bung từng khối rồi bỏ; chỉ một khối nằm trong bộ nhớ.

    ``theo_doi(so_khoi_da_xong, so_dong_da_xong)`` được gọi sau mỗi khối (ghi tiến độ)."""
    Q = np.asarray(Q, dtype=np.float64)
    R = np.zeros((A.shape[1],) + Q.shape[1:], dtype=np.float64)
    dong = 0
    for b, (i, j) in enumerate(cac_khoi(c, so_dong_moi_khoi), 1):
        B = bung_khoi(A, c, i, j)
        R += B.T @ (B @ Q)
        dong += B.shape[0]
        del B
        if theo_doi is not None:
            theo_doi(b, dong)
    return R


# --------------------------------------------------------------------------- thuật toán dùng chung

@dataclass
class KetQuaGram:
    """``s``: :math:`k` giá trị kỳ dị giảm dần; ``V``: vector kỳ dị phải (:math:`n\\times k`, phía từ);
    ``so_lan_gram``: số lần gọi hàm Gram (:math:`q+1`); ``l``: số cột của khối."""
    s: np.ndarray
    V: np.ndarray
    so_lan_gram: int
    l: int


def ma_tran_khoi_tao(n: int, l: int, seed: int) -> np.ndarray:
    """:math:`Q_0=\\mathrm{qr}(\\Omega)`, :math:`\\Omega` cỡ :math:`n\\times l` chuẩn tắc từ
    ``default_rng(seed)``. Hai cách tính gọi hàm này với cùng tham số nên có cùng :math:`Q_0`."""
    return np.linalg.qr(np.random.default_rng(seed).standard_normal((n, l)))[0]


def svd_ngau_nhien_gram(gram: Callable[[np.ndarray], np.ndarray], n: int, k: int, p: int = 10, q: int = 2,
                        seed: int = 1, Q0: np.ndarray | None = None) -> KetQuaGram:
    """SVD ngẫu nhiên trên phía từ, chỉ cần hàm :math:`G(Q)=A^TAQ` (như ``19_ma_tran_103gb.py``).

    :math:`Q\\leftarrow\\mathrm{qr}(G(Q))` lặp :math:`q` lần từ :math:`Q_0`, rồi Rayleigh–Ritz:
    :math:`H=Q^TG(Q)=(AQ)^T(AQ)`, :math:`H=Z\\Lambda Z^T`, :math:`\\sigma_i=\\sqrt{\\lambda_i}`,
    :math:`V=QZ`. Tổng cộng :math:`q+1` lần gọi :math:`G`. Làm việc với :math:`A^TA` bình phương số điều kiện,
    nhưng chỉ cần :math:`k` giá trị lớn nhất (với ma trận tiêu đề 103 GB, theo tham chiếu S2 của ngày 8,
    :math:`\\sigma_1/\\sigma_{100}\\approx2{,}56`), và hai cách tính dùng y hệt nhau nên phép so sánh không bị
    ảnh hưởng.
    """
    l = k + p
    if k < 1 or l > n:
        raise ValueError(f"cần 1 <= k và k + p <= n, nhận k = {k}, p = {p}, n = {n}")
    Q = ma_tran_khoi_tao(n, l, seed) if Q0 is None else np.array(Q0, dtype=np.float64)
    for _ in range(q):
        Q = sl.qr(gram(Q), mode="economic", check_finite=False)[0]
    H = Q.T @ gram(Q)
    H = (H + H.T) / 2
    w, Z = np.linalg.eigh(H)
    w, Z = w[::-1], Z[:, ::-1]
    return KetQuaGram(np.sqrt(np.maximum(w[:k], 0.0)), Q @ Z[:, :k], q + 1, l)


# --------------------------------------------------------------------------- so sánh hai kết quả

def lech_sigma(s1: np.ndarray, s2: np.ndarray) -> float:
    """Lệch tương đối lớn nhất :math:`\\max_i|\\sigma^{(1)}_i/\\sigma^{(2)}_i-1|`."""
    return float(np.max(np.abs(np.asarray(s1) / np.asarray(s2) - 1.0)))


def cos_goc_nho_nhat(V1: np.ndarray, V2: np.ndarray) -> float:
    """Cosin của góc chính lớn nhất giữa hai không gian cột (giá trị kỳ dị nhỏ nhất của :math:`V_1^TV_2`, cột
    trực chuẩn). 1 là trùng nhau. Gần 1 thì cosin mất phân giải (:math:`\\cos\\theta\\approx1-\\theta^2/2`,
    góc dưới :math:`10^{-8}` cho cosin bằng 1 trong float64): dùng :func:`sin_goc_lon_nhat`."""
    return float(np.linalg.svd(V1.T @ V2, compute_uv=False).min())


def sin_goc_lon_nhat(V1: np.ndarray, V2: np.ndarray) -> float:
    """Sin của góc chính lớn nhất giữa hai không gian cột (cột trực chuẩn, cùng số cột):
    :math:`\\|V_2-V_1(V_1^TV_2)\\|_2`, chuẩn phổ của phần :math:`V_2` nằm ngoài không gian của :math:`V_1`. Không
    mất phân giải khi góc nhỏ như cosin."""
    return float(np.linalg.norm(V2 - V1 @ (V1.T @ V2), 2))


def chon_truy_van(so_hang: int, so_truy_van: int = 1000, seed: int = 6) -> np.ndarray:
    """Chỉ số hàng dùng làm truy vấn (lấy mẫu không lặp, ``default_rng(seed)``)."""
    return np.random.default_rng(seed).choice(so_hang, size=so_truy_van, replace=False)


def xep_hang_loc_trung_doi(r: np.ndarray, doi: np.ndarray, qi: int, top: int = 10,
                            ung_vien: int = 300) -> list[tuple[str, float, int]]:
    """``top`` bài đầu của một truy vấn: điểm ``r`` (mỗi hàng một điểm), xếp theo (điểm giảm, chỉ số hàng tăng),
    lọc trùng DOI (giữ hàng đầu tiên của mỗi DOI) và bỏ DOI của hàng truy vấn ``qi``. Trả (DOI, điểm, hàng).

    Chỉ sắp các hàng có điểm :math:`\\ge` ngưỡng = điểm lớn thứ ``ung_vien``: **mọi** hàng hoà với ngưỡng đều được
    giữ, nên thứ tự trùng với sắp toàn bộ dù nhóm hoà lớn hơn ``ung_vien``. Thiếu bài sau khi lọc trùng thì nhân
    ``ung_vien`` lên 4 và làm lại, tới khi sắp toàn bộ.
    """
    n = len(r)
    so = min(max(ung_vien, top + 1), n)
    while True:
        if so < n:
            nguong = np.partition(r, n - so)[n - so]
            ung = np.flatnonzero(r >= nguong)
        else:
            ung = np.arange(n)
        ung = ung[np.lexsort((ung, -r[ung]))]
        L, da = [], {doi[qi]}
        for j in ung:
            d = doi[j]
            if d not in da:
                da.add(d)
                L.append((d, float(r[j]), int(j)))
                if len(L) == top:
                    return L
        if so >= n:
            return L
        so = min(4 * so, n)


def diem_theo_lo(A: sp.csr_matrix, V: np.ndarray, truy_van: np.ndarray, lo: int = 100):
    """Sinh (hàng truy vấn, vector điểm cosin với mọi hàng), tính theo lô ``lo`` truy vấn: :math:`y_i=a_iV`
    chuẩn hoá, điểm :math:`=Y_qY^T`. Dùng chung cho xếp hạng và chẩn đoán để điểm giống nhau từng bit."""
    Y = np.asarray(A @ V)
    Y /= np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
    for a in range(0, len(truy_van), lo):
        S = Y[truy_van[a:a + lo]] @ Y.T
        for r, qi in zip(S, truy_van[a:a + lo]):
            yield int(qi), r


def top10_loc_trung_doi(A: sp.csr_matrix, V: np.ndarray, doi: np.ndarray, truy_van: np.ndarray, top: int = 10,
                        ung_vien: int = 300, lo: int = 100) -> list[list[str]]:
    """Top ``top`` DOI cho mỗi hàng truy vấn, sau khi lọc trùng theo DOI và bỏ chính DOI của truy vấn
    (:func:`xep_hang_loc_trung_doi` trên điểm của :func:`diem_theo_lo`).

    Trên D-đủ mỗi hàng có :math:`c_i` bản sao cùng điểm; sau khi lọc trùng DOI, danh sách giống hệt danh sách tính
    trên các hàng khác nhau, nên chỉ cần tính trên :math:`A`.
    """
    doi = np.asarray(doi, dtype=object)
    return [[x[0] for x in xep_hang_loc_trung_doi(r, doi, qi, top, ung_vien)]
            for qi, r in diem_theo_lo(A, V, truy_van, lo)]


def so_top10(a: list[list[str]], b: list[list[str]]) -> dict:
    """Số truy vấn có cùng **tập** top 10 và số bài chung trung bình."""
    chung = [len(set(x) & set(y)) for x, y in zip(a, b)]
    return {"so_truy_van": len(a), "cung_tap": int(sum(set(x) == set(y) for x, y in zip(a, b))),
            "cung_thu_tu": int(sum(x == y for x, y in zip(a, b))),
            "so_bai_chung_trung_binh": float(np.mean(chung)) if chung else float("nan")}
