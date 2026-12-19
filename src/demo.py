"""Dữ liệu tính sẵn và truy hồi cho demo tìm kiếm (checklist ngày 18; đề cương 4.1–4.6, 4.11).

Demo so sánh bốn phương pháp cạnh nhau, đúng cấu hình đã khoá trong ``configs/khoa.json`` của một tập:

- **T2** (BM25, :math:`k_1, b` của tập), **L1** (LSA trên tf×idf, *k* của L1),
- **H2** (BM25 + LSA: :math:`\\alpha\\tilde s_{LSA}+(1-\\alpha)\\tilde s_{BM25}`, *k* và α của H2),
- **CA2** (BM25 + CA, cùng công thức với điểm CA thay cho LSA, *k* và α của CA2).

**Hai pha.** ``tinh_san`` (chạy một lần, vài phút: tiền xử lý kho, hai SVD S2 ở :math:`k_{\\max}=800`) ghi ra
thư mục ngoài repo (mặc định ``/data/tom_tat/demo/<tập>``):

- ``ma_tran.npz``: ma trận tần số :math:`X` (từ × tài liệu, CSR), từ vựng, :math:`U,\\sigma,V` của LSA cắt ở
  :math:`\\max(k_{L1}, k_{H2})`, :math:`U,\\sigma,V,r^{-1/2},c^{-1/2}` của CA cắt ở :math:`k_{CA2}`, hoán vị
  phá hoà;
- ``tai_lieu.json``: DOI, tiêu đề, tạp chí, năm và **trích đoạn** tóm tắt (tối đa ``SO_TU_TRICH`` từ) của từng
  tài liệu theo thứ tự cột của :math:`X`; tóm tắt có thể còn bản quyền nên chỉ nằm dưới ``/data/tom_tat``;
- ``meta.json``: cấu hình, thông tin SVD, cỡ kho, SHA-256 của hai file trên.

``nap_du_lieu`` (lúc mở demo) chỉ đọc các file này rồi dựng lại tf×idf, BM25 từ :math:`X` (phép toán thưa,
dưới một giây) và hai không gian LSA, CA từ các mảng đã lưu: không tính lại SVD. Vì dùng đúng các lớp
``TfIdf``, ``BM25``, ``LSA``, ``CA`` và cùng số liệu float64, điểm và thứ hạng trùng cấu hình khoá
(``kiem_tra`` đối chiếu trên truy vấn phát triển).

**Truy vấn** đi qua bước 1–5 của tiền xử lý (như tiêu đề của truy vấn tự động) rồi giữ từ thuộc từ vựng của kho.
Không còn từ nào thì ``tim`` trả kết quả rỗng có lời giải thích, không ném lỗi. Một phương pháp cũng có thể
"rỗng" riêng (ví dụ phép chiếu LSA của truy vấn gần 0); khi đó cột của nó báo không tìm được.

**Lọc trùng theo DOI** (``loc_trung_doi``): mỗi cột lấy ``SO_UNG_VIEN`` ứng viên đầu, bỏ bài có DOI (đã chuẩn hoá)
đã gặp, giữ ``SO_HIEN`` bài đầu. Kho đã khử trùng DOI và tiêu đề ở phễu lọc (mục 3.2), nên với dữ liệu hiện tại
bước này không đổi thứ hạng; nó là chốt chặn khi dữ liệu thay đổi.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

if __name__ == "__main__" and __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import evaluation as ev  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.ca import CA  # noqa: E402
from src.retrieval import LSA, chuan_hoa_min_max, ket_hop_tuyen_tinh, top_k, truy_van_rong  # noqa: E402
from src.weighting import BM25, TfIdf, dem_tf, tinh_df, tinh_idf, trong_so_tf_idf  # noqa: E402

KHOA = "configs/khoa.json"                         # tương đối với gốc repo (ghi vào meta, dùng ở main)
GOC_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KHOA_TUYET_DOI = os.path.join(GOC_REPO, KHOA)      # mặc định của nap_du_lieu: không phụ thuộc thư mục hiện tại
THU_MUC_DEMO = "/data/tom_tat/demo"
TAP_MAC_DINH = "mo_rong"
PHUONG_PHAP = ("T2", "L1", "H2", "CA2")
TEN_PHUONG_PHAP = {"T2": "BM25", "L1": "LSA", "H2": "BM25 + LSA", "CA2": "BM25 + CA"}
SO_HIEN = 10          # số bài hiện ở mỗi cột
SO_UNG_VIEN = 50      # số ứng viên lấy trước khi lọc trùng DOI
SO_TU_TRICH = 40      # độ dài tối đa (số từ) của trích đoạn tóm tắt hiện trong demo
FILE_MA_TRAN = "ma_tran.npz"
FILE_TAI_LIEU = "tai_lieu.json"
FILE_META = "meta.json"
PHIEN_BAN_DU_LIEU = 1

_RE_TIEN_TO_DOI = re.compile(r"^\s*(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Phần thuần (không đọc dữ liệu): cấu hình, lọc trùng, trích đoạn
# ---------------------------------------------------------------------------


def cau_hinh_demo(khoa: dict, tap: str) -> dict:
    """Lấy tham số của T2, L1, H2, CA2 cho ``tap`` từ ``khoa.json`` (không có giá trị mặc định nào khác).

    Kiểm tra H2 và CA2 dùng đúng :math:`(k_1, b)` của T2 (như khi chấm) và *k* của CA2 không vượt
    :math:`k_{\\max}` của SVD.
    """
    if tap not in khoa["cau_hinh"]:
        raise ValueError(f"tập không có trong khoa.json: {tap!r}")
    c = khoa["cau_hinh"][tap]
    ch = {"tap": tap,
          "T2": {"k1": float(c["T2"]["k1"]), "b": float(c["T2"]["b"])},
          "L1": {"k": int(c["L1"]["k"])},
          "H2": {"k": int(c["H2"]["k"]), "alpha": float(c["H2"]["alpha"])},
          "CA2": {"k": int(c["CA2"]["k"]), "alpha": float(c["CA2"]["alpha"])},
          "kho": dict(c["kho"]),
          "svd": {x: khoa["svd"][x] for x in ("thuat_toan", "seed", "tol", "k_max", "kiem_tra_moi")}}
    for ma in ("H2", "CA2"):
        if (float(c[ma]["k1"]), float(c[ma]["b"])) != (ch["T2"]["k1"], ch["T2"]["b"]):
            raise ValueError(f"{ma}: (k1, b) khác T2 trong khoa.json")
    if max(ch["L1"]["k"], ch["H2"]["k"], ch["CA2"]["k"]) > ch["svd"]["k_max"]:
        raise ValueError("k vượt k_max của SVD")
    return ch


def chuan_hoa_doi(doi: str) -> str:
    """DOI để so trùng: bỏ tiền tố ``https://doi.org/``, ``doi:``; bỏ khoảng trắng; chữ thường (DOI không phân
    biệt hoa thường)."""
    return _RE_TIEN_TO_DOI.sub("", str(doi)).strip().lower()


def loc_trung_doi(chi_so: np.ndarray | list[int], doi: list[str], so_hien: int = SO_HIEN) -> list[int]:
    """Giữ ``so_hien`` chỉ số tài liệu đầu của danh sách xếp hạng ``chi_so``, mỗi DOI (chuẩn hoá) một lần.

    Bỏ chỉ số âm (``top_k`` trả ``-1`` khi kho ít tài liệu). Thứ tự giữ nguyên, bài gặp trước được giữ.
    """
    da_gap, ra = set(), []
    for j in chi_so:
        j = int(j)
        if j < 0:
            continue
        d = chuan_hoa_doi(doi[j])
        if d in da_gap:
            continue
        da_gap.add(d)
        ra.append(j)
        if len(ra) >= so_hien:
            break
    return ra


def trich_doan(tom_tat: str | None, so_tu: int = SO_TU_TRICH) -> str:
    """Tối đa ``so_tu`` từ đầu của tóm tắt (tách theo khoảng trắng), thêm "…" nếu bị cắt; rỗng nếu không có."""
    if not tom_tat:
        return ""
    tu = tom_tat.split()
    return " ".join(tu[:so_tu]) + (" …" if len(tu) > so_tu else "")


_KY_TU_MARKDOWN = set("\\`*_{}[]()#+!|$<>~")


def thoat_markdown(s: str) -> str:
    """Thêm ``\\`` trước ký tự đặc biệt của Markdown (và ``$`` công thức của Streamlit) để tiêu đề, tóm tắt hiện
    đúng nguyên văn."""
    return "".join("\\" + ch if ch in _KY_TU_MARKDOWN else ch for ch in str(s))


def tach_tu_truy_van(cau: str, chi_so_tu: dict[str, int]) -> tuple[list[str], list[str]]:
    """Bước 1–5 của tiền xử lý cho một câu truy vấn (như ``TienXuLy.bien_doi_truy_van``, chế độ tiêu đề kèm tóm
    tắt có stemming). Trả ``(từ sau bước 5, từ còn lại sau khi giữ từ thuộc từ vựng)``."""
    tu = pp.tien_xu_ly(cau or "", tu_dung=pp.TU_DUNG, stem=True, latex_email_url=True)
    return tu, [w for w in tu if w in chi_so_tu]


# ---------------------------------------------------------------------------
# Mô hình đã nạp và truy hồi
# ---------------------------------------------------------------------------


def tf_idf_tu_X(X: sp.csr_matrix, tu_vung: list[str]) -> TfIdf:
    """Dựng ``TfIdf`` từ ma trận tần số :math:`X` đã lưu (cùng các bước như ``TfIdf.hoc``, không đếm lại)."""
    m = TfIdf()
    m.tu_vung = list(tu_vung)
    m.chi_so = {w: i for i, w in enumerate(m.tu_vung)}
    if len(m.chi_so) != len(m.tu_vung) or X.shape[0] != len(m.tu_vung):
        raise ValueError("từ vựng trùng hoặc không khớp số hàng của X")
    m.n = X.shape[1]
    m.X = sp.csr_matrix(X, dtype=np.float64)
    m.df = tinh_df(m.X)
    m.idf = tinh_idf(m.df, m.n)
    m.A = trong_so_tf_idf(m.X, m.idf)
    return m


@dataclass
class MoHinhDemo:
    """Mọi thứ cần để trả lời truy vấn: ``m1`` (tf×idf), ``m2`` (BM25 đặt :math:`k_1,b` của T2), ``lsa_l1``,
    ``lsa_h2`` (LSA cắt ở *k* của L1 và H2), ``ca`` (CA ở *k* của CA2), ``khoa_hoa`` (phá hoà), ``tai_lieu``
    (thông tin hiện của từng cột) và ``cau_hinh``."""
    m1: TfIdf
    m2: BM25
    lsa_l1: LSA
    lsa_h2: LSA
    ca: CA
    khoa_hoa: np.ndarray
    tai_lieu: list[dict]
    cau_hinh: dict
    thong_tin: dict = field(default_factory=dict)

    @property
    def doi(self) -> list[str]:
        return [t["doi"] for t in self.tai_lieu]


def dung_mo_hinh(X: sp.csr_matrix, tu_vung: list[str], lsa: LSA, ca: CA, tai_lieu: list[dict],
                 cau_hinh: dict, khoa_hoa: np.ndarray | None = None, m1: TfIdf | None = None) -> MoHinhDemo:
    """Ghép các phần đã có thành ``MoHinhDemo`` (dùng chung cho lúc tính sẵn và lúc nạp). ``m1``: ``TfIdf`` đã
    ``hoc`` trên kho (lúc tính sẵn); thiếu thì dựng lại từ ``X`` bằng ``tf_idf_tu_X`` (lúc nạp)."""
    m1 = tf_idf_tu_X(X, tu_vung) if m1 is None else m1
    m2 = BM25.tu_tf_idf(m1)
    m2.dat_tham_so(cau_hinh["T2"]["k1"], cau_hinh["T2"]["b"])
    if len(tai_lieu) != m1.n:
        raise ValueError("số tài liệu khác số cột của X")
    kh = ev.khoa_hoa_ngau_nhien(m1.n) if khoa_hoa is None else np.asarray(khoa_hoa)
    lsa_l1 = lsa if lsa.k == cau_hinh["L1"]["k"] else lsa.cat(cau_hinh["L1"]["k"])
    lsa_h2 = lsa if lsa.k == cau_hinh["H2"]["k"] else lsa.cat(cau_hinh["H2"]["k"])
    ca_k = ca if ca.k == cau_hinh["CA2"]["k"] else ca.cat(cau_hinh["CA2"]["k"])
    return MoHinhDemo(m1, m2, lsa_l1, lsa_h2, ca_k, kh, tai_lieu, cau_hinh)


def diem_bon_phuong_phap(mh: MoHinhDemo, tu_q: list[list[str]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Điểm (``số truy vấn × số tài liệu``) và cờ rỗng của T2, L1, H2, CA2 cho các truy vấn đã tách từ.

    Cùng công thức với lúc chấm (``results/kiem_thu/_cham_khoa.py::cham_chinh``): H2, CA2 kết hợp min-max
    theo hàng; truy vấn kết hợp chỉ rỗng khi rỗng với cả hai nguồn.
    """
    c = mh.cau_hinh
    Aq, Q2 = mh.m1.bien_doi_truy_van(tu_q), mh.m2.bien_doi_truy_van(tu_q)
    Fq = dem_tf(tu_q, mh.m1.chi_so, len(mh.m1.tu_vung)).T.tocsr()
    S_bm, rong_bm = mh.m2.diem(Q2), truy_van_rong(mh.m2, tu_q)
    Bn = chuan_hoa_min_max(S_bm)
    S_l1, rong_l1 = mh.lsa_l1.diem(Aq), mh.lsa_l1.truy_van_rong(Aq)
    S_lh, rong_lh = mh.lsa_h2.diem(Aq), mh.lsa_h2.truy_van_rong(Aq)
    S_c, rong_c = mh.ca.diem(Fq), mh.ca.truy_van_rong(Fq)
    S_h2 = ket_hop_tuyen_tinh(chuan_hoa_min_max(S_lh), Bn, c["H2"]["alpha"], da_chuan_hoa=True)
    S_ca2 = ket_hop_tuyen_tinh(chuan_hoa_min_max(S_c), Bn, c["CA2"]["alpha"], da_chuan_hoa=True)
    return {"T2": (S_bm, rong_bm), "L1": (S_l1, rong_l1), "H2": (S_h2, rong_lh & rong_bm),
            "CA2": (S_ca2, rong_c & rong_bm)}


@dataclass
class KetQuaTim:
    """Kết quả một truy vấn: ``tu_sau_tien_xu_ly`` (bước 1–5), ``tu_trong_tu_vung``, ``ket_qua[mã]`` (danh sách
    ``{hang, chi_so, diem}``, rỗng nếu phương pháp không tìm được), ``rong[mã]``, ``thong_bao`` (khác rỗng khi
    truy vấn không dùng được), ``ghi_chu[mã]`` (ví dụ BM25 chỉ có *n* bài chứa từ của truy vấn), ``thoi_gian_ms``."""
    cau: str
    tu_sau_tien_xu_ly: list[str]
    tu_trong_tu_vung: list[str]
    ket_qua: dict[str, list[dict]]
    rong: dict[str, bool]
    thong_bao: str = ""
    so_bo_trung: dict[str, int] = field(default_factory=dict)
    thoi_gian_ms: float = 0.0
    ghi_chu: dict[str, str] = field(default_factory=dict)


def tim(mh: MoHinhDemo, cau: str, so_hien: int = SO_HIEN, so_ung_vien: int = SO_UNG_VIEN) -> KetQuaTim:
    """Trả lời một câu truy vấn. Không ném lỗi với truy vấn rỗng hoặc ngoài từ vựng: trả ``thong_bao``.

    **Chỉ ở lớp hiển thị**, cột BM25 bỏ ứng viên có điểm :math:`\\le 0` (bài không chứa từ nào của truy vấn):
    khi truy vấn chỉ có từ hiếm, ít hơn ``so_hien`` bài có điểm dương, và phần còn lại của top 10 chỉ là bài
    điểm 0 xếp theo hoán vị phá hoà, không mang thông tin. Cột đó kèm ``ghi_chu``. Mã chấm (``top_k`` trên toàn
    kho, tính cả bài điểm 0) không đổi; H2, CA2 giữ nguyên vì điểm kết hợp có phần LSA hoặc CA dương.
    """
    t0 = time.perf_counter()
    cau = (cau or "").strip()
    rong_het = {ma: True for ma in PHUONG_PHAP}
    if not cau:
        return KetQuaTim(cau, [], [], {ma: [] for ma in PHUONG_PHAP}, rong_het, "Hãy nhập một câu truy vấn.")
    tu, tu_q = tach_tu_truy_van(cau, mh.m1.chi_so)
    if not tu_q:
        if tu:
            tb = ("Không từ nào của truy vấn có trong từ vựng của kho sau tiền xử lý (từ sau tiền xử lý: "
                  + ", ".join(tu) + "). Hãy thử từ khác, viết bằng tiếng Anh.")
        else:
            tb = ("Truy vấn không còn từ nào sau tiền xử lý (chỉ có số, từ ngắn hơn 3 chữ cái hoặc stop word). "
                  "Hãy thử từ khác, viết bằng tiếng Anh.")
        return KetQuaTim(cau, tu, [], {ma: [] for ma in PHUONG_PHAP}, rong_het, tb,
                         thoi_gian_ms=1000 * (time.perf_counter() - t0))
    D = diem_bon_phuong_phap(mh, [tu_q])
    doi = mh.doi
    ket, rong, bo, ghi = {}, {}, {}, {}
    for ma in PHUONG_PHAP:
        S, r = D[ma]
        rong[ma] = bool(r[0])
        if rong[ma]:
            ket[ma], bo[ma] = [], 0
            continue
        xep = [int(j) for j in top_k(S, so_ung_vien, mh.khoa_hoa)[0] if j >= 0]
        if ma == "T2":
            xep = [j for j in xep if S[0, j] > 0]
        giu = loc_trung_doi(xep, doi, so_hien)
        bo[ma] = xep.index(giu[-1]) + 1 - len(giu) if giu else 0     # số bài trùng DOI đã bỏ
        ket[ma] = [{"hang": i + 1, "chi_so": j, "diem": float(S[0, j])} for i, j in enumerate(giu)]
        if ma == "T2":
            so_duong = int((S[0] > 0).sum())        # đếm trên cả kho, không phụ thuộc lọc trùng DOI
            if so_duong < so_hien:
                ghi[ma] = f"Chỉ có {so_duong} bài chứa từ của truy vấn."
    return KetQuaTim(cau, tu, tu_q, ket, rong, "", bo, 1000 * (time.perf_counter() - t0), ghi)


# ---------------------------------------------------------------------------
# Lưu và nạp
# ---------------------------------------------------------------------------


def sha256(duong: str) -> str:
    h = hashlib.sha256()
    with open(duong, "rb") as g:
        for khoi in iter(lambda: g.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


def luu_du_lieu(thu_muc: str, X: sp.csr_matrix, tu_vung: list[str], lsa: LSA, ca: CA, tai_lieu: list[dict],
                cau_hinh: dict, khoa_hoa: np.ndarray, thong_tin: dict | None = None) -> dict:
    """Ghi ``ma_tran.npz``, ``tai_lieu.json``, ``meta.json`` vào ``thu_muc``. LSA được cắt ở
    :math:`\\max(k_{L1}, k_{H2})`, CA ở :math:`k_{CA2}` (không lưu phần không dùng). Trả nội dung ``meta``."""
    os.makedirs(thu_muc, exist_ok=True)
    k_lsa = max(cau_hinh["L1"]["k"], cau_hinh["H2"]["k"])
    lsa = lsa if lsa.k == k_lsa else lsa.cat(k_lsa)
    ca = ca if ca.k == cau_hinh["CA2"]["k"] else ca.cat(cau_hinh["CA2"]["k"])
    X = sp.csr_matrix(X)
    f_mt = os.path.join(thu_muc, FILE_MA_TRAN)
    tam = f_mt + ".tam.npz"
    np.savez(tam, X_data=X.data, X_indices=X.indices, X_indptr=X.indptr, X_shape=np.asarray(X.shape),
             tu_vung=np.asarray(tu_vung, dtype=str), lsa_U=lsa.U, lsa_s=lsa.s, lsa_V=lsa.V,
             ca_U=ca.U, ca_s=ca.s, ca_V=ca.V, ca_ir=ca.ir, ca_ic=ca.ic, khoa_hoa=np.asarray(khoa_hoa))
    os.replace(tam, f_mt)
    f_tl = os.path.join(thu_muc, FILE_TAI_LIEU)
    with open(f_tl, "w", encoding="utf-8", newline="\n") as g:
        json.dump(tai_lieu, g, ensure_ascii=False)
    meta = {"phien_ban": PHIEN_BAN_DU_LIEU, "cau_hinh": cau_hinh, "k_lsa_luu": lsa.k, "k_ca_luu": ca.k,
            "so_tai_lieu": int(X.shape[1]), "so_tu": int(X.shape[0]), "so_tu_trich": SO_TU_TRICH,
            "sha256": {FILE_MA_TRAN: sha256(f_mt), FILE_TAI_LIEU: sha256(f_tl)},
            "kich_thuoc_byte": {FILE_MA_TRAN: os.path.getsize(f_mt), FILE_TAI_LIEU: os.path.getsize(f_tl)},
            **(thong_tin or {})}
    with open(os.path.join(thu_muc, FILE_META), "w", encoding="utf-8", newline="\n") as g:
        json.dump(meta, g, ensure_ascii=False, indent=1)
        g.write("\n")
    return meta


class LoiDuLieuDemo(RuntimeError):
    """Thiếu hoặc hỏng dữ liệu tính sẵn (thông báo nói rõ lệnh tạo lại)."""


def nap_du_lieu(thu_muc: str, kiem_sha: bool = False, khoa: str | dict | None = KHOA_TUYET_DOI) -> MoHinhDemo:
    """Đọc dữ liệu tính sẵn và dựng ``MoHinhDemo``. Không tính SVD.

    ``kiem_sha``: kiểm SHA-256 của hai file dữ liệu so với ``meta.json`` (thêm khoảng 1 giây). Thiếu file thì
    ném ``LoiDuLieuDemo`` có hướng dẫn chạy ``python -m src.demo``.

    ``khoa`` (đường dẫn hoặc nội dung ``khoa.json``; ``None`` để bỏ qua): cấu hình lưu trong ``meta.json`` phải
    trùng ``cau_hinh_demo(khoa, tập)``; khác (dữ liệu tạo từ cấu hình cũ, hoặc sửa tay) thì ném ``LoiDuLieuDemo``.
    """
    t0 = time.perf_counter()
    f_meta = os.path.join(thu_muc, FILE_META)
    f_mt, f_tl = os.path.join(thu_muc, FILE_MA_TRAN), os.path.join(thu_muc, FILE_TAI_LIEU)
    if not all(os.path.exists(f) for f in (f_meta, f_mt, f_tl)):
        raise LoiDuLieuDemo(f"Chưa có dữ liệu tính sẵn ở {thu_muc}. Tạo bằng: "
                            "docker compose run --rm lab python -m src.demo")
    with open(f_meta, encoding="utf8") as g:
        meta = json.load(g)
    if meta.get("phien_ban") != PHIEN_BAN_DU_LIEU:
        raise LoiDuLieuDemo("dữ liệu tính sẵn khác phiên bản mã; chạy lại python -m src.demo")
    if khoa is not None:
        if isinstance(khoa, str):
            try:
                with open(khoa, encoding="utf8") as g:
                    khoa = json.load(g)
            except (OSError, json.JSONDecodeError) as e:
                raise LoiDuLieuDemo(f"không đọc được khoa.json ({khoa}): {e}") from e
        try:
            mong = cau_hinh_demo(khoa, meta["cau_hinh"]["tap"])
        except (KeyError, ValueError) as e:
            raise LoiDuLieuDemo(f"không đối chiếu được cấu hình của dữ liệu tính sẵn với khoa.json: {e}") from e
        if mong != meta["cau_hinh"]:
            raise LoiDuLieuDemo("cấu hình trong meta.json khác cấu hình khoá trong khoa.json; "
                                "chạy lại python -m src.demo")
    if kiem_sha:
        for f, ten in ((f_mt, FILE_MA_TRAN), (f_tl, FILE_TAI_LIEU)):
            if sha256(f) != meta["sha256"][ten]:
                raise LoiDuLieuDemo(f"{ten}: SHA-256 khác meta.json")
    with np.load(f_mt) as z:
        X = sp.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]), shape=tuple(z["X_shape"]))
        tu_vung = z["tu_vung"].tolist()
        lsa = LSA(z["lsa_U"], z["lsa_s"], z["lsa_V"], {"nguon": "tinh_san"})
        ca = CA(z["ca_U"], z["ca_s"], z["ca_V"], z["ca_ir"], z["ca_ic"], {"nguon": "tinh_san"})
        khoa_hoa = z["khoa_hoa"]
    t_doc = time.perf_counter() - t0
    with open(f_tl, encoding="utf8") as g:
        tai_lieu = json.load(g)
    mh = dung_mo_hinh(X, tu_vung, lsa, ca, tai_lieu, meta["cau_hinh"], khoa_hoa)
    mh.thong_tin = {"meta": meta, "thoi_gian_doc_npz_s": round(t_doc, 3),
                    "thoi_gian_nap_s": round(time.perf_counter() - t0, 3)}
    return mh


# ---------------------------------------------------------------------------
# Tính sẵn từ dữ liệu gốc (chạy một lần)
# ---------------------------------------------------------------------------


def doc_kho(khoa: dict, tap: str):
    """Kho của ``tap`` như khi chấm (``results/ket_hop/_ket_hop.py::doc_v2``): bài của tập trừ **mọi** truy vấn
    (phát triển và kiểm thử, chỉ dùng danh sách DOI để loại khỏi kho), tiền xử lý tiêu đề kèm tóm tắt, ngưỡng
    df của chế độ này. Kiểm SHA-256 của dữ liệu và file truy vấn với ``khoa.json``.

    Trả ``(p, bai, kho, tt)``: ``TienXuLy`` đã học, ``{doi: Bai}``, danh sách DOI của kho (trước bước 7), ``{doi:
    tóm tắt}``.
    """
    from src import data as dt
    from src.abstracts import doc_tom_tat_sach
    f_tv = khoa["du_lieu"]["tap"][tap]["file_truy_van"]
    for f, h in {**khoa["du_lieu"]["sha256"], f_tv: khoa["file_khoa_sha256"][f_tv]}.items():
        if sha256(f) != h:
            raise SystemExit(f"{f}: SHA-256 khác khoa.json")
    docs = dt.doc_ban_ghi(khoa["du_lieu"]["ban_ghi"])
    bg = doc_tom_tat_sach(khoa["du_lieu"]["tom_tat"])
    tt = {b["doi"]: b["tom_tat"] for b in bg}
    _, co, _ = dt.pheu_loc(docs, {b["doi"]: b["so_tu"] for b in bg})
    bai = {b.doi: b for b in dt.tao_hai_tap(co)[tap]["bai"]}
    q = dt.doc_truy_van_csv(f_tv)
    kho = sorted(set(bai) - q["phat_trien"] - q["kiem_thu"])
    txl = khoa["tien_xu_ly"]
    p = pp.TienXuLy("tieu_de_tom_tat", ti_le_df_toi_da=txl["ti_le_df_toi_da"]["tieu_de_tom_tat"])
    p.hoc([bai[d].tieu_de for d in kho], [tt[d] for d in kho])
    return p, bai, kho, tt, sorted(q["phat_trien"])


def tinh_san(khoa: dict, tap: str, thu_muc: str) -> tuple[MoHinhDemo, dict, dict]:
    """Tiền xử lý kho, SVD S2 cho LSA (tf×idf) và CA (số đếm) đúng tham số ``khoa.json → svd``, rồi lưu.

    Trả ``(mô hình trong bộ nhớ, meta, ngữ cảnh để kiểm tra)``.
    """
    c = cau_hinh_demo(khoa, tap)
    t0 = time.perf_counter()
    p, bai, kho, tt, dq = doc_kho(khoa, tap)
    doi_kho = [d for d, g in zip(kho, p.giu) if g]
    m1 = TfIdf().hoc(p.tu_kho, p.tu_vung)
    if {"so_tai_lieu_sau_buoc_7": m1.n, "so_tu": len(p.tu_vung)} != c["kho"]:
        raise SystemExit(f"cỡ kho {m1.n} × {len(p.tu_vung)} khác khoa.json {c['kho']}")
    t_txl = time.perf_counter() - t0
    s = c["svd"]
    k_max = s["k_max"]
    t1 = time.perf_counter()
    lsa = LSA.hoc(m1.A, k_max, thuat_toan=s["thuat_toan"], seed=s["seed"], tol=s["tol"],
                  so_buoc_toi_da=min(min(m1.A.shape), 4 * k_max), kiem_tra_moi=s["kiem_tra_moi"])
    t_lsa = time.perf_counter() - t1
    F = m1.X.T.tocsr()
    t2 = time.perf_counter()
    ca = CA.hoc(F, k_max, seed=s["seed"], tol=s["tol"], so_buoc_toi_da=min(min(F.shape), 4 * k_max),
                kiem_tra_moi=s["kiem_tra_moi"])
    t_ca = time.perf_counter() - t2
    if (ca.s > 0.999).any():
        raise SystemExit("CA: có σ > 0,999 (đồ thị tài liệu – từ không liên thông?), dừng như khi chấm")
    tai_lieu = [{"doi": d, "tieu_de": bai[d].tieu_de, "tap_chi": bai[d].tap_chi, "nam": bai[d].nam,
                 "trich": trich_doan(tt.get(d))} for d in doi_kho]
    kh = ev.khoa_hoa_ngau_nhien(m1.n)
    chon = ("so_buoc", "hoi_tu", "ly_do_dung", "phan_du_max_tuong_doi")
    tt_svd = {"lsa": {**{x: lsa.thong_tin[x] for x in chon}, "thoi_gian_s": round(t_lsa, 1)},
              "ca": {**{x: ca.thong_tin[x] for x in chon}, "thoi_gian_s": round(t_ca, 1)},
              "tien_xu_ly_s": round(t_txl, 1)}
    trung = len(doi_kho) - len({chuan_hoa_doi(d) for d in doi_kho})
    meta = luu_du_lieu(thu_muc, m1.X, p.tu_vung, lsa, ca, tai_lieu, c, kh,
                       {"svd": tt_svd, "so_doi_trung_sau_chuan_hoa": trung,
                        "nguon": {"khoa": KHOA, "du_lieu_sha256": khoa["du_lieu"]["sha256"]}})
    mh = dung_mo_hinh(m1.X, p.tu_vung, lsa, ca, tai_lieu, c, kh, m1=m1)     # tham chiếu: đối tượng như khi chấm
    return mh, meta, {"p": p, "bai": bai, "dq": dq, "doi_kho": doi_kho}


def kiem_tra(mh_nho: MoHinhDemo, mh_nap: MoHinhDemo, ngu_canh: dict, so_lo: int = 250) -> dict:
    """Đối chiếu trên **truy vấn phát triển** của tập (không đọc nhãn kiểm thử):

    1. top 10 của mô hình nạp từ đĩa (truy vấn tách từ bằng ``tach_tu_truy_van`` của demo) trùng top 10 của mô
       hình trong bộ nhớ (truy vấn qua ``TienXuLy.bien_doi_truy_van`` như khi chấm), từng truy vấn, từng phương
       pháp;
    2. trung bình P@10, R@100, nDCG@10 của mô hình nạp (làm tròn 4 chữ số) trùng số đã commit ở ngày 13–14
       (``results/ket_hop/quet_phat_trien.json``, ``results/ca/ca_phat_trien.json``).
    """
    p, bai, dq = ngu_canh["p"], ngu_canh["bai"], ngu_canh["dq"]
    c = mh_nap.cau_hinh
    td = [bai[d].tieu_de for d in dq]
    tu_cham = p.bien_doi_truy_van(td)
    tu_demo = [tach_tu_truy_van(t, mh_nap.m1.chi_so)[1] for t in td]
    bang = ev.doc_bang_gop_tap_chi()
    nhan_q = ev.nhan_danh_gia([bai[d].tap_chi for d in dq], bang)
    nhan_kho = ev.nhan_danh_gia([bai[d].tap_chi for d in ngu_canh["doi_kho"]], bang)
    lq = ev.ma_tran_lien_quan(nhan_q, nhan_kho)
    lech_top10 = {ma: 0 for ma in PHUONG_PHAP}
    cs = {ma: [] for ma in PHUONG_PHAP}
    for a in range(0, len(dq), so_lo):
        b = min(a + so_lo, len(dq))
        D1 = diem_bon_phuong_phap(mh_nho, tu_cham[a:b])
        D2 = diem_bon_phuong_phap(mh_nap, tu_demo[a:b])
        for ma in PHUONG_PHAP:
            x1 = top_k(D1[ma][0], 100, mh_nho.khoa_hoa)
            x2 = top_k(D2[ma][0], 100, mh_nap.khoa_hoa)
            lech_top10[ma] += int((x1[:, :10] != x2[:, :10]).any(axis=1).sum())
            cs[ma].append(ev.chi_so(x2, lq[a:b], D2[ma][1]))
        del D1, D2
    tb = {}
    for ma in PHUONG_PHAP:
        gop = {t: np.concatenate([x[t] for x in cs[ma]]) for t in ev.TEN_CHI_SO}
        tb[ma] = {t: round(float(v), 4) for t, v in ev.trung_binh(gop).items()}
    with open("results/ket_hop/quet_phat_trien.json", encoding="utf8") as g:
        q = json.load(g)["ket_qua"][c["tap"]]
    with open("results/ca/ca_phat_trien.json", encoding="utf8") as g:
        ca = json.load(g)["ket_qua"][c["tap"]]

    def o(luoi, k, alpha):
        x = next(x for x in luoi if x["k"] == k and x["alpha"] == alpha)
        return {t: x[t] for t in ev.TEN_CHI_SO}

    mong = {"T2": q["T2"], "L1": q[f"L1_k{c['L1']['k']}"], "H2": o(q["luoi_H2"], c["H2"]["k"], c["H2"]["alpha"]),
            "CA2": o(ca["luoi_CA2"], c["CA2"]["k"], c["CA2"]["alpha"])}
    mong = {ma: {t: v[t] for t in ev.TEN_CHI_SO} for ma, v in mong.items()}
    khac_tach_tu = sum(1 for x, y in zip(tu_cham, tu_demo) if x != y)
    return {"so_truy_van_phat_trien": len(dq), "so_truy_van_tach_tu_khac": khac_tach_tu,
            "so_truy_van_lech_top10": lech_top10,
            "trung_binh": {ma: {"demo": tb[ma], "da_commit": mong[ma], "khop": tb[ma] == mong[ma]}
                           for ma in PHUONG_PHAP},
            "dat": khac_tach_tu == 0 and not any(lech_top10.values()) and all(tb[ma] == mong[ma]
                                                                             for ma in PHUONG_PHAP)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tính sẵn dữ liệu cho demo (ngày 18) và đối chiếu với cấu hình khoá")
    ap.add_argument("--kho", choices=("chinh", "mo_rong"), default=TAP_MAC_DINH,
                    help="tập dùng làm kho của demo (mặc định mo_rong)")
    ap.add_argument("--tap", choices=("phat_trien",), default="phat_trien",
                    help="truy vấn dùng để đối chiếu; demo không bao giờ dùng tập kiểm thử")
    ap.add_argument("--ra", default=None, help=f"thư mục ghi (mặc định {THU_MUC_DEMO}/<kho>)")
    ap.add_argument("--log", default="results/demo/tinh_san.json", help="file log đo (trong repo, không có văn bản)")
    a = ap.parse_args(argv)
    thu_muc = a.ra or os.path.join(THU_MUC_DEMO, a.kho)
    with open(KHOA, encoding="utf8") as g:
        khoa = json.load(g)
    t0 = time.perf_counter()
    mh, meta, nc = tinh_san(khoa, a.kho, thu_muc)
    t_tinh = time.perf_counter() - t0
    print("đã ghi", thu_muc, json.dumps(meta["svd"], ensure_ascii=False), flush=True)
    t1 = time.perf_counter()
    mh_nap = nap_du_lieu(thu_muc, kiem_sha=True)
    t_nap = time.perf_counter() - t1
    kt = kiem_tra(mh, mh_nap, nc)
    print("đối chiếu:", json.dumps(kt, ensure_ascii=False), flush=True)
    ra = {"kho": a.kho, "thu_muc_ngoai_repo": thu_muc, "cau_hinh": meta["cau_hinh"], "so_tai_lieu": meta["so_tai_lieu"],
          "so_tu": meta["so_tu"], "k_lsa_luu": meta["k_lsa_luu"], "k_ca_luu": meta["k_ca_luu"], "svd": meta["svd"],
          "so_doi_trung_sau_chuan_hoa": meta["so_doi_trung_sau_chuan_hoa"], "sha256": meta["sha256"],
          "kich_thuoc_byte": meta["kich_thuoc_byte"], "thoi_gian_tinh_san_s": round(t_tinh, 1),
          "thoi_gian_nap_kiem_sha_s": round(t_nap, 2), "doi_chieu_phat_trien": kt,
          "bien_moi_truong": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}}
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    with open(a.log, "w", encoding="utf-8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    return 0 if kt["dat"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
