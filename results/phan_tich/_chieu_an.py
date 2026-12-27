"""Các chiều ẩn của LSA (L1) và của phân tích tương ứng (CA1), cùng phổ giá trị kỳ dị (ngày 21; đề cương 5.7, 5.8).

Chỉ dùng **kho** đã khoá (tiêu đề kèm tóm tắt, bỏ từ df > 50%); không đọc truy vấn, không chấm gì. SVD chạy đúng hàm của
bản khoá (S2, seed 0, *k* = 800).

- LSA: cột :math:`u_i` của SVD ma trận tf×idf (từ × tài liệu); trọng số của từ là :math:`u_i`.
- CA: vector phía từ :math:`v_i` của ma trận đã trừ kỳ vọng; :math:`v_i^2` là phần đóng góp của từ vào chiều *i*.

Dấu của mỗi chiều là tuỳ ý, nên "hai đầu" chỉ là hai phía đối nhau. ``CHIEU`` cố định trước khi xem kết quả: năm chiều
đầu, rồi 10, 25, 50, 100 và chiều cuối của cấu hình khoá. ``tap_trung``: tổng bình phương trọng số của 10 từ lớn nhất
(hai đầu gộp lại), bằng 1 nếu chiều chỉ gồm 10 từ. Đầu ra chỉ có từ gốc sau stemming, không có văn bản tóm tắt.

Chạy: ``MSYS_NO_PATHCONV=1 docker compose run --rm lab python results/phan_tich/_chieu_an.py`` (khoảng 15–20 phút).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GOC))
CHIEU = (1, 2, 3, 4, 5, 10, 25, 50, 100)
SO_TU = 8


def hai_dau(w, tu_vung, so=SO_TU):
    """``so`` từ ở mỗi đầu của vector trọng số ``w`` (chỉ lấy từ đúng dấu), số từ mỗi dấu và độ tập trung."""
    w = np.asarray(w)
    o = np.argsort(-w, kind="stable")
    lon = np.sort(w ** 2)[::-1]
    return {"duong": [tu_vung[i] for i in o[:so] if w[i] > 0], "am": [tu_vung[i] for i in o[::-1][:so] if w[i] < 0],
            "so_tu_duong": int((w > 0).sum()), "so_tu_am": int((w < 0).sum()), "tap_trung": float(lon[:10].sum() / lon.sum())}


def mo_ta(W, s, tu_vung, chieu):
    return [{"chieu": i, "sigma": float(s[i - 1]), "khoang_cach_tuong_doi": float((s[i - 1] - s[i]) / s[i - 1]) if i < len(s) else None,
             **hai_dau(W[:, i - 1], tu_vung)} for i in chieu]


def main():
    from src import data as dt
    from src.weighting import TfIdf
    spec = importlib.util.spec_from_file_location("ca14", GOC / "results/ca/_ca.py")
    ca_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ca_mod)
    kh = ca_mod.kh13
    khoa = json.loads((GOC / "configs/khoa.json").read_text(encoding="utf8"))["du_lieu"]["tap"]
    k_khoa = {"chinh": {"L1": 100, "CA1": 100}, "mo_rong": {"L1": 800, "CA1": 300}}
    ra = {"so_tu_moi_dau": SO_TU, "tap": {}}
    for t, v in kh.doc_v2(dt.doc_ban_ghi(dt.DOCS), "phat_trien"):     # chỉ dùng v["kho"], không dùng truy vấn
        p = kh.tien_xu_ly(v, "tieu_de_tom_tat", kh.NGUONG_TT)
        m = TfIdf().hoc(p.tu_kho, p.tu_vung)
        assert m.n == khoa[t]["kho_sau_buoc_7"]
        lsa, tt = ca_mod.l1.svd_lsa(m.A)
        ca, tc = ca_mod.svd_ca(m.X.T.tocsr(), ca_mod.K_MAX)
        ra["tap"][t] = {"so_tai_lieu": m.n, "so_tu": len(p.tu_vung), "fro2_tf_idf": float((m.A.data ** 2).sum()),
                        "hoi_tu": [tt["hoi_tu"], tc["hoi_tu"]], "sigma": {"L1": lsa.s.tolist(), "CA1": ca.s.tolist()},
                        "chieu": {ten: mo_ta(W, s, p.tu_vung, sorted({*CHIEU, k_khoa[t][ten]}))
                                  for ten, W, s in (("L1", lsa.U, lsa.s), ("CA1", ca.V, ca.s))}}
        with open(GOC / "results/phan_tich/chieu_an.json", "w", encoding="utf8", newline="\n") as g:
            json.dump(ra, g, ensure_ascii=False, indent=1)
            g.write("\n")
        print(t, "xong", flush=True)


if __name__ == "__main__":
    main()
