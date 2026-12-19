"""Tái lập toàn bộ kết quả ngày 11–14 trong một container mới trước khi khoá cấu hình (checklist ngày 15).

Mục đích: chứng minh các số đã commit ở ``results/danh_gia``, ``results/l1``, ``results/ket_hop``, ``results/ca``
(và do đó mọi cấu hình đã chọn) được tạo lại **giống hệt** từ ``docs.json`` và tóm tắt đã lưu (``/data``, chỉ
đọc), qua đủ các bước: tiền xử lý → ma trận → SVD → chấm → chọn tham số. Chỉ dùng truy vấn ``phat_trien``.

Cách làm:

1. Chép mã của commit được khoá (``src/``, ``configs/``, các script ``results/<thư mục>/_*.py``) sang một thư mục
   làm việc trống trong container (``/tmp/tai_lap``). Mỗi file được đối chiếu mã băm blob git với danh sách
   ``git ls-tree`` do script vỏ ``_chay_tai_lap.sh`` ghi ra trên máy chủ (container không có git), nên mã chạy
   lại đúng là mã của commit đó. Thư mục làm việc **không chứa** file kết quả cũ: mọi json/csv đều được tạo mới.
2. Chạy lại các script theo đúng thứ tự phụ thuộc, mỗi script một tiến trình con, cùng số luồng BLAS (4).
   Nhóm ``chinh`` gồm các script sinh số dùng để chọn cấu hình; nhóm ``phu`` là các chẩn đoán đi kèm.
3. So từng file kết quả đã commit với bản tạo lại: csv so từng byte; json so từng lá (số so bằng ``==`` trên giá
   trị đã làm tròn khi ghi, tức cho phép lệch 0), bỏ qua các trường đo thời gian (``thoi_gian*``, ``ms_moi_buoc``)
   và thông tin máy (``may``); hình png chỉ ghi có/không trùng byte (không dùng để kết luận).
4. Rút cấu hình đã chọn từ các json tạo lại và ghi ``results/khoa/tai_lap.json``.

Không đọc nhãn hay truy vấn ``kiem_thu``; không ghi ma trận, vector kỳ dị hay văn bản tóm tắt ra đĩa.

Chạy (trên máy chủ, Git Bash): ``sh results/khoa/_chay_tai_lap.sh "<ghi chú máy>"``.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time

GOC = "/lab"
LAM_VIEC = "/tmp/tai_lap"
THU_MUC_KQ = ("results/danh_gia", "results/l1", "results/ket_hop", "results/ca")
BO_QUA = ("may", "ms_moi_buoc")

# (nhóm, script, đối số). Thứ tự theo phụ thuộc: _khao_sat_k50 đọc l1_phat_trien.json; _ket_hop (e1, p1) dùng
# quet trong cùng lần chạy; _khao_sat_alpha và _ca đọc ket_hop/quet_phat_trien.json; _bo_sung đọc kết quả L1.
CAC_BUOC = (
    ("chinh", "results/danh_gia/_danh_gia_t1_t2.py", ["--tap", "phat_trien"]),
    ("chinh", "results/l1/_l1.py", ["--tap", "phat_trien"]),
    ("chinh", "results/l1/_khao_sat_k50.py", ["--tap", "phat_trien"]),
    ("chinh", "results/ket_hop/_ket_hop.py", ["--tap", "phat_trien", "--phan", "kiem_tra_ma", "quet", "e1", "p1"]),
    ("chinh", "results/ket_hop/_khao_sat_alpha.py", []),
    ("chinh", "results/ca/_ca.py", ["--tap", "phat_trien", "--phan", "kiem_tra_ma", "quet", "t3"]),
    ("phu", "results/danh_gia/_nhan_tap_chi_trung_ten.py", []),
    ("phu", "results/danh_gia/_nhay_pha_hoa.py", []),
    ("phu", "results/danh_gia/_chan_doan_tien_xu_ly.py", []),
    ("phu", "results/l1/_bo_sung.py", []),
    ("phu", "results/l1/_bo_sung.py", ["--s4"]),
    ("phu", "results/l1/_chan_doan_thanh_phan.py", []),
    ("phu", "results/l1/_deerwester.py", []),
)


def blob_git(du_lieu: bytes) -> str:
    """Mã băm blob của git: SHA-1 của ``b"blob <độ dài>\\0" + nội dung``."""
    return hashlib.sha1(b"blob %d\x00" % len(du_lieu) + du_lieu).hexdigest()


def sha256(duong):
    with open(duong, "rb") as g:
        return hashlib.sha256(g.read()).hexdigest()


def doc_cay(duong):
    """Đọc ``git ls-tree -r <commit>``: trả {đường dẫn: mã blob}."""
    cay = {}
    with open(duong, encoding="utf8") as g:
        for dong in g:
            dau, ten = dong.rstrip("\n").split("\t", 1)
            cay[ten] = dau.split()[2]
    return cay


def can_chep(ten):
    if ten.startswith("src/") or ten.startswith("configs/"):
        return True
    thu_muc, co_so = os.path.split(ten)
    return thu_muc in THU_MUC_KQ and co_so.startswith("_") and co_so.endswith(".py")


def chep_ma(cay):
    """Chép các file mã cần thiết sang thư mục làm việc; kiểm mã blob từng file. Trả bảng kiểm tra."""
    if os.path.exists(LAM_VIEC):
        shutil.rmtree(LAM_VIEC)
    kiem = {"so_file": 0, "khop_nguyen_byte": 0, "khop_sau_bo_CR": 0, "lech": []}
    for ten, ma in sorted(cay.items()):
        if not can_chep(ten):
            continue
        with open(os.path.join(GOC, ten), "rb") as g:
            b = g.read()
        kiem["so_file"] += 1
        if blob_git(b) == ma:
            kiem["khop_nguyen_byte"] += 1
        elif blob_git(b.replace(b"\r\n", b"\n")) == ma:
            kiem["khop_sau_bo_CR"] += 1
            b = b.replace(b"\r\n", b"\n")
        else:
            kiem["lech"].append(ten)
            continue
        dich = os.path.join(LAM_VIEC, ten)
        os.makedirs(os.path.dirname(dich), exist_ok=True)
        with open(dich, "wb") as g:
            g.write(b)
    for t in THU_MUC_KQ:
        os.makedirs(os.path.join(LAM_VIEC, t), exist_ok=True)
    return kiem


def thong_tin_may():
    import numpy
    import scipy
    try:
        from threadpoolctl import threadpool_info
        blas = [{k: x.get(k) for k in ("internal_api", "num_threads", "version")} for x in threadpool_info()]
    except Exception as e:      # noqa: BLE001
        blas = str(e)
    return {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
            "nen_tang": platform.platform(), "so_cpu_container": os.cpu_count(),
            "bien_moi_truong": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                              "MKL_NUM_THREADS")},
            "blas": blas}


# ---------------------------------------------------------------------------
# So sánh
# ---------------------------------------------------------------------------


def bo_qua(khoa):
    return khoa in BO_QUA or khoa.startswith("thoi_gian")


def so_json(a, b, duong="", lech=None, dem=None):
    """So đệ quy hai cây json; ghi đường dẫn các lá khác nhau vào ``lech``; đếm số lá đã so."""
    if lech is None:
        lech, dem = [], [0]
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if bo_qua(k):
                continue
            if k not in a or k not in b:
                lech.append(f"{duong}/{k}: chỉ có ở {'bản cũ' if k in a else 'bản mới'}")
                continue
            so_json(a[k], b[k], f"{duong}/{k}", lech, dem)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            lech.append(f"{duong}: độ dài {len(a)} ≠ {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            so_json(x, y, f"{duong}[{i}]", lech, dem)
    else:
        dem[0] += 1
        # So kiểu chặt: bool ≠ int ≠ float (json.load trả 1 và 1.0 thành int và float; True == 1 trong Python), nên
        # một số đổi từ 1.0 sang 1 hay từ True sang 1 cũng bị báo là khác.
        if type(a) is not type(b):
            lech.append(f"{duong}: kiểu {type(a).__name__} ≠ {type(b).__name__}")
        elif a != b:
            lech.append(f"{duong}: {a!r} ≠ {b!r}")
    return lech, dem[0]


def so_file(cu, moi):
    if not os.path.exists(moi):
        return {"ket_qua": "khong_tao_lai"}
    if cu.endswith(".json"):
        with open(cu, encoding="utf8") as g:
            a = json.load(g)
        with open(moi, encoding="utf8") as g:
            b = json.load(g)
        lech, n = so_json(a, b)
        return {"ket_qua": "giong_het" if not lech else "khac", "so_la_da_so": n, "so_la_khac": len(lech),
                "vi_du_khac": lech[:40], "trung_byte": sha256(cu) == sha256(moi)}
    trung = sha256(cu) == sha256(moi)
    if cu.endswith(".png"):
        return {"ket_qua": "trung_byte" if trung else "khac_byte (hình, không dùng để kết luận)"}
    return {"ket_qua": "giong_het" if trung else "khac", "trung_byte": trung}


def so_sanh_tat_ca():
    ra = {}
    for t in THU_MUC_KQ:
        cu_ds = sorted(f for f in os.listdir(os.path.join(GOC, t))
                       if not f.startswith("_") and f.endswith((".json", ".csv", ".png")))
        moi_ds = sorted(f for f in os.listdir(os.path.join(LAM_VIEC, t))
                        if not f.startswith("_") and f.endswith((".json", ".csv", ".png")))
        for f in cu_ds:
            ra[f"{t}/{f}"] = so_file(os.path.join(GOC, t, f), os.path.join(LAM_VIEC, t, f))
        for f in sorted(set(moi_ds) - set(cu_ds)):
            ra[f"{t}/{f}"] = {"ket_qua": "chi_co_ban_moi"}
    return ra


# ---------------------------------------------------------------------------
# Cấu hình chọn (rút từ json tạo lại)
# ---------------------------------------------------------------------------


def doc_moi(duong):
    with open(os.path.join(LAM_VIEC, duong), encoding="utf8") as g:
        return json.load(g)


def cau_hinh_tai_lap():
    q = doc_moi("results/ket_hop/quet_phat_trien.json")
    c = doc_moi("results/ca/ca_phat_trien.json")
    e = doc_moi("results/ket_hop/e1_phat_trien.json")
    ra = {}
    for t in ("chinh", "mo_rong"):
        rq, rc, re_ = q["ket_qua"][t], c["ket_qua"][t], e["ket_qua"][t]
        ra[t] = {"T2": {"k1": rq["chon_bm25"]["k1"], "b": rq["chon_bm25"]["b"]},
                 "L1": {"k": rq["L1_chon"]["k"]},
                 "H1": {"k": rq["chon"]["H1"]["k"], "alpha": rq["chon"]["H1"]["alpha"]},
                 "H2": {"k": rq["chon"]["H2"]["k"], "alpha": rq["chon"]["H2"]["alpha"]},
                 "H3": {"k": rq["chon"]["H3"]["k"]},
                 "CA1": {"k": rc["chon"]["CA1"]["k"]},
                 "CA2": {"k": rc["chon"]["CA2"]["k"], "alpha": rc["chon"]["CA2"]["alpha"]},
                 "T3": {"a": rc["chon"]["T3"]["a"]},
                 "CA_doi_chieu_ngay_13_khop": rc["doi_chieu_ngay_13"]["khop"],
                 "E1": {cd: {"T2": {"k1": re_[cd]["chon_bm25"]["k1"], "b": re_[cd]["chon_bm25"]["b"]},
                             "L1": {"k": re_[cd]["L1_chon"]["k"]},
                             "H2": {"k": re_[cd]["chon"]["H2"]["k"], "alpha": re_[cd]["chon"]["H2"]["alpha"]}}
                        for cd in ("tieu_de", "tieu_de_tom_tat")}}
    return ra


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cay", required=True, help="file kết quả git ls-tree -r <commit> (ghi trên máy chủ)")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--nhom", nargs="+", default=["chinh", "phu"], choices=("chinh", "phu"))
    a = ap.parse_args()
    t_bd = time.time()
    tien_do = os.path.join(GOC, "results/khoa/_tai_lap_tien_do.log")

    def ghi_tien_do(s):
        with open(tien_do, "a", encoding="utf8") as g:
            g.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {s}\n")
        print(s, flush=True)

    ra = {"commit": a.commit, "may": thong_tin_may(), "thu_muc_lam_viec": LAM_VIEC, "nhom": a.nhom}
    ra["kiem_ma"] = chep_ma(doc_cay(a.cay))
    ghi_tien_do(f"chép mã: {json.dumps(ra['kiem_ma'], ensure_ascii=False)}")
    if ra["kiem_ma"]["lech"]:
        raise SystemExit("mã trong /lab khác commit được khoá; dừng")
    buoc = []
    for nhom, script, doi in CAC_BUOC:
        if nhom not in a.nhom:
            continue
        t0 = time.time()
        ghi_tien_do(f"bắt đầu {script} {' '.join(doi)}")
        ten_log = os.path.join(GOC, "results/khoa/_tai_lap_" + os.path.basename(script)[1:-3]
                               + ("_" + doi[0].strip("-") if doi and doi[0] == "--s4" else "") + ".log")
        with open(ten_log, "w", encoding="utf8") as g:
            r = subprocess.run([sys.executable, script, *doi], cwd=LAM_VIEC, stdout=g, stderr=subprocess.STDOUT)
        buoc.append({"nhom": nhom, "script": script, "doi_so": doi, "ma_thoat": r.returncode,
                     "thoi_gian_s": round(time.time() - t0, 1)})
        ghi_tien_do(f"xong {script}: mã thoát {r.returncode}, {buoc[-1]['thoi_gian_s']} s")
        if r.returncode != 0:
            ra["buoc"] = buoc
            break
    ra["buoc"] = buoc
    ra["so_sanh"] = so_sanh_tat_ca()
    tom = {}
    for f, v in ra["so_sanh"].items():
        tom.setdefault(v["ket_qua"], []).append(f)
    ra["tom_tat_so_sanh"] = {k: len(v) for k, v in tom.items()}
    ra["file_khong_giong"] = {k: v for k, v in tom.items() if k not in ("giong_het", "trung_byte")}
    if "chinh" in a.nhom and all(b["ma_thoat"] == 0 for b in buoc if b["nhom"] == "chinh"):
        ra["cau_hinh_chon_tai_lap"] = cau_hinh_tai_lap()
    ra["thoi_gian_s"] = round(time.time() - t_bd, 1)
    with open(os.path.join(GOC, "results/khoa/tai_lap.json"), "w", encoding="utf8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    ghi_tien_do(f"so sánh: {json.dumps(ra['tom_tat_so_sanh'], ensure_ascii=False)}; tổng {ra['thoi_gian_s']} s")


if __name__ == "__main__":
    main()
