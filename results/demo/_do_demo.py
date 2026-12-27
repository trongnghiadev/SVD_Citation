"""Đo thời gian mở demo và đối chiếu top 10 với chấm tay (checklist ngày 18–19).

1. ``nap_du_lieu`` ``--lan`` lần trong cùng tiến trình (lần đầu: đọc file từ ổ gắn vào container), có và không
   kiểm SHA-256.
2. Lần chạy đầu của ``app/app.py`` qua ``streamlit.testing.v1.AppTest`` (tiến trình mới, bộ nhớ đệm rỗng): gồm
   import, nạp dữ liệu và vẽ trang; rồi một lượt tìm.
3. Thời gian trả lời một truy vấn (``tim``) cho sáu câu chấm tay và vài câu thử (trung vị của 5 lần).
4. Sáu câu chấm tay (``configs/truy_van_cham_tay.csv``): top 10 của T2, L1, H2 trong demo phải trùng top 10 đã
   dùng khi chấm tay lần 1 (``/data/tom_tat/cham_tay/an/top10_lan1.json``, tạo bằng
   ``results/cham_tay/_chuan_bi_cham_tay.py`` theo cấu hình khoá của tập mở rộng). CA2 không có trong file đó.
   Kiểm thêm: truy vấn ngoài từ vựng không ném lỗi.
5. Gộp số đo mở demo bằng compose (``_do_mo_demo.sh``, ``_do_trang.mjs``) theo điều kiện: ngày 18, gần nguội, và so sánh
   cách cũ với cách mới (ngày 19).

Ghi file ``--ra`` (chỉ số đo, mã truy vấn, số DOI trùng; không có văn bản). Phải nêu tên file, và script không đè file đã có
trừ khi thêm ``--ghi-de``: ``do_demo.json`` là số đo ngày 18 (report/19), ``do_demo_ngay19.json`` là số đo ngày 19 (report/20).
Chạy: ``docker compose run --rm lab python results/demo/_do_demo.py --ra results/demo/<tên mới>.json``.
"""
import argparse
import csv
import json
import os
import statistics
import sys
import time

T_BAT_DAU = time.perf_counter()
sys.path.insert(0, ".")
from src import demo as dm  # noqa: E402

TOP10_CHAM_TAY = "/data/tom_tat/cham_tay/an/top10_lan1.json"
GHI_CHU_BO_DEM = "bộ đệm ấm, trừ lần gần nguội của bản cũ; bản mới chưa đo lúc nguội"
CAU_THU = ["latent semantic indexing for document retrieval", "zebra giraffe savannah", "the of and 2024"]


def doc_jsonl(duong):
    if not os.path.exists(duong):
        return []
    with open(duong, encoding="utf8") as g:
        return [json.loads(x) for x in g if x.strip()]


def gop_mo_demo(compose="results/demo/mo_demo.jsonl", trang="results/demo/mo_demo_trinh_duyet.jsonl"):
    """Ghép dòng của ``_do_mo_demo.sh`` với dòng đo trang theo số ``lan``, rồi tóm tắt từng nhóm (trung vị, nhỏ nhất,
    lớn nhất). Lần 1–3 (ngày 18) không có ``tong_ms`` nên tổng là health + trang. Lần 4: gần nguội. Lần 5–14 (đợt 1) và
    từ 15 (đợt 2): đo xen kẽ cũ/mới; giữa hai đợt, cách mới tắt thêm việc theo dõi file mã của Streamlit."""
    t = {x["lan"]: x for x in doc_jsonl(trang)}
    lan = []
    for x in doc_jsonl(compose):
        y = t.get(x["lan"], {})
        x = {**x, **{k: y.get(k) for k in ("trang_co_du_lieu_ms", "tong_ms", "ket_qua_dau_ms")}}
        if x["tong_ms"] is None and None not in (x["health_ms"], x["trang_co_du_lieu_ms"]):
            x["tong_ms"] = x["health_ms"] + x["trang_co_du_lieu_ms"]
        x["cach"] = x.get("cach", "cu")
        dot = "gan_nguoi" if x["bo_dem_he_dieu_hanh"] != "am" else "dot_1" if x["lan"] <= 14 else "dot_2"
        x["nhom"] = "ngay_18_cu" if x["lan"] <= 3 else f"ngay_19_{dot}_{x['cach']}"
        lan.append(x)
    tom = {}
    for n in dict.fromkeys(x["nhom"] for x in lan):
        tom[n] = {"so_lan": sum(x["nhom"] == n for x in lan)}
        for k in ("health_ms", "trang_co_du_lieu_ms", "tong_ms", "ket_qua_dau_ms", "nap_du_lieu_s", "doc_npz_s"):
            v = [x[k] for x in lan if x["nhom"] == n and x[k] is not None]
            if v:
                tom[n][k] = {"trung_vi": statistics.median(v), "nho_nhat": min(v), "lon_nhat": max(v)}
    return {"lan": lan, "tom_tat": tom, "muc_tieu_s": 10,
            "cach_do": {
                "health_ms": "từ `docker compose --profile demo up -d demo` đến khi /_stcore/health trả lời",
                "trang_co_du_lieu_ms": "performance.now() trong trình duyệt khi trang hiện dòng 'Nạp dữ liệu' (gốc: lúc "
                                       "bắt đầu mở trang). Ngày 18: đoạn mã chạy trong trang kiểm mỗi 50 ms; ngày 19: "
                                       "_do_trang.mjs, trình duyệt headless, kiểm mỗi 20 ms",
                "tong_ms": "ngày 18: health_ms + trang_co_du_lieu_ms; ngày 19: health_ms + thời gian từ lúc nhận HEALTH_MS "
                           "tới lúc trang có dữ liệu và nút Tìm bấm được",
                "ket_qua_dau_ms": "từ phím Enter tới khi trang hiện đủ 40 kết quả của câu đầu tiên",
                "nap_du_lieu_s, doc_npz_s": "dòng DEMO_NAP_S trong log của app; cách cũ: chỉ nap_du_lieu, không tính import; "
                                            "cách mới: tính cả import src.demo, việc đọc file chạy song song với import",
                "cach": "cu: mã ngày 18 (commit 28aa428), nạp ở phiên đầu tiên; moi: nạp khi server khởi động, đọc song "
                        "song, ánh xạ bộ nhớ cho U của LSA; từ đợt 2 tắt theo dõi file mã (fileWatcherType = none). "
                        "moi_khong_mang: như moi, container không có đường ra Internet (_tat_mang.yaml)"}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--thu-muc", default=os.path.join(dm.THU_MUC_DEMO, dm.TAP_MAC_DINH))
    ap.add_argument("--lan", type=int, default=3)
    ap.add_argument("--ra", required=True, help="file kết quả, ví dụ results/demo/do_demo_ngay19.json")
    ap.add_argument("--ghi-de", action="store_true", help="cho phép đè file --ra đã có")
    ap.add_argument("--ghi-chu-may", default="")
    a = ap.parse_args()
    if os.path.exists(a.ra) and not a.ghi_de:
        ap.error(f"--ra: {a.ra} đã có; chọn tên khác hoặc thêm --ghi-de")
    t_import = time.perf_counter() - T_BAT_DAU
    ra = {"ghi_chu": GHI_CHU_BO_DEM, "thu_muc": a.thu_muc, "ghi_chu_may": a.ghi_chu_may,
          "thoi_gian_import_src_demo_s": round(t_import, 2)}

    # 2. Lần chạy đầu của ứng dụng (trước mọi lần nạp khác trong tiến trình này, để bộ đệm Streamlit rỗng).
    from streamlit.testing.v1 import AppTest
    os.environ["DEMO_DU_LIEU"] = a.thu_muc
    t0 = time.perf_counter()
    at = AppTest.from_file(os.path.abspath("app/app.py"), default_timeout=120).run()
    t_app = time.perf_counter() - t0
    at.text_input(key="cau").input(CAU_THU[0])
    t0 = time.perf_counter()
    at.button[0].click().run()
    t_tim_app = time.perf_counter() - t0
    ra["app_lan_dau"] = {"thoi_gian_s": round(t_app, 2), "thoi_gian_lan_tim_dau_s": round(t_tim_app, 2),
                         "loi": [str(x.value) for x in at.exception], "so_cot": len(at.subheader),
                         "canh_bao": [x.value for x in at.warning]}
    del at

    # 1. Nạp dữ liệu nhiều lần.
    lan = []
    for i in range(a.lan):
        t0 = time.perf_counter()
        mh = dm.nap_du_lieu(a.thu_muc, kiem_sha=(i == 0))
        lan.append({"kiem_sha": i == 0, "thoi_gian_s": round(time.perf_counter() - t0, 2),
                    "doc_npz_s": mh.thong_tin["thoi_gian_doc_npz_s"]})
    ra["nap_du_lieu"] = lan
    ra["kich_thuoc_byte"] = mh.thong_tin["meta"]["kich_thuoc_byte"]

    # 3, 4. Sáu câu chấm tay.
    with open("configs/truy_van_cham_tay.csv", encoding="utf8", newline="") as g:
        tv = list(csv.DictReader(g))
    co_top10 = os.path.exists(TOP10_CHAM_TAY)
    top_ct = json.load(open(TOP10_CHAM_TAY, encoding="utf8")) if co_top10 else {}
    doi_chieu, thoi_gian = {}, {}
    for x in tv:
        kq = dm.tim(mh, x["truy_van"])
        ms = []
        for _ in range(5):
            ms.append(dm.tim(mh, x["truy_van"]).thoi_gian_ms)
        thoi_gian[x["ma"]] = round(statistics.median(ms), 1)
        d = {}
        for ma in ("T2", "L1", "H2"):
            demo = [mh.doi[r["chi_so"]] for r in kq.ket_qua[ma]]
            cu = top_ct.get(x["ma"], {}).get(ma)
            d[ma] = {"so_bai_demo": len(demo), "co_ban_cham_tay": cu is not None,
                     "trung_thu_tu": demo == cu if cu is not None else None,
                     "so_doi_chung": len(set(demo) & set(cu)) if cu is not None else None}
        d["CA2"] = {"so_bai_demo": len(kq.ket_qua["CA2"])}
        d["so_bo_trung_doi"] = kq.so_bo_trung
        doi_chieu[x["ma"]] = d
    for c in CAU_THU:
        ms = [dm.tim(mh, c).thoi_gian_ms for _ in range(5)]
        kq = dm.tim(mh, c)
        thoi_gian[c] = round(statistics.median(ms), 1)
        doi_chieu[c] = {"thong_bao": bool(kq.thong_bao), "so_tu_trong_tu_vung": len(kq.tu_trong_tu_vung),
                        "so_bai": {ma: len(v) for ma, v in kq.ket_qua.items()}}
    ra["top10_cham_tay"] = {"file": TOP10_CHAM_TAY, "co_file": co_top10, "theo_truy_van": doi_chieu,
                            "tat_ca_trung": co_top10 and all(doi_chieu[x["ma"]][ma]["trung_thu_tu"]
                                                             for x in tv for ma in ("T2", "L1", "H2"))}
    ra["thoi_gian_tim_ms_trung_vi"] = thoi_gian

    # 5. Số đo mở demo bằng compose.
    ra["mo_demo_compose"] = gop_mo_demo()
    os.makedirs(os.path.dirname(a.ra) or ".", exist_ok=True)
    with open(a.ra, "w", encoding="utf-8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print(json.dumps(ra, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
