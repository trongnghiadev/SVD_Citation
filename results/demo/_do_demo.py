"""Đo thời gian mở demo và đối chiếu top 10 với chấm tay (checklist ngày 18).

1. ``nap_du_lieu`` ``--lan`` lần trong cùng tiến trình (lần đầu: đọc file từ ổ gắn vào container), có và không
   kiểm SHA-256.
2. Lần chạy đầu của ``app/app.py`` qua ``streamlit.testing.v1.AppTest`` (tiến trình mới, bộ nhớ đệm rỗng): gồm
   import, nạp dữ liệu và vẽ trang; rồi một lượt tìm.
3. Thời gian trả lời một truy vấn (``tim``) cho sáu câu chấm tay và vài câu thử (trung vị của 5 lần).
4. Sáu câu chấm tay (``configs/truy_van_cham_tay.csv``): top 10 của T2, L1, H2 trong demo phải trùng top 10 đã
   dùng khi chấm tay lần 1 (``/data/tom_tat/cham_tay/an/top10_lan1.json``, tạo bằng
   ``results/cham_tay/_chuan_bi_cham_tay.py`` theo cấu hình khoá của tập mở rộng). CA2 không có trong file đó.
   Kiểm thêm: truy vấn ngoài từ vựng không ném lỗi.

Ghi ``results/demo/do_demo.json`` (chỉ số đo, mã truy vấn, số DOI trùng; không có văn bản).
Chạy: ``docker compose run --rm lab python results/demo/_do_demo.py``.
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
CAU_THU = ["latent semantic indexing for document retrieval", "zebra giraffe savannah", "the of and 2024"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--thu-muc", default=os.path.join(dm.THU_MUC_DEMO, dm.TAP_MAC_DINH))
    ap.add_argument("--lan", type=int, default=3)
    ap.add_argument("--ra", default="results/demo/do_demo.json")
    ap.add_argument("--ghi-chu-may", default="")
    a = ap.parse_args()
    t_import = time.perf_counter() - T_BAT_DAU
    ra = {"thu_muc": a.thu_muc, "ghi_chu_may": a.ghi_chu_may, "thoi_gian_import_src_demo_s": round(t_import, 2)}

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

    # 5. Số đo mở demo bằng compose (results/demo/_do_mo_demo.sh, mỗi lần một dòng) và thời gian tới khi trang có
    #    dữ liệu (mở bằng trình duyệt, bấm giờ tay bằng performance.now() của trang). Bộ đệm hệ điều hành ấm.
    def doc_jsonl(duong):
        if not os.path.exists(duong):
            return []
        with open(duong, encoding="utf8") as g:
            return [json.loads(x) for x in g if x.strip()]
    compose = doc_jsonl("results/demo/mo_demo.jsonl")
    # Ghép theo số `lan` (dòng ghi trước 19/12 15:30 không có thoi_diem; từ nay ghi bằng `_do_mo_demo.sh trang`).
    trang = {x["lan"]: x["trang_co_du_lieu_ms"] for x in doc_jsonl("results/demo/mo_demo_trinh_duyet.jsonl")}
    for x in compose:
        x["trang_co_du_lieu_ms"] = trang.get(x["lan"])
        x["tong_mo_s"] = (round((x["health_ms"] + trang[x["lan"]]) / 1000, 1)
                          if x["lan"] in trang and x["health_ms"] is not None else None)
    ra["mo_demo_compose"] = {"lan": compose, "bo_dem_he_dieu_hanh": "ấm; lần mở nguội chưa đo",
                             "cach_do": "health_ms: từ `docker compose --profile demo up -d demo` đến khi "
                                        "/_stcore/health trả lời; nap_du_lieu_s: dòng DEMO_NAP_S trong log app; "
                                        "trang_co_du_lieu_ms: mở bằng trình duyệt, bấm giờ tay (performance.now "
                                        "khi trang hiện dòng 'Nạp dữ liệu'); tong_mo_s = health + trang",
                             "muc_tieu_s": 10}
    os.makedirs(os.path.dirname(a.ra), exist_ok=True)
    with open(a.ra, "w", encoding="utf-8", newline="\n") as g:
        json.dump(ra, g, ensure_ascii=False, indent=1)
        g.write("\n")
    print(json.dumps(ra, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
