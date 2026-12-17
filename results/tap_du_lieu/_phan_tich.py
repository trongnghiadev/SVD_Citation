"""Phân tích phụ cho tập chính thức ngày 3 (cùng cách đếm với chay_thu/): ngưỡng 80, tiếng Anh trong từng tập, tỉ lệ theo tạp chí."""
import json, sys
from collections import Counter
sys.path.insert(0, ".")
from src import data as dt
from src.abstracts import dau_hieu_con_sot, doc_tom_tat_sach

docs = dt.doc_ban_ghi(dt.DOCS); so_tu = dt.doc_so_tu_tom_tat(dt.TOM_TAT)
truoc, co, _ = dt.pheu_loc(docs, so_tu)
ra = {}
for ng in (80, 50):
    b = dt.loc_theo_nguong(co, ng); ra[f"nguong_{ng}"] = dt.mo_ta_tap(b)
hai = dt.tao_hai_tap(co)
tt = {r["doi"]: r["tom_tat"] for r in doc_tom_tat_sach(dt.TOM_TAT)}
for t in ("chinh", "mo_rong"):
    bai = hai[t]["bai"]; dem = Counter()
    for b in bai:
        for k in dau_hieu_con_sot(tt[b.doi], b.tap_chi): dem[k] += 1
    ra[f"tu_dong_{t}"] = {k: [v, round(v / len(bai), 4)] for k, v in sorted(dem.items())}
    nkta = Counter(b.tap_chi for b in bai if "nghi_khong_tieng_anh" in dau_hieu_con_sot(tt[b.doi], b.tap_chi))
    ra[f"tap_chi_nhieu_khong_tieng_anh_{t}"] = nkta.most_common(8)
# tỉ lệ có tóm tắt của các tạp chí từng ở tập chính cũ (>= 80 bài, chỉ tiêu đề)
dem_truoc = Counter(b.tap_chi for b in truoc)
tl = {r["nhom"]: r for r in dt.ti_le_co_tom_tat(truoc, lambda b: b.tap_chi)}
cu = sorted((tl[j]["ti_le"], j, tl[j]["so_bai"]) for j, n in dem_truoc.items() if n >= 80)
ra["tap_chinh_cu"] = {"so_tap_chi": len(cu), "ti_le_trung_vi": cu[len(cu) // 2][0],
                      "thap_nhat": cu[:6], "cao_nhat": cu[-6:],
                      "con_tu_80_sau_loc": sum(1 for r, j, n in cu if r * n >= 80)}
print(json.dumps(ra, ensure_ascii=False, indent=1))
