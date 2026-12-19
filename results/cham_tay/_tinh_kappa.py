"""Tính kappa trọng số bậc hai giữa lần chấm đầu và lần chấm lại 30 cặp (đề cương 5.4).

Đọc (ngoài repo, /data/tom_tat/cham_tay/): ``cham_tay_lan1.csv`` (nhãn lần đầu theo stt),
``cham_lai/an/anh_xa_cham_lai.csv`` (stt_lai -> stt lần đầu, mã truy vấn, DOI) và
``cham_lai/nhan_cham_lai_30.csv`` (stt_lai, nhan). Ghi vào repo ``results/cham_tay/nhan_cham_lai.csv``
(mã truy vấn, DOI, nhãn hai lần; không có văn bản) và ``results/cham_tay/kappa_cham_lai.json``.

Chạy: docker compose run --rm lab python results/cham_tay/_tinh_kappa.py "<ghi chú về khoảng cách hai lần chấm>"
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.cham_tay import THANG, doc_nhan, kappa_bac_hai  # noqa: E402

THU_MUC = "/data/tom_tat/cham_tay"
DAY = os.path.dirname(__file__)


def main() -> None:
    ghi_chu = sys.argv[1] if len(sys.argv) > 1 else ""
    lan1 = doc_nhan(os.path.join(THU_MUC, "cham_tay_lan1.csv"))
    lan2 = doc_nhan_cham_lai(os.path.join(THU_MUC, "cham_lai", "nhan_cham_lai_30.csv"))
    ax = doc_csv_cham_anh_xa(os.path.join(THU_MUC, "cham_lai", "an", "anh_xa_cham_lai.csv"))
    if set(lan2) != set(ax):
        raise SystemExit(f"File chấm lại có {len(lan2)} cặp, ánh xạ có {len(ax)} cặp; không khớp")

    dong, a, b = [], [], []
    for s in sorted(ax):
        r = ax[s]
        n1, n2 = lan1[r["stt_lan1"]], lan2[s]
        a.append(n1)
        b.append(n2)
        dong.append({"ma_truy_van": r["ma_truy_van"], "doi": r["doi"], "nhan_lan1": n1, "nhan_lan2": n2})
    dong.sort(key=lambda d: (d["ma_truy_van"], d["doi"]))

    k = kappa_bac_hai(a, b)
    trung = sum(x == y for x, y in zip(a, b))
    bang = {f"{i}->{j}": sum(1 for x, y in zip(a, b) if x == i and y == j) for i in THANG for j in THANG}
    lech = Counter(abs(x - y) for x, y in zip(a, b))
    ket_qua = {
        "so_cap": len(a), "kappa_bac_hai": round(k, 4), "trung_khop": trung, "ti_le_trung": round(trung / len(a), 4),
        "lech_theo_muc": {str(d): lech.get(d, 0) for d in range(len(THANG))},
        "bang_lan1_lan2": bang,
        "phan_bo_lan1": {str(i): a.count(i) for i in THANG}, "phan_bo_lan2": {str(i): b.count(i) for i in THANG},
        "khoang_cach_hai_lan": ghi_chu,
    }
    with open(os.path.join(DAY, "nhan_cham_lai.csv"), "w", encoding="utf-8", newline="") as g:
        w = csv.DictWriter(g, fieldnames=["ma_truy_van", "doi", "nhan_lan1", "nhan_lan2"])
        w.writeheader()
        w.writerows(dong)
    with open(os.path.join(DAY, "kappa_cham_lai.json"), "w", encoding="utf-8") as g:
        json.dump(ket_qua, g, ensure_ascii=False, indent=1)
    print(json.dumps(ket_qua, ensure_ascii=False))


def doc_nhan_cham_lai(duong: str) -> dict[int, int]:
    """File tải từ trang HTML: ``stt_lai,nhan``; nhãn phải là 0, 1 hoặc 2, không ô trống."""
    with open(duong, encoding="utf-8-sig", newline="") as g:
        hang = list(csv.DictReader(g))
    ra = {}
    for r in hang:
        v = (r.get("nhan") or "").strip()
        if v not in {str(t) for t in THANG}:
            raise SystemExit(f"stt_lai {r.get('stt_lai')}: nhãn '{v}' không hợp lệ")
        ra[int(r["stt_lai"])] = int(v)
    return ra


def doc_csv_cham_anh_xa(duong: str) -> dict[int, dict]:
    with open(duong, encoding="utf-8-sig", newline="") as g:
        return {int(r["stt_lai"]): {"stt_lan1": int(r["stt_lan1"]), "ma_truy_van": r["ma_truy_van"], "doi": r["doi"]}
                for r in csv.DictReader(g)}


if __name__ == "__main__":
    main()
