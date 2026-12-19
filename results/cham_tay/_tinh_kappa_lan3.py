"""Kappa trọng số bậc hai cho lần chấm thứ ba của 30 cặp (đề cương 5.4), so với lần đầu và lần chấm lại thứ hai.

Đọc (ngoài repo, /data/tom_tat/cham_tay/): ``cham_tay_lan1.csv``, ``cham_lai/an/anh_xa_cham_lai.csv``,
``cham_lai/nhan_cham_lai_30.csv`` (lần 2) và ``cham_lai/nhan_cham_lai_30_lan3.json`` (lần 3: khoá ``cap``, mỗi phần
tử có ``stt_lai`` và ``nhan``). Ghi vào repo ``results/cham_tay/nhan_cham_lai.csv`` (thêm cột ``nhan_lan3``) và
``results/cham_tay/kappa_cham_lai_lan3.json``.

Chạy: docker compose run --rm lab python results/cham_tay/_tinh_kappa_lan3.py "<ghi chú về khoảng cách>"
"""
from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _tinh_kappa import doc_csv_cham_anh_xa, doc_nhan_cham_lai  # noqa: E402
from src.cham_tay import THANG, doc_nhan, kappa_bac_hai  # noqa: E402

THU_MUC = "/data/tom_tat/cham_tay"
DAY = os.path.dirname(__file__)


def doc_lan3(duong: str) -> dict[int, int]:
    with open(duong, encoding="utf-8-sig") as g:
        cap = json.load(g)["cap"]
    ra = {}
    for c in cap:
        v, s = c.get("nhan"), int(c["stt_lai"])
        if type(v) is not int or v not in THANG:
            raise SystemExit(f"stt_lai {s}: nhãn {v!r} không hợp lệ (phải là số nguyên 0, 1 hoặc 2)")
        if s in ra:
            raise SystemExit(f"stt_lai {s} lặp lại trong file lần 3")
        ra[s] = v
    return ra


def so_sanh(a: list[int], b: list[int]) -> dict:
    trung = sum(x == y for x, y in zip(a, b))
    return {"kappa_bac_hai": round(kappa_bac_hai(a, b), 4), "trung_khop": trung,
            "ti_le_trung": round(trung / len(a), 4),
            "lech_theo_muc": {str(d): sum(abs(x - y) == d for x, y in zip(a, b)) for d in range(len(THANG))},
            "sau_cao_hon": sum(y > x for x, y in zip(a, b)), "sau_thap_hon": sum(y < x for x, y in zip(a, b)),
            "bang": {f"{i}->{j}": sum(1 for x, y in zip(a, b) if x == i and y == j) for i in THANG for j in THANG}}


def main() -> None:
    ghi_chu = sys.argv[1] if len(sys.argv) > 1 else ""
    lan1 = doc_nhan(os.path.join(THU_MUC, "cham_tay_lan1.csv"))
    lan2 = doc_nhan_cham_lai(os.path.join(THU_MUC, "cham_lai", "nhan_cham_lai_30.csv"))
    lan3 = doc_lan3(os.path.join(THU_MUC, "cham_lai", "nhan_cham_lai_30_lan3.json"))
    ax = doc_csv_cham_anh_xa(os.path.join(THU_MUC, "cham_lai", "an", "anh_xa_cham_lai.csv"))
    if not (set(lan2) == set(lan3) == set(ax)):
        raise SystemExit("số cặp của lần 2, lần 3 và ánh xạ không khớp")
    dong = []
    for s in sorted(ax):
        r = ax[s]
        dong.append({"ma_truy_van": r["ma_truy_van"], "doi": r["doi"], "nhan_lan1": lan1[r["stt_lan1"]],
                     "nhan_lan2": lan2[s], "nhan_lan3": lan3[s]})
    dong.sort(key=lambda d: (d["ma_truy_van"], d["doi"]))
    a1 = [d["nhan_lan1"] for d in dong]
    a2 = [d["nhan_lan2"] for d in dong]
    a3 = [d["nhan_lan3"] for d in dong]
    ket_qua = {"so_cap": len(dong), "lan1_lan3": so_sanh(a1, a3), "lan2_lan3": so_sanh(a2, a3),
               "phan_bo_lan3": {str(i): a3.count(i) for i in THANG}, "khoang_cach_hai_lan": ghi_chu}
    with open(os.path.join(DAY, "nhan_cham_lai.csv"), "w", encoding="utf-8", newline="") as g:
        w = csv.DictWriter(g, fieldnames=["ma_truy_van", "doi", "nhan_lan1", "nhan_lan2", "nhan_lan3"])
        w.writeheader()
        w.writerows(dong)
    with open(os.path.join(DAY, "kappa_cham_lai_lan3.json"), "w", encoding="utf-8") as g:
        json.dump(ket_qua, g, ensure_ascii=False, indent=1)
    print(json.dumps(ket_qua, ensure_ascii=False))


if __name__ == "__main__":
    main()
