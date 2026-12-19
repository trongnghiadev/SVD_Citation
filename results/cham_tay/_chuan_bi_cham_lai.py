"""Chuẩn bị lần chấm lại 30 cặp (đề cương 5.4; configs/khoa.json -> cham_tay.cham_lai).

Rút 30 cặp bằng ``default_rng(20260111).choice(n, 30, replace=False)`` trên danh sách 103 cặp đã sắp theo
(mã truy vấn, DOI), dùng ``src.cham_tay.rut_cham_lai``. Ghi ra ngoài repo, trong ``/data/tom_tat/cham_tay/cham_lai/``:

- ``cham_lai_30.csv``: stt_lai, mã truy vấn, câu truy vấn, tiêu đề, tóm tắt, cột ``nhan`` trống. Không có nhãn
  hay ghi chú của lần đầu.
- ``cham_lai_30.html``: cùng nội dung, mỗi cặp có ô chọn 0/1/2; tiến độ lưu trong trình duyệt; nút tải về
  ``nhan_cham_lai_30.csv`` (stt_lai, nhan).
- ``an/anh_xa_cham_lai.csv``: stt_lai -> stt lần đầu, mã truy vấn, DOI. Không mở khi chấm.

Nếu có ``cham_lai/ban_dich_vi.json`` (câu truy vấn và tiêu đề dịch sang tiếng Việt, kèm tóm tắt ngắn tiếng
Việt, chỉ để đọc cho nhanh) thì trang HTML hiện thêm các dòng đó dưới bản gốc. Chạy với ``--chi_html`` để chỉ
dựng lại trang HTML (giữ nguyên CSV và ánh xạ; tiến độ đã chấm trong trình duyệt vẫn còn vì gắn theo stt_lai).

Script không ghi đè file đã có. Repo chỉ giữ thống kê và SHA-256 (``results/cham_tay/chuan_bi_cham_lai.json``).

Chạy: docker compose run --rm lab python results/cham_tay/_chuan_bi_cham_lai.py
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.cham_tay import doc_csv_cham, rut_cham_lai  # noqa: E402

THU_MUC = "/data/tom_tat/cham_tay"
RA = os.path.join(THU_MUC, "cham_lai")
KHOA = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "khoa.json")
JSON_RA = os.path.join(os.path.dirname(__file__), "chuan_bi_cham_lai.json")


def sha(duong: str) -> str:
    with open(duong, "rb") as g:
        return hashlib.sha256(g.read()).hexdigest()


def trang_html(cap: list[dict], vi: dict | None = None) -> str:
    vi = vi or {"truy_van": {}, "cap": {}}
    dong = []
    for c in cap:
        tv_vi = vi["truy_van"].get(c["ma_truy_van"])
        td_vi, tt_vi = vi["cap"].get(str(c["stt_lai"]), (None, None))
        them_tv = f' <span class="vi">({html.escape(tv_vi)})</span>' if tv_vi else ""
        them_td = f'<div class="vi">{html.escape(td_vi)}</div>' if td_vi else ""
        them_tt = f'<div class="vi tt">Tóm tắt ngắn: {html.escape(tt_vi)}</div>' if tt_vi else ""
        o = "".join(
            f'<label><input type="radio" name="n{c["stt_lai"]}" value="{v}"> {v}</label>' for v in (0, 1, 2))
        dong.append(
            f'<div class="cap" data-stt="{c["stt_lai"]}"><div class="dau">#{c["stt_lai"]} · '
            f'<b>{html.escape(c["ma_truy_van"])}</b>: {html.escape(c["truy_van"])}{them_tv}</div>'
            f'<div class="td">{html.escape(c["tieu_de"])}</div>{them_td}<div class="tt">{html.escape(c["tom_tat"])}</div>'
            f'{them_tt}'
            f'<div class="chon">{o}</div></div>')
    return """<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Chấm lại 30 cặp</title>
<style>body{font-family:system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;line-height:1.45}
.cap{border:1px solid #ccc;border-radius:6px;padding:.8em 1em;margin:1em 0}.cap.xong{border-color:#2a7}
.dau{color:#555;font-size:.9em}.td{font-weight:600;margin:.4em 0}.tt{font-size:.95em}
.vi{color:#1a5fb4;font-style:italic;margin:.2em 0}.chon{margin-top:.6em}.chon label{margin-right:1.5em;cursor:pointer}
#thanh{position:sticky;top:0;background:#fff;padding:.6em 0;border-bottom:1px solid #ddd}</style></head><body>
<h1>Chấm lại 30 cặp</h1>
<p>Thang: <b>0</b> không liên quan; <b>1</b> liên quan một phần (cùng lĩnh vực hoặc chỉ chạm một ý);
<b>2</b> rất liên quan (đúng chủ đề, đáng đọc ngay). Chỉ dựa vào câu truy vấn, tiêu đề và tóm tắt.
Không xem nhãn lần đầu.</p>
<p><i style="color:#1a5fb4">Dòng chữ xanh nghiêng là bản dịch tiêu đề và tóm tắt ngắn tiếng Việt, chỉ để đọc cho nhanh;
khi phân vân thì dựa vào tiêu đề và tóm tắt gốc.</i></p>
<div id="thanh">Đã chấm <span id="dem">0</span>/30 · <button id="tai">Tải nhan_cham_lai_30.csv</button></div>
""" + "\n".join(dong) + """
<script>
const KHOA="cham_lai_30_nhan";let nhan=JSON.parse(localStorage.getItem(KHOA)||"{}");
function cap_nhat(){let d=0;document.querySelectorAll(".cap").forEach(e=>{const s=e.dataset.stt;
 if(nhan[s]!==undefined){d++;e.classList.add("xong");const r=e.querySelector(`input[value="${nhan[s]}"]`);if(r)r.checked=true;}});
 document.getElementById("dem").textContent=d;}
document.querySelectorAll("input[type=radio]").forEach(r=>r.addEventListener("change",e=>{
 nhan[e.target.name.slice(1)]=e.target.value;localStorage.setItem(KHOA,JSON.stringify(nhan));cap_nhat();}));
document.getElementById("tai").onclick=()=>{const ds=[...document.querySelectorAll(".cap")].map(e=>e.dataset.stt);
 const thieu=ds.filter(s=>nhan[s]===undefined);if(thieu.length&&!confirm("Còn "+thieu.length+" cặp chưa chấm. Vẫn tải?"))return;
 const csv="\\ufeffstt_lai,nhan\\n"+ds.map(s=>s+","+(nhan[s]??"")).join("\\n")+"\\n";
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
 a.download="nhan_cham_lai_30.csv";a.click();};
cap_nhat();
</script></body></html>
"""


def main() -> None:
    chi_html = "--chi_html" in sys.argv[1:]
    with open(KHOA, encoding="utf-8") as g:
        cl = json.load(g)["cham_tay"]["cham_lai"]
    so_cap, seed = int(cl["so_cap"]), int(cl["seed"])

    anh_xa = os.path.join(THU_MUC, "an", "anh_xa_lan1.csv")
    file_lan1 = os.path.join(THU_MUC, "cham_tay_lan1.csv")
    van_ban = {int(r["stt"]): r for r in doc_csv_cham(file_lan1)}
    with open(anh_xa, encoding="utf-8-sig", newline="") as g:
        cap = [{"stt": int(r["stt"]), "ma_truy_van": r["ma_truy_van"], "doi": r["doi"]} for r in csv.DictReader(g)]
    cap_sap = sorted(cap, key=lambda r: (r["ma_truy_van"], r["doi"]))
    chon = rut_cham_lai(cap_sap, so_cap, seed)

    ra = []
    for i, c in enumerate(chon, 1):
        v = van_ban[c["stt"]]
        assert v["ma_truy_van"] == c["ma_truy_van"]
        ra.append({"stt_lai": i, "stt_lan1": c["stt"], "ma_truy_van": c["ma_truy_van"], "doi": c["doi"],
                   "truy_van": v["truy_van"], "tieu_de": v["tieu_de"], "tom_tat": v["tom_tat"]})

    f_vi = os.path.join(RA, "ban_dich_vi.json")
    vi = None
    if os.path.exists(f_vi):
        with open(f_vi, encoding="utf-8") as g:
            vi = json.load(g)
    if chi_html:
        f_html = os.path.join(RA, "cham_lai_30.html")
        with open(f_html, "w", encoding="utf-8") as g:
            g.write(trang_html(ra, vi))
        with open(JSON_RA, encoding="utf-8") as g:
            tom = json.load(g)
        tom["file_ngoai_repo"]["cham_lai/cham_lai_30.html"] = sha(f_html)
        if vi is not None:
            tom["file_ngoai_repo"]["cham_lai/ban_dich_vi.json"] = sha(f_vi)
        with open(JSON_RA, "w", encoding="utf-8") as g:
            json.dump(tom, g, ensure_ascii=False, indent=1)
        print("Đã dựng lại", f_html)
        return

    os.makedirs(os.path.join(RA, "an"), exist_ok=True)
    f_csv = os.path.join(RA, "cham_lai_30.csv")
    f_html = os.path.join(RA, "cham_lai_30.html")
    f_ax = os.path.join(RA, "an", "anh_xa_cham_lai.csv")
    for f in (f_csv, f_html, f_ax):
        if os.path.exists(f):
            raise SystemExit(f"Đã có {f}; không ghi đè.")
    with open(f_csv, "w", encoding="utf-8-sig", newline="") as g:
        w = csv.writer(g)
        w.writerow(["stt_lai", "ma_truy_van", "truy_van", "tieu_de", "tom_tat", "nhan"])
        for r in ra:
            w.writerow([r["stt_lai"], r["ma_truy_van"], r["truy_van"], r["tieu_de"], r["tom_tat"], ""])
    with open(f_html, "w", encoding="utf-8") as g:
        g.write(trang_html(ra, vi))
    with open(f_ax, "w", encoding="utf-8-sig", newline="") as g:
        w = csv.writer(g)
        w.writerow(["stt_lai", "stt_lan1", "ma_truy_van", "doi"])
        for r in ra:
            w.writerow([r["stt_lai"], r["stt_lan1"], r["ma_truy_van"], r["doi"]])

    theo_tv: dict[str, int] = {}
    for r in ra:
        theo_tv[r["ma_truy_van"]] = theo_tv.get(r["ma_truy_van"], 0) + 1
    tom = {"nguon": "configs/khoa.json -> cham_tay.cham_lai", "so_cap": so_cap, "seed": seed,
           "so_cap_lan1": len(cap), "so_cap_theo_truy_van": dict(sorted(theo_tv.items())),
           "file_ngoai_repo": {"cham_lai/cham_lai_30.csv": sha(f_csv), "cham_lai/cham_lai_30.html": sha(f_html),
                               "cham_lai/an/anh_xa_cham_lai.csv": sha(f_ax)}}
    with open(JSON_RA, "w", encoding="utf-8") as g:
        json.dump(tom, g, ensure_ascii=False, indent=1)
    print(json.dumps(tom, ensure_ascii=False))


if __name__ == "__main__":
    main()
