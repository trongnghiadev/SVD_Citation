"""Kiểm tra src/data.py trên dữ liệu giả nhỏ: phễu, 5 quy tắc tạo tập, tách truy vấn, ghi file."""
import csv
import json
import os

import pytest

import src.data as dt
from src.data import (Bai, bai_chua_hoi_crossref, doc_doi_da_hoi_crossref, ghi_truy_van, kho_tai_lieu,
                      kiem_tra_giao_thuc, pheu_loc, sha256, so_truy_van, tach_truy_van, tao_hai_tap, tao_tap,
                      thap_ky, ti_le_co_tom_tat)

TIEU_DE = "Effect of {} on the growth of cells number {}"


def _docs_va_tom_tat(kich_thuoc: dict[str, tuple[int, int]], bat_dau: int = 0):
    """``kich_thuoc = {tạp chí: (số bài, số bài có tóm tắt ≥ 20 từ)}`` -> (docs, so_tu)."""
    docs, so_tu, i = {}, {}, bat_dau
    for tc, (n, co) in kich_thuoc.items():
        for j in range(n):
            d = f"10.1/{tc.replace(' ', '_')}.{i}"
            docs[d] = [3, TIEU_DE.format(tc, i), tc, str(1950 + i % 70), 0]
            so_tu[d] = 150 if j < co else (10 if j % 2 else 0)
            i += 1
    return docs, so_tu


def _bai(kich_thuoc: dict[str, int]) -> list[Bai]:
    """Danh sách bài đã có tóm tắt: ``{tạp chí: số bài}``."""
    ra, i = [], 0
    for tc, n in kich_thuoc.items():
        for _ in range(n):
            ra.append(Bai(f"10.9/{i:06d}", f"title {i}", tc, "2000", 100))
            i += 1
    return ra


# ---------------------------------------------------------------------------
# Phễu lọc (mục 3.2) và quy tắc 2
# ---------------------------------------------------------------------------


def test_pheu_loc_tung_buoc():
    docs = {
        "a": [3, "A long enough title here", "J One", "2001", 0],
        "b": [2, "Book chapter with long title", "J One", "2001", 0],          # không phải bài tạp chí
        "c": [3, "", "J One", "2001", 0],                                       # không có tiêu đề
        "d": [3, "Title without any journal name", "", "2001", 0],             # không có tên tạp chí
        "e": [3, "Editorial board", "J One", "2001", 0],                        # dưới 4 từ
        "f": [3, "A LONG ENOUGH TITLE HERE", "J Two", "2002", 0],               # trùng tiêu đề với "a"
        "g": [3, "Some other article about cells", "Nature", "2003", 0],        # nguồn đa ngành
        "h": [3, "Some third article about cells", "J Two", "2004", 0],         # tóm tắt ngắn
    }
    so_tu = {"a": 25, "f": 100, "g": 100, "h": 19}
    truoc, co, buoc = pheu_loc(docs, so_tu)
    assert [b["so_bai"] for b in buoc] == [8, 7, 5, 4, 3, 2, 1]
    assert [b.doi for b in truoc] == ["a", "h"]        # "f" bị khử trùng: giữ bài gặp trước
    assert [b.doi for b in co] == ["a"]                # đúng ngưỡng 20 từ, 19 từ bị loại
    assert buoc[-1]["so_tap_chi"] == 1


def test_dem_bai_sau_khi_loc_tom_tat():
    """Quy tắc 2: tạp chí có 100 bài nhưng chỉ 60 bài có tóm tắt thì KHÔNG vào tập chính (80)."""
    kt = {f"Journal {k}": (90, 90) for k in range(50)}
    kt["Journal Thieu"] = (100, 60)
    docs, so_tu = _docs_va_tom_tat(kt)
    _, co, _ = pheu_loc(docs, so_tu)
    hai = tao_hai_tap(co)
    assert "Journal Thieu" not in {b.tap_chi for b in hai["chinh"]["bai"]}
    assert "Journal Thieu" in {b.tap_chi for b in hai["mo_rong"]["bai"]}
    assert not hai["chinh"]["ha_nguong"]


# ---------------------------------------------------------------------------
# Quy tắc 3: ngưỡng và hạ ngưỡng
# ---------------------------------------------------------------------------


def test_nguong_80_va_20():
    bai = _bai({**{f"A{k}": 90 for k in range(50)}, "B": 79, "C": 20, "D": 19})
    hai = tao_hai_tap(bai)
    assert hai["chinh"]["nguong"] == 80 and not hai["chinh"]["ha_nguong"]
    assert {b.tap_chi for b in hai["chinh"]["bai"]} == {f"A{k}" for k in range(50)}
    assert {"B", "C"} <= {b.tap_chi for b in hai["mo_rong"]["bai"]}
    assert "D" not in {b.tap_chi for b in hai["mo_rong"]["bai"]}


def test_ha_nguong_khi_duoi_4000_bai():
    bai = _bai({**{f"A{k}": 85 for k in range(40)}, "B": 60, "C": 49})   # 3.400 bài, 40 tạp chí
    hai = tao_hai_tap(bai)
    assert hai["chinh"]["ha_nguong"] and hai["chinh"]["nguong"] == 50
    tc = {b.tap_chi for b in hai["chinh"]["bai"]}
    assert "B" in tc and "C" not in tc


def test_ha_nguong_khi_duoi_30_tap_chi():
    bai = _bai({**{f"A{k}": 200 for k in range(25)}, "B": 55})            # 5.000 bài, 25 tạp chí
    hai = tao_hai_tap(bai)
    assert hai["chinh"]["ha_nguong"] and "B" in {b.tap_chi for b in hai["chinh"]["bai"]}


def test_khong_ha_nguong_khi_vua_du():
    bai = _bai({f"A{k}": 134 for k in range(30)})                          # 4.020 bài, 30 tạp chí
    assert not tao_hai_tap(bai)["chinh"]["ha_nguong"]


# ---------------------------------------------------------------------------
# Quy tắc 4 và 5: tách truy vấn
# ---------------------------------------------------------------------------


def test_so_truy_van():
    assert so_truy_van(7999) == 500
    assert so_truy_van(8000) == 1000


@pytest.fixture(scope="module")
def hai_tap_lon():
    # tập chính: 60 tạp chí x 150 = 9.000 bài (1.000 truy vấn); mở rộng thêm 300 tạp chí x 25
    bai = _bai({**{f"A{k}": 150 for k in range(60)}, **{f"B{k}": 25 for k in range(300)}})
    return tao_hai_tap(bai)


def test_tach_truy_van_dung_giao_thuc(hai_tap_lon):
    tap_chinh = sorted(b.doi for b in hai_tap_lon["chinh"]["bai"])
    tham_do = set(tap_chinh[::7])                       # khoảng 1.300 DOI "đã dùng khi thăm dò"
    q = tach_truy_van(hai_tap_lon, tham_do)
    for t in ("chinh", "mo_rong"):
        assert len(q[t]["phat_trien"]) == 1000 and len(q[t]["kiem_thu"]) == 1000
        assert not set(q[t]["kiem_thu"]) & tham_do                         # truy vấn cũ không vào kiểm thử
        assert not set(q[t]["kiem_thu"]) & set(q[t]["phat_trien"])         # dev và test không giao nhau
    # phát triển của tập này không làm kiểm thử ở tập kia
    assert not set(q["mo_rong"]["kiem_thu"]) & set(q["chinh"]["phat_trien"])
    assert not set(q["chinh"]["kiem_thu"]) & set(q["mo_rong"]["phat_trien"])
    assert not set(q["chinh"]["kiem_thu"]) & set(q["mo_rong"]["kiem_thu"])
    kt = kiem_tra_giao_thuc(hai_tap_lon, q, tham_do)
    for t in ("chinh", "mo_rong"):
        kho = {b.doi for b in kho_tai_lieu(hai_tap_lon[t]["bai"], q[t])}
        assert not kho & (set(q[t]["phat_trien"]) | set(q[t]["kiem_thu"]))   # truy vấn nằm ngoài kho
        assert kt[t]["so_kho"] == len(hai_tap_lon[t]["bai"]) - 2000


def test_tach_truy_van_seed_co_dinh(hai_tap_lon):
    a = tach_truy_van(hai_tap_lon, set())
    b = tach_truy_van({k: {**v, "bai": list(reversed(v["bai"]))} for k, v in hai_tap_lon.items()}, set())
    assert a == b                                      # không phụ thuộc thứ tự bài
    c = tach_truy_van(hai_tap_lon, set(), seed_phat_trien=1)
    assert c["chinh"]["phat_trien"] != a["chinh"]["phat_trien"]


def test_tap_nho_lay_500():
    hai = tao_hai_tap(_bai({f"A{k}": 100 for k in range(50)}))   # 5.000 bài
    q = tach_truy_van(hai, set())
    assert len(q["chinh"]["phat_trien"]) == 500 and len(q["chinh"]["kiem_thu"]) == 500


def test_kiem_tra_giao_thuc_bat_loi(hai_tap_lon):
    q = tach_truy_van(hai_tap_lon, set())
    q["chinh"]["kiem_thu"] = q["chinh"]["kiem_thu"][:-1] + [q["chinh"]["phat_trien"][0]]
    with pytest.raises(AssertionError):
        kiem_tra_giao_thuc(hai_tap_lon, q, set())


def test_thieu_doi_hop_le_thi_bao_loi():
    hai = tao_hai_tap(_bai({f"A{k}": 30 for k in range(30)}))     # 900 bài: không đủ 2 x 500
    with pytest.raises(ValueError):
        tach_truy_van(hai, set())


# ---------------------------------------------------------------------------
# Thống kê và ghi file
# ---------------------------------------------------------------------------


def test_ti_le_chi_tinh_bai_da_hoi():
    bai = [Bai("a", "t", "J", "2001", 30), Bai("b", "t", "J", "2001", 0), Bai("c", "t", "J", "2001", 0)]
    r = ti_le_co_tom_tat(bai, lambda b: b.tap_chi, da_hoi={"a", "b"})
    assert r == [{"nhom": "J", "so_bai": 3, "da_hoi": 2, "co_tom_tat": 1, "ti_le": 0.5}]
    assert ti_le_co_tom_tat(bai, lambda b: b.tap_chi)[0]["ti_le"] == round(1 / 3, 4)


def test_thap_ky():
    assert thap_ky("1987") == "1980–1989"
    assert thap_ky("") == "không rõ" and thap_ky("19xx") == "không rõ"


def test_ghi_truy_van_on_dinh(tmp_path):
    q = {"phat_trien": ["10.1/a", "10.1/b"], "kiem_thu": ["10.1/c"]}
    f = str(tmp_path / "q.csv")
    h1 = ghi_truy_van(f, q)
    raw = open(f, "rb").read()
    assert raw == b"tap,doi\nphat_trien,10.1/a\nphat_trien,10.1/b\nkiem_thu,10.1/c\n"   # LF, không BOM
    assert h1 == sha256(f) == ghi_truy_van(f, q)
    assert not os.path.exists(f + ".tam")


def _ghi_dau_vao(tmp_path, kt, lo_crossref=True, bo_hoi_crossref=()):
    """Ghi dữ liệu giả. Lô Crossref ghi ``dois_hoi`` = mọi bài có tóm tắt dưới 20 từ, trừ ``bo_hoi_crossref``."""
    docs, so_tu = _docs_va_tom_tat(kt)
    (tmp_path / "docs.json").write_text(json.dumps(docs), encoding="utf8")
    with open(tmp_path / "tt.jsonl", "w", encoding="utf8") as g:
        for d, n in so_tu.items():
            if n:
                g.write(json.dumps({"doi": d, "nguon": "openalex", "tom_tat": "x " * n, "so_tu": n}) + "\n")
    for ten in ("openalex", "crossref"):
        os.makedirs(tmp_path / ten)
    (tmp_path / "openalex" / "lo_00000.json").write_text(json.dumps({"lo": 0, "dois": list(docs)}), encoding="utf8")
    if lo_crossref:
        hoi = [d for d in docs if so_tu[d] < 20 and d not in bo_hoi_crossref]
        (tmp_path / "crossref" / "lo_00000.json").write_text(json.dumps({"lo": 0, "dois_hoi": hoi}),
                                                              encoding="utf8")
    (tmp_path / "cu.txt").write_text("# thăm dò\n" + "\n".join(list(docs)[::5]) + "\n", encoding="utf8")
    return docs


def test_tao_tap_tu_dau_den_cuoi(tmp_path):
    kt = {f"Journal {k}": (100, 90) for k in range(45)}
    kt["Nature"] = (200, 200)
    _ghi_dau_vao(tmp_path, kt)
    p = tmp_path
    args = (str(p / "docs.json"), str(p / "tt.jsonl"), str(p / "cu.txt"))
    tk1 = tao_tap(*args, str(p / "tk1"), str(p / "openalex"), str(p / "cfg1"), thu_muc_crossref=str(p / "crossref"))
    tk2 = tao_tap(*args, str(p / "tk2"), str(p / "openalex"), str(p / "cfg2"), thu_muc_crossref=str(p / "crossref"))
    assert tk1["tap"]["chinh"]["so_bai"] == 45 * 90 and tk1["tap"]["chinh"]["so_tap_chi"] == 45
    assert tk1["tap"]["chinh"]["so_truy_van_moi_phan"] == 500
    for t in ("chinh", "mo_rong"):
        assert tk1["truy_van"][t]["sha256"] == tk2["truy_van"][t]["sha256"]   # chạy lại ra y hệt
    cu = {x.strip() for x in open(p / "cu.txt", encoding="utf8") if x.strip() and not x.startswith("#")}
    with open(p / "cfg1" / "truy_van_chinh_v2.csv", encoding="utf8") as g:
        rows = list(csv.DictReader(g))
    assert not {r["doi"] for r in rows if r["tap"] == "kiem_thu"} & cu
    assert os.path.exists(p / "tk1" / "ti_le_theo_tap_chi.csv")
    assert "Nature" not in open(p / "tk1" / "ti_le_theo_tap_chi.csv", encoding="utf8").read()


def test_tu_choi_ghi_khi_chua_du_du_lieu(tmp_path):
    kt = {f"Journal {k}": (100, 90) for k in range(45)}
    _ghi_dau_vao(tmp_path, kt, lo_crossref=False)
    p = tmp_path
    args = (str(p / "docs.json"), str(p / "tt.jsonl"), str(p / "cu.txt"), str(p / "tk"))
    with pytest.raises(SystemExit):                                     # thiếu lô Crossref
        tao_tap(*args, str(p / "openalex"), str(p / "cfg"), thu_muc_crossref=str(p / "crossref"))
    with pytest.raises(SystemExit):                                     # không biết bài nào đã hỏi
        tao_tap(*args, None, str(p / "cfg"))
    assert not os.path.exists(p / "cfg" / "truy_van_chinh_v2.csv")
    tk = tao_tap(*args, str(p / "openalex"), None)                     # chạy thử: chỉ thống kê
    assert "truy_van" not in tk


def test_bai_chua_hoi_crossref_theo_doi(tmp_path):
    bai = [Bai("a", "t", "J", "2001", 30), Bai("b", "t", "J", "2001", 19), Bai("c", "t", "J", "2001", 0)]
    assert bai_chua_hoi_crossref(bai, {"b"}) == ["c"]                 # bài có tóm tắt từ 20 từ không cần hỏi
    assert bai_chua_hoi_crossref(bai, {"b", "c"}) == []
    os.makedirs(tmp_path / "cr")
    (tmp_path / "cr" / "lo_00000.json").write_text(json.dumps({"lo": 0, "dois_hoi": ["b"]}), encoding="utf8")
    (tmp_path / "cr" / "lo_00001.json").write_text(json.dumps({"lo": 1, "dois_hoi": ["c"]}), encoding="utf8")
    (tmp_path / "cr" / "lo_00002.json").write_text(json.dumps({"lo": 2}), encoding="utf8")
    assert doc_doi_da_hoi_crossref(str(tmp_path / "cr")) == {"b", "c"}   # hợp mọi lô


def test_tu_choi_ghi_khi_con_bai_chua_hoi_crossref(tmp_path):
    """Đủ lô Crossref nhưng một bài thiếu tóm tắt chưa nằm trong dois_hoi -> từ chối, nhắc bo-sung-crossref."""
    kt = {f"Journal {k}": (100, 90) for k in range(45)}
    docs, so_tu = _docs_va_tom_tat(kt)
    thieu = next(d for d in docs if so_tu[d] < 20)
    _ghi_dau_vao(tmp_path, kt, bo_hoi_crossref={thieu})
    p = tmp_path
    args = (str(p / "docs.json"), str(p / "tt.jsonl"), str(p / "cu.txt"), str(p / "tk"))
    with pytest.raises(SystemExit, match="bo-sung-crossref"):
        tao_tap(*args, str(p / "openalex"), str(p / "cfg"), thu_muc_crossref=str(p / "crossref"))
    assert not os.path.exists(p / "cfg" / "truy_van_chinh_v2.csv")
    tk = tao_tap(*args, str(p / "openalex"), None, thu_muc_crossref=str(p / "crossref"))   # chỉ thống kê
    assert tk["bai_khong_tom_tat_chua_hoi_crossref"] == 1


def test_nguon_da_nganh_14_nguon():
    ten = {t.lower() for t in dt.NGUON_DA_NGANH}
    assert len(dt.NGUON_DA_NGANH) == 15 and len(ten) == 14            # PLoS ONE = PLOS ONE


def test_ghi_ly_do_ha_nguong():
    bai = _bai({**{f"A{k}": 85 for k in range(40)}, "B": 60})
    assert tao_hai_tap(bai)["chinh"]["o_nguong_80"] == {"so_bai": 3400, "so_tap_chi": 40}
