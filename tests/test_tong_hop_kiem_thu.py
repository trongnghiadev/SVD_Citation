"""Kiểm tra ``results/kiem_thu/_tong_hop_kiem_thu.py``: thống kê viết riêng, đối chiếu csv với json, làm tròn, và hai
ràng buộc của tập kiểm thử: script không gọi mã chấm, không ghi vào thư mục số gốc."""
import ast
import copy
import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src import evaluation as ev

GOC = Path(__file__).resolve().parent.parent
SCRIPT = GOC / "results/kiem_thu/_tong_hop_kiem_thu.py"
SO_GOC = GOC / "results/kiem_thu/kiem_thu"
E1, P1 = ("T2_co_dinh", "L1_chon", "L1_k100", "H2_co_dinh"), ("T1", "T2_co_dinh", "L1_co_dinh", "L1_k100", "H2_co_dinh")
CHE_DO = ("tieu_de", "tieu_de_tom_tat")


def _nap(duong=SCRIPT):
    spec = importlib.util.spec_from_file_location(duong.stem, duong)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m = _nap()
dem_kho = _nap(GOC / "results/kiem_thu/_dem_kho_chung.py")


def _bam(thu_muc):
    return {f.name: (hashlib.sha256(f.read_bytes()).hexdigest(), f.stat().st_mtime_ns) for f in thu_muc.iterdir()}


# ---------------------------------------------------------------------- dữ liệu nhỏ tự tạo

DG = {"bootstrap": {"so_lan": 400, "seed": 7, "muc": 0.95}, "hoan_vi": {"so_lan": 400, "seed": 7}, "muc_y_nghia": 0.05,
      "dieu_kien_H3": {"nguong": -0.005},
      "holm": {"cap_chinh": [{"cap": "T2 − T1", "chi_so": "nDCG@10"}, {"cap": "T2 − L1", "chi_so": "nDCG@10"},
                             {"cap": "H2 − T2", "chi_so": "R@100"}, {"cap": "H2 − H1", "chi_so": "nDCG@10"}],
               "cap_bo_tro_hieu_chinh_rieng": [{"cap": "CA1 − L1", "chi_so": "nDCG@10"}, {"cap": "CA2 − T2", "chi_so": "R@100"}]}}


@pytest.fixture(scope="module")
def nho(tmp_path_factory):
    """csv và json nhỏ theo đúng dạng script chấm ghi: csv 6 chữ số có nghĩa, json 4 chữ số và số đầy đủ của 6 cặp."""
    rng = np.random.default_rng(1)
    nhan = [f"tc{i % 9}" for i in range(45)]
    cot = [*m.MA, "T3", *(f"{x}|{cd}" for cd in CHE_DO for x in E1), *(f"P1_{x}" for x in P1)]
    muc = {"T1": 0.1, "H2": 0.45, "CA1": 0.6, "CA2": 0.6}
    cs = {x: {c: np.clip(muc.get(x, 0.3) + 0.2 * rng.random(45), 0, 1) for c in ev.TEN_CHI_SO} for x in cot}
    day_du = {**cs, "L1_k100": cs["L1"], "L1_kH2": cs["L1"]}

    def r4(x):
        return round(float(x), 4)

    def ss(d):
        so = ev.so_sanh(d, {c: np.zeros(45) for c in d}, nhan, 400, 7)
        return so, {c: {"chenh": r4(v["chenh"]), "ci_cum": [r4(v["ci_cum"]["duoi"]), r4(v["ci_cum"]["tren"])],
                        "p_hoan_vi_cum": r4(v["hoan_vi"]["p"])} for c, v in so.items()}

    def tru(a, b):
        return {c: day_du[a][c] - day_du[b][c] for c in ev.TEN_CHI_SO}

    def tb(x):
        return {c: r4(v.mean()) for c, v in day_du[x].items()}

    duoi = ss(tru("H2", "T2"))[0]["nDCG@10"]["ci_cum"]["duoi"]
    tk = {"dieu_kien_H3": {"can_duoi_ci_H2_tru_T2_nDCG@10": duoi, "nguong": -0.005, "dat": duoi > -0.005}, "bao_rieng": {}}
    for ho, khai in (("ho_chinh", "cap_chinh"), ("ho_bo_tro", "cap_bo_tro_hieu_chinh_rieng")):
        cap = []
        for x in DG["holm"][khai]:
            so, tom = ss(tru(*x["cap"].split(" − ")))
            v = so[x["chi_so"]]
            cap.append({**x, "so_sanh": tom, "p_tho": v["hoan_vi"]["p"],
                        "ket_luan": {"chenh_day_du": v["chenh"], "ci_cum_day_du": [v["ci_cum"]["duoi"], v["ci_cum"]["tren"]]}})
        for x, p in zip(cap, ev.holm([x["p_tho"] for x in cap])):
            x["p_holm"] = float(p)
            c = x["ket_luan"]["chenh_day_du"]
            x["ket_luan"]["ket_luan"] = ("chưa đủ bằng chứng" if p > 0.05 else "đạt" if c > 0 else "ngược giả thuyết")
        tk[ho] = {"cap": cap}
    br = tk["bao_rieng"]
    for cap in ("T3 − T2", "H3 − T2", "L2 − L1"):
        br[cap] = ss(tru(*cap.split(" − ")))[1]
    for x in E1:
        br[f"E1 {x}: tom_tat_tru_tieu_de"] = ss(tru(f"{x}|tieu_de_tom_tat", f"{x}|tieu_de"))[1]
    for x in ("L1_chon", "L1_k100"):
        a, b = (tru(f"T2_co_dinh|{cd}", f"{x}|{cd}") for cd in CHE_DO)
        br[f"E1 H2c: (T2_co_dinh - {x})_tieu_de - (T2_co_dinh - {x})_tom_tat"] = ss({c: a[c] - b[c] for c in a})[1]
    br["P1 khong_stem_tru_stem"] = {x: ss(tru(f"P1_{x}", g))[1] for x, g in m.P1.items()}
    r = {x: tb(x) for x in (*m.MA, "T3", "L1_k100", "L1_kH2")}
    r |= {"E1": {cd: {x: tb(f"{x}|{cd}") for x in E1} for cd in CHE_DO}, "P1": {x: tb(f"P1_{x}") for x in P1}, "thong_ke": tk}

    f = tmp_path_factory.mktemp("nho") / "theo_truy_van.csv"
    with open(f, "w", encoding="utf8", newline="") as g:
        w = csv.writer(g)
        w.writerow(["doi", "tap_chi", "nhan"] + [f"{x}_{c}" for x in cot for c in ev.TEN_CHI_SO])
        w.writerows([f"10.1/{i}", nhan[i], nhan[i]] + [f"{cs[x][c][i]:.6g}" for x in cot for c in ev.TEN_CHI_SO] for i in range(45))
    return f, json.loads(json.dumps(r))


def _so(nho, r=None, k_l1=100):
    _, nhan, cs = m.doc_csv(nho[0])
    m.them_cot_trung(cs, {"L1": {"k": k_l1}, "H2": {"k": 100}})
    return m.doi_chieu(r or nho[1], nhan, cs, DG)


# ---------------------------------------------------------------------- thống kê

def test_ci_va_p_trung_ma_danh_gia():
    rng = np.random.default_rng(3)
    x, nhan = rng.normal(0.02, 0.1, 60), [f"n{i}" for i in rng.integers(0, 12, 60)]
    b = ev.bootstrap_cum(x, nhan, 2000, 5, 0.95)
    assert m.ci_cum(x, nhan, 2000, 5, 0.95) == pytest.approx([b["duoi"], b["tren"]], abs=1e-14)
    assert m.p_hoan_vi(x, nhan, 1500, 5) == ev.hoan_vi_cum(x, np.zeros(60), nhan, 1500, 5)["p"]


def test_p_gan_gia_tri_duyet_du():
    x, nhan = np.array([0.3, 0.1, -0.2, 0.4, 0.2, 0.1, 0.5, -0.1]), list("aabbccdd")
    assert m.p_hoan_vi(x, nhan, 20000, 0) == pytest.approx(ev.hoan_vi_cum_chinh_xac(x, np.zeros(8), nhan), abs=0.01)


def test_phan_vi_noi_suy():
    assert m.phan_vi(np.array([4.0, 1.0, 2.0, 3.0]), 0.5) == 2.5
    assert m.phan_vi(np.array([1.0, 2.0]), 1.0) == 2.0


def test_holm_tinh_tay():
    # 0,01·4 = 0,04; 0,02·3 = 0,06; 0,03·2 = 0,06; 0,5·1.
    assert m.holm([0.03, 0.01, 0.5, 0.02]) == pytest.approx([0.06, 0.04, 0.5, 0.06])
    assert m.holm([0.6, 0.7]) == [1.0, 1.0]


@pytest.mark.parametrize("vao, ra", [
    ((0.1, 0.05), "đạt"), ((-0.1, 0.01), "ngược giả thuyết"), ((0.1, 0.0501), "chưa đủ bằng chứng"),
    ((0.0, 0.01), "chưa đủ bằng chứng"), ((0.1, 0.001, False), "không đạt (hỏng điều kiện nDCG@10)")])
def test_ket_luan_theo_muc_5_3(vao, ra):
    chenh, p, *dk = vao
    assert m.ket_luan(chenh, p, 0.05, *dk) == ra


# ---------------------------------------------------------------------- đối chiếu

def test_doi_chieu_khop_tren_du_lieu_nho(nho):
    so, thieu = _so(nho)
    assert all(n["khop"] for n in so.nhom.values()), so.nhom
    assert thieu == []
    assert so.nhom["p sau Holm"]["so_o"] == 6 and so.nhom["Trung bình"]["so_o"] == 3 * (12 + 8 + 5)


def test_doi_chieu_ghi_ro_so_khong_tinh_lai_duoc(nho):
    so, thieu = _so(nho, k_l1=800)       # như tập mở rộng: csv không có cột L1 ở k = 100
    assert thieu == ["trung bình L1_k100", "trung bình L1_kH2", "so sánh P1 L1_co_dinh", "so sánh P1 L1_k100"]
    assert all(n["khop"] for n in so.nhom.values())


@pytest.mark.parametrize("nhom, sua", [
    ("Trung bình", lambda r: r["CA2"].__setitem__("P@10", r["CA2"]["P@10"] + 0.0002)),
    ("Chênh và CI của 6 cặp, json đầy đủ",
     lambda r: r["thong_ke"]["ho_chinh"]["cap"][0]["ket_luan"]["ci_cum_day_du"].__setitem__(0, 0.0)),
    ("p hoán vị của 6 cặp, json đầy đủ", lambda r: r["thong_ke"]["ho_chinh"]["cap"][1].__setitem__("p_tho", 0.9)),
    ("p sau Holm", lambda r: r["thong_ke"]["ho_bo_tro"]["cap"][0].__setitem__("p_holm", 0.04)),
    ("Kết luận", lambda r: r["thong_ke"]["ho_chinh"]["cap"][3]["ket_luan"].__setitem__("ket_luan", "ngược giả thuyết")),
    ("Kết luận", lambda r: r["thong_ke"]["ho_chinh"]["cap"][2].__setitem__("chi_so", "nDCG@10")),
    ("CI cụm, json 4 chữ số",
     lambda r: r["thong_ke"]["bao_rieng"]["T3 − T2"]["R@100"]["ci_cum"].__setitem__(1, 0.9))])
def test_doi_chieu_bat_duoc_so_sai(nho, nhom, sua):
    r = copy.deepcopy(nho[1])
    sua(r)
    assert not _so(nho, r)[0].nhom[nhom]["khop"]


def test_doi_seed(nho):
    """Cùng seed thì cho lại đúng kết luận khoá; kết luận khoá sai thì bị phát hiện."""
    _, nhan, cs = m.doc_csv(nho[0])
    cap = [x for ho in ("ho_chinh", "ho_bo_tro") for x in nho[1]["thong_ke"][ho]["cap"]]
    goc = {x["cap"]: x["ket_luan"]["ket_luan"] for x in cap}
    d = m.doi_seed(nhan, cs, DG, goc, seeds=(7,))
    assert d["ket_luan_khong_doi"] and set(d["cap"]) == set(goc)
    assert all(d["cap"][x["cap"]]["p_holm"] == pytest.approx([x["p_holm"]] * 2) for x in cap)
    sai = m.doi_seed(nhan, cs, DG, goc | {"CA1 − L1": "ngược giả thuyết"}, seeds=(7,))
    assert not sai["ket_luan_khong_doi"] and sai["cap"]["CA1 − L1"]["so_seed_cung_ket_luan"] == 0


# ---------------------------------------------------------------------- đếm phần chung của hai tập

def test_dem_kho_chung_tinh_tay():
    tap = {"chinh": {"a": "X", "b": "X", "c": "Y", "q1": "X", "p1": "Y"},
           "mo_rong": {"a": "X", "b": "X", "q1": "X", "z": "Z", "q2": "Z", "c": "Y"}}
    tv = {"chinh": {"phat_trien": {"p1"}, "kiem_thu": {"q1"}}, "mo_rong": {"phat_trien": {"c"}, "kiem_thu": {"q2"}}}
    d = dem_kho.dem(tap, tv)
    assert d["so_bai_kho"] == {"chinh": 3, "mo_rong": 4} and d["so_bai_kho_chung"] == 2      # a, b
    assert d["kiem_thu"]["so_truy_van_chung"] == 0
    assert d["kiem_thu"]["chinh"] == {
        "so_truy_van": 1, "so_tap_chi_truy_van": 1, "tap_chi_truy_van_co_trong_kho_tap_kia": 1,
        "tap_chi_truy_van_la_tap_chi_truy_van_tap_kia": 0, "truy_van_la_tai_lieu_trong_kho_tap_kia": 1}
    assert d["kiem_thu"]["mo_rong"]["tap_chi_truy_van_co_trong_kho_tap_kia"] == 0


# ---------------------------------------------------------------------- làm tròn và bảng

def test_so_vn():
    assert m.so_vn(0.00005, 4) == "0,0001" and m.so_vn(-0.00004, 4, True) == "0,0000"
    assert m.so_vn(0.0186, 4, True) == "+0,0186" and m.so_vn(-0.0186, 4) == "−0,0186"
    assert m.so_vn(0.5) == "0,5"
    # Làm tròn một lần: 0,18446 cho 0,184; qua 4 chữ số trước (0,1845) sẽ ra 0,185.
    assert m.so_vn(0.18446, 3) == "0,184"


def test_mu():
    assert m.mu(2.4e-8) == "2,4 × 10⁻⁸" and m.mu(0) == "0"


# ---------------------------------------------------------------------- không chấm lại, không ghi vào số gốc

def test_script_khong_goi_ma_cham():
    """Chỉ import thư viện chuẩn, numpy và ``src.evaluation``; không có đường nào chạy script khác."""
    cay = ast.parse(SCRIPT.read_text(encoding="utf8"))
    nap = {a.name for n in ast.walk(cay) if isinstance(n, ast.Import) for a in n.names}
    nap |= {n.module for n in ast.walk(cay) if isinstance(n, ast.ImportFrom)}
    assert nap == {"csv", "hashlib", "json", "re", "sys", "decimal", "pathlib", "numpy", "src.evaluation"}
    goi = {n.func.id for n in ast.walk(cay) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert not goi & {"exec", "eval", "compile", "__import__"}
    # Chỉ một chỗ mở file để ghi, nằm trong ghi_json.
    ghi = [n for n in ast.walk(cay) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "open"
           and len(n.args) > 1 and n.args[1].value != "r"]
    assert len(ghi) == 1
    assert not {n.attr for n in ast.walk(cay) if isinstance(n, ast.Attribute)} & {
        "write_text", "write_bytes", "unlink", "rename", "replace_file", "mkdir", "touch"}


def test_khong_nap_module_cham_khi_chay():
    ma = ("import importlib.util, sys; s = importlib.util.spec_from_file_location('m', sys.argv[1]); "
          "x = importlib.util.module_from_spec(s); s.loader.exec_module(x); "
          "print([t for t in sys.modules if t.startswith('src.') and t != 'src.evaluation' or 'cham_khoa' in t])")
    ra = subprocess.run([sys.executable, "-c", ma, str(SCRIPT)], cwd=GOC, capture_output=True, text=True, check=True)
    assert ra.stdout.strip() == "[]"


def test_ghi_json_tu_choi_thu_muc_so_goc(tmp_path):
    goc = tmp_path / "goc"
    (goc / "con").mkdir(parents=True)
    for dich in (goc / "a.json", goc / "con/a.json", tmp_path / "x/../goc/a.json"):
        with pytest.raises(ValueError):
            m.ghi_json({}, dich, goc)
    with pytest.raises(ValueError):
        m.ghi_json({}, SO_GOC / "a.json")
    assert list(goc.rglob("*.json")) == [] and not (SO_GOC / "a.json").exists()
    m.ghi_json({"a": 1}, tmp_path / "a.json", goc)
    assert json.loads((tmp_path / "a.json").read_text(encoding="utf8")) == {"a": 1}
    assert SO_GOC not in m.RA.parents


# ---------------------------------------------------------------------- số thật và báo cáo

@pytest.fixture(scope="module")
def that():
    truoc = _bam(SO_GOC)
    d = m.tong_hop()
    assert _bam(SO_GOC) == truoc, "tổng hợp không được đụng vào số gốc"
    return d


def test_so_that_khop_va_bang_chung_mot_lan(that):
    assert that["doi_chieu"]["tat_ca_khop"]
    assert all(n["so_o_lam_tron_khac"] in (0, None) for n in that["doi_chieu"]["nhom"].values())
    b = that["bang_chung"]
    assert b["so_lan_bat_dau"] == 1 and b["ma_thoat"] == [0] and b["bat_dau"] == [b["file_danh_dau"]]
    assert b["head_trung_tag"] and b["image_trung_khoa"] and b["log_trung_json"]
    assert b["so_file_lech"] == b["so_loi_truoc_cham"] == 0
    assert all(b["truy_van_dung_phan_kiem_thu"].values())
    assert b["chay_kho"]["so_muc"] == b["chay_kho"]["so_muc_khop"] > 100


def test_json_tong_hop_va_bao_cao_trung_so_goc(that):
    assert m.doc_json(m.RA) == json.loads(json.dumps(that))
    assert m.kiem(that, m.BAO_CAO.read_text(encoding="utf8")) == []


def test_kiem_bat_duoc_bao_cao_sai(that):
    bc = m.BAO_CAO.read_text(encoding="utf8")
    assert m.kiem(that, bc.replace("| 0,2550 | 0,2446 |", "| 0,2551 | 0,2446 |"))       # một ô của bảng 5.7
    assert m.kiem(that, bc + "\nH2 tăng 0,9876.\n") == ["số trong lời văn không có trong bảng: 0,9876"]
    assert m.kiem(that, bc.replace("**chưa đủ bằng chứng**", "**đạt**", 1))


def test_kho_chung_khop_csv_va_bao_cao(that):
    """Số đếm trong ``kho_chung.json`` khớp csv của lượt chấm, và báo cáo ghi đúng các số đó."""
    k, bc = that["kho_chung"], m.BAO_CAO.read_text(encoding="utf8")
    for t in m.TAP:
        x = that["kiem_thu"][t]
        assert (k["kiem_thu"][t]["so_truy_van"], k["kiem_thu"][t]["so_tap_chi_truy_van"]) == (x["so_truy_van"], x["so_tap_chi"])
        assert f"Kho {k['so_bai_kho'][t]:,} bài".replace(",", ".") in bc
    assert k["kiem_thu"]["so_truy_van_chung"] == 0
    n = k["kiem_thu"]["chinh"]
    assert n["so_tap_chi_truy_van"] == n["tap_chi_truy_van_co_trong_kho_tap_kia"] == n["tap_chi_truy_van_la_tap_chi_truy_van_tap_kia"]
    assert f"Cả {n['so_tap_chi_truy_van']} tạp chí truy vấn" in bc
    assert (f"{k['so_bai_kho_chung']:,} bài chung, tức {k['so_bai_kho_chung'] / k['so_bai_kho']['chinh']:.0%} "
            "kho của tập chính").replace(",", ".", 1) in bc


def test_doi_seed_tren_so_that(that):
    assert all(that["doi_seed"][t]["ket_luan_khong_doi"] and len(that["doi_seed"][t]["cap"]) == 6 for t in m.TAP)


def test_bang_h2c_dau_va_phep_tru(that):
    """Cột cuối = T2 − L1 chỉ tiêu đề trừ T2 − L1 kèm tóm tắt; "hẹp lại" chỉ đúng khi T2 − L1 dương ở cả hai chế độ."""
    for t in m.TAP:
        x = that["kiem_thu"][t]
        for l in ("L1_chon", "L1_k100"):
            for c in m.HAI:
                a, b = (x["E1"][cd]["T2_co_dinh"][c] - x["E1"][cd][l][c] for cd in CHE_DO)
                assert a - b == pytest.approx(x["bao_rieng"][f"E1 H2c {l}"][c]["chenh"], abs=1e-12)
                assert (a > b > 0) if c == "nDCG@10" else b < 0
