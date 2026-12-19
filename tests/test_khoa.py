"""Kiểm tra ``configs/khoa.json`` khớp hằng trong mã và json kết quả trên truy vấn phát triển (checklist ngày 15).

Phạm vi: các hằng mà test đọc từ ``src/`` (ngưỡng df, lưới, seed, số lần bootstrap...), bốn file cấu hình khoá,
các json kết quả phát triển và blob git của các file trong ``configs/``. Đổi một trong các thứ đó thì test hỏng. File
mã (``src/``, script) được sửa sau tag thì test chỉ bỏ qua có lý do, vì ngày 20 chạy mã của chính commit có tag
(worktree) và ``results/kiem_thu/_cham_khoa.py`` từ chối chấm tập kiểm thử khi blob khác bản khoá.
Không phụ thuộc thư mục làm việc: mọi đường dẫn tính từ ``__file__``.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

from src import evaluation as ev
from src import preprocess as pp
from src import svd as sv
from src import weighting as wt
from src.do_thi import CAC_A, SO_LANG_GIENG, TOL_CG
from src.retrieval import CAC_ALPHA, DUNG_SAI_CHON, HANG_SO_RRF

GOC = Path(__file__).resolve().parent.parent
TAP = ("chinh", "mo_rong")


def _doc(ten):
    with open(GOC / ten, encoding="utf8") as g:
        return json.load(g)


def _nap(ten, duong):
    """Nạp script theo đường dẫn tuyệt đối; các script nạp tiếp script khác theo đường dẫn tương đối với gốc repo,
    nên tạm chuyển thư mục làm việc về ``GOC`` rồi trả lại."""
    cu = os.getcwd()
    os.chdir(GOC)
    try:
        spec = importlib.util.spec_from_file_location(ten, GOC / duong)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(cu)
    return mod


def _blob(duong):
    """Blob git của file, thử cả byte thô và bản đổi CRLF thành LF (checkout trên Windows)."""
    b = (GOC / duong).read_bytes()
    b2 = b.replace(b"\r\n", b"\n")
    return {hashlib.sha1(b"blob %d\x00" % len(x) + x).hexdigest() for x in (b, b2)}


def _chuoi(x):
    """Mọi chuỗi (khoá và giá trị) trong cây json."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield k
            yield from _chuoi(v)
    elif isinstance(x, list):
        for v in x:
            yield from _chuoi(v)
    elif isinstance(x, str):
        yield x


@pytest.fixture(scope="module")
def khoa():
    return _doc("configs/khoa.json")


@pytest.fixture(scope="module")
def kq():
    return {"quet": _doc("results/ket_hop/quet_phat_trien.json"), "ca": _doc("results/ca/ca_phat_trien.json"),
            "e1": _doc("results/ket_hop/e1_phat_trien.json"), "l2": _doc("results/l2/l2_phat_trien.json"),
            "e1_dd": _doc("results/khoa/e1_l1_day_du.json")}


def test_sha256_file_khoa(khoa):
    assert set(khoa["file_khoa_sha256"]) == {"configs/truy_van_chinh_v2.csv", "configs/truy_van_mo_rong_v2.csv",
                                             "configs/gop_tap_chi.csv", "configs/truy_van_cham_tay.csv"}
    for f, h in khoa["file_khoa_sha256"].items():
        assert hashlib.sha256((GOC / f).read_bytes()).hexdigest() == h, f
    # 16 ký tự đầu như đã ghi ở đề cương 3.6 và checklist ngày 14.
    assert khoa["file_khoa_sha256"]["configs/truy_van_chinh_v2.csv"].startswith("2ff40cb65f8dd4a0")
    assert khoa["file_khoa_sha256"]["configs/truy_van_mo_rong_v2.csv"].startswith("6c04d4470bc5847c")
    assert khoa["file_khoa_sha256"]["configs/truy_van_cham_tay.csv"].startswith("834fb4a7535a41b9")


def test_tien_xu_ly_khop_ma(khoa):
    t = khoa["tien_xu_ly"]
    assert t["so_buoc"] == 7 and t["che_do"] == "tieu_de_tom_tat" and t["stemming"] is True
    assert t["ti_le_df_toi_da"] == {"tieu_de_tom_tat": pp.TI_LE_DF_TOI_DA_TOM_TAT, "tieu_de": pp.TI_LE_DF_TOI_DA}
    assert (pp.TI_LE_DF_TOI_DA_TOM_TAT, pp.TI_LE_DF_TOI_DA) == (0.5, 0.1)
    assert t["df_toi_thieu"] == pp.DF_TOI_THIEU == 2
    assert t["so_tu_toi_thieu_moi_tai_lieu"] == pp.SO_TU_TOI_THIEU == 2
    sw = t["stop_word"]
    assert sw["giu_lai"] == sorted(pp.GIU_LAI) and len(sw["giu_lai"]) == 20
    assert sw["khong_bo_duc"] == sorted(pp.KHONG_BO_DUC) and len(sw["khong_bo_duc"]) == 10
    assert sw["so_tu"] == len(pp.TU_DUNG)
    assert sw["sha256_danh_sach"] == hashlib.sha256("\n".join(sorted(pp.TU_DUNG)).encode("utf8")).hexdigest()


def test_trong_so_svd_luoi_khop_ma(khoa, kq):
    b = khoa["trong_so"]["bm25"]
    assert b["mac_dinh"] == {"k1": wt.K1_MAC_DINH, "b": wt.B_MAC_DINH}
    assert b["luoi_k1"] == kq["quet"]["luoi_k1"] == [0.6, 0.9, 1.2, 1.5, 2.0]
    assert b["luoi_b"] == kq["quet"]["luoi_b"] == [0.25, 0.5, 0.75, 1.0]
    l1 = _nap("l1_khoa", "results/l1/_l1.py")
    s = khoa["svd"]
    assert s["thuat_toan"] == "S2"
    assert (s["seed"], s["k_max"], s["kiem_tra_moi"]) == (l1.SEED_SVD, l1.K_MAX, l1.KIEM_TRA_MOI) == (0, 800, 50)
    assert s["tol"] == sv.TOL_S2_MAC_DINH == 1e-8
    assert kq["ca"]["svd"]["tol"] == s["tol"] and kq["quet"]["svd"]["k_max"] == s["k_max"]
    lu = khoa["luoi"]
    assert lu["k"] == list(l1.CAC_K) == kq["quet"]["cac_k"] == kq["ca"]["cac_k"]
    assert lu["alpha"] == list(CAC_ALPHA) == kq["quet"]["cac_alpha"] and max(lu["alpha"]) == 0.5
    assert lu["a_T3"] == list(CAC_A) == kq["ca"]["t3"]["cac_a"]
    assert lu["dung_sai_chon"] == DUNG_SAI_CHON == kq["quet"]["dung_sai_chon"] == 0.002


def test_danh_gia_khop_ma(khoa):
    d = khoa["danh_gia"]
    assert d["do_sau_xep_hang"] == ev.K_XEP_HANG == 100
    assert d["ten_chi_so"] == list(ev.TEN_CHI_SO)
    assert d["pha_hoa"]["seed"] == ev.SEED_HOA_DIEM
    assert d["bootstrap"]["so_lan"] == d["hoan_vi"]["so_lan"] == ev.SO_LAN == 10_000
    assert d["bootstrap"]["seed"] == d["hoan_vi"]["seed"] == ev.SEED == 20261228
    h = d["holm"]
    assert [(x["cap"], x["chi_so"]) for x in h["cap_chinh"]] == [
        ("T2 − T1", "nDCG@10"), ("T2 − L1", "nDCG@10"), ("H2 − T2", "R@100"), ("H2 − H1", "nDCG@10")]
    assert [(x["cap"], x["chi_so"]) for x in h["cap_bo_tro_hieu_chinh_rieng"]] == [
        ("CA1 − L1", "nDCG@10"), ("CA2 − T2", "R@100")]
    assert h["m"] == {"cap_chinh": 4, "cap_bo_tro": 2} and "mỗi tập là một họ riêng" in h["pham_vi_ho"]
    rieng = {x.get("cap") or x["muc"]: x["chi_so"] for x in h["bao_rieng_khong_hieu_chinh"]}
    assert rieng["T3 − T2"] == ["R@100", "nDCG@10"] and "H3 − T2" in rieng and "L2 − L1" in rieng
    assert not any("L2" in x["cap"] for x in h["cap_chinh"] + h["cap_bo_tro_hieu_chinh_rieng"])
    assert d["dieu_kien_H3"]["cap"] == "H2 − T2" and "−0,005" in d["dieu_kien_H3"]["dat_khi"]
    assert khoa["nhan"]["so_cap_gop"] == len(ev.doc_bang_gop_tap_chi()) == 4


@pytest.mark.parametrize("t", TAP)
def test_cau_hinh_khop_json_ket_qua(khoa, kq, t):
    c = khoa["cau_hinh"][t]
    rq, rc, re_ = kq["quet"]["ket_qua"][t], kq["ca"]["ket_qua"][t], kq["e1"]["ket_qua"][t]
    assert (c["T2"]["k1"], c["T2"]["b"]) == (rq["chon_bm25"]["k1"], rq["chon_bm25"]["b"])
    assert c["T2"] == {**c["T2"], **khoa["trong_so"]["bm25"]["tham_so_theo_tap"][t]}
    assert c["L1"]["k"] == rq["L1_chon"]["k"] == rc["chon"]["L1"]["k"]
    for m in ("H1", "H2"):
        assert (c[m]["k"], c[m]["alpha"]) == (rq["chon"][m]["k"], rq["chon"][m]["alpha"])
    assert (c["H2"]["k"], c["H2"]["alpha"]) == (rc["chon"]["H2"]["k"], rc["chon"]["H2"]["alpha"])
    assert (c["H2"]["k1"], c["H2"]["b"]) == (c["CA2"]["k1"], c["CA2"]["b"]) == (c["T2"]["k1"], c["T2"]["b"])
    assert (rc["chon_bm25"]["k1"], rc["chon_bm25"]["b"]) == (c["T2"]["k1"], c["T2"]["b"])
    assert c["H3"]["k"] == rq["chon"]["H3"]["k"] and c["H3"]["hang_so_rrf"] == HANG_SO_RRF
    assert c["CA1"]["k"] == rc["chon"]["CA1"]["k"]
    assert (c["CA2"]["k"], c["CA2"]["alpha"]) == (rc["chon"]["CA2"]["k"], rc["chon"]["CA2"]["alpha"])
    assert c["T3"]["a"] == rc["chon"]["T3"]["a"] and c["T3"]["so_lang_gieng"] == SO_LANG_GIENG
    assert c["T3"]["tol_cg"] == TOL_CG
    e = c["E1"]
    assert {x: e["T2_va_H2_co_dinh"][x] for x in ("k1", "b", "k", "alpha")} == re_["cau_hinh_co_dinh"]
    assert e["L1_k_theo_che_do"] == {cd: re_[cd]["L1_chon"]["k"] for cd in ("tieu_de", "tieu_de_tom_tat")}
    assert c["P1"]["ket_luan"] == "giữ stemming"
    assert c["P1"]["L1_co_dinh_k"] == c["H2"]["k"] and "k của H2" in c["P1"]["cau_hinh"]
    rl = kq["l2"]["ket_qua"][t]
    assert c["L2"]["k"] == rl["L2_chon"]["k"] and (c["L2"]["k1"], c["L2"]["b"]) == (c["T2"]["k1"], c["T2"]["b"])
    assert all(rl["doi_chieu_ngay_13"].values())
    # Mọi tham số nằm trên lưới đã khai báo.
    lu = khoa["luoi"]
    for m in ("L1", "L2", "H1", "H2", "H3", "CA1", "CA2"):
        assert c[m]["k"] in lu["k"]
    for m in ("H1", "H2", "CA2"):
        assert c[m]["alpha"] in lu["alpha"]
    assert c["T3"]["a"] in lu["a_T3"]
    assert c["T2"]["k1"] in khoa["trong_so"]["bm25"]["luoi_k1"] and c["T2"]["b"] in khoa["trong_so"]["bm25"]["luoi_b"]


def test_tai_lap_dat(khoa):
    tl = _doc(khoa["tai_lap"]["file"])
    assert tl["commit"] == khoa["ma_nguon"]["commit_tai_lap"]
    assert all(b["ma_thoat"] == 0 for b in tl["buoc"])
    assert not tl["file_khong_giong"]       # không có khac, khong_tao_lai, chi_co_ban_moi, khac_byte
    assert not tl["kiem_ma"]["lech"]


def test_khong_con_cau_hoi_mo(khoa):
    assert khoa["cau_hoi_can_xac_nhan_truoc_tag"] == []
    assert not any("CẦN XÁC NHẬN" in x.upper() for x in _chuoi(khoa))


def test_kiem_chon_khop_script():
    kc = _doc("results/khoa/kiem_chon.json")
    vi_tri = [(t, m, v) for t, r in kc["ket_qua"].items() for m, v in r.items()]
    assert len(vi_tri) == 2 * 13
    assert all(v["khop_script"] for _, _, v in vi_tri), [(t, m) for t, m, v in vi_tri if not v["khop_script"]]


def test_e1_l1_day_du_xac_nhan_k(khoa, kq):
    """Tập chính, tiêu đề kèm tóm tắt: k = 100 và k = 300 cùng hiện 0,1946 khi làm tròn; số đầy đủ chọn k = 100."""
    for t in TAP:
        for cd in ("tieu_de", "tieu_de_tom_tat"):
            x = kq["e1_dd"]["ket_qua"][t][cd]
            assert x["khop"] and x["lam_tron_khop_json"]
            assert x["k_chon_ap_lai"] == khoa["cau_hinh"][t]["E1"]["L1_k_theo_che_do"][cd]
    x = kq["e1_dd"]["ket_qua"]["chinh"]["tieu_de_tom_tat"]["L1_day_du"]
    assert round(x["100"]["nDCG@10"], 4) == round(x["300"]["nDCG@10"], 4)
    assert x["100"]["nDCG@10"] > x["300"]["nDCG@10"]


def test_blob_cau_hinh_va_ma(khoa):
    ds = khoa["ma_nguon"]["blob_git"]
    assert "configs/khoa.json" not in ds
    for f in ("src/retrieval.py", "src/evaluation.py", "results/kiem_thu/_cham_khoa.py", "results/l2/_l2.py"):
        assert f in ds
    # File cấu hình: so chặt.
    for f, h in ds.items():
        if f.startswith("configs/"):
            assert h in _blob(f), f
    lech = [f for f, h in ds.items() if not f.startswith("configs/") and h not in _blob(f)]
    if lech:
        pytest.skip(f"mã đã sửa sau khi khoá: {lech}; ngày 20 chạy ở worktree của tag, _cham_khoa.py kiểm chặt")


def test_du_lieu_va_moi_truong(khoa):
    d = khoa["du_lieu"]
    assert set(d["sha256"]) == {"/data/nho/docs.json", "/data/tom_tat/tom_tat_sach.jsonl"}
    mt = khoa["moi_truong"]
    assert mt["openblas_num_threads"] == 4 and mt["image_id"].startswith("sha256:")
    assert set(mt["phien_ban"]) == {"python", "numpy", "scipy", "scikit-learn", "nltk"}
    if not all(os.path.exists(f) for f in d["sha256"]):
        pytest.skip("không có /data (chạy ngoài container): bỏ qua đối chiếu SHA-256 và cỡ dữ liệu")
    for f, h in d["sha256"].items():
        g = hashlib.sha256()
        with open(f, "rb") as x:
            for khoi in iter(lambda: x.read(1 << 20), b""):
                g.update(khoi)
        assert g.hexdigest() == h, f
    with open(d["ban_ghi"], encoding="utf8") as g:
        assert len(json.load(g)) == d["co"]["so_ban_ghi_docs"]


def test_cham_tay_va_chay_kiem_thu(khoa):
    c = khoa["cham_tay"]
    assert c["kho"] in TAP and c["so_cap_toi_da"] == 180 and c["top"] == 10
    t = khoa["cau_hinh"][c["kho"]]
    assert c["phuong_phap"]["T2"] == {"k1": t["T2"]["k1"], "b": t["T2"]["b"]}
    assert c["phuong_phap"]["L1"] == {"k": t["L1"]["k"]}
    assert c["phuong_phap"]["H2"] == {"k": t["H2"]["k"], "alpha": t["H2"]["alpha"]}
    assert isinstance(c["xao_tron"]["seed"], int)
    k = khoa["chay_kiem_thu"]
    assert (GOC / k["script"]).exists() and (GOC / k["vo"]).exists()
    assert k["script"] in khoa["ma_nguon"]["blob_git"] and k["vo"] in khoa["ma_nguon"]["blob_git"]
    assert "compose.yaml" in khoa["ma_nguon"]["blob_git"]
    assert "chạy lại" in k["chay_lai"] and "đúng một lần" in k["chay_lai"] and "--force" in k["chay_lai"]
    assert "--dung_lai" in k["lenh_chay_lai"] and "svd-citation:khoa" in k["image"]
    assert "_da_bat_dau_cham" in k["chay_lai"] and "SO_CHI_SO" in k["chay_lai"]
    assert "docker load" in k["du_phong_image"] and "Không build lại" in k["du_phong_image"]
    assert k["lenh"].startswith("git show khoa-cau-hinh:results/kiem_thu/_chay_cham_khoa.sh")


def test_script_vo_rang_buoc():
    """Kiểm tĩnh script vỏ (container không có git nên kịch bản tag tạm chạy trên máy, xem report/16 mục 5.1)."""
    s = (GOC / "results/kiem_thu/_chay_cham_khoa.sh").read_text(encoding="utf8")
    assert "TAG_KHOA=khoa-cau-hinh" in s and "chế độ này chỉ dùng tag $TAG_KHOA" in s       # buộc tag
    assert 'git hash-object "$VO"' in s and "results/kiem_thu/_chay_cham_khoa.sh" in s     # vỏ trùng bản ở tag
    assert "SVD_Citation_khoa_thu" in s and 'git worktree remove --force "$THU_MUC"' in s  # chay_kho riêng
    assert "svd-citation:khoa" in s and "moi_truong.image_id" in s and "LAB_IMAGE=$ANH" in s
    assert " cham python results/kiem_thu/_cham_khoa.py" in s and "--dung_lai" in s
    # "đã in số" chỉ theo tên tập kiểm thử (không khớp cham_khoa_phat_trien.json đã commit), file đánh dấu, docker ps
    assert 'cham_khoa_"$TAP_KT"*' in s and "cham_khoa_*.json" not in s
    assert "_da_bat_dau_cham" in s and "^SO_CHI_SO" in s and '[ -z "$(docker ps -q)" ]' in s
    assert 'if [ "$MA" -eq 0 ]; then' in s                                              # chỉ chép khi thành công
    assert "git rev-parse --show-prefix" in s and "KHOA_WORKTREE=$KHOA_WORKTREE" in s
    assert s.index('[ -z "$(docker ps -q)" ]') < s.index("ly_do=$(da_in_so)")              # docker ps kiểm trước
    assert s.index('[ -z "$(docker ps -q)" ]') < s.index('git worktree remove --force "$WT"')


def test_cham_khoa_in_so_sau_khi_ghi_csv():
    s = (GOC / "results/kiem_thu/_cham_khoa.py").read_text(encoding="utf8")
    # nguyên tử: mọi lệnh mở file để ghi và mọi dòng SO_CHI_SO nằm sau vòng chấm hai tập
    sau_vong = s.index('ra["thoi_gian_s"] = round(time.time() - t0, 1)')
    ghi = [i for i in range(len(s)) if s.startswith('"w", encoding="utf8"', i)]
    assert ghi and min(ghi) > sau_vong and s.index('print("SO_CHI_SO"') > max(ghi)
    assert 'print(t, "chính:"' not in s


def test_compose_service_cham_chi_doc():
    s = (GOC / "compose.yaml").read_text(encoding="utf8")
    khoi = s[s.index("\n  cham:"):s.index("\n  demo:")]
    gan = [d.strip()[2:] for d in khoi.splitlines() if d.strip().startswith("- ")]
    assert "image: ${LAB_IMAGE:-svd-citation:cpu}" in khoi and "build" not in khoi
    du_lieu = [g for g in gan if ":/data/" in g]
    assert len(du_lieu) == 6 and all(g.endswith(":ro") for g in du_lieu)
    lab = s[s.index("\n  lab:"):s.index("\n  cham:")]
    assert "${LAB_IMAGE:-svd-citation:cpu}" in lab


def test_so_json_phan_biet_kieu():
    tl = _nap("tai_lap_khoa", "results/khoa/_tai_lap.py")
    assert tl.so_json({"a": 1}, {"a": 1})[0] == []
    assert tl.so_json({"a": 1}, {"a": 1.0})[0]            # int ≠ float
    assert tl.so_json({"a": True}, {"a": 1})[0]           # bool ≠ int
    assert tl.so_json([0.5, "x"], [0.5, "x"])[0] == []


def test_muc_y_nghia_va_chieu_gia_thuyet(khoa):
    d = khoa["danh_gia"]
    assert d["muc_y_nghia"] == 0.05
    assert khoa["ngay_khoa"] == "2026-12-19"
    for x in d["holm"]["cap_chinh"] + d["holm"]["cap_bo_tro_hieu_chinh_rieng"]:
        assert x["chieu"] == "> 0", x["cap"]
    q = d["quy_tac_ket_luan"]
    assert {"tieu_chi", "thu_tu", "khong_dat_H3", "dat", "nguoc_gia_thuyet", "chua_du_bang_chung"} <= set(q)
    assert "khong_dat" not in q and "dat_H3" not in q          # quy tắc cũ (CI quyết định) đã bỏ


@pytest.fixture(scope="module")
def cham():
    return _nap("cham_khoa_test", "results/kiem_thu/_cham_khoa.py")


def _dd(chenh, duoi, tren, chi_so="nDCG@10"):
    return {chi_so: {"chenh": chenh, "ci_cum": [duoi, tren]}}


def test_ket_luan_theo_quy_tac(cham):
    x = {"cap": "T2 − T1", "chi_so": "nDCG@10"}
    assert cham.ket_luan(x, _dd(0.01, 0.002, 0.02), 0.01, 0.05)["ket_luan"] == "đạt"
    assert cham.ket_luan(x, _dd(0.01, 0.002, 0.02), 0.05, 0.05)["ket_luan"] == "đạt"      # p_holm = α vẫn đạt
    assert cham.ket_luan(x, _dd(0.01, -0.002, 0.02), 0.01, 0.05)["ket_luan"] == "đạt"     # chỉ p quyết định
    assert cham.ket_luan(x, _dd(-0.01, -0.02, -0.002), 0.01, 0.05)["ket_luan"] == "ngược giả thuyết"
    # p_holm > α: "chưa đủ bằng chứng" bất kể CI; CI không chứa 0 thì lý do ghi rõ, kèm chiều
    r = cham.ket_luan(x, _dd(0.01, 0.002, 0.02), 0.06, 0.05)
    assert r["ket_luan"] == "chưa đủ bằng chứng" and "không chứa 0" in r["ly_do"] and "ngược" not in r["ly_do"]
    r = cham.ket_luan(x, _dd(-0.01, -0.02, -0.002), 0.06, 0.05)
    assert r["ket_luan"] == "chưa đủ bằng chứng" and "không chứa 0" in r["ly_do"] and "ngược" in r["ly_do"]
    r = cham.ket_luan(x, _dd(0.01, -0.002, 0.02), 0.2, 0.05)
    assert r["ket_luan"] == "chưa đủ bằng chứng" and "không chứa 0" not in r["ly_do"]
    # H3: điều kiện nDCG@10 xét trước
    h3 = {"cap": "H2 − T2", "chi_so": "R@100"}
    dd = _dd(0.03, 0.02, 0.04, "R@100")
    assert cham.ket_luan(h3, dd, 0.001, 0.05, {"dat": True})["ket_luan"] == "đạt"
    assert cham.ket_luan(h3, dd, 0.001, 0.05, {"dat": False})["ket_luan"] == "không đạt (hỏng điều kiện nDCG@10)"
    assert cham.ket_luan(h3, dd, 0.3, 0.05, {"dat": False})["ket_luan"] == "không đạt (hỏng điều kiện nDCG@10)"
    assert cham.ket_luan(h3, dd, 0.3, 0.05, {"dat": True})["ket_luan"] == "chưa đủ bằng chứng"


def test_kiem_worktree(cham, tmp_path, monkeypatch):
    monkeypatch.setenv("KHOA_WORKTREE_TEN", "SVD_Citation_khoa")
    (tmp_path / ".git").mkdir()
    assert not cham.kiem_worktree(str(tmp_path))["dat"]                    # repo chính: .git là thư mục
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").write_text("gitdir: C:/x/SVD_Citation/.git/worktrees/SVD_Citation_khoa\n", encoding="utf8")
    assert cham.kiem_worktree(str(wt))["dat"]
    (wt / ".git").write_text("gitdir: C:/x/SVD_Citation/.git/worktrees/khac\n", encoding="utf8")
    assert not cham.kiem_worktree(str(wt))["dat"]


@pytest.mark.parametrize("f", ["results/ket_hop/_ket_hop.py", "results/ca/_ca.py", "results/l1/_l1.py",
                               "results/l1/_khao_sat_k50.py", "results/danh_gia/_danh_gia_t1_t2.py",
                               "results/l2/_l2.py"])
def test_script_chon_tham_so_chi_nhan_phat_trien(f):
    assert 'choices=("phat_trien",)' in (GOC / f).read_text(encoding="utf8")
