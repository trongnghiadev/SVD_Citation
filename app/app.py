"""Demo tìm kiếm tài liệu khoa học: BM25, LSA, BM25 + LSA, BM25 + CA cạnh nhau (checklist ngày 18).

Chạy: ``docker compose --profile demo up demo`` rồi mở http://localhost:8501.

Dữ liệu tính sẵn (ma trận, SVD) đọc từ ``DEMO_DU_LIEU`` (mặc định ``/data/tom_tat/demo/<DEMO_KHO>``,
``DEMO_KHO`` mặc định ``mo_rong``); tạo bằng ``docker compose run --rm lab python -m src.demo``. Demo không tính
SVD, chỉ chiếu truy vấn vào không gian đã lưu. Tham số của bốn phương pháp là cấu hình đã khoá trong
``configs/khoa.json``. Mỗi bài hiện tiêu đề, tạp chí, năm, DOI và một trích đoạn ngắn của tóm tắt (tóm tắt đầy đủ
có thể còn bản quyền nên không hiện).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st  # noqa: E402

from src import demo as dm  # noqa: E402

THU_MUC = os.environ.get("DEMO_DU_LIEU") or os.path.join(dm.THU_MUC_DEMO,
                                                         os.environ.get("DEMO_KHO", dm.TAP_MAC_DINH))
KHOA = os.environ.get("DEMO_KHOA") or dm.KHOA_TUYET_DOI   # khoa.json (theo gốc repo) để đối chiếu với meta.json


@st.cache_resource(show_spinner="Đang nạp dữ liệu tính sẵn…")
def nap(thu_muc: str) -> dm.MoHinhDemo:
    """Nạp một lần cho mọi phiên trình duyệt (``cache_resource``). Ghi thời gian nạp ra log của container
    (dòng ``DEMO_NAP_S``) để đo thời gian mở demo."""
    mh = dm.nap_du_lieu(thu_muc, khoa=KHOA)
    print(f"DEMO_NAP_S {mh.thong_tin['thoi_gian_nap_s']:.3f} doc_npz_s {mh.thong_tin['thoi_gian_doc_npz_s']:.3f}",
          flush=True)
    return mh


def mo_ta_tham_so(ma: str, c: dict) -> str:
    if ma == "T2":
        return f"k₁ = {c['T2']['k1']:g}, b = {c['T2']['b']:g}"
    if ma == "L1":
        return f"k = {c['L1']['k']}"
    return f"k = {c[ma]['k']}, α = {c[ma]['alpha']:g}"


def hien_cot(mh: dm.MoHinhDemo, kq: dm.KetQuaTim, ma: str) -> None:
    st.subheader(dm.TEN_PHUONG_PHAP[ma])
    st.caption(f"{ma} · {mo_ta_tham_so(ma, mh.cau_hinh)}")
    if kq.rong[ma]:
        st.info("Phương pháp này không tìm được bài nào cho truy vấn (vector truy vấn bằng 0 sau khi chiếu).")
        return
    if kq.ghi_chu.get(ma):
        st.caption(kq.ghi_chu[ma])
    for r in kq.ket_qua[ma]:
        t = mh.tai_lieu[r["chi_so"]]
        st.markdown(f"**{r['hang']}. [{dm.thoat_markdown(t['tieu_de'])}](https://doi.org/{t['doi']})**  \n"
                    f"{dm.thoat_markdown(t['tap_chi'])}, {t['nam']} · điểm {r['diem']:.3f}")
        if t.get("trich"):
            with st.expander("Trích đoạn tóm tắt"):
                st.markdown(dm.thoat_markdown(t["trich"]))


def main() -> None:
    st.set_page_config(page_title="Tìm kiếm tài liệu khoa học", layout="wide")
    st.title("Tìm kiếm tài liệu khoa học: BM25, LSA và kết hợp")
    try:
        mh = nap(THU_MUC)
    except dm.LoiDuLieuDemo as e:
        st.error(str(e))
        st.stop()
    c = mh.cau_hinh
    n, m = f"{mh.m1.n:,}".replace(",", "."), f"{len(mh.m1.tu_vung):,}".replace(",", ".")
    t_nap = f"{mh.thong_tin.get('thoi_gian_nap_s', 0):.1f}".replace(".", ",")
    st.caption(f"Kho: tập {'mở rộng' if c['tap'] == 'mo_rong' else 'chính'}, {n} bài, {m} từ; "
               f"cấu hình khoá trong configs/khoa.json. Nạp dữ liệu {t_nap} s.")
    with st.form("tim"):
        cau = st.text_input("Truy vấn (tiếng Anh, như một tiêu đề bài báo)", key="cau")
        bam = st.form_submit_button("Tìm")
    if not bam:
        return
    kq = dm.tim(mh, cau)
    if kq.thong_bao:
        st.warning(kq.thong_bao)
        return
    st.caption(f"Từ dùng để tìm: {', '.join(kq.tu_trong_tu_vung)} · {kq.thoi_gian_ms:.0f} ms")
    for col, ma in zip(st.columns(len(dm.PHUONG_PHAP)), dm.PHUONG_PHAP):
        with col:
            hien_cot(mh, kq, ma)


main()
