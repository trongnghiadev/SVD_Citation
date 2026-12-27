"""Demo tìm kiếm tài liệu khoa học: BM25, LSA, BM25 + LSA, BM25 + CA cạnh nhau (checklist ngày 18–19).

Chạy: ``docker compose --profile demo up demo`` rồi mở http://localhost:8501.

Dữ liệu tính sẵn (ma trận, SVD) đọc từ ``DEMO_DU_LIEU`` (mặc định ``/data/tom_tat/demo/v2/<DEMO_KHO>``,
``DEMO_KHO`` mặc định ``mo_rong``); tạo bằng ``docker compose run --rm lab python -m src.demo``. Demo không tính
SVD, chỉ chiếu truy vấn vào không gian đã lưu. Tham số của bốn phương pháp là cấu hình đã khoá trong
``configs/khoa.json``. Mỗi bài hiện tiêu đề, tạp chí, năm, DOI, các từ trùng với truy vấn và một trích đoạn ngắn của
tóm tắt (tóm tắt đầy đủ có thể còn bản quyền nên không hiện).

**File này được chạy theo hai cách.** ``streamlit run`` thấy ``app = st.App(...)`` nên import file một lần khi server
khởi động; ``lifespan`` bắt đầu nạp dữ liệu ngay lúc đó, trong luồng nền. Sau đó, mỗi lần có người mở trang hoặc bấm
nút, Streamlit chạy file như một script (``__name__ == "__main__"``) và gọi ``main``. Hai cách dùng chung một bộ nạp
(``nap_san.bo_nap``), nên dữ liệu chỉ nạp một lần, kể cả khi trang được mở trước lúc nạp xong.
"""
import os
import sys
from contextlib import asynccontextmanager

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if GOC not in sys.path:
    sys.path.insert(0, GOC)

import streamlit as st  # noqa: E402

from src import nap_san as ns  # noqa: E402  (module nhẹ; src.demo import numpy, scipy, nltk nên để luồng nạp lo)

THU_MUC = os.environ.get("DEMO_DU_LIEU") or os.path.join(ns.THU_MUC_DEMO,
                                                         os.environ.get("DEMO_KHO", ns.TAP_MAC_DINH))
KHOA = os.environ.get("DEMO_KHOA") or ns.KHOA_TUYET_DOI   # khoa.json (theo gốc repo) để đối chiếu với meta.json


@asynccontextmanager
async def khoi_dong(_app):
    """Chạy lúc server khởi động: bắt đầu nạp trong luồng nền rồi cho server nhận kết nối ngay (không chờ nạp)."""
    ns.bo_nap(THU_MUC, KHOA).bat_dau()
    yield


def lay_mo_hinh():
    """Mô hình đã nạp. Trang mở trước khi nạp xong thì hiện vòng chờ và đợi đúng lần nạp đang chạy."""
    bo = ns.bo_nap(THU_MUC, KHOA)
    if bo.xong:
        return bo.lay()
    with st.spinner("Đang nạp dữ liệu tính sẵn…"):
        return bo.lay()


def mo_ta_tham_so(ma: str, c: dict) -> str:
    if ma == "T2":
        return f"k₁ = {c['T2']['k1']:g}, b = {c['T2']['b']:g}"
    if ma == "L1":
        return f"k = {c['L1']['k']}"
    return f"k = {c[ma]['k']}, α = {c[ma]['alpha']:g}"


def hien_tu_truy_van(kq) -> None:
    """Từ của truy vấn sau tiền xử lý, tách phần có và không có trong từ vựng của kho."""
    from src import demo as dm
    dong = "Từ dùng để tìm (dạng gốc từ, sau tiền xử lý): **" \
           + dm.thoat_markdown(", ".join(dict.fromkeys(kq.tu_trong_tu_vung))) + "**"
    if kq.tu_ngoai_tu_vung:
        dong += " · Không có trong từ vựng của kho nên bị bỏ qua: **" \
                + dm.thoat_markdown(", ".join(kq.tu_ngoai_tu_vung)) + "**"
    st.markdown(dong)
    st.caption(f"Dạng gốc từ là kết quả stemming (ví dụ entanglement thành entangl), nên có thể không phải một từ "
               f"tiếng Anh đầy đủ. “Từ trùng” ở mỗi bài là các dạng gốc này có trong tiêu đề hoặc tóm tắt của bài. "
               f"Tìm trong {kq.thoi_gian_ms:.0f} ms.")


def hien_cot(mh, kq, ma: str) -> None:
    from src import demo as dm
    st.subheader(dm.TEN_PHUONG_PHAP[ma])
    st.caption(f"{ma} · {mo_ta_tham_so(ma, mh.cau_hinh)}")
    if kq.rong[ma]:
        st.info("Phương pháp này không tìm được bài nào cho truy vấn (vector truy vấn bằng 0 sau khi chiếu).")
        return
    if kq.ghi_chu.get(ma):
        st.caption(kq.ghi_chu[ma])
    for r in kq.ket_qua[ma]:
        t = mh.tai_lieu[r["chi_so"]]
        trung = ("Từ trùng: " + dm.thoat_markdown(", ".join(r["tu_trung"])) if r["tu_trung"]
                 else "Không có từ trùng, bài được tìm qua chủ đề ẩn")
        st.markdown(f"**{r['hang']}. [{dm.thoat_markdown(dm.tieu_de_hien(t['tieu_de']))}]({dm.url_doi(t['doi'])})**  \n"
                    f"{dm.thoat_markdown(t['tap_chi'])}, {t['nam']} · điểm {r['diem']:.3f}  \n"
                    f":small[{trung}]")
        if t.get("trich"):
            with st.expander("Trích đoạn tóm tắt"):
                st.markdown(dm.thoat_markdown(t["trich"]))


def chon_cau(cau: str) -> None:
    """Nút truy vấn trình diễn: điền câu vào ô nhập và tìm luôn ở lượt chạy này."""
    st.session_state["cau"] = cau
    st.session_state["tim_ngay"] = True


def main() -> None:
    st.set_page_config(page_title="Tìm kiếm tài liệu khoa học", layout="wide")
    st.title("Tìm kiếm tài liệu khoa học: BM25, LSA và kết hợp")
    try:
        mh = lay_mo_hinh()
    except ns.LoiDuLieuDemo as e:
        st.error(str(e))
        st.stop()
    from src import demo as dm
    c = mh.cau_hinh
    n, m = f"{mh.m1.n:,}".replace(",", "."), f"{len(mh.m1.tu_vung):,}".replace(",", ".")
    t_nap = f"{mh.thong_tin.get('thoi_gian_nap_s', 0):.1f}".replace(".", ",")
    st.caption(f"Kho: tập {'mở rộng' if c['tap'] == 'mo_rong' else 'chính'}, {n} bài, {m} từ; "
               f"cấu hình khoá trong configs/khoa.json. Nạp dữ liệu {t_nap} s.")
    with st.form("tim"):
        cau = st.text_input("Truy vấn (tiếng Anh, như một tiêu đề bài báo)", key="cau")
        bam = st.form_submit_button("Tìm")
    st.caption("Ba truy vấn trình diễn, được chọn sau khi xem kết quả để minh hoạ, không phải bằng chứng thống kê. "
               "Bấm để tìm ngay.")
    for cot, x in zip(st.columns(len(dm.TRUY_VAN_TRINH_DIEN)), dm.TRUY_VAN_TRINH_DIEN):
        cot.markdown(f"**{x['nhan']}**")
        cot.button(x["cau"], key=f"trinh_dien_{x['ma']}", on_click=chon_cau, args=(x["cau"],), width="stretch")
    if not (bam or st.session_state.pop("tim_ngay", False)):
        return
    kq = dm.tim(mh, cau)
    if kq.thong_bao:
        st.warning(kq.thong_bao)
        return
    hien_tu_truy_van(kq)
    for x in dm.TRUY_VAN_TRINH_DIEN:
        if x["cau"] == kq.cau:
            st.info(x["giai_thich"])
    for col, ma in zip(st.columns(len(dm.PHUONG_PHAP)), dm.PHUONG_PHAP):
        with col:
            hien_cot(mh, kq, ma)


if __name__ == "__main__":
    main()                                             # Streamlit chạy file như script cho từng phiên
else:
    app = st.App(__file__, lifespan=khoi_dong)         # import một lần khi server khởi động
