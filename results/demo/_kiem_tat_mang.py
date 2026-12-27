"""Kiểm trong container: có đường ra Internet không, và demo có chạy đủ ba truy vấn trình diễn không (checklist ngày 19).

    python results/demo/_kiem_tat_mang.py            thử ra Internet, rồi chạy app/app.py qua AppTest với ba truy vấn
    python results/demo/_kiem_tat_mang.py mang       chỉ thử ra Internet (chạy ở container có mạng để đối chứng)

In một dòng JSON. Mọi lần gọi ``socket`` tới địa chỉ ngoài container trong lúc AppTest chạy đều được ghi lại.
"""
import json
import os
import socket
import sys
import time

sys.path.insert(0, ".")


def thu_mang() -> dict:
    ra = {}
    for ten, viec in (("phan_giai_ten_doi.org", lambda: socket.getaddrinfo("doi.org", 443)),
                      ("ket_noi_1.1.1.1:443", lambda: socket.create_connection(("1.1.1.1", 443), timeout=5).close())):
        try:
            viec()
            ra[ten] = "được"
        except OSError as e:
            ra[ten] = f"không được ({type(e).__name__})"
    return ra


def main():
    ra = {"mang": thu_mang()}
    if sys.argv[1:] != ["mang"]:
        goi_ngoai, that = [], socket.socket.connect

        def ghi(self, dia_chi):
            if self.family in (socket.AF_INET, socket.AF_INET6) and not str(dia_chi[0]).startswith(("127.", "::1")):
                goi_ngoai.append(str(dia_chi))
            return that(self, dia_chi)

        socket.socket.connect = ghi
        t0 = time.perf_counter()
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(os.path.abspath("app/app.py"), default_timeout=120).run()
        ra["apptest_mo_s"] = round(time.perf_counter() - t0, 2)
        from src import demo as dm
        ra["truy_van"] = []
        for x in dm.TRUY_VAN_TRINH_DIEN:
            at.button(key=f"trinh_dien_{x['ma']}").click().run()
            ra["truy_van"].append({"cau": x["cau"], "so_cot": len(at.subheader), "loi": len(at.exception) + len(at.error),
                                   "so_ket_qua": sum("](https://doi.org/" in m.value for m in at.markdown)})
        ra["so_lan_goi_ra_ngoai_container"] = len(goi_ngoai)
        ra["dia_chi_goi_ra_ngoai"] = sorted(set(goi_ngoai))
    print(json.dumps(ra, ensure_ascii=False))


if __name__ == "__main__":
    main()
