"""Đối chiếu S3, S6 trong N1 (``results/n1/n1.json``) với ngày 8 (``results/svd/s3_s6.json``), tập chính.

Chỉ đọc hai file JSON, không chạy lại thuật toán nào. Hai lần đo dùng cùng ma trận, cùng seed 0–4, nhưng khác số
luồng BLAS (ngày 8: mặc định; N1: 4). Với mỗi cấu hình và mỗi chỉ số, ghi lệch tương đối lớn nhất qua 5 seed
:math:`\\max_s |x_{N1}(s) - x_{ngày 8}(s)| / |x_{ngày 8}(s)|`.

Chạy: ``docker compose run --rm lab python results/n1/_doi_chieu_ngay8.py``; ghi ``results/n1/doi_chieu_ngay8.json``.
"""
import json

CAP = {"S3_gauss_q0": "S3_q0", "S3_gauss_q1": "S3_q1", "S3_gauss_q2": "S3_q2", "S3_gauss_q4": "S3_q4",
       "S3_gauss_q5": "S3_q5", "S6_b20_q18": "S6_b20_q18", "S6_b60_q18": "S6_b60_q18"}
CHI_SO = ("sai_so_sigma", "phan_du", "mat_truc_giao", "do_vuot_toi_uu")


def main():
    cu = json.load(open("results/svd/s3_s6.json", encoding="utf8"))["chinh"]["ket_qua"]
    moi = json.load(open("results/n1/n1.json", encoding="utf8"))["chinh"]
    ra = {"nguon": ["results/svd/s3_s6.json (ngay 8)", "results/n1/n1.json (N1)"],
          "dinh_nghia": "max qua seed 0-4 cua |N1 - ngay8| / |ngay8|", "ket_qua": {}}
    lon_nhat = {x: 0.0 for x in CHI_SO}
    for k in ("k100", "k300"):
        for a, b in CAP.items():
            if a not in cu.get(k, {}) or b not in moi.get(k, {}):
                continue
            sa = {d["seed"]: d for d in cu[k][a]["tung_seed"]}
            sb = {d["seed"]: d for d in moi[k][b]["tung_lan"]}
            assert sorted(sa) == sorted(sb) == [0, 1, 2, 3, 4]
            o = {}
            for x in CHI_SO:
                o[x] = max(abs(sb[s][x] - sa[s][x]) / abs(sa[s][x]) for s in sa)
                if x != "mat_truc_giao":      # mất trực giao cỡ 1e-15: lệch tương đối không có nghĩa
                    lon_nhat[x] = max(lon_nhat[x], o[x])
            o["so_cot_khop"] = all(sb[s]["cot_A"] + sb[s]["cot_At"] == sa[s]["so_cot_nhan"] for s in sa)
            ra["ket_qua"][f"{k}/{b}"] = o
    ra["lech_lon_nhat"] = {x: v for x, v in lon_nhat.items() if x != "mat_truc_giao"}
    with open("results/n1/doi_chieu_ngay8.json", "w", encoding="utf8", newline="\n") as f:
        json.dump(ra, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps(ra["lech_lon_nhat"]), all(v["so_cot_khop"] for v in ra["ket_qua"].values()))


if __name__ == "__main__":
    main()
