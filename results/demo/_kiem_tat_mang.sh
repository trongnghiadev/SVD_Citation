#!/bin/sh
# Kiểm demo khi không có đường ra Internet (checklist ngày 19). Không đụng tới mạng của máy chủ.
#
#   sh results/demo/_kiem_tat_mang.sh "<ghi chú máy>" [lần đầu của 3 lần đo thời gian]
#
# 1. Đối chứng: container lab bình thường ra được Internet (nếu không thì phép thử không có ý nghĩa).
# 2. Dựng demo với results/demo/_tat_mang.yaml (mạng Docker nội bộ), rồi trong chính container demo: thử ra Internet (phải
#    không được) và chạy app qua AppTest với ba truy vấn trình diễn, ghi mọi kết nối ra ngoài container.
# 3. Mở trang từ máy chủ bằng trình duyệt headless chặn mọi tên miền trừ localhost, bấm ba truy vấn, ghi mọi yêu cầu mạng.
# 4. Nếu có tham số thứ hai: đo thời gian mở 3 lần bằng _do_trang.mjs trong cùng điều kiện (cách "moi_khong_mang").
# 5. Dọn: xoá container demo, chuyen_tiep và mạng nội bộ do script này tạo.
# Kết quả: results/demo/tat_mang.json.
set -u
GHI_CHU="${1:-}"; LAN="${2:-}"
RA=results/demo/tat_mang.json
don() {
  docker compose --profile demo rm -sf demo chuyen_tiep >/dev/null 2>&1
  docker network rm svd-citation_kin >/dev/null 2>&1
}
docker compose --profile demo rm -sf demo >/dev/null 2>&1
doi_chung=$(docker compose run --rm -T lab python results/demo/_kiem_tat_mang.py mang 2>/dev/null | tail -1)
export COMPOSE_FILE="compose.yaml;results/demo/_tat_mang.yaml"
trap 'don; exit 130' INT TERM
docker compose --profile demo up -d demo >/dev/null 2>&1
i=0
until curl -sf http://127.0.0.1:8501/_stcore/health >/dev/null; do
  sleep 0.5; i=$((i + 1)); [ $i -ge 120 ] && { echo "server không lên"; docker compose --profile demo logs demo; don; exit 1; }
done
noi_bo=$(docker network inspect svd-citation_kin --format '{{.Internal}}')
mang_demo=$(docker inspect svd-citation-demo-1 --format '{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}')
trinh_duyet=$(node results/demo/_kiem_tat_mang.mjs)
trong=$(docker exec svd-citation-demo-1 python results/demo/_kiem_tat_mang.py 2>/dev/null | tail -1)
nhat_ky=$(docker compose --profile demo logs demo 2>/dev/null | grep -ci "error\|traceback\|External URL\|download")
printf '{"thoi_diem": "%s", "ghi_chu_may": "%s",\n "doi_chung_container_co_mang": %s,\n "mang_noi_bo": %s, "mang_cua_container_demo": "%s",\n "trong_container_demo": %s,\n "trinh_duyet_chan_ten_mien": %s,\n "so_dong_loi_hoac_tai_xuong_trong_log": %s}\n' \
  "$(date -Iseconds)" "$GHI_CHU" "$doi_chung" "$noi_bo" "${mang_demo% }" "${trong:-null}" "${trinh_duyet:-null}" "$nhat_ky" > "$RA"
cat "$RA"
if [ -n "$LAN" ]; then
  for k in 0 1 2; do
    node results/demo/_do_trang.mjs $((LAN + k)) "$GHI_CHU" moi_khong_mang
  done
fi
don
trap - INT TERM
