#!/bin/sh
# Đo một lần mở demo bằng compose (checklist ngày 18–19).
#
#   sh results/demo/_do_mo_demo.sh <lần> "<ghi chú máy>" <cách>   đo một lần (các bước 1–5 dưới đây); cách bắt buộc:
#                                                                 cu (mã ngày 18) | moi | moi_khong_mang (_kiem_tat_mang.sh)
#   sh results/demo/_do_mo_demo.sh trang <lần> <ms>               ghi thời gian mở trang đo bằng performance.now() trong
#                                                                 trình duyệt (khi trang hiện "Nạp dữ liệu") vào
#                                                                 results/demo/mo_demo_trinh_duyet.jsonl, kèm thời điểm
#
# Từ ngày 19 thường chạy qua results/demo/_do_trang.mjs: script đó gọi script này, tự mở trang và tự ghi thời gian.
#
# 1. Dừng và xoá container demo của dự án này (chỉ service demo), rồi `docker compose --profile demo up -d demo`.
# 2. Thời gian từ lệnh up đến khi /_stcore/health trả lời (tối đa 120 s; quá thì health_ms = null).
# 3. Chờ (tối đa 180 s) dòng DEMO_NAP_S trong log: app/app.py in thời gian nạp dữ liệu khi phiên trình duyệt
#    đầu tiên mở trang (cách cũ) hoặc khi server khởi động (cách mới). Trang được mở sau khi script in HEALTH_MS.
# 4. Đếm dòng "External URL" trong log (Streamlit không được gọi ra ngoài tra IP).
# 5. Dừng và xoá container demo (cả khi bị ngắt: trap). Ghi một dòng JSON vào results/demo/mo_demo.jsonl.
# Trường bo_dem_he_dieu_hanh lấy từ biến BO_DEM (mặc định "am": dữ liệu vừa được đọc ở lần trước). Biến DEMO_THU_MUC_REPO:
# thư mục chứa compose.yaml cần đo (mặc định thư mục hiện tại), để đo bản mã cũ dựng ở thư mục khác; file kết quả vẫn ghi ở
# thư mục hiện tại.
set -u
if [ "${1:-}" = "trang" ]; then
  printf '{"lan": %s, "trang_co_du_lieu_ms": %s, "thoi_diem": "%s"}\n' "$2" "$3" "$(date -Iseconds)" \
    >> results/demo/mo_demo_trinh_duyet.jsonl
  tail -1 results/demo/mo_demo_trinh_duyet.jsonl
  exit 0
fi
cach_dung() {
  echo "$1" >&2
  echo 'cách dùng: sh results/demo/_do_mo_demo.sh <lần, số nguyên> "<ghi chú máy>" <cu|moi|moi_khong_mang>' >&2
  exit 2
}
LAN="${1:-}"; GHI_CHU="${2:-}"; CACH="${3:-}"; BO_DEM="${BO_DEM:-am}"
case "$LAN" in ""|*[!0-9]*) cach_dung "thiếu <lần> hoặc <lần> không phải số nguyên" ;; esac
case "$CACH" in cu|moi|moi_khong_mang) ;; *) cach_dung "thiếu <cách> hoặc <cách> không hợp lệ: '$CACH'" ;; esac
RA=$(pwd)/results/demo/mo_demo.jsonl
cd "${DEMO_THU_MUC_REPO:-.}" || exit 2
ms() { date +%s%3N; }
don() { docker compose --profile demo rm -sf demo >/dev/null 2>&1; }
trap 'don; exit 130' INT TERM
truoc=$(docker ps -q | wc -l)
don
t0=$(ms)
docker compose --profile demo up -d demo >/dev/null 2>&1
health_ms=null
i=0
while [ $i -lt 1200 ]; do
  if curl -sf http://127.0.0.1:8501/_stcore/health >/dev/null; then health_ms=$(( $(ms) - t0 )); break; fi
  sleep 0.1; i=$((i + 1))
done
echo "HEALTH_MS $health_ms"
nap=""
if [ "$health_ms" != null ]; then
  i=0
  while [ $i -lt 1800 ]; do
    nap=$(docker compose --profile demo logs demo 2>/dev/null | grep -o "DEMO_NAP_S [0-9.]* doc_npz_s [0-9.]*" | head -1)
    [ -n "$nap" ] && break
    sleep 1; i=$((i + 10))
  done
  sleep 8      # giữ container để trình duyệt nhận xong trang và tìm thử một câu (không tính vào số đo nào)
fi
ext=$(docker compose --profile demo logs demo 2>/dev/null | grep -c "External URL")
don
trap - INT TERM
sau=$(docker ps -q | wc -l)
nap_s=$(echo "$nap" | awk '{print $2}'); npz_s=$(echo "$nap" | awk '{print $4}')
printf '{"lan": %s, "thoi_diem": "%s", "health_ms": %s, "nap_du_lieu_s": %s, "doc_npz_s": %s, "so_dong_external_url": %s, "docker_ps_truoc": %s, "docker_ps_sau": %s, "bo_dem_he_dieu_hanh": "%s", "cach": "%s", "ghi_chu_may": "%s"}\n' \
  "$LAN" "$(date -Iseconds)" "$health_ms" "${nap_s:-null}" "${npz_s:-null}" "$ext" "$truoc" "$sau" "$BO_DEM" "$CACH" "$GHI_CHU" >> "$RA"
tail -1 "$RA"
