#!/bin/sh
# Chạy N9 trên máy chủ (Git Bash/sh): ghi docker ps trước và sau mỗi phần vào log, rồi chạy script đo với 4 luồng BLAS.
# Dùng: sh results/n9/_chay_n9.sh "<ghi chú máy>" thu3 k100 k10
# Giờ ở đầu dòng của script đo là giờ container (UTC); dòng '---- ... docker ps' là giờ máy (UTC+7).
LOG=results/n9/_do_n9.log
GHI_CHU="$1"; shift
for phan in "$@"; do
  { echo "---- $(date '+%Y-%m-%d %H:%M:%S') docker ps truoc khi do $phan:"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "---- het docker ps"; } >> "$LOG"
  MSYS_NO_PATHCONV=1 docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
    lab python results/n9/_do_n9.py "$GHI_CHU" "$phan"
  { echo "---- $(date '+%Y-%m-%d %H:%M:%S') docker ps sau khi do $phan:"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "---- het docker ps"; } >> "$LOG"
done
