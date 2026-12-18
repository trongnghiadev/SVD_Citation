#!/bin/sh
# Chạy N1 trên máy chủ (Git Bash/sh): ghi docker ps trước và sau mỗi tập vào log, rồi chạy script đo với 4 luồng BLAS.
# Dùng: sh results/n1/_chay_n1.sh "<ghi chú máy>"
LOG=results/n1/_do_n1.log
for tap in chinh mo_rong; do
  { echo "---- $(date '+%Y-%m-%d %H:%M:%S') docker ps truoc khi do $tap:"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "---- het docker ps"; } >> "$LOG"
  MSYS_NO_PATHCONV=1 docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
    lab python results/n1/_do_n1.py "$tap" "$1"
  { echo "---- $(date '+%Y-%m-%d %H:%M:%S') docker ps sau khi do $tap:"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "---- het docker ps"; } >> "$LOG"
done
