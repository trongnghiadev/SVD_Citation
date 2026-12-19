#!/bin/sh
# Ngày 17 (N4 hướng 3–4, N10, N5): chạy một script trong Docker với 4 luồng BLAS, ghi docker ps trước/sau và mã
# thoát vào results/<thư mục>/_may.log. Chỉ truy vấn phát triển.
# Dùng: sh results/n4/_chay_ngay17.sh <n4|n10|n5> "<ghi chú máy>" <script.py> [tham số...]
THU=results/$1; GHI="$2"; shift 2
mkdir -p "$THU"
MAY=$THU/_may.log
{ echo "---- $(date '+%Y-%m-%d %H:%M:%S') docker ps truoc: $*"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "---- het"; } >> "$MAY"
SCRIPT=$1; shift
MSYS_NO_PATHCONV=1 docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 lab python "$SCRIPT" "$@" "$GHI"
MA=$?
echo "ma thoat $MA" >> "$MAY"
{ echo "---- $(date '+%Y-%m-%d %H:%M:%S') docker ps sau: $SCRIPT $*"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "---- het"; } >> "$MAY"
exit $MA
