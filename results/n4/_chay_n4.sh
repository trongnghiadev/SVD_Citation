#!/bin/sh
# N4 hướng 1–2 (ngày 16): ghi docker ps trước/sau từng lượt vào _may.log, chạy với 4 luồng BLAS, chỉ truy vấn phát triển.
# Dùng: sh results/n4/_chay_n4.sh "<ghi chú máy>"
MAY=results/n4/_may.log
chay() {
  { echo "---- $(date '+%Y-%m-%d %H:%M:%S') docker ps truoc: $*"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "---- het"; } >> "$MAY"
  MSYS_NO_PATHCONV=1 docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 lab python "$@"
  echo "ma thoat $?" >> "$MAY"
  { echo "---- $(date '+%Y-%m-%d %H:%M:%S') docker ps sau: $*"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "---- het"; } >> "$MAY"
}
chay results/n4/_n4_huong1.py chinh "$1"
chay results/n4/_n4_huong1.py mo_rong "$1"
chay results/n4/_n4_huong2.py "$1"
