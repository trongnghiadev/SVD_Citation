#!/bin/sh
# Chạy L2 trên máy chủ (Git Bash/sh): ghi docker ps trước và sau vào _may.log, 4 luồng BLAS như L1.
# Dùng: sh results/l2/_chay_l2.sh "<ghi chú máy>" [thư mục ra, mặc định results/l2]
RA=${2:-results/l2}
TEN=$(basename "$RA")
LOG=results/l2/_l2_$TEN.log
MAY=results/l2/_may.log
{ echo "== $(date -Iseconds) truoc khi chay L2 (ra $RA). Ghi chu: $1"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
MSYS_NO_PATHCONV=1 docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
  lab python results/l2/_l2.py --tap phat_trien --ra "$RA" > "$LOG" 2>&1
echo "ma thoat $?" >> "$LOG"
{ echo "== $(date -Iseconds) sau khi chay L2 (ra $RA)"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
