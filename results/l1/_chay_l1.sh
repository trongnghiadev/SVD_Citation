#!/bin/sh
# Chạy L1 trên máy chủ (Git Bash/sh): ghi docker ps trước và sau vào log, rồi chạy script với 4 luồng BLAS (như N1).
# Dùng: sh results/l1/_chay_l1.sh "<ghi chú máy>"
LOG=results/l1/_l1.log
MAY=results/l1/_may.log
{ echo "== $(date -Iseconds) truoc khi chay. Ghi chu: $1"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
MSYS_NO_PATHCONV=1 docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
  lab python results/l1/_l1.py --tap phat_trien > "$LOG" 2>&1
echo "ma thoat $?" >> "$LOG"
{ echo "== $(date -Iseconds) sau khi chay"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
