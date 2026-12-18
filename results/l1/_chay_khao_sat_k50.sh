#!/bin/sh
# Chạy khảo sát phụ L1 k = 50 (Git Bash/sh): ghi docker ps trước và sau vào _may.log, 4 luồng BLAS như ngày 12.
# Dùng: sh results/l1/_chay_khao_sat_k50.sh "<ghi chú máy>"
LOG=results/l1/_khao_sat_k50.log
MAY=results/l1/_may.log
{ echo "== $(date -Iseconds) truoc khao sat k=50. Ghi chu: $1"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
MSYS_NO_PATHCONV=1 docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
  lab python results/l1/_khao_sat_k50.py --tap phat_trien > "$LOG" 2>&1
echo "ma thoat $?" >> "$LOG"
{ echo "== $(date -Iseconds) sau khao sat k=50"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
