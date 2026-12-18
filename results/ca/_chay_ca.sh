#!/bin/sh
# Chạy CA1, CA2, T3 trên máy chủ (Git Bash/sh): ghi docker ps trước và sau vào log, 4 luồng BLAS (như N1, L1, H2).
# Dùng: sh results/ca/_chay_ca.sh "<ghi chú máy>" [các phần: kiem_tra_ma quet t3]
GHI_CHU=$1; shift
PHAN=${*:-kiem_tra_ma quet t3}
TEN=$(echo "$PHAN" | tr ' ' '_')
LOG=results/ca/_ca_$TEN.log
MAY=results/ca/_may.log
{ echo "== $(date -Iseconds) truoc khi chay ($PHAN). Ghi chu: $GHI_CHU"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
MSYS_NO_PATHCONV=1 docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
  lab python results/ca/_ca.py --tap phat_trien --phan $PHAN > "$LOG" 2>&1
echo "ma thoat $?" >> "$LOG"
{ echo "== $(date -Iseconds) sau khi chay ($PHAN)"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
