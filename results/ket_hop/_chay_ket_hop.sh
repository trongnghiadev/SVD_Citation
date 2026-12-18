#!/bin/sh
# Chạy phần kết hợp trên máy chủ (Git Bash/sh): ghi docker ps trước và sau vào log, 4 luồng BLAS (như N1, L1).
# Dùng: sh results/ket_hop/_chay_ket_hop.sh "<ghi chú máy>" [các phần: kiem_tra_ma quet e1 p1]
GHI_CHU=$1; shift
PHAN=${*:-kiem_tra_ma quet e1 p1}
TEN=$(echo "$PHAN" | tr ' ' '_')
LOG=results/ket_hop/_ket_hop_$TEN.log
MAY=results/ket_hop/_may.log
{ echo "== $(date -Iseconds) truoc khi chay ($PHAN). Ghi chu: $GHI_CHU"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
MSYS_NO_PATHCONV=1 docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
  lab python results/ket_hop/_ket_hop.py --tap phat_trien --phan $PHAN > "$LOG" 2>&1
echo "ma thoat $?" >> "$LOG"
{ echo "== $(date -Iseconds) sau khi chay ($PHAN)"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
