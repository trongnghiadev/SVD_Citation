#!/bin/sh
# Tái lập kết quả ngày 11–14 trong một container mới (checklist ngày 15). Chạy trên máy chủ (Git Bash/sh):
#   sh results/khoa/_chay_tai_lap.sh "<ghi chú máy>" [chinh] [phu]
# Ghi: commit HEAD, trạng thái git của mã và kết quả, docker ps trước/sau vào _may.log; danh sách blob của commit
# (git ls-tree) vào _cay_ma.tam để _tai_lap.py kiểm mã chép sang thư mục làm việc. 4 luồng BLAS như ngày 12–14.
GHI_CHU=$1; shift
NHOM=${*:-chinh phu}
MAY=results/khoa/_may.log
LOG=results/khoa/_tai_lap.log
COMMIT=$(git rev-parse HEAD)
BAN=$(git status --porcelain -- src configs results/danh_gia results/l1 results/ket_hop results/ca)
{ echo "== $(date -Iseconds) truoc khi tai lap ($NHOM). Ghi chu: $GHI_CHU"; echo "commit $COMMIT"
  echo "git status (src, configs, results 11-14):"; echo "${BAN:-  sach}"
  docker version --format 'docker client {{.Client.Version}} | server {{.Server.Version}}'
  docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
if [ -n "$BAN" ]; then echo "Mã hoặc kết quả khác HEAD; dừng." | tee -a "$MAY"; exit 1; fi
git ls-tree -r "$COMMIT" > results/khoa/_cay_ma.tam
MSYS_NO_PATHCONV=1 docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
  lab python results/khoa/_tai_lap.py --cay results/khoa/_cay_ma.tam --commit "$COMMIT" --nhom $NHOM > "$LOG" 2>&1
echo "ma thoat $?" >> "$LOG"
rm -f results/khoa/_cay_ma.tam
BAN=$(git status --porcelain -- src configs results/danh_gia results/l1 results/ket_hop results/ca)
{ echo "== $(date -Iseconds) sau khi tai lap ($NHOM)"; echo "git status (src, configs, results 11-14):"; echo "${BAN:-  sach}"
  docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
