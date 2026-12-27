#!/bin/sh
# N4 hướng 7, phần CPU: chạy _n4_huong7_luong.py trong Docker với trần 8 luồng BLAS (script tự đặt 1, 2, 4, 8 trong
# cùng tiến trình), ghi docker ps trước/sau và mã thoát vào results/n4/_may.log. Chỉ truy vấn phát triển.
# Dùng: sh results/n4/_chay_huong7.sh "<ghi chú máy>" <chinh|mo_rong|bo_sung>  (bo_sung: _n4_huong7_bo_sung.py)
# Đối số thứ ba tuỳ chọn, ví dụ --khoa=chinh_luot2: ghi lượt lặp lại vào khoá khác của json.
GHI="$1"; TAP="$2"
MAY=results/n4/_may.log
SCRIPT=results/n4/_n4_huong7_luong.py
[ "$TAP" = bo_sung ] && { SCRIPT=results/n4/_n4_huong7_bo_sung.py; TAP=; }
{ echo "---- $(date '+%Y-%m-%d %H:%M:%S') docker ps truoc: $SCRIPT $TAP"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "---- het"; } >> "$MAY"
MSYS_NO_PATHCONV=1 docker compose run --rm -e OPENBLAS_NUM_THREADS=8 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 lab python "$SCRIPT" $TAP "$GHI" $3
MA=$?
echo "ma thoat $MA" >> "$MAY"
{ echo "---- $(date '+%Y-%m-%d %H:%M:%S') docker ps sau: $SCRIPT $TAP"; docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "---- het"; } >> "$MAY"
exit $MA
