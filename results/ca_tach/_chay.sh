#!/bin/sh
# Chạy đủ khảo sát (Git Bash/sh): 16 biến thể chia 3 container, mỗi cái 2 luồng BLAS; rồi k lớn từng tập, 4 luồng; rồi gộp.
# Thời gian chạy không được báo cáo, nên chạy song song không ảnh hưởng kết quả.
D=results/ca_tach
chay() { L=$1; shift; docker compose run --rm -T -e OPENBLAS_NUM_THREADS=$L -e OMP_NUM_THREADS=$L lab python $D/_tach_ca.py "$@"; }
chay 2 a --tap mo_rong --phan 0/2 > $D/_a_mo_rong_0.log 2>&1 & P2=$!
chay 2 a --tap mo_rong --phan 1/2 > $D/_a_mo_rong_1.log 2>&1 & P3=$!
{ chay 2 a --tap chinh > $D/_a_chinh.log 2>&1 && chay 2 b --tap chinh > $D/_b_chinh.log 2>&1; } & P1=$!
wait $P1 && wait $P2 && wait $P3 || exit 1
chay 4 b --tap mo_rong > $D/_b_mo_rong.log 2>&1 || exit 1
chay 4 gop
