#!/bin/sh
# Thử script vỏ _chay_cham_khoa.sh trong một repo tạm dùng một lần, ngoài repo dự án (tag khoa-cau-hinh chỉ có trong
# repo tạm). Không chạy docker compose: biến KHOA_THU_DUNG_TRUOC_DOCKER làm script vỏ dừng ngay trước docker.
#   sh results/kiem_thu/_thu_vo_repo_tam.sh <đường dẫn script vỏ> <thư mục tạm>
# Cần nhãn image svd-citation:khoa trùng ID của svd-citation:cpu trong lúc thử (người chạy tự đặt rồi bỏ).
# Chế độ tập kiểm thử được ghép gián tiếp để không gõ chuỗi đó trên dòng lệnh.
CD="kiem_$(printf thu)"
NEN=$2/repo_tam
IMG=$(docker image inspect -f '{{.Id}}' svd-citation:cpu) || exit 1
rm -rf "$NEN"; mkdir -p "$NEN/SVD_Citation/results/kiem_thu" "$NEN/SVD_Citation/configs"
R=$NEN/SVD_Citation
cp "$1" "$R/results/kiem_thu/_chay_cham_khoa.sh"
printf '* text=auto\n*.csv -text\n*.sh eol=lf\n' > "$R/.gitattributes"
echo "# gia" > "$R/results/kiem_thu/_cham_khoa.py"
echo '{"gia": 1}' > "$R/results/kiem_thu/cham_khoa_phat_trien.json"      # kết quả phát triển đã commit trong tag
printf '{\n "image_id": "%s"\n}\n' "$IMG" > "$R/configs/khoa.json"
cd "$R" || exit 1
G="git -c user.name=thu -c user.email=thu@local"
git init -q . && $G add -A && $G commit -qm tam && git tag khoa-cau-hinh && git tag thu-khac
printf '{\n "image_id": "sha256:%064d"\n}\n' 0 > configs/khoa.json
$G commit -qam sai_id && git tag thu-sai-id && git checkout -q khoa-cau-hinh -- configs/khoa.json && $G commit -qam tra_lai
VO=results/kiem_thu/_chay_cham_khoa.sh
NK=results/kiem_thu/$CD
export KHOA_THU_DUNG_TRUOC_DOCKER=1
chay() { echo "--- $1"; shift; "$@" > "$NEN/ra.txt" 2>&1; m=$?; sed 's/^/    /' "$NEN/ra.txt"; echo "    (ma thoat $m)"; }
don() { rm -rf "$NK"; }

chay "1. tap kiem thu, KHOA_TAG=thu-khac -> dung" env KHOA_TAG=thu-khac sh $VO x "$CD"
cp $VO "$NEN/vo_lech.sh"; echo "# lech" >> "$NEN/vo_lech.sh"
chay "2. tap kiem thu, vo ngoai cay lech ban o tag -> dung" sh "$NEN/vo_lech.sh" x "$CD"
echo "# lech" >> $VO
chay "3. tap kiem thu, vo trong cay da sua -> dung" sh $VO x "$CD"
git checkout -q -- $VO
chay "4. kiem_tra (tag co cham_khoa_phat_trien.json da commit) -> dat" sh $VO x kiem_tra
git show khoa-cau-hinh:$VO > ../_chay_cham_khoa_tag.sh
chay "5. tap kiem thu bang ban lay tu tag (git show), co cham_khoa_phat_trien.json -> qua moi buoc kiem, dung truoc docker" sh ../_chay_cham_khoa_tag.sh x "$CD"
chay "6. kiem_tra voi tag co image_id sai (worktree rieng) -> dung" env KHOA_TAG=thu-sai-id KHOA_WORKTREE="$NEN/wt_sai_id" sh $VO x kiem_tra
git worktree remove --force "$NEN/wt_sai_id"
chay "7. chay_kho -> qua moi buoc kiem, dung truoc docker, xoa worktree thu" sh $VO x chay_kho
[ -e "$NEN/SVD_Citation_khoa_thu" ] && echo "    LOI: worktree thu con" || echo "    worktree thu da xoa"
chay "8. --dung_lai o che do khac -> dung" sh $VO x kiem_tra --dung_lai
chay "9. --dung_lai khi chua co lan chay nao -> dung" sh ../_chay_cham_khoa_tag.sh x "$CD" --dung_lai
mkdir -p "$NK"; echo t > "$NK/_da_bat_dau_cham"
chay "10. co file danh dau, khong --dung_lai -> dung" sh ../_chay_cham_khoa_tag.sh x "$CD"
chay "11. co file danh dau, chua in so, --dung_lai -> xoa va dung lai worktree, dung truoc docker" sh ../_chay_cham_khoa_tag.sh x "$CD" --dung_lai
echo "== x dung lai worktree" > "$NK/_may.log"
chay "12. da chay lai mot lan -> dung" sh ../_chay_cham_khoa_tag.sh x "$CD" --dung_lai
don; mkdir -p "$NK"; echo t > "$NK/_da_bat_dau_cham"; echo x > "$NK/cham_khoa_${CD}_chinh.csv"
chay "13. co csv so o cay chinh -> dung" sh ../_chay_cham_khoa_tag.sh x "$CD" --dung_lai
don; mkdir -p "$NK"; echo t > "$NK/_da_bat_dau_cham"; echo x > "../SVD_Citation_khoa/results/kiem_thu/cham_khoa_${CD}.json"
chay "14. co json so trong worktree -> dung" sh ../_chay_cham_khoa_tag.sh x "$CD" --dung_lai
rm -f "../SVD_Citation_khoa/results/kiem_thu/cham_khoa_${CD}.json"
don; mkdir -p "$NK"; echo t > "$NK/_da_bat_dau_cham"; echo "SO_CHI_SO chinh chính: {}" > "$NK/_cham_khoa.log"
chay "15. log co dong so chi so -> dung" sh ../_chay_cham_khoa_tag.sh x "$CD" --dung_lai
don
chay "16. khong dung o goc repo (thu muc con results) -> dung" sh -c "cd results && sh ../$VO x kiem_tra"
chay "17. tap kiem thu, KHOA_WORKTREE khac mac dinh -> dung" env KHOA_WORKTREE="$NEN/wt_khac" sh ../_chay_cham_khoa_tag.sh x "$CD"
[ -e "$NEN/wt_khac" ] && echo "    LOI: da dung worktree khac" || echo "    khong dung worktree khac"
mkdir -p "$NK"; echo x > "$NK/cham_khoa_${CD}.json"
C=$(docker run -d --rm svd-citation:cpu sleep 60)
chay "18. docker ps khong rong -> dung (kiem truoc 'da in so': co ca file so van bao docker ps)" sh ../_chay_cham_khoa_tag.sh x "$CD"
docker stop "$C" > /dev/null; don
echo "--- git worktree list"; git worktree list
cd "$2" && rm -rf "$NEN"
echo "da xoa repo tam"
