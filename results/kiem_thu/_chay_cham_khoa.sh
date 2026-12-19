#!/bin/sh
# Chấm các cấu hình đã khoá (configs/khoa.json). Chạy trên máy chủ (Git Bash/sh) từ thư mục repo chính:
#   sh results/kiem_thu/_chay_cham_khoa.sh "<ghi chú máy>" <chế độ> [--dung_lai]
# Ngày 20 chạy bản lấy từ tag (không chạy bản trong cây chính):
#   git show khoa-cau-hinh:results/kiem_thu/_chay_cham_khoa.sh > ../_chay_cham_khoa_tag.sh   (trong Git Bash)
#   sh ../_chay_cham_khoa_tag.sh "<ghi chú máy>" kiem_thu
#
# Chế độ:
#   phat_trien  chấm truy vấn phát triển ngay trong cây chính (image svd-citation:cpu); _cham_khoa.py chỉ cảnh báo
#               khi mã khác bản khoá và ghi doi_chieu_phat_trien.json.
#   kiem_tra    chỉ kiểm tag, worktree khoá ../SVD_Citation_khoa và image svd-citation:khoa; dừng trước docker,
#               không ghi file kết quả.
#   chay_kho    kiểm như kiem_tra trên một worktree RIÊNG ../SVD_Citation_khoa_thu (dựng mới), chấm truy vấn phát
#               triển từ đó, chép kết quả về results/kiem_thu/chay_kho/ rồi xoá worktree thử. Không chạm worktree khoá.
#   kiem_thu    ngày 20, đúng một lần: tag bắt buộc là khoa-cau-hinh; script vỏ phải trùng bản ở tag; không có container
#               nào đang chạy; chấm tập kiểm thử từ worktree khoá. --dung_lai: chạy lại theo quy tắc dưới đây.
#
# Phương án worktree (a): nhánh chính vẫn commit được sau tag, nên không đòi HEAD = tag hay cây chính sạch. Ở các
# chế độ dùng worktree: tag tồn tại; .git của worktree là file; worktree ở đúng commit của tag và sạch; image
# svd-citation:khoa có ID trùng moi_truong.image_id trong khoa.json của worktree. Container dùng service "cham" của
# compose.yaml trong worktree (gắn worktree vào /lab, mọi /data chỉ đọc), image LAB_IMAGE=svd-citation:khoa.
# Chỉ ghi file sau mọi bước kiểm: log ở results/kiem_thu/<chế độ>/ của cây chính; _cham_khoa.py ghi kết quả trong
# worktree; mã thoát 0 thì chép về cùng thư mục đó.
#
# Quy tắc chạy lại (khoa.json, chay_kiem_thu.chay_lai), chỉ cho chế độ tập kiểm thử. "Đã in số" nghĩa là có một file
# cham_khoa_<tập kiểm thử>* (json hoặc csv) ở results/kiem_thu/kiem_thu/ hay trong worktree, hoặc log có dòng bắt đầu
# bằng "SO_CHI_SO" (_cham_khoa.py chấm xong cả hai tập rồi mới ghi mọi file số và in dòng này). Ngay trước docker, script ghi file
# đánh dấu _da_bat_dau_cham. Có file đánh dấu mà chưa in số thì được chạy lại đúng một lần bằng --dung_lai: worktree
# cũ bị xoá bằng git worktree remove --force và dựng mới; cả hai lần ghi vào _may.log. Đã in số thì không chạy lại.
GHI_CHU=$1
CHE_DO=${2:-phat_trien}
DUNG_LAI=$3
TAG_KHOA=khoa-cau-hinh
TAP_KT=kiem_thu
GOC=$(pwd)
VO=$0

dung() {
  echo "Dừng: $1"
  # chay_kho: không để lại worktree thử khi dừng giữa chừng
  if [ -n "$WT_THU" ] && [ -e "$WT_THU" ]; then git -C "$GOC" worktree remove --force "$WT_THU"; fi
  exit 1
}

# Phải đứng ở gốc repo chính: mọi đường dẫn (results/..., ../SVD_Citation_khoa) tính từ đây.
TIEN_TO=$(git rev-parse --show-prefix 2>/dev/null) || dung "không ở trong repo git; chạy từ gốc repo chính"
[ -z "$TIEN_TO" ] || dung "không đứng ở gốc repo (đang ở $TIEN_TO); chạy từ gốc repo chính"

kiem_worktree() {   # $1 = đường dẫn worktree; dùng TAG, TAG_COMMIT
  [ -f "$1/.git" ] || dung "$1 không phải worktree (.git phải là file)"
  [ "$(git -C "$1" rev-parse HEAD)" = "$TAG_COMMIT" ] || dung "worktree $1 không ở commit của tag $TAG"
  [ -z "$(git -C "$1" status --porcelain)" ] || dung "worktree $1 không sạch"
}

kiem_image() {      # $1 = worktree; bắt buộc ($2 = "bat_buoc") hoặc bỏ qua nếu commit chưa có khoa.json
  f="$1/configs/khoa.json"
  if [ ! -f "$f" ]; then
    [ "$2" = bat_buoc ] && dung "commit của tag không có configs/khoa.json"
    echo "Bỏ qua kiểm image: commit của tag chưa có configs/khoa.json."; return 0
  fi
  can=$(grep -o '"image_id": "sha256:[0-9a-f]*"' "$f" | grep -o 'sha256:[0-9a-f]*')
  co=$(docker image inspect -f '{{.Id}}' svd-citation:khoa 2>/dev/null) || dung "chưa có nhãn image svd-citation:khoa"
  [ "$co" = "$can" ] || dung "ID của svd-citation:khoa ($co) khác moi_truong.image_id ($can)"
  echo "Đạt: svd-citation:khoa = $co trùng khoa.json."
}

da_in_so() {        # trả 0 nếu đã in số của tập kiểm thử (file số ở cây chính hoặc worktree, hoặc dòng số trong log)
  for f in "$NHAT_KY"/cham_khoa_"$TAP_KT"* "$WT"/results/kiem_thu/cham_khoa_"$TAP_KT"*; do
    [ -e "$f" ] && { echo "có file số $f"; return 0; }
  done
  grep -q '^SO_CHI_SO' "$NHAT_KY/_cham_khoa.log" 2>/dev/null && { echo "log có dòng số chỉ số"; return 0; }
  return 1
}

case "$CHE_DO" in
  phat_trien)
    THU_MUC=$GOC; TAG_COMMIT=""; WT_TEN=""; TAP=phat_trien; ANH=svd-citation:cpu ;;
  kiem_tra|chay_kho|"$TAP_KT")
    WT_MAC_DINH=$(cd .. && pwd)/SVD_Citation_khoa
    if [ "$CHE_DO" = "$TAP_KT" ]; then
      # Kiểm container trước mọi phép kiểm khác (trước da_in_so và mọi lệnh worktree remove).
      [ -z "$(docker ps -q)" ] || dung "đang có container chạy (docker ps không rỗng); dừng chúng trước khi chấm"
      [ -z "$KHOA_TAG" ] || [ "$KHOA_TAG" = "$TAG_KHOA" ] || dung "chế độ này chỉ dùng tag $TAG_KHOA (KHOA_TAG=$KHOA_TAG)"
      [ -z "$KHOA_WORKTREE" ] || [ "$KHOA_WORKTREE" = "$WT_MAC_DINH" ] \
        || dung "chế độ này chỉ dùng worktree $WT_MAC_DINH (KHOA_WORKTREE=$KHOA_WORKTREE)"
      TAG=$TAG_KHOA
    else
      TAG=${KHOA_TAG:-$TAG_KHOA}
    fi
    TAG_COMMIT=$(git rev-parse -q --verify "refs/tags/$TAG^{commit}") || dung "chưa có tag $TAG"
    if [ "$CHE_DO" = "$TAP_KT" ]; then
      [ "$(git hash-object "$VO")" = "$(git rev-parse -q --verify "$TAG:results/kiem_thu/_chay_cham_khoa.sh")" ] \
        || dung "script vỏ đang chạy khác bản ở tag $TAG"
    fi
    if [ "$CHE_DO" = chay_kho ]; then
      WT=${KHOA_WORKTREE_THU:-$(cd .. && pwd)/SVD_Citation_khoa_thu}
      if [ -e "$WT" ]; then git worktree remove --force "$WT" || dung "không xoá được worktree thử cũ $WT"; fi
    else
      WT=${KHOA_WORKTREE:-$WT_MAC_DINH}
    fi
    NHAT_KY=$GOC/results/kiem_thu/$CHE_DO
    [ -z "$DUNG_LAI" ] || [ "$DUNG_LAI" = --dung_lai ] || dung "đối số thứ ba không hợp lệ: $DUNG_LAI"
    [ -z "$DUNG_LAI" ] || [ "$CHE_DO" = "$TAP_KT" ] || dung "--dung_lai chỉ dùng cho chế độ chấm tập kiểm thử"
    if [ "$CHE_DO" = "$TAP_KT" ]; then
      ly_do=$(da_in_so) && dung "đã in số ($ly_do); không chạy lại"
      if [ -e "$NHAT_KY/_da_bat_dau_cham" ]; then
        [ "$DUNG_LAI" = --dung_lai ] || dung "đã có một lần chạy chưa in số; chỉ chạy lại bằng --dung_lai khi lỗi kỹ thuật"
        grep -q 'dung lai worktree' "$NHAT_KY/_may.log" 2>/dev/null && dung "đã chạy lại một lần; quy tắc chỉ cho chạy lại đúng một lần"
        git worktree remove --force "$WT" 2>/dev/null; [ -e "$WT" ] && dung "không xoá được worktree cũ $WT"
        DA_DUNG_LAI=1
      else
        [ -z "$DUNG_LAI" ] || dung "chưa có lần chạy nào (không có _da_bat_dau_cham); không dùng --dung_lai"
      fi
    fi
    if [ ! -e "$WT" ]; then git worktree add --detach "$WT" "$TAG_COMMIT" >/dev/null || dung "không dựng được worktree $WT"; fi
    [ "$CHE_DO" = chay_kho ] && WT_THU=$WT
    kiem_worktree "$WT"
    WT_TEN=$(basename "$(git -C "$WT" rev-parse --git-dir)")
    echo "Đạt: tag $TAG = $TAG_COMMIT; worktree $WT ở đúng commit đó và sạch."
    if [ "$CHE_DO" = kiem_tra ]; then kiem_image "$WT"; exit 0; fi
    kiem_image "$WT" bat_buoc
    [ -f "$WT/results/kiem_thu/_cham_khoa.py" ] || dung "commit của tag không có results/kiem_thu/_cham_khoa.py"
    THU_MUC=$WT; ANH=svd-citation:khoa
    if [ "$CHE_DO" = chay_kho ]; then TAP=phat_trien; else TAP=$TAP_KT; fi ;;
  *) echo "Chế độ không hợp lệ: $CHE_DO"; exit 2 ;;
esac

IMG=$(docker image inspect -f '{{.Id}}' "$ANH") || dung "không có image $ANH"
# Chỉ để thử script trong repo tạm: dừng ở đây, sau mọi bước kiểm và trước khi ghi file hay gọi docker.
if [ -n "$KHOA_THU_DUNG_TRUOC_DOCKER" ]; then
  echo "Đạt mọi bước kiểm; dừng trước docker (chế độ thử)."
  if [ -n "$WT_THU" ]; then git worktree remove --force "$WT_THU" && echo "Đã xoá worktree thử."; fi
  exit 3
fi

# Từ đây mới ghi file (sau mọi bước kiểm).
NHAT_KY=$GOC/results/kiem_thu/$CHE_DO
mkdir -p "$NHAT_KY"
MAY=$NHAT_KY/_may.log
LOG=$NHAT_KY/_cham_khoa.log
{ [ -n "$DA_DUNG_LAI" ] && echo "== $(date -Iseconds) dung lai worktree $(basename "$WT") (quy tac chay lai, lan 2)"
  echo "== $(date -Iseconds) truoc khi cham (che do $CHE_DO, tap $TAP). Ghi chu: $GHI_CHU"
  echo "thu muc $(basename "$THU_MUC") | HEAD $(git -C "$THU_MUC" rev-parse HEAD) | tag ${TAG:-khong dung} ${TAG_COMMIT} | image $ANH $IMG"
  docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
if [ "$THU_MUC" != "$GOC" ]; then
  # Không để kết quả cũ của commit (vd. cham_khoa_phat_trien.json đã commit) bị chép nhầm như kết quả mới.
  rm -f "$THU_MUC"/results/kiem_thu/cham_khoa_"$TAP"*
  [ "$TAP" = phat_trien ] && rm -f "$THU_MUC"/results/kiem_thu/doi_chieu_*
fi
# chay_kho: bỏ kết quả của lần chay_kho trước ở cây chính, để thư mục chỉ chứa kết quả của lần này.
[ "$CHE_DO" = chay_kho ] && rm -f "$NHAT_KY"/cham_khoa_* "$NHAT_KY"/doi_chieu_*
[ "$CHE_DO" = "$TAP_KT" ] && date -Iseconds > "$NHAT_KY/_da_bat_dau_cham"
cd "$THU_MUC" || exit 1
LAB_IMAGE=$ANH MSYS_NO_PATHCONV=1 docker compose run --rm -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 \
  -e MKL_NUM_THREADS=4 -e KHOA_TAG_COMMIT="$TAG_COMMIT" -e KHOA_IMAGE_ID="$IMG" -e KHOA_WORKTREE_TEN="$WT_TEN" \
  cham python results/kiem_thu/_cham_khoa.py --tap "$TAP" >> "$LOG" 2>&1
MA=$?
echo "ma thoat $MA" >> "$LOG"
{ echo "== $(date -Iseconds) sau khi cham (che do $CHE_DO), ma thoat $MA"
  docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}'; echo "== het docker ps"; } >> "$MAY"
cd "$GOC" || exit 1
if [ "$THU_MUC" != "$GOC" ]; then
  KQ=$THU_MUC/results/kiem_thu
  if [ "$MA" -eq 0 ]; then
    cp "$KQ"/cham_khoa_"$TAP"* "$NHAT_KY/"
    [ "$TAP" = phat_trien ] && cp "$KQ"/doi_chieu_phat_trien.json "$NHAT_KY/"
  else
    echo "Mã thoát $MA: không chép kết quả; xem $LOG"
  fi
  if [ "$CHE_DO" = chay_kho ]; then git worktree remove --force "$THU_MUC" && echo "Đã xoá worktree thử $THU_MUC."; fi
fi
exit $MA
