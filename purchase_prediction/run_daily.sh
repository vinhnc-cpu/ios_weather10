#!/bin/bash
# Daily pipeline: update geo → build feature mart → predict all
# Schedule: 18:00 VN (11:00 UTC), sau khi raw_to_staging hoàn thành (~10 UTC)
#
# Log: /home/toh/purchase_prediction/logs/daily_YYYYMMDD.log

set -euo pipefail

PROJECT=/home/toh/purchase_prediction
DATE=$(date -d 'yesterday' +%Y-%m-%d)
LOG=$PROJECT/logs/daily_$(date +%Y%m%d).log

mkdir -p "$PROJECT/logs"
exec > >(tee -a "$LOG") 2>&1

echo "=== $(date '+%Y-%m-%d %H:%M:%S') START date=$DATE ==="

# 1. Update geo/device table từ raw GA4 cho ngày hôm qua
echo "[1/3] update_geo_table date=$DATE"
cd "$PROJECT" && PYTHONPATH="$PROJECT" python3 scripts/update_geo.py --date "$DATE"

# 2. Build feature mart snapshot
echo "[2/3] build_feature_mart date=$DATE"
cd "$PROJECT" && PYTHONPATH="$PROJECT" python3 features/build_feature_mart.py --date "$DATE"

# 3. Score tất cả users, ghi vào ios_weather10_user_all_scores
echo "[3/3] predict_all date=$DATE"
cd "$PROJECT" && PYTHONPATH="$PROJECT" python3 prediction/predict_all.py --date "$DATE"

echo "=== $(date '+%Y-%m-%d %H:%M:%S') DONE ==="
