#!/bin/bash
#SBATCH --job-name=news_features_3tickers
#SBATCH --partition=tue.default.q
#SBATCH --time=18:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --output=/home/%u/finsight_persist/FinSight_AI/logs/%x_%j.out
#SBATCH --error=/home/%u/finsight_persist/FinSight_AI/logs/%x_%j.err

set -euo pipefail

REPO_DIR="/home/$USER/finsight_persist/FinSight_AI"
VENV_DIR="$REPO_DIR/.venv"
LOCAL_NEWS_DATASET="${LOCAL_NEWS_DATASET:-/home/$USER/finsight_persist/hf_full_train_saved}"
START_DATE="${START_DATE:-2015-01-01}"
END_DATE="${END_DATE:-2025-12-31}"
MAX_NEWS="${MAX_NEWS:-100000}"
DEVICE="${DEVICE:-cpu}"

mkdir -p "$REPO_DIR/logs" "$REPO_DIR/outputs"
cd "$REPO_DIR"

if [[ ! -d "$VENV_DIR" ]]; then
  python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

export PYTHONUNBUFFERED=1
export FINSIGHT_USE_IMPACT_STUDENT=1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python generate_daily_news_features_csv.py \
  --ticker XOM \
  --company-name "Exxon Mobil" \
  --aliases "Exxon Mobil,ExxonMobil,Exxon,Mobil,Exxon Mobil Corporation" \
  --output "$REPO_DIR/outputs/xom_features.csv" \
  --start-date "$START_DATE" \
  --end-date "$END_DATE" \
  --out-dir "$REPO_DIR/outputs/xom_news_daily_builder" \
  --device "$DEVICE" \
  --local-news-dataset-path "$LOCAL_NEWS_DATASET" \
  --local-news-sampling-mode random \
  --max-news "$MAX_NEWS"

python generate_daily_news_features_csv.py \
  --ticker BA \
  --company-name "Boeing" \
  --aliases "Boeing,The Boeing Company,Boeing Co" \
  --output "$REPO_DIR/outputs/ba_features.csv" \
  --start-date "$START_DATE" \
  --end-date "$END_DATE" \
  --out-dir "$REPO_DIR/outputs/ba_news_daily_builder" \
  --device "$DEVICE" \
  --local-news-dataset-path "$LOCAL_NEWS_DATASET" \
  --local-news-sampling-mode random \
  --max-news "$MAX_NEWS"

python generate_daily_news_features_csv.py \
  --ticker WMT \
  --company-name "Walmart" \
  --aliases "Walmart,Wal-Mart,Walmart Inc,Wal-Mart Stores" \
  --output "$REPO_DIR/outputs/wmt_features.csv" \
  --start-date "$START_DATE" \
  --end-date "$END_DATE" \
  --out-dir "$REPO_DIR/outputs/wmt_news_daily_builder" \
  --device "$DEVICE" \
  --local-news-dataset-path "$LOCAL_NEWS_DATASET" \
  --local-news-sampling-mode random \
  --max-news "$MAX_NEWS"

echo "Done: outputs/xom_features.csv outputs/ba_features.csv outputs/wmt_features.csv"
