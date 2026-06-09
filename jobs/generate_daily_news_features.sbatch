#!/bin/bash
#SBATCH --job-name=news_features
#SBATCH --partition=tue.default.q
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/home/%u/finsight_persist/FinSight_AI/logs/%x_%j.out
#SBATCH --error=/home/%u/finsight_persist/FinSight_AI/logs/%x_%j.err

set -euo pipefail

REPO_DIR="/home/$USER/finsight_persist/FinSight_AI"
VENV_DIR="$REPO_DIR/.venv"

TICKER="${TICKER:-TSLA}"
COMPANY_NAME="${COMPANY_NAME:-Tesla}"
ALIASES="${ALIASES:-Tesla,Tesla Inc,Tesla Motors,Elon Musk}"
START_DATE="${START_DATE:-2015-01-01}"
END_DATE="${END_DATE:-2025-12-31}"
LOCAL_NEWS_DATASET="${LOCAL_NEWS_DATASET:-/home/$USER/finsight_persist/hf_full_train_saved}"
MAX_NEWS="${MAX_NEWS:-100000}"
DEVICE="${DEVICE:-cpu}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/outputs/${TICKER,,}_news_daily_builder}"
OUTPUT_CSV="${OUTPUT_CSV:-$REPO_DIR/outputs/${TICKER,,}_daily_news_features.csv}"
MARKET_CSV="${MARKET_CSV:-$REPO_DIR/${TICKER}_daily.csv}"

mkdir -p "$REPO_DIR/logs" "$REPO_DIR/outputs" "$OUT_DIR"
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
  --ticker "$TICKER" \
  --company-name "$COMPANY_NAME" \
  --aliases "$ALIASES" \
  --output "$OUTPUT_CSV" \
  --start-date "$START_DATE" \
  --end-date "$END_DATE" \
  --out-dir "$OUT_DIR" \
  --device "$DEVICE" \
  --local-news-dataset-path "$LOCAL_NEWS_DATASET" \
  --local-news-sampling-mode random \
  --max-news "$MAX_NEWS" \
  --market-csv "$MARKET_CSV"

echo "Done: $OUTPUT_CSV"
