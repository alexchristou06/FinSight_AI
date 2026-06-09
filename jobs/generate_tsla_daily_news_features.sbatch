#!/bin/bash
#SBATCH --job-name=tsla_news_daily
#SBATCH --partition=tue.default.q
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --output=/home/%u/finsight_persist/FinSight_AI/logs/%x_%j.out
#SBATCH --error=/home/%u/finsight_persist/FinSight_AI/logs/%x_%j.err

set -euo pipefail

REPO_DIR="/home/$USER/finsight_persist/FinSight_AI"
VENV_DIR="$REPO_DIR/.venv"
OUT_DIR="$REPO_DIR/outputs/tsla_news_daily_builder"
FINAL_CSV="$REPO_DIR/outputs/tesla_daily_news_features.csv"
LOCAL_NEWS_DATASET="/home/$USER/finsight_persist/hf_full_train_saved"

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
  --ticker TSLA \
  --company-name "Tesla" \
  --aliases "Tesla,Tesla Inc,Tesla Motors,Elon Musk" \
  --output "$FINAL_CSV" \
  --start-date 2015-01-01 \
  --end-date 2025-12-31 \
  --out-dir "$OUT_DIR" \
  --device cpu \
  --local-news-dataset-path "$LOCAL_NEWS_DATASET" \
  --local-news-sampling-mode random \
  --max-news 100000 \
  --market-csv "$REPO_DIR/TSLA_daily.csv"

echo "Done: $FINAL_CSV"