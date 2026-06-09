#!/bin/bash
#SBATCH --job-name=build_tsla_news_daily
#SBATCH --partition=tue.default.q
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/home/%u/finsight_persist/FinSight_AI/logs/%x_%j.out
#SBATCH --error=/home/%u/finsight_persist/FinSight_AI/logs/%x_%j.err

set -euo pipefail

REPO_DIR="/home/$USER/finsight_persist/FinSight_AI"
VENV_DIR="$REPO_DIR/.venv"
OUT_DIR="$REPO_DIR/artifacts"
FINAL_CSV="$REPO_DIR/artifacts/tsla_news_daily.csv"

mkdir -p "$REPO_DIR/logs" "$REPO_DIR/artifacts"
cd "$REPO_DIR"

if [[ ! -d "$VENV_DIR" ]]; then
  python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
export PYTHONUNBUFFERED=1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Ensure TSLA OHLCV cache exists
python - <<'PY'
import os
from pathlib import Path
import pandas as pd

repo = Path("/home") / os.environ["USER"] / "finsight_persist" / "FinSight_AI"
csv_path = repo / "TSLA_daily.csv"
market_dir = repo / "data" / "market"
market_dir.mkdir(parents=True, exist_ok=True)
pq_path = market_dir / "TSLA_daily.parquet"

if not pq_path.exists():
    df = pd.read_csv(csv_path)
    rename = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    df = df.rename(columns={c: rename[c] for c in df.columns if c in rename})
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
    cols = ["Open", "High", "Low", "Close", "Volume"]
    df = df[cols].copy()
    df.to_parquet(pq_path)
    print(f"[INFO] wrote market cache: {pq_path}")
else:
    print(f"[INFO] market cache exists: {pq_path}")
PY

# Run the build script
python straddle_rl/build_tsla_news_daily.py --dataset-path ../hf_full_train_saved --output-path "$FINAL_CSV"

echo "Done: $FINAL_CSV"
