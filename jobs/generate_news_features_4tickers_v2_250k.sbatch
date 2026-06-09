#!/bin/bash
#SBATCH --job-name=news4_250k
#SBATCH --array=0-3
#SBATCH --partition=tue.cpu2.q
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=logs/news4_250k_%A_%a.out
#SBATCH --error=logs/news4_250k_%A_%a.err

set -eo pipefail

# ============================================================================
# SETUP
# ============================================================================
cd /home/20231370/finsight_persist/FinSight_AI

export PYTHONUNBUFFERED=1
export FINSIGHT_USE_IMPACT_STUDENT=1

# ============================================================================
# CHECKPOINT SETUP
# ============================================================================
CHECKPOINT_DIR="checkpoints/news4_250k_${SLURM_ARRAY_JOB_ID}"
mkdir -p "$CHECKPOINT_DIR"

# Map task ID to ticker/company
TICKERS=("TSLA" "XOM" "BA" "WMT")
COMPANY_NAMES=(
  "Tesla"
  "Exxon Mobil"
  "Boeing"
  "Walmart"
)
ALIASES=(
  "Tesla,Tesla Inc,Tesla Motors,Elon Musk,Musk,Gigafactory,Model 3,Model S,Model X,Model Y,Cybertruck,Autopilot,Full Self-Driving,FSD,Supercharger,Powerwall,Megapack"
  "Exxon Mobil,ExxonMobil,Exxon,Mobil,XOM,Exxon Mobil Corp,Exxon Mobil Corporation,Esso,Imperial Oil,XTO Energy,Permian Basin,Guyana oil,Stabroek Block,Liza field,LNG"
  "Boeing,Boeing Co,Boeing Company,The Boeing Company,737 MAX,Boeing 737,787 Dreamliner,Dreamliner,777X,Boeing 777,Starliner,Spirit AeroSystems,Boeing Commercial Airplanes"
  "Walmart,Wal-Mart,Walmart Inc,Walmart Stores,Sam's Club,Sams Club,Flipkart,Walmart+,Walmart Plus,Walmart Marketplace,Walmart Connect,Walmart Grocery"
)

IDX=${SLURM_ARRAY_TASK_ID}
TICKER=${TICKERS[$IDX]}
COMPANY_NAME=${COMPANY_NAMES[$IDX]}
ALIAS_STR=${ALIASES[$IDX]}
LOWER_TICKER=$(echo "${TICKER}" | tr '[:upper:]' '[:lower:]')

OUTPUT_CSV="outputs/${LOWER_TICKER}_daily_news_features_v2_250k.csv"
CHECKPOINT_FILE="${CHECKPOINT_DIR}/task_${SLURM_ARRAY_TASK_ID}_state.txt"
INTERMEDIATE_PARQUET="${CHECKPOINT_DIR}/task_${SLURM_ARRAY_TASK_ID}_intermediate.parquet"

# ============================================================================
# SIGNAL HANDLING FOR GRACEFUL SHUTDOWN
# ============================================================================
cleanup() {
	echo "[CHECKPOINT] Saving state before termination..."
	echo "status=interrupted" > "$CHECKPOINT_FILE"
	echo "timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$CHECKPOINT_FILE"
	echo "last_command=generate_daily_news_features_csv.py" >> "$CHECKPOINT_FILE"
	echo "[CHECKPOINT] State saved to $CHECKPOINT_FILE"
	exit 128
}

trap cleanup SIGTERM SIGINT

# ============================================================================
# CHECKPOINT CHECK & RESUME LOGIC
# ============================================================================
if [ -f "$OUTPUT_CSV" ]; then
	echo "[CHECKPOINT] Output CSV already exists: $OUTPUT_CSV"
	echo "[CHECKPOINT] Skipping task ${SLURM_ARRAY_TASK_ID} (${TICKER})"
	exit 0
fi

if [ -f "$CHECKPOINT_FILE" ]; then
	echo "[CHECKPOINT] Found checkpoint file: $CHECKPOINT_FILE"
	cat "$CHECKPOINT_FILE"
	echo "[CHECKPOINT] Resuming task ${SLURM_ARRAY_TASK_ID} (${TICKER})..."
fi

# ============================================================================
# LOG TASK INFO
# ============================================================================
echo "============================================================================"
echo "TASK: ${SLURM_ARRAY_TASK_ID} (${TICKER})"
echo "JOB ID: ${SLURM_ARRAY_JOB_ID}"
echo "============================================================================"
echo "Ticker: ${TICKER}"
echo "Company: ${COMPANY_NAME}"
echo "Aliases: ${ALIAS_STR}"
echo "Output: ${OUTPUT_CSV}"
echo "Max news rows: 250000"
echo "Sampling mode: random"
echo "Date range: 2015-01-01 to 2025-12-31"
echo "Checkpoint dir: ${CHECKPOINT_DIR}"
echo "============================================================================"

# ============================================================================
# ACTIVATION & EXECUTION
# ============================================================================
source .venv/bin/activate

echo "[$(date)] Starting generate_daily_news_features_csv.py for ${TICKER}..."

python generate_daily_news_features_csv.py \
	--ticker "${TICKER}" \
	--company-name "${COMPANY_NAME}" \
	--aliases "${ALIAS_STR}" \
	--output "${OUTPUT_CSV}" \
	--start-date "2015-01-01" \
	--end-date "2025-12-31" \
	--local-news-dataset-path "/home/20231370/finsight_persist/hf_full_train_saved" \
	--local-news-sampling-mode random \
	--max-news 250000 \
	--device cpu

# If we got here, job completed successfully
echo "[CHECKPOINT] Task ${SLURM_ARRAY_TASK_ID} (${TICKER}) completed successfully"
echo "status=completed" > "$CHECKPOINT_FILE"
echo "timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$CHECKPOINT_FILE"
echo "output=${OUTPUT_CSV}" >> "$CHECKPOINT_FILE"

echo "[$(date)] Task ${SLURM_ARRAY_TASK_ID} finished"
exit 0
