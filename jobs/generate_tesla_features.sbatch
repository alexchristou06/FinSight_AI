#!/bin/bash
#SBATCH --job-name=tsla_features
#SBATCH --partition=tue.default.q
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/vast.mnt/scratch/shared/%u/FinSight_AI/logs/%x_%j.out
#SBATCH --error=/vast.mnt/scratch/shared/%u/FinSight_AI/logs/%x_%j.err

set -euo pipefail

REPO_DIR="/vast.mnt/scratch/shared/$USER/FinSight_AI"
VENV_DIR="$REPO_DIR/.venv"
INPUT_CSV="$REPO_DIR/TSLA_daily.csv"
OUTPUT_CSV="$REPO_DIR/outputs/tesla_features.csv"

mkdir -p "$REPO_DIR/logs" "$REPO_DIR/outputs"

cd "$REPO_DIR"

if [[ ! -d "$VENV_DIR" ]]; then
  python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip

# Numerical feature CSV generation only needs numpy+pandas.
python - <<'PY'
import importlib.util
missing = [m for m in ("numpy", "pandas") if importlib.util.find_spec(m) is None]
if missing:
    print("MISSING=" + ",".join(missing))
else:
    print("MISSING=")
PY

MISSING_PKGS=$(python - <<'PY'
import importlib.util
missing = [m for m in ("numpy", "pandas") if importlib.util.find_spec(m) is None]
print(" ".join(missing))
PY
)

if [[ -n "${MISSING_PKGS}" ]]; then
  python -m pip install ${MISSING_PKGS}
fi

python generate_tesla_features_csv.py \
  --input "$INPUT_CSV" \
  --output "$OUTPUT_CSV"

echo "Done: $OUTPUT_CSV"