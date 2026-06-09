# Input Dataset Change Guide

This guide explains exactly where to change input data settings and when code edits are required.

## 1. Fastest path: change dataset without touching core code

### Option A: edit constants in run_eval_only.py
If you run evaluation with run_eval_only.py, change these constants at the top of the file:

- MODEL_PATH
- CSV_PATH
- OUTPUT_DIR
- TRAIN_START_YEAR
- TRAIN_END_YEAR
- VALIDATION_YEAR
- TEST_YEAR

File to edit:
- run_eval_only.py

### Option B: use run_straddle_rl.py arguments
If you run run_straddle_rl.py, provide dataset path and split years in command arguments.

## 2. Where input CSV is consumed in code

The csv path is passed through TrainConfig and then loaded in prepare_datasets.

Exact flow:
1. straddle_rl/train.py
   - TrainConfig.csv_path
   - train_and_evaluate() calls prepare_datasets(...)
   - evaluate_only() calls prepare_datasets(...)
2. straddle_rl/data.py
   - load_market_data(csv_path) reads the CSV

Files:
- straddle_rl/train.py
- straddle_rl/data.py

## 3. Mandatory columns

Your CSV must contain these columns (case-insensitive because loader lowercases names):

- Date
- open
- high
- low
- close
- volume

Defined in:
- straddle_rl/data.py
  - BASE_FEATURE_COLUMNS
  - load_market_data()

If any required column is missing, the loader raises an error.

## 4. What happens if your CSV has new columns

If your new column is numeric (example: encoding_1 as decimal), no code change is needed.

Why:
- build_feature_columns() in straddle_rl/data.py automatically includes all numeric columns as model features.
- Extra non-numeric columns are ignored.

Important:
- If feature columns change, old saved models can become incompatible because input dimension changes.
- In that case retrain the model before evaluating.

## 5. If your new column is not read as numeric

Sometimes decimal columns are loaded as text (object dtype), for example because commas are used as decimal separators.

Then add conversion logic in straddle_rl/data.py inside load_market_data(), after reading the CSV.

Typical place:
- inside load_market_data(), before numeric_columns = frame.select_dtypes(...)

Example conversion pattern:
1. Replace comma with dot
2. Convert to numeric with errors coerced to NaN
3. Fill or drop NaN as needed

## 6. Where to change split years (train/validation/test)

In straddle_rl/train.py:
- TrainConfig fields:
  - train_start_year
  - train_end_year
  - validation_year
  - test_year
- build_arg_parser() default values for these fields

In straddle_rl/data.py:
- prepare_datasets(...)
  - receives split years and builds masks

## 7. Where to change default CSV path in code

If you want a permanent default without passing arguments:

1. straddle_rl/train.py
   - build_arg_parser(): default for --csv-path

2. run_eval_only.py
   - CSV_PATH constant

## 8. Where to control which columns are used as features

Current behavior:
- Mandatory OHLCV first
- Then all remaining numeric columns

Change this in:
- straddle_rl/data.py
  - build_feature_columns()

If you want explicit include/exclude lists, implement them there.

## 9. Practical checklist when switching to a new CSV

1. Ensure required columns exist: Date/open/high/low/close/volume.
2. Confirm Date parses correctly.
3. Confirm new indicator columns are numeric if you want them as features.
4. Update CSV_PATH in run_eval_only.py or pass csv path in runner.
5. If features changed, retrain model.
6. Run and check summary.json and generated plots.

## 10. Quick "where exactly" map

- Change input CSV for eval-only:
  - run_eval_only.py (CSV_PATH)

- Change input CSV for train/eval runner defaults:
  - straddle_rl/train.py (build_arg_parser --csv-path default)

- Change mandatory columns:
  - straddle_rl/data.py (BASE_FEATURE_COLUMNS)

- Change feature auto-selection:
  - straddle_rl/data.py (build_feature_columns)

- Change year splits:
  - straddle_rl/train.py (TrainConfig + build_arg_parser)
  - straddle_rl/data.py (prepare_datasets parameters and masks)

- Handle decimal text columns:
  - straddle_rl/data.py (load_market_data)

## 11. Most common confusion

Question: Do I need to write new code if I add a numeric column such as encoding_1?

Answer: Usually no. If encoding_1 is truly numeric in the CSV, it is auto-used. You only need code edits if:
- it is loaded as text
- you want strict include/exclude feature control
- you want to keep old model compatibility without retraining
