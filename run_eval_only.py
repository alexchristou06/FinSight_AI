from __future__ import annotations

import json
from pathlib import Path

from straddle_rl.plot_artifacts import (
    plot_agent_nav_by_split,
    plot_daily_return_distributions,
    plot_test_baseline_navs,
    plot_test_cumulative_returns,
)
from straddle_rl.train import TrainConfig, evaluate_only


# Edit these values once, then run this file directly.
MODEL_PATH = "artifacts/straddle_rl_smoke/20260330_131544/dqn_tesla_straddle.zip"
CSV_PATH = "TSLA_daily.csv"
OUTPUT_DIR = "artifacts/straddle_rl_eval2022"

# Split settings: this evaluates the existing model on 2022 as test.
TRAIN_START_YEAR = 2010
TRAIN_END_YEAR = 2019
VALIDATION_YEAR = 2021
TEST_YEAR = 2022


def main() -> None:
    config = TrainConfig(
        csv_path=CSV_PATH,
        output_dir=OUTPUT_DIR,
        total_timesteps=0,
        train_start_year=TRAIN_START_YEAR,
        train_end_year=TRAIN_END_YEAR,
        validation_year=VALIDATION_YEAR,
        test_year=TEST_YEAR,
    )
    summary = evaluate_only(config=config, model_path=MODEL_PATH)
    run_dir = Path(summary["artifacts_dir"])
    chart_paths = [
        plot_agent_nav_by_split(run_dir),
        plot_test_baseline_navs(run_dir),
        plot_test_cumulative_returns(run_dir),
        plot_daily_return_distributions(run_dir),
    ]
    print(json.dumps(summary, indent=2, default=str))
    print("Generated charts:")
    for chart_path in chart_paths:
        print(chart_path)


if __name__ == "__main__":
    main()