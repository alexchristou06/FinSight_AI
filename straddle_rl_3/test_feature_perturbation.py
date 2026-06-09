from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3 import DQN

from .inspect_policy import inspect_policy
from .plot_artifacts import (
    plot_agent_nav_by_split,
    plot_daily_return_distributions,
    plot_test_baseline_navs,
    plot_test_cumulative_returns,
)
from .train import TrainConfig, evaluate_model
from .data import prepare_datasets


def _load_overrides(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError("Overrides JSON must be a list of objects.")
    return payload


def _apply_overrides(frame: pd.DataFrame, overrides: list[dict[str, Any]]) -> pd.DataFrame:
    modified = frame.copy()
    modified["Date"] = pd.to_datetime(modified["Date"])

    for idx, override in enumerate(overrides, start=1):
        if not isinstance(override, dict):
            raise ValueError(f"Override #{idx} must be an object.")
        if "date" not in override or "features" not in override:
            raise ValueError(f"Override #{idx} must include 'date' and 'features'.")
        override_date = pd.to_datetime(override["date"])
        features = override["features"]
        if not isinstance(features, dict):
            raise ValueError(f"Override #{idx} 'features' must be an object.")

        mask = modified["Date"] == override_date
        if not mask.any():
            raise ValueError(f"Override #{idx} date not found in CSV: {override['date']}")

        for column, value in features.items():
            if column not in modified.columns:
                raise ValueError(f"Override #{idx} references unknown column: {column}")
            modified.loc[mask, column] = value

    return modified


def _write_min_qvalue_table(run_dir: Path) -> Path:
    actions = pd.read_csv(run_dir / "agent_test_actions.csv")
    inspect = pd.read_csv(run_dir / "policy_inspection_test.csv")
    merged = actions.merge(inspect, left_on="decision_date", right_on="date", how="left")
    out = merged[
        [
            "decision_date",
            "valid_actions",
            "event",
            "forced_close_reason",
            "chosen_action_name",
            "q_stay_flat",
            "q_buy",
            "q_hold",
            "q_sell",
        ]
    ].copy()
    output_path = run_dir / "test_action_qvalue_audit_min.csv"
    out.to_csv(output_path, index=False)
    return output_path


def run_perturbation(
    base_csv: str,
    model_path: str,
    overrides_json: str,
    output_dir: str,
    train_start_year: int,
    train_end_year: int,
    validation_year: int,
    test_year: int,
) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir) / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(base_csv)
    overrides = _load_overrides(overrides_json)
    modified = _apply_overrides(base, overrides)

    modified_csv_path = run_dir / "modified_test_input.csv"
    modified.to_csv(modified_csv_path, index=False)
    with (run_dir / "applied_overrides.json").open("w", encoding="utf-8") as handle:
        json.dump(overrides, handle, indent=2)

    config = TrainConfig(
        csv_path=str(modified_csv_path),
        output_dir=str(Path(output_dir)),
        train_start_year=train_start_year,
        train_end_year=train_end_year,
        validation_year=validation_year,
        test_year=test_year,
    )
    dataset = prepare_datasets(
        modified_csv_path,
        train_start_year=train_start_year,
        train_end_year=train_end_year,
        validation_year=validation_year,
        test_year=test_year,
    )
    model = DQN.load(model_path)
    evaluate_model(model=model, dataset=dataset, config=config, output_dir=run_dir, mode="evaluate_only_modified_test")

    plot_agent_nav_by_split(run_dir)
    plot_test_baseline_navs(run_dir)
    plot_test_cumulative_returns(run_dir)
    plot_daily_return_distributions(run_dir)

    inspect_policy(
        csv_path=str(modified_csv_path),
        model_path=model_path,
        split="test",
        train_start_year=train_start_year,
        train_end_year=train_end_year,
        validation_year=validation_year,
        test_year=test_year,
        output_csv=str(run_dir / "policy_inspection_test.csv"),
    )
    _write_min_qvalue_table(run_dir)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply test-row feature overrides, rerun rl_3 evaluation, and export plots plus the lean Q-value table."
    )
    parser.add_argument("--base-csv", required=True, help="Base RL-ready CSV, e.g. outputs/tesla_merged_features_rl.csv")
    parser.add_argument("--model-path", required=True, help="Saved DQN zip to replay.")
    parser.add_argument("--overrides-json", required=True, help="JSON file with date-specific feature overrides.")
    parser.add_argument("--output-dir", default="artifacts/straddle_rl_3_variants", help="Parent directory for variant runs.")
    parser.add_argument("--train-start-year", type=int, default=2010)
    parser.add_argument("--train-end-year", type=int, default=2019)
    parser.add_argument("--validation-year", type=int, default=2020)
    parser.add_argument("--test-year", type=int, default=2021)
    args = parser.parse_args()

    run_dir = run_perturbation(
        base_csv=args.base_csv,
        model_path=args.model_path,
        overrides_json=args.overrides_json,
        output_dir=args.output_dir,
        train_start_year=args.train_start_year,
        train_end_year=args.train_end_year,
        validation_year=args.validation_year,
        test_year=args.test_year,
    )
    print(run_dir)


if __name__ == "__main__":
    main()
