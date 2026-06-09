from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN

from .data import PreparedDataset, prepare_datasets
from .env import TeslaStraddleEnv
from .evaluation import (
    PolicyFn,
    always_flat_policy,
    always_long_straddle_policy,
    buy_and_hold_stock_baseline,
    compute_nav_metrics,
    random_valid_policy,
    summarize_trades,
)
from .inspect_policy import ACTION_NAMES
from .train import TrainConfig, build_env


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _q_values(model: DQN, observation: np.ndarray) -> np.ndarray:
    obs_tensor, _ = model.policy.obs_to_tensor(observation)
    with torch.no_grad():
        return model.q_net(obs_tensor).detach().cpu().numpy()[0]


def _masked_dqn_policy_with_q(model: DQN, observation: np.ndarray, info: dict[str, Any]) -> tuple[int, np.ndarray, np.ndarray]:
    valid_actions = np.array(info["valid_actions"], dtype=np.int64)
    q_values = _q_values(model, observation)
    masked_q = np.full_like(q_values, -np.inf)
    masked_q[valid_actions] = q_values[valid_actions]
    action = int(np.argmax(masked_q))
    return action, q_values, masked_q


def _set_start_state(env: TeslaStraddleEnv, start_idx: int, initial_nav: float) -> tuple[np.ndarray, dict[str, Any]]:
    env.current_step = start_idx
    env.cash = float(initial_nav)
    env.position = None
    env.invalid_action_count = 0
    env.nav_history = [float(initial_nav)]
    env.action_history = []
    env.trade_history = []
    return env._get_observation(), env._get_info()


def _nav_frame_for_window(env: TeslaStraddleEnv, start_idx: int) -> pd.DataFrame:
    date_slice = env.dates[start_idx : start_idx + len(env.nav_history)]
    return pd.DataFrame(
        {
            "date": [str(date.date()) for date in date_slice],
            "nav": env.nav_history,
        }
    )


def evaluate_window_policy(
    env: TeslaStraddleEnv,
    policy_fn: PolicyFn,
    policy_name: str,
    start_idx: int,
) -> dict[str, Any]:
    observation, info = _set_start_state(env, start_idx=start_idx, initial_nav=env.initial_nav)
    done = False
    while not done:
        action = int(policy_fn(observation, info))
        observation, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    nav = _nav_frame_for_window(env, start_idx=start_idx)
    actions = pd.DataFrame(env.action_history)
    trades = pd.DataFrame(env.trade_history)
    summary = {
        "policy": policy_name,
        **compute_nav_metrics(nav),
        **summarize_trades(trades),
        "invalid_action_count": int(env.invalid_action_count),
    }
    return {
        "summary": summary,
        "nav": nav,
        "actions": actions,
        "trades": trades,
    }


def inspect_window_policy(
    model: DQN,
    env: TeslaStraddleEnv,
    dataset: PreparedDataset,
    start_idx: int,
) -> pd.DataFrame:
    observation, info = _set_start_state(env, start_idx=start_idx, initial_nav=env.initial_nav)
    rows: list[dict[str, Any]] = []
    portfolio_columns = [
        "portfolio_position_flag",
        "portfolio_days_in_position",
        "portfolio_entry_straddle_value",
        "portfolio_current_straddle_value",
        "portfolio_unrealized_pnl",
    ]
    input_columns = dataset.feature_columns + portfolio_columns

    done = False
    while not done:
        action, q_values, masked_q = _masked_dqn_policy_with_q(model, observation, info)
        row: dict[str, Any] = {
            "date": info["date"],
            "valid_actions": "|".join(ACTION_NAMES[a] for a in info["valid_actions"]),
            "chosen_action_id": action,
            "chosen_action_name": ACTION_NAMES[action],
            "q_stay_flat": float(q_values[0]),
            "q_buy": float(q_values[1]),
            "q_hold": float(q_values[2]),
            "q_sell": float(q_values[3]),
            "masked_q_stay_flat": float(masked_q[0]),
            "masked_q_buy": float(masked_q[1]),
            "masked_q_hold": float(masked_q[2]),
            "masked_q_sell": float(masked_q[3]),
        }
        for column_name, value in zip(input_columns, observation.tolist()):
            row[f"nn_input_{column_name}"] = float(value)
        rows.append(row)

        observation, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    return pd.DataFrame(rows)


def _plot_scenario_nav(run_dir: Path) -> Path:
    files = {
        "DQN Agent": "agent_test_nav.csv",
        "Always Flat": "always_flat_nav.csv",
        "Always Long Straddle": "always_long_straddle_nav.csv",
        "Random Valid": "random_valid_nav.csv",
        "Tesla Buy/Hold Stock": "tesla_buy_and_hold_stock_nav.csv",
    }
    fig, axis = plt.subplots(figsize=(10, 5))
    for label, file_name in files.items():
        frame = pd.read_csv(run_dir / file_name)
        frame["date"] = pd.to_datetime(frame["date"])
        axis.plot(frame["date"], frame["nav"], label=label, linewidth=1.4)
    axis.set_title("Scenario NAV Comparison")
    axis.set_xlabel("Date")
    axis.set_ylabel("NAV")
    axis.grid(alpha=0.3)
    axis.legend(loc="best")
    fig.tight_layout()
    output_path = run_dir / "chart_scenario_nav.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_scenario(
    csv_path: str,
    model_path: str,
    output_dir: str,
    start_date: str,
    train_start_year: int,
    train_end_year: int,
    validation_year: int,
    test_year: int,
) -> Path:
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    config = TrainConfig(
        csv_path=csv_path,
        output_dir=output_dir,
        train_start_year=train_start_year,
        train_end_year=train_end_year,
        validation_year=validation_year,
        test_year=test_year,
    )
    dataset = prepare_datasets(
        csv_path,
        train_start_year=train_start_year,
        train_end_year=train_end_year,
        validation_year=validation_year,
        test_year=test_year,
    )
    split = dataset.splits["test"]
    start_timestamp = pd.Timestamp(start_date)
    if start_timestamp not in split.market_frame.index:
        raise ValueError(f"start_date {start_date} not found in test split")
    start_idx = int(split.market_frame.index.get_loc(start_timestamp))
    if start_idx <= 0:
        raise ValueError("start_date must not be the first row of the split; it needs a previous-day feature row.")

    model = DQN.load(model_path)

    agent_result = evaluate_window_policy(
        build_env(split, dataset, config),
        lambda obs, info: _masked_dqn_policy_with_q(model, obs, info)[0],
        "dqn_test",
        start_idx=start_idx,
    )
    baseline_results = {
        "always_flat": evaluate_window_policy(build_env(split, dataset, config), always_flat_policy, "always_flat", start_idx),
        "always_long_straddle": evaluate_window_policy(
            build_env(split, dataset, config),
            always_long_straddle_policy,
            "always_long_straddle",
            start_idx,
        ),
        "random_valid": evaluate_window_policy(
            build_env(split, dataset, config),
            random_valid_policy(seed=config.seed),
            "random_valid",
            start_idx,
        ),
        "tesla_buy_and_hold_stock": buy_and_hold_stock_baseline(
            split.market_frame.iloc[start_idx:].copy(),
            initial_nav=config.initial_nav,
        ),
    }

    agent_result["nav"].to_csv(run_dir / "agent_test_nav.csv", index=False)
    agent_result["actions"].to_csv(run_dir / "agent_test_actions.csv", index=False)
    agent_result["trades"].to_csv(run_dir / "agent_test_trades.csv", index=False)
    for name, result in baseline_results.items():
        result["nav"].to_csv(run_dir / f"{name}_nav.csv", index=False)
        result["actions"].to_csv(run_dir / f"{name}_actions.csv", index=False)
        result["trades"].to_csv(run_dir / f"{name}_trades.csv", index=False)

    inspection = inspect_window_policy(model, build_env(split, dataset, config), dataset, start_idx=start_idx)
    inspection.to_csv(run_dir / "policy_inspection_test.csv", index=False)
    q_min = inspection[["date", "valid_actions", "chosen_action_name", "q_stay_flat", "q_buy", "q_hold", "q_sell"]].copy()
    q_min.rename(columns={"date": "decision_date"}, inplace=True)
    q_min.to_csv(run_dir / "test_action_qvalue_audit_min.csv", index=False)

    summary = {
        "config": asdict(config),
        "run_mode": "evaluate_only_scenario_window",
        "start_date": start_date,
        "agent": agent_result["summary"],
        "baselines_test": {name: result["summary"] for name, result in baseline_results.items()},
        "artifacts_dir": str(run_dir),
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=_json_default)

    _plot_scenario_nav(run_dir)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved rl_3 model on a tiny scenario window starting from a chosen test date.")
    parser.add_argument("--csv-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--start-date", required=True, help="First actual decision date inside the test split.")
    parser.add_argument("--train-start-year", type=int, default=2026)
    parser.add_argument("--train-end-year", type=int, default=2026)
    parser.add_argument("--validation-year", type=int, default=2026)
    parser.add_argument("--test-year", type=int, default=2026)
    args = parser.parse_args()

    run_dir = run_scenario(
        csv_path=args.csv_path,
        model_path=args.model_path,
        output_dir=args.output_dir,
        start_date=args.start_date,
        train_start_year=args.train_start_year,
        train_end_year=args.train_end_year,
        validation_year=args.validation_year,
        test_year=args.test_year,
    )
    print(run_dir)


if __name__ == "__main__":
    main()
