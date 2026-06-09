from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN

from .env import ACTION_BUY, ACTION_HOLD, ACTION_SELL, ACTION_STAY_FLAT, TeslaStraddleEnv
from .train import TrainConfig, build_env
from .data import prepare_datasets


ACTION_NAMES = {
    ACTION_STAY_FLAT: "stay_flat",
    ACTION_BUY: "buy",
    ACTION_HOLD: "hold",
    ACTION_SELL: "sell",
}
PORTFOLIO_INPUT_COLUMNS = [
    "portfolio_position_flag",
    "portfolio_days_in_position",
    "portfolio_entry_straddle_value",
    "portfolio_current_straddle_value",
    "portfolio_unrealized_pnl",
]


def _format_valid_actions(valid_actions: list[int]) -> str:
    return "|".join(ACTION_NAMES[action] for action in valid_actions)


def _q_values(model: DQN, observation: np.ndarray) -> np.ndarray:
    obs_tensor, _ = model.policy.obs_to_tensor(observation)
    with torch.no_grad():
        return model.q_net(obs_tensor).detach().cpu().numpy()[0]


def inspect_policy(
    csv_path: str,
    model_path: str,
    split: str,
    train_start_year: int,
    train_end_year: int,
    validation_year: int,
    test_year: int,
    output_csv: str | None = None,
) -> Path:
    if split not in {"train", "validation", "test"}:
        raise ValueError("--split must be one of: train, validation, test")

    dataset = prepare_datasets(
        csv_path,
        train_start_year=train_start_year,
        train_end_year=train_end_year,
        validation_year=validation_year,
        test_year=test_year,
    )
    config = TrainConfig(
        csv_path=csv_path,
        train_start_year=train_start_year,
        train_end_year=train_end_year,
        validation_year=validation_year,
        test_year=test_year,
    )
    model = DQN.load(model_path)
    env = build_env(dataset.splits[split], dataset, config)

    observation, info = env.reset()
    input_columns = dataset.feature_columns + PORTFOLIO_INPUT_COLUMNS
    rows: list[dict[str, object]] = []

    done = False
    while not done:
        q_values = _q_values(model, observation)
        valid_actions = list(info["valid_actions"])
        masked_q = np.full_like(q_values, -np.inf)
        masked_q[valid_actions] = q_values[valid_actions]
        chosen_action = int(np.argmax(masked_q))

        row: dict[str, object] = {
            "date": info["date"],
            "split": split,
            "valid_actions": _format_valid_actions(valid_actions),
            "chosen_action_id": chosen_action,
            "chosen_action_name": ACTION_NAMES[chosen_action],
            "position_flag": info["position_flag"],
            "days_in_position": info["days_in_position"],
            "position_expiry_days": info["position_expiry_days"],
            "cash": float(info["cash"]),
            "nav": float(info["nav"]),
            "current_straddle_value": float(info["current_straddle_value"]),
            "unrealized_pnl": float(info["unrealized_pnl"]),
            "q_stay_flat": float(q_values[ACTION_STAY_FLAT]),
            "q_buy": float(q_values[ACTION_BUY]),
            "q_hold": float(q_values[ACTION_HOLD]),
            "q_sell": float(q_values[ACTION_SELL]),
            "masked_q_stay_flat": float(masked_q[ACTION_STAY_FLAT]),
            "masked_q_buy": float(masked_q[ACTION_BUY]),
            "masked_q_hold": float(masked_q[ACTION_HOLD]),
            "masked_q_sell": float(masked_q[ACTION_SELL]),
        }
        for column_name, value in zip(input_columns, observation.tolist()):
            row[f"nn_input_{column_name}"] = float(value)
        rows.append(row)

        observation, _, terminated, truncated, info = env.step(chosen_action)
        done = terminated or truncated

    output_path = Path(output_csv) if output_csv else Path(model_path).resolve().parent / f"policy_inspection_{split}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export per-step network inputs and Q-values for a trained rl_3 policy.")
    parser.add_argument("--csv-path", required=True, help="Path to the RL-ready dataset CSV.")
    parser.add_argument("--model-path", required=True, help="Path to the saved DQN zip.")
    parser.add_argument("--split", default="test", help="Split to inspect: train, validation, or test.")
    parser.add_argument("--train-start-year", type=int, default=2010)
    parser.add_argument("--train-end-year", type=int, default=2019)
    parser.add_argument("--validation-year", type=int, default=2020)
    parser.add_argument("--test-year", type=int, default=2021)
    parser.add_argument("--output-csv", default=None, help="Optional path for the inspection CSV.")
    args = parser.parse_args()

    output_path = inspect_policy(
        csv_path=args.csv_path,
        model_path=args.model_path,
        split=args.split,
        train_start_year=args.train_start_year,
        train_end_year=args.train_end_year,
        validation_year=args.validation_year,
        test_year=args.test_year,
        output_csv=args.output_csv,
    )
    print(output_path)


if __name__ == "__main__":
    main()
