from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from .data import PreparedDataset, SplitData, prepare_datasets
from .env import TeslaStraddleEnv
from .evaluation import (
    always_flat_policy,
    always_long_straddle_policy,
    buy_and_hold_stock_baseline,
    evaluate_policy,
    masked_dqn_policy,
    random_valid_policy,
)


@dataclass(frozen=True)
class TrainConfig:
    csv_path: str
    train_csv_paths: tuple[str, ...] = ()
    eval_csv_path: str = ""
    output_dir: str = "artifacts/straddle_rl_3"
    total_timesteps: int = 10000
    train_start_year: int = 2010
    train_end_year: int = 2019
    validation_year: int = 2020
    test_year: int = 2021
    expiry_days: int = 5
    stochastic_expiry: bool = True
    expiry_sigma_days: float = 1.0
    min_expiry_days: int = 1
    expiry_penalty: float = 0.0
    flat_penalty: float = 0.0
    initial_nav: float = 1.0
    invalid_action_penalty: float = -1e-3
    learning_rate: float = 1e-3
    batch_size: int = 32
    buffer_size: int = 50000
    gamma: float = 0.99
    train_freq: int = 1
    gradient_steps: int = 1
    exploration_fraction: float = 0.2
    seed: int = 7


class MultiTickerEpisodeEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, envs: list[TeslaStraddleEnv], seed: int = 7) -> None:
        super().__init__()
        if not envs:
            raise ValueError("MultiTickerEpisodeEnv requires at least one environment.")
        self.envs = envs
        self.rng = np.random.default_rng(seed)
        self.active_env = envs[0]
        self.action_space = self.active_env.action_space
        self.observation_space = self.active_env.observation_space

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.active_env = self.envs[int(self.rng.integers(0, len(self.envs)))]
        return self.active_env.reset(seed=seed, options=options)

    def step(self, action: int):
        return self.active_env.step(action)

    def get_valid_actions(self) -> list[int]:
        return self.active_env.get_valid_actions()

    def action_mask(self) -> np.ndarray:
        return self.active_env.action_mask()


def build_env(split: SplitData, dataset: PreparedDataset, config: TrainConfig) -> TeslaStraddleEnv:
    return TeslaStraddleEnv(
        market_frame=split.market_frame,
        feature_frame=split.feature_frame,
        feature_columns=dataset.feature_columns,
        vol_column=dataset.vol_column,
        split_name=split.name,
        initial_nav=config.initial_nav,
        expiry_days=config.expiry_days,
        stochastic_expiry=config.stochastic_expiry,
        expiry_sigma_days=config.expiry_sigma_days,
        min_expiry_days=config.min_expiry_days,
        expiry_penalty=config.expiry_penalty,
        flat_penalty=config.flat_penalty,
        invalid_action_penalty=config.invalid_action_penalty,
        random_seed=config.seed,
    )


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_evaluation(output_dir: Path, prefix: str, result: dict[str, Any]) -> None:
    result["nav"].to_csv(output_dir / f"{prefix}_nav.csv", index=False)
    result["actions"].to_csv(output_dir / f"{prefix}_actions.csv", index=False)
    result["trades"].to_csv(output_dir / f"{prefix}_trades.csv", index=False)


def evaluate_model(
    model: DQN,
    dataset: PreparedDataset,
    config: TrainConfig,
    output_dir: Path,
    mode: str,
) -> dict[str, Any]:
    agent_results = {}
    for split_name in ["train", "validation", "test"]:
        env = build_env(dataset.splits[split_name], dataset, config)
        result = evaluate_policy(env, masked_dqn_policy(model), f"dqn_{split_name}")
        agent_results[split_name] = result
        save_evaluation(output_dir, f"agent_{split_name}", result)

    baseline_specs = {
        "always_flat": lambda: evaluate_policy(
            build_env(dataset.splits["test"], dataset, config),
            always_flat_policy,
            "always_flat",
        ),
        "always_long_straddle": lambda: evaluate_policy(
            build_env(dataset.splits["test"], dataset, config),
            always_long_straddle_policy,
            "always_long_straddle",
        ),
        "random_valid": lambda: evaluate_policy(
            build_env(dataset.splits["test"], dataset, config),
            random_valid_policy(seed=config.seed),
            "random_valid",
        ),
        "tesla_buy_and_hold_stock": lambda: buy_and_hold_stock_baseline(
            dataset.splits["test"].market_frame,
            initial_nav=config.initial_nav,
        ),
    }

    baseline_results = {}
    for baseline_name, baseline_fn in baseline_specs.items():
        result = baseline_fn()
        baseline_results[baseline_name] = result
        save_evaluation(output_dir, baseline_name, result)

    summary = {
        "config": asdict(config),
        "run_mode": mode,
        "feature_columns": dataset.feature_columns,
        "volatility_proxy_column": dataset.vol_column,
        "split_sizes": {name: len(split.market_frame) for name, split in dataset.splits.items()},
        "agent": {name: result["summary"] for name, result in agent_results.items()},
        "baselines_test": {name: result["summary"] for name, result in baseline_results.items()},
        "artifacts_dir": str(output_dir),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=_json_default)
    return summary


def _prepare_dataset(csv_path: str, config: TrainConfig) -> PreparedDataset:
    return prepare_datasets(
        csv_path,
        train_start_year=config.train_start_year,
        train_end_year=config.train_end_year,
        validation_year=config.validation_year,
        test_year=config.test_year,
    )


def train_and_evaluate(config: TrainConfig) -> dict[str, Any]:
    train_csv_paths = config.train_csv_paths or (config.csv_path,)
    eval_csv_path = config.eval_csv_path or config.csv_path
    train_datasets = [_prepare_dataset(path, config) for path in train_csv_paths]
    dataset = _prepare_dataset(eval_csv_path, config)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config.output_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    train_envs = [build_env(train_dataset.splits["train"], train_dataset, config) for train_dataset in train_datasets]
    train_env = Monitor(MultiTickerEpisodeEnv(train_envs, seed=config.seed))
    model = DQN(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=config.learning_rate,
        batch_size=config.batch_size,
        buffer_size=config.buffer_size,
        gamma=config.gamma,
        train_freq=config.train_freq,
        gradient_steps=config.gradient_steps,
        exploration_fraction=config.exploration_fraction,
        learning_starts=min(250, max(50, len(dataset.splits["train"].market_frame) // 20)),
        seed=config.seed,
        verbose=1,
    )
    model.learn(total_timesteps=config.total_timesteps)
    model.save(output_dir / "dqn_tesla_straddle")
    summary = evaluate_model(model=model, dataset=dataset, config=config, output_dir=output_dir, mode="multi_ticker_train_eval")
    summary["train_csv_paths"] = list(train_csv_paths)
    summary["eval_csv_path"] = eval_csv_path
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=_json_default)
    return summary


def evaluate_only(config: TrainConfig, model_path: str) -> dict[str, Any]:
    dataset = prepare_datasets(
        config.csv_path,
        train_start_year=config.train_start_year,
        train_end_year=config.train_end_year,
        validation_year=config.validation_year,
        test_year=config.test_year,
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config.output_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    model = DQN.load(model_path)
    return evaluate_model(model=model, dataset=dataset, config=config, output_dir=output_dir, mode="evaluate_only")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a DQN on an open-execution Tesla synthetic long-straddle environment with derived-only observations.")
    parser.add_argument("--csv-path", default="TSLA_daily.csv", help="Path to the Tesla daily CSV.")
    parser.add_argument(
        "--train-csv-paths",
        default="",
        help="Comma-separated RL-ready CSV paths used for multi-ticker training. Defaults to --csv-path.",
    )
    parser.add_argument(
        "--eval-csv-path",
        default="",
        help="RL-ready CSV path used for evaluation. Defaults to --csv-path.",
    )
    parser.add_argument("--output-dir", default="artifacts/straddle_rl_3", help="Directory for training outputs.")
    parser.add_argument("--total-timesteps", type=int, default=10000, help="Total DQN training timesteps.")
    parser.add_argument("--train-start-year", type=int, default=2010, help="First year in the training split.")
    parser.add_argument("--train-end-year", type=int, default=2019, help="Last year in the training split.")
    parser.add_argument("--validation-year", type=int, default=2020, help="Validation split year.")
    parser.add_argument("--test-year", type=int, default=2021, help="Test split year.")
    parser.add_argument("--expiry-days", type=int, default=5, help="Mean expiry in trading days.")
    parser.add_argument(
        "--expiry-sigma-days",
        type=float,
        default=1.0,
        help="Standard deviation for per-trade sampled expiry days.",
    )
    parser.add_argument(
        "--fixed-expiry",
        action="store_true",
        help="Disable stochastic expiry sampling and always use --expiry-days.",
    )
    parser.add_argument(
        "--min-expiry-days",
        type=int,
        default=1,
        help="Lower bound for sampled expiry days.",
    )
    parser.add_argument(
        "--expiry-penalty",
        type=float,
        default=0.0,
        help="Reward penalty added when a position is force-closed at expiry. Use a negative value.",
    )
    parser.add_argument(
        "--flat-penalty",
        type=float,
        default=0.0,
        help="Reward penalty added when the agent chooses to remain flat with no open position. Use a small negative value.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and only evaluate a saved model.",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path to a saved model zip for --eval-only (or for explicit model reload).",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="DQN learning rate.")
    parser.add_argument("--buffer-size", type=int, default=50000, help="Replay buffer size.")
    parser.add_argument("--exploration-fraction", type=float, default=0.2, help="Fraction of total steps for exploration.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = TrainConfig(
        csv_path=args.csv_path,
        train_csv_paths=tuple(path.strip() for path in args.train_csv_paths.split(",") if path.strip()),
        eval_csv_path=args.eval_csv_path,
        output_dir=args.output_dir,
        total_timesteps=args.total_timesteps,
        train_start_year=args.train_start_year,
        train_end_year=args.train_end_year,
        validation_year=args.validation_year,
        test_year=args.test_year,
        expiry_days=args.expiry_days,
        stochastic_expiry=not args.fixed_expiry,
        expiry_sigma_days=args.expiry_sigma_days,
        min_expiry_days=args.min_expiry_days,
        expiry_penalty=args.expiry_penalty,
        flat_penalty=args.flat_penalty,
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        exploration_fraction=args.exploration_fraction,
        seed=args.seed,
    )
    if args.eval_only:
        if not args.model_path:
            raise ValueError("--eval-only requires --model-path pointing to a saved DQN zip file.")
        summary = evaluate_only(config=config, model_path=args.model_path)
    else:
        summary = train_and_evaluate(config)
    print(json.dumps(summary, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
