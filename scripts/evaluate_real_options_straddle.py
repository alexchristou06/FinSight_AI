from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN

from straddle_rl_3.data import PreparedDataset, SplitData, prepare_datasets
from straddle_rl_3.env import (
    ACTION_BUY,
    ACTION_HOLD,
    ACTION_SELL,
    ACTION_STAY_FLAT,
    TeslaStraddleEnv,
)
from straddle_rl_3.evaluation import compute_nav_metrics, evaluate_policy, masked_dqn_policy, summarize_trades
from straddle_rl_3.train import TrainConfig, build_env


@dataclass
class RealStraddlePosition:
    entry_step: int
    entry_date: str
    entry_underlying: float
    expire_date: pd.Timestamp
    strike: float
    entry_call_mid: float
    entry_put_mid: float
    entry_straddle_value: float
    entry_dte: int


def clean_columns(columns: list[str]) -> list[str]:
    return (
        pd.Index(columns)
        .str.strip()
        .str.strip("[]")
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", "_", regex=True)
        .tolist()
    )


def load_real_option_chain(raw_csv: str | Path, min_year: int, max_year: int) -> pd.DataFrame:
    raw_csv = Path(raw_csv)
    raw_header = pd.read_csv(raw_csv, nrows=0)
    cleaned = clean_columns(raw_header.columns.tolist())
    source_columns = dict(zip(cleaned, raw_header.columns.tolist()))
    wanted = [
        "quote_date",
        "underlying_last",
        "expire_date",
        "dte",
        "strike",
        "c_bid",
        "c_ask",
        "p_bid",
        "p_ask",
    ]
    usecols = [source_columns[column] for column in wanted if column in source_columns]
    chain = pd.read_csv(raw_csv, usecols=usecols, low_memory=False)
    chain.columns = clean_columns(chain.columns.tolist())
    chain["quote_date"] = pd.to_datetime(chain["quote_date"], errors="coerce")
    chain["expire_date"] = pd.to_datetime(chain["expire_date"], errors="coerce")
    numeric_columns = [column for column in chain.columns if column not in {"quote_date", "expire_date"}]
    for column in numeric_columns:
        chain[column] = pd.to_numeric(chain[column], errors="coerce")
    chain = chain.loc[chain["quote_date"].dt.year.between(min_year, max_year)].copy()
    if "dte" not in chain.columns:
        chain["dte"] = (chain["expire_date"] - chain["quote_date"]).dt.days
    chain = chain.dropna(subset=["quote_date", "expire_date", "underlying_last", "dte", "strike", "c_bid", "c_ask", "p_bid", "p_ask"])
    chain = chain.loc[
        (chain["underlying_last"] > 0.0)
        & (chain["dte"] >= 0.0)
        & (chain["strike"] > 0.0)
        & (chain["c_bid"] >= 0.0)
        & (chain["c_ask"] >= chain["c_bid"])
        & (chain["p_bid"] >= 0.0)
        & (chain["p_ask"] >= chain["p_bid"])
    ].copy()
    chain["call_mid"] = (chain["c_bid"] + chain["c_ask"]) / 2.0
    chain["put_mid"] = (chain["p_bid"] + chain["p_ask"]) / 2.0
    chain["straddle_mid"] = chain["call_mid"] + chain["put_mid"]
    chain["atm_distance"] = (chain["strike"] - chain["underlying_last"]).abs() / chain["underlying_last"]
    return chain.sort_values(["quote_date", "expire_date", "strike"]).reset_index(drop=True)


class RealOptionsStraddleReplay:
    def __init__(
        self,
        split: SplitData,
        dataset: PreparedDataset,
        options_chain: pd.DataFrame,
        split_name: str,
        initial_nav: float = 1.0,
        target_dte: int = 5,
        min_dte: int = 3,
        max_dte: int = 7,
        pricing_mode: str = "mid",
        portfolio_feature_count: int = 5,
        require_existing_quotes: bool = False,
        invalid_action_penalty: float = -1e-3,
    ) -> None:
        self.market_frame = split.market_frame.copy()
        self.feature_frame = split.feature_frame.copy()
        self.feature_columns = dataset.feature_columns
        self.options_chain = options_chain.copy()
        self.split_name = split_name
        self.initial_nav = float(initial_nav)
        self.target_dte = int(target_dte)
        self.min_dte = int(min_dte)
        self.max_dte = int(max_dte)
        if pricing_mode not in {"mid", "bid_ask"}:
            raise ValueError("pricing_mode must be 'mid' or 'bid_ask'")
        self.pricing_mode = pricing_mode
        if portfolio_feature_count not in {5, 13}:
            raise ValueError("portfolio_feature_count must be 5 for RL3 or 13 for RL4")
        self.portfolio_feature_count = int(portfolio_feature_count)
        self.require_existing_quotes = bool(require_existing_quotes)
        self.invalid_action_penalty = float(invalid_action_penalty)

        self.dates = self.market_frame.index.to_list()
        self.feature_array = self.feature_frame[self.feature_columns].to_numpy(dtype=np.float32)
        self.last_step = len(self.market_frame) - 1
        self.by_quote_date = {
            pd.Timestamp(date).normalize(): frame.reset_index(drop=True)
            for date, frame in self.options_chain.groupby("quote_date", sort=True)
        }
        self.by_contract = {
            (pd.Timestamp(row.quote_date).normalize(), pd.Timestamp(row.expire_date).normalize(), float(row.strike)): row
            for row in self.options_chain.itertuples(index=False)
        }
        self.reset()

    def reset(self) -> tuple[np.ndarray, dict[str, Any]]:
        self.current_step = 0
        self.cash = self.initial_nav
        self.position: RealStraddlePosition | None = None
        self.invalid_action_count = 0
        self.nav_history = [self.initial_nav]
        self.action_history: list[dict[str, Any]] = []
        self.trade_history: list[dict[str, Any]] = []
        return self._get_observation(), self._get_info()

    def get_valid_actions(self) -> list[int]:
        if self.position is None:
            if self._select_entry_contract(self.current_step) is None:
                return [ACTION_STAY_FLAT]
            return [ACTION_STAY_FLAT, ACTION_BUY]
        return [ACTION_HOLD, ACTION_SELL]

    def _date(self, step: int) -> pd.Timestamp:
        return pd.Timestamp(self.dates[step]).normalize()

    def _select_entry_contract(self, step: int) -> pd.Series | None:
        frame = self.by_quote_date.get(self._date(step))
        if frame is None or frame.empty:
            return None
        candidates = frame.loc[frame["dte"].between(self.min_dte, self.max_dte)].copy()
        if candidates.empty:
            return None
        if self.require_existing_quotes:
            candidates = candidates.loc[
                candidates.apply(
                    lambda row: self._has_quotes_until_exit(
                        step=step,
                        expire_date=pd.Timestamp(row["expire_date"]),
                        strike=float(row["strike"]),
                    ),
                    axis=1,
                )
            ].copy()
            if candidates.empty:
                return None
        candidates["dte_gap"] = (candidates["dte"] - self.target_dte).abs()
        candidates = candidates.sort_values(["dte_gap", "atm_distance", "straddle_mid"])
        return candidates.iloc[0]

    def _has_quotes_until_exit(self, step: int, expire_date: pd.Timestamp, strike: float) -> bool:
        for future_step in range(step, self.last_step + 1):
            quote_date = self._date(future_step)
            if quote_date > expire_date.normalize():
                break
            if (quote_date, expire_date.normalize(), strike) not in self.by_contract:
                return False
        return True

    def _entry_value(self, row: pd.Series) -> float:
        if self.pricing_mode == "bid_ask":
            return float(row["c_ask"] + row["p_ask"]) / float(row["underlying_last"])
        return float(row["straddle_mid"]) / float(row["underlying_last"])

    def _exit_value_from_row(self, row: Any) -> float:
        if self.position is None:
            return 0.0
        if self.pricing_mode == "bid_ask":
            return float(row.c_bid + row.p_bid) / self.position.entry_underlying
        return float(row.straddle_mid) / self.position.entry_underlying

    def _contract_value(self, step: int) -> float | None:
        if self.position is None:
            return 0.0
        quote_date = self._date(step)
        key = (quote_date, self.position.expire_date.normalize(), float(self.position.strike))
        row = self.by_contract.get(key)
        if row is not None:
            return self._exit_value_from_row(row)

        if self.require_existing_quotes:
            return None

        date_frame = self.by_quote_date.get(quote_date)
        if date_frame is not None and not date_frame.empty:
            underlying = float(date_frame["underlying_last"].median())
        else:
            underlying = self.position.entry_underlying
        intrinsic = abs(underlying - self.position.strike)
        return float(intrinsic / self.position.entry_underlying)

    def _nav(self, step: int) -> float:
        contract_value = self._contract_value(step)
        return float(self.cash + (0.0 if contract_value is None else contract_value))

    def _portfolio_features(self) -> np.ndarray:
        if self.position is None:
            return np.zeros(self.portfolio_feature_count, dtype=np.float32)
        current_value = self._contract_value(self.current_step)
        current_value = 0.0 if current_value is None else current_value
        days_in_position = max(self.current_step - self.position.entry_step, 0)
        remaining_days = max((self.position.expire_date.normalize() - self._date(self.current_step)).days, 0)
        expiry_days = max(self.position.entry_dte, 1)
        unrealized_pnl = float(current_value - self.position.entry_straddle_value)
        entry_value = max(float(self.position.entry_straddle_value), 1e-8)
        base_features = [
            1.0,
            float(days_in_position),
            float(self.position.entry_straddle_value),
            float(current_value),
            float(unrealized_pnl),
        ]
        if self.portfolio_feature_count == 5:
            return np.array(base_features, dtype=np.float32)

        quote_frame = self.by_quote_date.get(self._date(self.current_step))
        current_underlying = (
            float(quote_frame["underlying_last"].median())
            if quote_frame is not None and not quote_frame.empty
            else float(self.position.entry_underlying)
        )
        current_vol_proxy = 0.0
        return np.array(
            [
                1.0,
                float(days_in_position),
                float(remaining_days),
                float(expiry_days),
                float(days_in_position / expiry_days),
                float(remaining_days / expiry_days),
                float(self.position.entry_straddle_value),
                float(current_value),
                float(unrealized_pnl),
                float(unrealized_pnl / entry_value),
                float(current_underlying / max(float(self.position.strike), 1e-8)),
                0.0,
                float(current_vol_proxy),
            ],
            dtype=np.float32,
        )

    def _get_observation(self) -> np.ndarray:
        return np.concatenate([self.feature_array[self.current_step], self._portfolio_features()]).astype(np.float32)

    def _get_info(self) -> dict[str, Any]:
        return {
            "split": self.split_name,
            "date": str(self._date(self.current_step).date()),
            "valid_actions": self.get_valid_actions(),
            "position_flag": int(self.position is not None),
            "cash": float(self.cash),
            "nav": float(self._nav(self.current_step)),
        }

    def _open_position(self) -> None:
        row = self._select_entry_contract(self.current_step)
        if row is None:
            return
        entry_underlying = float(row["underlying_last"])
        entry_value = self._entry_value(row)
        self.cash -= entry_value
        self.position = RealStraddlePosition(
            entry_step=self.current_step,
            entry_date=str(self._date(self.current_step).date()),
            entry_underlying=entry_underlying,
            expire_date=pd.Timestamp(row["expire_date"]),
            strike=float(row["strike"]),
            entry_call_mid=float(row["call_mid"]),
            entry_put_mid=float(row["put_mid"]),
            entry_straddle_value=entry_value,
            entry_dte=int(round(float(row["dte"]))),
        )

    def _close_position(self, step: int, reason: str) -> float:
        if self.position is None:
            return 0.0
        exit_value = self._contract_value(step)
        exit_value = 0.0 if exit_value is None else exit_value
        trade = {
            **asdict(self.position),
            "expire_date": str(self.position.expire_date.date()),
            "exit_step": step,
            "exit_date": str(self._date(step).date()),
            "exit_straddle_value": float(exit_value),
            "holding_period": int(step - self.position.entry_step),
            "trade_pnl": float(exit_value - self.position.entry_straddle_value),
            "close_reason": reason,
        }
        self.trade_history.append(trade)
        self.position = None
        return float(exit_value)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        requested_action = int(action)
        valid_actions = self.get_valid_actions()
        invalid_penalty = 0.0
        executed_action = requested_action
        event = "none"
        nav_before = self._nav(self.current_step)

        if requested_action not in valid_actions:
            self.invalid_action_count += 1
            invalid_penalty = self.invalid_action_penalty
            executed_action = ACTION_STAY_FLAT if self.position is None else ACTION_HOLD
            event = "invalid_fallback"

        if self.position is None and executed_action == ACTION_BUY:
            self._open_position()
            event = "buy"
        elif self.position is not None and executed_action == ACTION_SELL:
            self.cash += self._close_position(self.current_step, "manual_sell")
            event = "sell"
        elif self.position is None and executed_action == ACTION_STAY_FLAT:
            event = "stay_flat"
        elif self.position is not None and executed_action == ACTION_HOLD:
            event = "hold"

        self.current_step += 1
        forced_close_reason = None
        if self.position is not None:
            if self._date(self.current_step) >= self.position.expire_date.normalize():
                forced_close_reason = "expiry"
            elif self.current_step == self.last_step:
                forced_close_reason = "end_of_data"
            if forced_close_reason is not None:
                self.cash += self._close_position(self.current_step, forced_close_reason)

        nav_after = self._nav(self.current_step)
        reward = float(nav_after - nav_before + invalid_penalty)
        self.nav_history.append(nav_after)
        self.action_history.append(
            {
                "date": str(self._date(self.current_step).date()),
                "requested_action": requested_action,
                "executed_action": executed_action,
                "event": event,
                "reward": reward,
                "nav": nav_after,
            }
        )
        terminated = self.current_step >= self.last_step
        return self._get_observation(), reward, terminated, False, self._get_info()

    def diagnostics(self) -> dict[str, pd.DataFrame]:
        dates = [str(pd.Timestamp(date).date()) for date in self.dates[: len(self.nav_history)]]
        return {
            "nav": pd.DataFrame({"date": dates, "nav": self.nav_history}),
            "actions": pd.DataFrame(self.action_history),
            "trades": pd.DataFrame(self.trade_history),
        }


def model_policy(model: DQN):
    def _policy(observation: np.ndarray, info: dict[str, Any]) -> int:
        valid_actions = np.array(info["valid_actions"], dtype=np.int64)
        obs_tensor, _ = model.policy.obs_to_tensor(observation)
        with torch.no_grad():
            q_values = model.q_net(obs_tensor).detach().cpu().numpy()[0]
        masked_q = np.full_like(q_values, -np.inf)
        masked_q[valid_actions] = q_values[valid_actions]
        return int(np.argmax(masked_q))

    return _policy


def evaluate_real(env: RealOptionsStraddleReplay, model: DQN) -> dict[str, Any]:
    observation, info = env.reset()
    done = False
    policy = model_policy(model)
    while not done:
        action = policy(observation, info)
        observation, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    diagnostics = env.diagnostics()
    return {
        "summary": {
            "policy": f"dqn_real_options_{env.pricing_mode}",
            **compute_nav_metrics(diagnostics["nav"]),
            **summarize_trades(diagnostics["trades"]),
            "invalid_action_count": int(env.invalid_action_count),
        },
        **diagnostics,
    }


def plot_comparison(output_dir: Path, synthetic: dict[str, Any], real_results: dict[str, dict[str, Any]]) -> list[Path]:
    synthetic_nav = synthetic["nav"].copy()
    synthetic_nav["date"] = pd.to_datetime(synthetic_nav["date"])

    nav_path = output_dir / "chart_synthetic_vs_real_nav.png"
    fig, axis = plt.subplots(figsize=(12, 5))
    axis.plot(synthetic_nav["date"], synthetic_nav["nav"], label="Synthetic Black-Scholes", linewidth=1.4)
    for label, result in real_results.items():
        real_nav = result["nav"].copy()
        real_nav["date"] = pd.to_datetime(real_nav["date"])
        axis.plot(real_nav["date"], real_nav["nav"], label=label, linewidth=1.4)
    axis.set_title("DQN Test NAV: Synthetic vs Real Long Straddle")
    axis.set_xlabel("Date")
    axis.set_ylabel("NAV")
    axis.grid(alpha=0.3)
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(nav_path, dpi=150)
    plt.close(fig)

    trades_path = output_dir / "chart_synthetic_vs_real_trades.png"
    rows = 1 + len(real_results)
    fig, axes = plt.subplots(rows, 1, figsize=(12, 3.5 * rows), sharex=True)
    if rows == 1:
        axes = [axes]
    panels = [(axes[0], synthetic, "Synthetic trades")]
    panels.extend((axis, result, f"{label} trades") for axis, (label, result) in zip(axes[1:], real_results.items()))
    for axis, result, label in panels:
        nav = result["nav"].copy()
        nav["date"] = pd.to_datetime(nav["date"])
        axis.plot(nav["date"], nav["nav"], linewidth=1.2)
        trades = result["trades"].copy()
        if not trades.empty:
            trades["entry_date"] = pd.to_datetime(trades["entry_date"])
            trades["exit_date"] = pd.to_datetime(trades["exit_date"])
            for _, trade in trades.iterrows():
                color = "tab:green" if float(trade["trade_pnl"]) >= 0 else "tab:red"
                axis.axvspan(trade["entry_date"], trade["exit_date"], color=color, alpha=0.15)
                entry_nav = nav.loc[nav["date"].eq(trade["entry_date"]), "nav"].head(1)
                exit_nav = nav.loc[nav["date"].eq(trade["exit_date"]), "nav"].head(1)
                if not entry_nav.empty:
                    axis.scatter(trade["entry_date"], entry_nav, color="tab:blue", s=18)
                if not exit_nav.empty:
                    axis.scatter(trade["exit_date"], exit_nav, color=color, s=18)
        axis.set_title(label)
        axis.set_ylabel("NAV")
        axis.grid(alpha=0.3)
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(trades_path, dpi=150)
    plt.close(fig)
    return [nav_path, trades_path]


def save_result(output_dir: Path, prefix: str, result: dict[str, Any]) -> None:
    result["nav"].to_csv(output_dir / f"{prefix}_nav.csv", index=False)
    result["actions"].to_csv(output_dir / f"{prefix}_actions.csv", index=False)
    result["trades"].to_csv(output_dir / f"{prefix}_trades.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare saved DQN synthetic straddles with real TSLA option-chain straddles.")
    parser.add_argument("--model-path", default="artifacts/straddle_rl_3_merged/20260426_191902/dqn_tesla_straddle.zip")
    parser.add_argument("--csv-path", default="outputs/tesla_merged_features_rl.csv")
    parser.add_argument("--raw-options-csv", default="tsla_2019_2022.csv")
    parser.add_argument("--output-dir", default="artifacts/real_options_straddle_eval")
    parser.add_argument("--train-start-year", type=int, default=2010)
    parser.add_argument("--train-end-year", type=int, default=2019)
    parser.add_argument("--validation-year", type=int, default=2020)
    parser.add_argument("--test-year", type=int, default=2021)
    parser.add_argument("--target-dte", type=int, default=5)
    parser.add_argument("--min-dte", type=int, default=3)
    parser.add_argument("--max-dte", type=int, default=7)
    parser.add_argument("--skip-synthetic", action="store_true", help="Only run real option-chain replay.")
    parser.add_argument(
        "--fixed-synthetic-expiry",
        action="store_true",
        help="Use fixed target DTE for the synthetic comparison instead of the original stochastic expiry setting.",
    )
    parser.add_argument(
        "--allow-missing-contract-fallback",
        action="store_true",
        help="Allow intrinsic-value fallback when an exact held contract quote is missing.",
    )
    args = parser.parse_args()

    config = TrainConfig(
        csv_path=args.csv_path,
        output_dir=args.output_dir,
        train_start_year=args.train_start_year,
        train_end_year=args.train_end_year,
        validation_year=args.validation_year,
        test_year=args.test_year,
        expiry_days=args.target_dte,
        stochastic_expiry=not args.fixed_synthetic_expiry,
        expiry_sigma_days=1.0,
        min_expiry_days=1,
    )
    dataset = prepare_datasets(
        args.csv_path,
        train_start_year=args.train_start_year,
        train_end_year=args.train_end_year,
        validation_year=args.validation_year,
        test_year=args.test_year,
    )
    model = DQN.load(args.model_path)
    expected_obs = int(model.observation_space.shape[0])
    portfolio_feature_count = expected_obs - len(dataset.feature_columns)
    actual_obs = len(dataset.feature_columns) + portfolio_feature_count
    if expected_obs != actual_obs:
        raise ValueError(
            f"Model expects observation width {expected_obs}, but {args.csv_path} produces {actual_obs}. "
            "Use the same feature CSV/model pair used during training."
        )

    output_dir = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    synthetic_result = None
    if not args.skip_synthetic:
        synthetic_env = build_env(dataset.splits["test"], dataset, config)
        synthetic_result = evaluate_policy(synthetic_env, masked_dqn_policy(model), "dqn_synthetic")

    chain = load_real_option_chain(args.raw_options_csv, min_year=args.test_year, max_year=args.test_year)
    real_results: dict[str, dict[str, Any]] = {}
    for pricing_mode, label in [
        ("mid", "Real options mid"),
        ("bid_ask", "Real options bid/ask"),
    ]:
        real_env = RealOptionsStraddleReplay(
            split=dataset.splits["test"],
            dataset=dataset,
            options_chain=chain,
            split_name="test",
            initial_nav=config.initial_nav,
            target_dte=args.target_dte,
            min_dte=args.min_dte,
            max_dte=args.max_dte,
            pricing_mode=pricing_mode,
            portfolio_feature_count=portfolio_feature_count,
            require_existing_quotes=not args.allow_missing_contract_fallback,
            invalid_action_penalty=config.invalid_action_penalty,
        )
        real_results[label] = evaluate_real(real_env, model)

    if synthetic_result is not None:
        save_result(output_dir, "synthetic_agent_test", synthetic_result)
    for label, result in real_results.items():
        save_result(output_dir, label.lower().replace(" ", "_").replace("/", "_"), result)
    chart_paths = plot_comparison(output_dir, synthetic_result, real_results) if synthetic_result is not None else []

    summary = {
        "config": {
            "model_path": args.model_path,
            "csv_path": args.csv_path,
            "raw_options_csv": args.raw_options_csv,
            "test_year": args.test_year,
            "target_dte": args.target_dte,
            "min_dte": args.min_dte,
            "max_dte": args.max_dte,
        },
        "synthetic": synthetic_result["summary"] if synthetic_result is not None else None,
        "real_options": {label: result["summary"] for label, result in real_results.items()},
        "charts": [str(path) for path in chart_paths],
        "artifacts_dir": str(output_dir),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
