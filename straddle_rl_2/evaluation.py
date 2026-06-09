from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN

from .env import ACTION_BUY, ACTION_HOLD, ACTION_STAY_FLAT, TeslaStraddleEnv


PolicyFn = Callable[[np.ndarray, dict[str, Any]], int]


def _safe_float(value: float) -> float:
    if np.isnan(value) or np.isinf(value):
        return 0.0
    return float(value)


def compute_nav_metrics(nav_frame: pd.DataFrame) -> dict[str, float]:
    nav_series = nav_frame["nav"].astype(float)
    returns = nav_series.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    cumulative_return = _safe_float((nav_series.iloc[-1] - nav_series.iloc[0]) / nav_series.iloc[0])
    running_peak = nav_series.cummax()
    drawdown = (nav_series - running_peak) / running_peak
    max_drawdown = _safe_float(drawdown.min())
    daily_volatility = _safe_float(returns.std(ddof=0))
    sharpe_like = 0.0
    if daily_volatility > 0.0:
        sharpe_like = _safe_float(np.sqrt(252.0) * returns.mean() / daily_volatility)
    return {
        "final_nav": _safe_float(nav_series.iloc[-1]),
        "cumulative_return": cumulative_return,
        "daily_volatility": daily_volatility,
        "max_drawdown": max_drawdown,
        "sharpe_like": sharpe_like,
    }


def summarize_trades(trades_frame: pd.DataFrame) -> dict[str, float]:
    if trades_frame.empty:
        return {
            "number_of_trades": 0,
            "average_trade_pnl": 0.0,
            "win_rate": 0.0,
            "average_holding_period": 0.0,
            "profit_factor": 0.0,
        }
    pnl = trades_frame["trade_pnl"].astype(float)
    positive = pnl[pnl > 0.0].sum()
    negative = pnl[pnl < 0.0].sum()
    profit_factor = float(positive / abs(negative)) if negative < 0.0 else float("inf") if positive > 0.0 else 0.0
    return {
        "number_of_trades": int(len(trades_frame)),
        "average_trade_pnl": _safe_float(pnl.mean()),
        "win_rate": _safe_float((pnl > 0.0).mean()),
        "average_holding_period": _safe_float(trades_frame["holding_period"].astype(float).mean()),
        "profit_factor": _safe_float(profit_factor) if np.isfinite(profit_factor) else float(profit_factor),
    }


def evaluate_policy(env: TeslaStraddleEnv, policy_fn: PolicyFn, policy_name: str) -> dict[str, Any]:
    observation, info = env.reset()
    done = False
    while not done:
        action = int(policy_fn(observation, info))
        observation, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    diagnostics = env.diagnostics()
    summary = {
        "policy": policy_name,
        **compute_nav_metrics(diagnostics["nav"]),
        **summarize_trades(diagnostics["trades"]),
        "invalid_action_count": int(env.invalid_action_count),
    }
    return {
        "summary": summary,
        "nav": diagnostics["nav"],
        "actions": diagnostics["actions"],
        "trades": diagnostics["trades"],
    }


def masked_dqn_policy(model: DQN) -> PolicyFn:
    def _policy(observation: np.ndarray, info: dict[str, Any]) -> int:
        valid_actions = np.array(info["valid_actions"], dtype=np.int64)
        obs_tensor, _ = model.policy.obs_to_tensor(observation)
        with torch.no_grad():
            q_values = model.q_net(obs_tensor).detach().cpu().numpy()[0]
        masked_q = np.full_like(q_values, -np.inf)
        masked_q[valid_actions] = q_values[valid_actions]
        return int(np.argmax(masked_q))

    return _policy


def always_flat_policy(_: np.ndarray, info: dict[str, Any]) -> int:
    if ACTION_STAY_FLAT in info["valid_actions"]:
        return ACTION_STAY_FLAT
    return ACTION_HOLD


def always_long_straddle_policy(_: np.ndarray, info: dict[str, Any]) -> int:
    if ACTION_BUY in info["valid_actions"]:
        return ACTION_BUY
    return ACTION_HOLD


def random_valid_policy(seed: int = 7) -> PolicyFn:
    rng = np.random.default_rng(seed)

    def _policy(_: np.ndarray, info: dict[str, Any]) -> int:
        return int(rng.choice(info["valid_actions"]))

    return _policy


def buy_and_hold_stock_baseline(market_frame: pd.DataFrame, initial_nav: float = 1.0) -> dict[str, Any]:
    open_prices = market_frame["open"].astype(float)
    units = initial_nav / open_prices.iloc[0]
    nav_frame = pd.DataFrame({"date": market_frame.index.astype(str), "nav": units * open_prices})
    summary = {
        "policy": "tesla_buy_and_hold_stock",
        **compute_nav_metrics(nav_frame),
        "number_of_trades": 1,
        "average_trade_pnl": _safe_float(nav_frame["nav"].iloc[-1] - nav_frame["nav"].iloc[0]),
        "win_rate": float(nav_frame["nav"].iloc[-1] > nav_frame["nav"].iloc[0]),
        "average_holding_period": float(len(nav_frame) - 1),
        "profit_factor": float("inf") if nav_frame["nav"].iloc[-1] > nav_frame["nav"].iloc[0] else 0.0,
        "invalid_action_count": 0,
    }
    return {
        "summary": summary,
        "nav": nav_frame,
        "actions": pd.DataFrame(),
        "trades": pd.DataFrame(),
    }
