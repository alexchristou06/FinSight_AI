from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from .pricing import black_scholes_straddle


ACTION_STAY_FLAT = 0
ACTION_BUY = 1
ACTION_HOLD = 2
ACTION_SELL = 3


@dataclass
class StraddlePosition:
    entry_step: int
    entry_date: str
    entry_stock_price: float
    strike: float
    entry_straddle_value: float
    entry_volatility: float
    expiry_days: int


class TeslaStraddleEnv(gym.Env[np.ndarray, int]):
    metadata = {"render_modes": []}

    def __init__(
        self,
        market_frame: pd.DataFrame,
        feature_frame: pd.DataFrame,
        feature_columns: list[str],
        vol_column: str,
        split_name: str,
        initial_nav: float = 1.0,
        expiry_days: int = 5,
        stochastic_expiry: bool = True,
        expiry_sigma_days: float = 1.0,
        min_expiry_days: int = 1,
        expiry_penalty: float = 0.0,
        flat_penalty: float = 0.0,
        invalid_action_penalty: float = -1e-3,
        random_seed: int | None = None,
    ) -> None:
        super().__init__()
        if len(market_frame) < 2:
            raise ValueError("Each split requires at least two rows.")

        self.market_frame = market_frame.copy()
        self.feature_frame = feature_frame.copy()
        self.feature_columns = feature_columns
        self.vol_column = vol_column
        self.split_name = split_name
        self.initial_nav = float(initial_nav)
        self.expiry_days = int(expiry_days)
        self.stochastic_expiry = bool(stochastic_expiry)
        self.expiry_sigma_days = float(expiry_sigma_days)
        self.min_expiry_days = max(1, int(min_expiry_days))
        self.expiry_penalty = float(expiry_penalty)
        self.flat_penalty = float(flat_penalty)
        self.invalid_action_penalty = float(invalid_action_penalty)
        self.rng = np.random.default_rng(random_seed)

        self.dates = self.market_frame.index.to_list()
        self.open_prices = self.market_frame["open"].to_numpy(dtype=np.float64)
        self.close_prices = self.market_frame["close"].to_numpy(dtype=np.float64)
        self.vol_proxy = self.market_frame[self.vol_column].to_numpy(dtype=np.float64)
        self.feature_array = self.feature_frame[self.feature_columns].to_numpy(dtype=np.float32)

        self.action_space = spaces.Discrete(4)
        obs_size = self.feature_array.shape[1] + 13
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float32,
        )

        self.last_step = len(self.market_frame) - 1
        self.current_step = 0
        self.cash = self.initial_nav
        self.position: StraddlePosition | None = None
        self.invalid_action_count = 0
        self.nav_history: list[float] = []
        self.action_history: list[dict[str, Any]] = []
        self.trade_history: list[dict[str, Any]] = []

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.current_step = 0
        self.cash = self.initial_nav
        self.position = None
        self.invalid_action_count = 0
        self.nav_history = [self.initial_nav]
        self.action_history = []
        self.trade_history = []
        return self._get_observation(), self._get_info()

    def get_valid_actions(self) -> list[int]:
        if self.position is None:
            return [ACTION_STAY_FLAT, ACTION_BUY]
        return [ACTION_HOLD, ACTION_SELL]

    def action_mask(self) -> np.ndarray:
        mask = np.zeros(self.action_space.n, dtype=np.int8)
        mask[self.get_valid_actions()] = 1
        return mask

    def _days_in_position(self, step: int) -> int:
        if self.position is None:
            return 0
        return max(step - self.position.entry_step, 0)

    def _remaining_days(self, step: int) -> int:
        if self.position is None:
            return 0
        return max(self.position.expiry_days - self._days_in_position(step), 0)

    def _sample_expiry_days(self) -> int:
        if not self.stochastic_expiry:
            return max(self.expiry_days, self.min_expiry_days)
        sampled = int(round(self.rng.normal(loc=self.expiry_days, scale=self.expiry_sigma_days)))
        return max(sampled, self.min_expiry_days)

    def _position_value(self, step: int) -> float:
        if self.position is None:
            return 0.0
        return black_scholes_straddle(
            spot=float(self.open_prices[step]),
            strike=float(self.position.strike),
            volatility=float(self.position.entry_volatility),
            time_to_expiry_years=self._remaining_days(step) / 252.0,
        )

    def _nav(self, step: int) -> float:
        return float(self.cash + self._position_value(step))

    def _portfolio_features(self) -> np.ndarray:
        if self.position is None:
            return np.zeros(13, dtype=np.float32)

        current_value = self._position_value(self.current_step)
        days_in_position = self._days_in_position(self.current_step)
        remaining_days = self._remaining_days(self.current_step)
        expiry_days = max(self.position.expiry_days, 1)
        entry_value = max(float(self.position.entry_straddle_value), 1e-8)
        current_open = float(self.open_prices[self.current_step])
        moneyness = current_open / max(float(self.position.strike), 1e-8)
        current_vol = float(max(self.vol_proxy[self.current_step], 1e-6))
        unrealized_pnl = float(current_value - self.position.entry_straddle_value)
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
                float(moneyness),
                float(self.position.entry_volatility),
                float(current_vol),
            ],
            dtype=np.float32,
        )

    def _get_observation(self) -> np.ndarray:
        return np.concatenate([self.feature_array[self.current_step], self._portfolio_features()]).astype(np.float32)

    def _get_info(self) -> dict[str, Any]:
        current_value = self._position_value(self.current_step)
        return {
            "split": self.split_name,
            "date": str(self.dates[self.current_step].date()),
            "valid_actions": self.get_valid_actions(),
            "action_mask": self.action_mask(),
            "position_flag": int(self.position is not None),
            "days_in_position": self._days_in_position(self.current_step),
            "remaining_days": self._remaining_days(self.current_step),
            "entry_straddle_price": 0.0 if self.position is None else float(self.position.entry_straddle_value),
            "current_straddle_value": float(current_value),
            "unrealized_pnl": 0.0 if self.position is None else float(current_value - self.position.entry_straddle_value),
            "unrealized_pnl_pct": 0.0
            if self.position is None or abs(self.position.entry_straddle_value) < 1e-12
            else float((current_value - self.position.entry_straddle_value) / self.position.entry_straddle_value),
            "position_expiry_days": 0 if self.position is None else int(self.position.expiry_days),
            "cash": float(self.cash),
            "nav": float(self._nav(self.current_step)),
            "invalid_action_count": self.invalid_action_count,
        }

    def _open_position(self) -> None:
        entry_price = float(self.open_prices[self.current_step])
        entry_volatility = float(max(self.vol_proxy[self.current_step], 1e-6))
        sampled_expiry_days = self._sample_expiry_days()
        entry_value = black_scholes_straddle(
            spot=entry_price,
            strike=entry_price,
            volatility=entry_volatility,
            time_to_expiry_years=sampled_expiry_days / 252.0,
        )
        self.cash -= entry_value
        self.position = StraddlePosition(
            entry_step=self.current_step,
            entry_date=str(self.dates[self.current_step].date()),
            entry_stock_price=entry_price,
            strike=entry_price,
            entry_straddle_value=float(entry_value),
            entry_volatility=entry_volatility,
            expiry_days=sampled_expiry_days,
        )

    def _close_position(self, step: int, reason: str) -> float:
        if self.position is None:
            return 0.0

        exit_value = self._position_value(step)
        trade_record = {
            **asdict(self.position),
            "exit_step": step,
            "exit_date": str(self.dates[step].date()),
            "exit_stock_price": float(self.open_prices[step]),
            "exit_straddle_value": float(exit_value),
            "holding_period": int(step - self.position.entry_step),
            "trade_pnl": float(exit_value - self.position.entry_straddle_value),
            "close_reason": reason,
        }
        self.trade_history.append(trade_record)
        self.position = None
        return float(exit_value)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.current_step >= self.last_step:
            raise RuntimeError("Episode has already terminated. Call reset() before step().")

        requested_action = int(action)
        valid_actions = self.get_valid_actions()
        invalid_penalty = 0.0
        expiry_penalty = 0.0
        flat_penalty = 0.0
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
            exit_value = self._close_position(self.current_step, reason="manual_sell")
            self.cash += exit_value
            event = "sell"
        elif self.position is None and executed_action == ACTION_STAY_FLAT:
            event = "stay_flat"
            flat_penalty = self.flat_penalty
        elif self.position is not None and executed_action == ACTION_HOLD:
            event = "hold"

        self.current_step += 1
        forced_close_reason = None
        if self.position is not None:
            if self._remaining_days(self.current_step) == 0:
                forced_close_reason = "expiry"
            elif self.current_step == self.last_step:
                forced_close_reason = "end_of_data"

            if forced_close_reason is not None:
                exit_value = self._close_position(self.current_step, reason=forced_close_reason)
                self.cash += exit_value
                if forced_close_reason == "expiry":
                    expiry_penalty = self.expiry_penalty

        nav_after = self._nav(self.current_step)
        reward = float(nav_after - nav_before + invalid_penalty + expiry_penalty + flat_penalty)
        self.nav_history.append(float(nav_after))
        self.action_history.append(
            {
                "decision_date": str(self.dates[self.current_step - 1].date()),
                "next_date": str(self.dates[self.current_step].date()),
                "requested_action": requested_action,
                "executed_action": executed_action,
                "event": event,
                "forced_close_reason": forced_close_reason,
                "reward": reward,
                "expiry_penalty": float(expiry_penalty),
                "flat_penalty": float(flat_penalty),
                "nav_before": float(nav_before),
                "nav_after": float(nav_after),
            }
        )
        terminated = self.current_step >= self.last_step
        info = self._get_info()
        info.update(
            {
                "requested_action": requested_action,
                "executed_action": executed_action,
                "event": event,
                "invalid_action_penalty": float(invalid_penalty),
                "forced_close_reason": forced_close_reason,
            }
        )
        return self._get_observation(), reward, terminated, False, info

    def diagnostics(self) -> dict[str, pd.DataFrame]:
        nav_frame = pd.DataFrame(
            {
                "date": [str(date.date()) for date in self.dates[: len(self.nav_history)]],
                "nav": self.nav_history,
            }
        )
        actions_frame = pd.DataFrame(self.action_history)
        trades_frame = pd.DataFrame(self.trade_history)
        return {
            "nav": nav_frame,
            "actions": actions_frame,
            "trades": trades_frame,
        }
