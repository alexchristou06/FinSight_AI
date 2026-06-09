# Tesla Synthetic Long-Straddle RL — Complete Guide

## 1. Code Architecture & Data Flow

### Big Picture
```
TSLA_daily.csv (data) 
    ↓
[data.py] Load, validate, compute vol proxy, normalize, split by year
    ↓
[env.py] Gymnasium environment: state, actions, reward, step logic
    ↓
[pricing.py] Black-Scholes synthetic straddle pricing
    ↓
[train.py] DQN training loop + evaluation on train/validation/test
    ↓
[evaluation.py] Compute metrics, run baselines, compare policies
    ↓
[plot_artifacts.py] Visualize NAV, trades, returns, compare baselines
    ↓
artifacts/run_timestamp/ (CSVs, JSON summary, PNG charts)
```

### Entry Point
- **run_straddle_rl.py**: CLI that calls `train_and_evaluate()` from train.py with config.

### File Responsibilities

| File | Role | Key Classes/Functions |
|------|------|----------------------|
| **data.py** | Load CSV, validate columns, compute volatility proxy, normalize features, create train/val/test splits | `prepare_datasets()`, `load_market_data()`, `ensure_volatility_proxy()` |
| **pricing.py** | Black-Scholes call/put and straddle valuation | `black_scholes_straddle()`, `black_scholes_call()`, `black_scholes_put()` |
| **env.py** | Gymnasium environment with 4 actions, reward as NAV change, position tracking | `TeslaStraddleEnv`, `StraddlePosition` |
| **evaluation.py** | Policy evaluation, metric computation, baseline policies | `evaluate_policy()`, `masked_dqn_policy()`, `always_flat_policy()`, baseline functions |
| **train.py** | DQN training orchestration, save results | `train_and_evaluate()`, `TrainConfig` |
| **plot_artifacts.py** | Generate PNG plots and print trade reports | `plot_agent_nav_by_split()`, `plot_test_cumulative_returns()`, `print_test_trade_report()` |

---

## 2. Understanding the Results

### Key Metrics (in summary.json)

#### NAV & Return Metrics
- **final_nav**: Portfolio value at end of split (1.0 = break-even).
- **cumulative_return**: (final_nav - 1.0) / 1.0. Example: 0.4481 = +44.81% return.
- **daily_volatility**: Std dev of daily returns. Higher = riskier.
- **max_drawdown**: Largest peak-to-trough loss. Example: -0.36 = portfolio fell 36% from peak.
- **sharpe_like**: (mean daily return) / (daily vol) * sqrt(252). Higher = better risk-adjusted return.

#### Trade Metrics
- **number_of_trades**: How many straddle positions were opened/closed.
- **average_trade_pnl**: Mean PnL per trade. Negative = losing money per trade.
- **win_rate**: Fraction of profitable trades. 0.36 = 36% of trades made money.
- **average_holding_period**: Days held per trade. 1.0 = 1-day trades.
- **profit_factor**: (sum of wins) / (abs sum of losses). >1.0 is good; >2.0 is excellent.

### Example Interpretation (from smoke test)

**Test Split (2021):**
- DQN Agent: final_nav=5.98, cumulative_return=+398%, sharpe_like=-0.32
  - Interpretation: Made a lot of money overall, but very volatile/risky; negative Sharpe means daily volatility was huge.
  
- Tesla Buy/Hold Stock: final_nav=1.45, cumulative_return=+44.8%, sharpe_like=0.95
  - Interpretation: Steady, lower-risk 45% gain; better risk-adjusted return.
  
- Always Long Straddle: final_nav=-59.3, cumulative_return=-6026%
  - Interpretation: Lost tons due to time decay and no capital constraints (went highly negative).
  
- Always Flat: final_nav=1.0, cumulative_return=0%
  - Interpretation: Baseline; no trades, no risk, no return.

**Verdict:** DQN beat buy-and-hold on absolute % but with extreme volatility. Not risk-adjusted good yet.

---

## 3. Code Manipulation & Parameters

### Easy Changes (no code edit needed)

From command line:
```bash
C:/Users/borka/AppData/Local/Programs/Python/Python313/python.exe run_straddle_rl.py \
  --csv-path TSLA_daily.csv \
  --total-timesteps 50000 \
  --output-dir artifacts/straddle_rl_main \
  --seed 42
```

| Parameter | Effect |
|-----------|--------|
| `--csv-path` | Path to daily OHLCV CSV (must have Date, open, high, low, close, volume) |
| `--total-timesteps` | DQN training timesteps. Higher = longer training, better convergence (try 10k-100k) |
| `--output-dir` | Where to save artifacts (timestamped subfolder created auto) |
| `--seed` | Random seed for reproducibility |

### Moderate Changes (edit TrainConfig in train.py)

```python
# straddle_rl/train.py, line ~20
@dataclass(frozen=True)
class TrainConfig:
    csv_path: str
    output_dir: str = "artifacts/straddle_rl"
    total_timesteps: int = 10000
    expiry_days: int = 5              # <-- Change straddle duration (try 3, 5, 10)
    initial_nav: float = 1.0
    invalid_action_penalty: float = -1e-3
    learning_rate: float = 1e-3       # <-- DQN learning rate (lower = slower learn)
    batch_size: int = 32              # <-- More = smoother gradient but slower
    buffer_size: int = 50000          # <-- Replay buffer size
    gamma: float = 0.99               # <-- Discount factor (0.9-0.99)
    train_freq: int = 1               # <-- Train every N steps
    gradient_steps: int = 1           # <-- Gradient steps per update
    exploration_fraction: float = 0.2 # <-- Epsilon decay schedule (0.1-0.3)
    seed: int = 7
```

Examples:
- **Longer expiry (10 days)**: More time value decay, but longer holding = higher margin risk.
- **Lower learning_rate (1e-4)**: Slower training but more stable.
- **Higher batch_size (64)**: Needs more data to train but less noisy gradients.
- **Lower gamma (0.9)**: Agent cares less about distant future; more short-term focused.

### Advanced Changes (edit env.py)

#### Reward Function
Current: `reward = NAV_after - NAV_before + invalid_penalty`

To add transaction costs (v2):
```python
# straddle_rl/env.py, _open_position() method, line ~130
TRANSACTION_COST_RATE = 0.01  # 1%
self.cash -= entry_value * (1 + TRANSACTION_COST_RATE)
```

To add margin/leverage constraints:
```python
# straddle_rl/env.py, _open_position() method
if self.cash < 0 and abs(self.cash) > 0.5 * self.initial_nav:
    # Reject buy if margin < 50%
    return
```

#### Action Validity
Current: flat can buy/stay flat; holding can hold/sell.

To add "hold max 2 days":
```python
# straddle_rl/env.py, get_valid_actions() method
if self.position and self._days_in_position(self.current_step) >= 2:
    return [ACTION_SELL]  # Force sell after 2 days
```

---

## 4. Simplifying the Code

### Option A: Minimal Version (100 lines)
Remove:
- Fancy normalization → use raw OHLCV only
- Baseline policies → keep only DQN
- Per-trade diagnostics → aggregate trade stats only
- Plot generation → print JSON summary only

Result: Single env + training loop, ~300 lines total.

### Option B: Modular But Minimal Structure
Keep current structure but:
1. Merge `pricing.py` into `env.py` (no separate module)
2. Merge `evaluation.py` into `train.py` (evaluation is orthogonal)
3. Keep `data.py` and `env.py` as core
4. Keep `train.py` for orchestration
5. Remove `plot_artifacts.py` → use Jupyter for plots

Result: 4 files, ~600 lines, cleaner separation.

---

## 5. Extending the Code

### Extension Point 1: Multi-Underlying
Currently: Tesla only.

To support any ticker:
```python
# straddle_rl/train.py, TrainConfig
ticker: str = "TSLA"  # Add this field

# straddle_rl/data.py, prepare_datasets()
# Add filter: dataset[dataset['ticker'] == config.ticker]
```

### Extension Point 2: Different Option Strategies
Currently: long straddle only (long call + long put).

To add iron condor (sell call spread + sell put spread):
```python
# straddle_rl/pricing.py
def black_scholes_iron_condor(spot, call_strike, put_strike, width, vol, tau):
    # Sell call spread, sell put spread
    ...

# straddle_rl/env.py
# Add action: ACTION_IRON_CONDOR = 2
```

### Extension Point 3: Real Market Data
Currently: synthetic prices only.

To add bid-ask spreads and slippage:
```python
# straddle_rl/env.py, _open_position()
entry_value_bid = black_scholes_straddle(...) * (1 - bid_ask_spread)
self.cash -= entry_value_bid + slippage_cost
```

### Extension Point 4: Multiple Assets Simultaneously
Currently: one position at a time.

To allow a portfolio:
```python
# straddle_rl/env.py
self.positions: dict[str, StraddlePosition] = {}  # Not just one position
# Modify actions to specify which underlying to trade
```

---

## 6. How to Know If the Model is Good

### Quantitative Benchmarks

| Metric | Poor | Fair | Good | Excellent |
|--------|------|------|------|-----------|
| **Cumulative Return** | < 0% | 0-20% | 20-50% | > 50% |
| **Sharpe Ratio** | < 0 | 0-0.5 | 0.5-1.5 | > 1.5 |
| **Max Drawdown** | < -50% | -50% to -20% | -20% to -5% | > -5% |
| **Win Rate** | < 30% | 30-45% | 45-60% | > 60% |
| **Profit Factor** | < 0.8 | 0.8-1.2 | 1.2-2.0 | > 2.0 |

### Checklist

```
✓ Does test performance look like train/validation? (overfitting test = bad sign)
✓ Does Sharpe ratio > 0.5? (risk-adjusted positive)
✓ Is max drawdown < -30%? (not catastrophic losses)
✓ Does win_rate > 40%? (more wins than losses, roughly)
✓ Does agent beat always_flat baseline? (at least profitable)
✓ Does test Sharpe compete with Tesla buy-and-hold? (comparable risk-return)
✓ Do trades cluster around volatility spikes? (good feature capture)
```

### Red Flags

1. **Train good, test bad**: Overfit. Reduce model capacity or increase regularization.
2. **Sharpe < 0**: Losing money on risk-adjusted basis.
3. **Max drawdown < -100%**: Capital management broken.
4. **Win rate < 30%**: Most trades lose. Strategy flawed.
5. **Similar to random baseline**: Agent not learning.

---

## 7. Synthetic vs. Real Options (Roadmap)

### Current (Synthetic, v1)
- Black-Scholes pricing with frozen vol at entry
- ATM strike = spot at entry
- Fixed 5-day expiry
- No bid-ask, slippage, or option chain
- Intrinsic payoff at expiry

### Path to Real Options (v2-v3)

#### v2: Real Option Chain + Slippage
**What changes:**
- Load real option chain (bid, mid, ask) instead of BS pricing
- Add transaction costs: `entry_cost = (ask - bid) / 2`
- Use mid-price for mark-to-market
- Respect available strikes and expiries on chain

**Files affected:**
- New: `straddle_rl/option_chain.py` — loads/filters real option data
- Modify: `straddle_rl/env.py` — use real prices instead of BS
- Modify: `straddle_rl/data.py` — merge option chain with daily prices

**Example:**
```python
# straddle_rl/option_chain.py, new file
def load_option_chain(csv_path, date, symbol):
    # Load from data vendor (yfinance, Polygon, IB, etc)
    # Filter to nearest ATM call/put
    # Return (call_bid, call_ask, put_bid, put_ask)

# straddle_rl/env.py, _open_position()
call_bid, call_ask, put_bid, put_ask = load_option_chain(...)
entry_value = (call_ask + put_ask) / 2  # Mid price
self.cash -= entry_value + slippage
```

#### v3: Live Backtesting Against Real OptionMetrics
**What changes:**
- Use OptionMetrics historical option data (industry standard)
- Simulate real market impact and bid-ask dynamics
- Add Greeks tracking (delta, gamma, theta, vega)
- Implement realistic margin requirements

**Files affected:**
- New: `straddle_rl/option_metrics_loader.py`
- Modify: `straddle_rl/env.py` — track Greeks, enforce margin
- Add: Greeks computation in evaluation

#### v4: Paper Trading + Live Trading
**What changes:**
- Connect to broker API (Interactive Brokers, etc.)
- Paper trade (order simulation) for weeks
- If consistent Sharpe > 1.0, flip to live trading with 1% of capital
- Real-time position management

---

## 8. How to Use This Guide

### Quick Start (5 min)
1. Read Section 2 (results).
2. Run a training: `python run_straddle_rl.py --total-timesteps 10000`
3. Check final summary.json for Sharpe and max drawdown.

### Understanding Code (30 min)
1. Read Section 1 (architecture).
2. Open each file: data.py → env.py → pricing.py → train.py.
3. Skim the main functions; don't memorize details.

### Tuning the Model (1-2 hours)
1. Read Section 3 (parameters).
2. Edit TrainConfig in train.py: try `expiry_days=10, learning_rate=1e-4`.
3. Run 3-5 experiments with different seeds.
4. Compare test Sharpe between experiments.

### Extending (1-2 days)
1. Read Section 5 (extensions).
2. Pick one: multi-ticker, iron condor, or real options.
3. Implement, test on the environment.
4. Backtest and compare results.

### Production Path (3-6 months)
1. Hit Section 6 (goodness criteria).
2. Validate Sharpe > 0.8 on out-of-sample test.
3. Follow Section 7 (v2/v3 roadmap) to add real options.
4. Paper trade for 4 weeks.
5. If consistent, go live with 1% notional.

---

## 9. Common Questions

**Q: Why does validation beat test?**  
A: Validation (2020) was a higher-vol year (0.83 realized vol vs. 0.50 in 2021), so long straddle thrived. Test had lower vol, so strategy struggled. This is regime-dependent.

**Q: Can I use this for other stocks?**  
A: Yes, swap TSLA_daily.csv for any other ticker CSV with the same columns. Year splits (2010-2019 train, 2020 val, 2021 test) are hard-coded; change in data.py if you want different date ranges.

**Q: Why no transaction costs?**  
A: v1 is prototype. Real options have 1-3% bid-ask + commissions. Add in v2.

**Q: Is DQN the best RL algorithm for this?**  
A: No; PPO or A2C might be better. Try swapping `policy="MlpPolicy"` and `class=DQN` in train.py to use PPO. Stable-Baselines3 supports all three with same API.

**Q: Can I use this on intraday data?**  
A: Partially. Current expiry_days assumes 5 trading days = ~1 week. Intraday would need expiry_hours and a different time grid. Bigger refactor needed.

**Q: How do I deploy this to production?**  
A: Load the trained model, feed it live market data, and execute trades via a broker API. See Section 7 v4 for outline.

---

## 10. File Tree

```
FinSight_AI/
├── run_straddle_rl.py                     # CLI entry
├── TSLA_daily.csv                         # Input data
├── straddle_rl/
│   ├── __init__.py
│   ├── data.py                            # Data loading & splits
│   ├── pricing.py                         # Black-Scholes
│   ├── env.py                             # Gymnasium environment
│   ├── evaluation.py                      # Metrics & baselines
│   ├── train.py                           # DQN training
│   └── plot_artifacts.py                  # Visualization
├── artifacts/
│   └── straddle_rl_smoke/
│       └── 20260330_131544/               # Run timestamp
│           ├── summary.json               # Results
│           ├── agent_test_nav.csv         # Agent NAV timeseries
│           ├── agent_test_trades.csv      # Per-trade details
│           ├── tesla_buy_and_hold_stock_nav.csv
│           ├── chart_*.png                # Visualizations
│           └── dqn_tesla_straddle.zip     # Trained model
└── STRADDLE_RL_GUIDE.md                  # This file
```

---

## 11. Next Steps

1. **Understand**: Read Sections 1-2 above.
2. **Experiment**: Change one parameter in Section 3, run a new training.
3. **Evaluate**: Check test Sharpe (Section 6); if < 0.5, try tuning.
4. **Extend**: Pick one goal from Section 5; implement and backtest.
5. **Scale**: Follow Section 7 roadmap; move toward real options or live trading.

Happy backTesting!
