# DQN Synthetic Long-Straddle RL Report Notes

These notes answer the parts of the DQN / synthetic long-straddle question list that are directly supported by the current codebase and saved artifacts. They are intended as report-writing support, not as a claim that the trading strategy is production-ready.

## Short Verdict

The DQN component should be described as a **research prototype** or **proof-of-concept simulation**, not a deployable trading system. It demonstrates that an RL agent can learn non-trivial long-straddle timing behavior in a synthetic option-pricing environment, but the result is still limited by simplified pricing, missing real-market frictions, and unstable risk characteristics.

## Project Goal and Motivation

The DQN module explores whether reinforcement learning can learn when to open, hold, or close a synthetic long-straddle options position using daily Tesla market and feature data.

The reason for using a long straddle is that it is directionally neutral in principle: it profits from large price movement and volatility rather than only from the stock going up. This connects naturally to FinSight AI because the broader project builds numerical and news-derived features that may help identify volatility or event-driven market regimes.

The DQN component is therefore best framed as:

- A volatility-based trading simulation.
- A proof of concept for using interpretable market/news features in an RL environment.
- A prototype for future real-options backtesting, not a final trading product.

## Dataset and Preparation

The main RL4 Tesla tuning runs used:

`outputs/tesla_merged_features_rl.csv`

The file spans:

- Full file date range: `2015-01-02` to `2025-12-31`
- Total rows in file: `2766`

The experiment split was fixed by year:

| Split | Configured years | Effective rows |
|---|---:|---:|
| Train | `2010-2019` | `1258` |
| Validation | `2020` | `253` |
| Test | `2021` | `252` |

Because the Tesla RL-ready file begins in 2015, the effective training period is 2015-2019 even though the config says `train_start_year=2010`.

The required base CSV columns are:

- `Date`
- `open`
- `high`
- `low`
- `close`
- `volume`

The RL-ready Tesla file also contains engineered numerical and news-derived feature columns. The saved RL4 tuned run used 65 normalized feature columns plus 13 portfolio-state variables, giving a 78-dimensional observation vector.

Feature preparation choices:

- Data is sorted by date and duplicate dates are dropped.
- Numeric columns are cast to floating point.
- Features are normalized using means and standard deviations computed on the training split only.
- Validation and test features use the training normalization statistics, which helps avoid leakage.
- Decision-time features are lagged: most feature values are shifted by one day, while `current_open` is included as the current decision price.
- The volatility proxy used by the environment is `decision_vol_proxy`, based on yesterday's volatility proxy.

The volatility proxy is selected from available columns such as:

- `realized_vol_20`
- `rv_20`
- `rv20`
- `volatility_20`
- `realized_volatility_20`

If none exist, the code computes annualized 20-day realized volatility:

```text
log_return = log(close).diff()
realized_vol_20 = rolling_std(log_return, window=20, min_periods=5) * sqrt(252)
```

## News Features in the RL State

The RL4 Tesla run did include news-derived aggregate columns in the observation vector, including:

- `has_news`
- `news_count`
- `news_sentiment_*`
- `news_impact_*`
- `news_novelty_*`
- `news_horizon_*`
- `news_trust_*`
- `news_length_tokens_*`

These were used as tabular daily features after aggregation. The RL agent did not directly process raw text.

## Synthetic Options and Black-Scholes Pricing

The environment uses synthetic options because real historical option chains were not used for this prototype. A synthetic long straddle is priced as:

```text
straddle_value = BlackScholesCall + BlackScholesPut
```

Important assumptions:

- The straddle is at-the-money at entry.
- Strike is set equal to the stock open price at entry.
- The agent buys one synthetic straddle when opening a position.
- Expiry is stochastic by default around a mean of 5 trading days.
- Default `expiry_days = 5`
- Default `expiry_sigma_days = 1.0`
- Minimum expiry is 1 day.
- Time-to-expiry is measured as remaining trading days divided by 252.
- The option is marked to market each daily step using the current open price.
- Volatility is frozen at entry using the decision-time volatility proxy.
- At expiry, the Black-Scholes helper falls back to intrinsic straddle value: `abs(spot - strike)`.

The Black-Scholes implementation does **not** include an explicit risk-free rate or dividends. In effect, the model uses a simplified zero-rate, no-dividend form.

Real-market effects not modeled:

- Bid-ask spread
- Slippage
- Commission
- Liquidity constraints
- Margin requirements
- Capital constraints
- Discrete strikes
- Real option expiry calendars
- Implied volatility smiles/skews

NAV can become unrealistic because the environment subtracts the straddle entry value from cash but does not enforce a rule preventing purchases beyond available capital. This is a key limitation.

## RL Environment Design

The Gymnasium environment is:

`TeslaStraddleEnv`

One episode covers one full chronological split, such as the full training period, validation year, or test year. Each step corresponds to one trading day.

Initial NAV:

```text
initial_nav = 1.0
```

Action space:

| Action id | Meaning |
|---:|---|
| `0` | Stay flat |
| `1` | Buy / open long straddle |
| `2` | Hold open position |
| `3` | Sell / close position |

Valid actions:

- If flat: `stay_flat` or `buy`
- If holding a straddle: `hold` or `sell`

If an invalid action is selected:

- The environment increments `invalid_action_count`.
- It applies `invalid_action_penalty = -0.001`.
- It falls back to a valid action: stay flat if no position exists, or hold if a position exists.

During evaluation, the DQN policy uses a masked Q-value policy. Invalid actions are assigned `-inf` before choosing the argmax. Training uses standard Stable-Baselines3 DQN and does not use this custom mask inside the learner.

The observation vector contains:

1. Normalized daily feature vector.
2. Portfolio-state vector of length 13:
   - position flag
   - days in position
   - remaining days
   - expiry days
   - fraction of expiry elapsed
   - fraction of expiry remaining
   - entry straddle value
   - current straddle value
   - unrealized PnL
   - unrealized PnL percentage
   - moneyness
   - entry volatility
   - current volatility proxy

The RL4 tuned run used:

```text
65 feature columns + 13 portfolio features = 78 observation dimensions
```

Reward:

```text
reward = NAV_after - NAV_before + invalid_action_penalty + expiry_penalty
```

For the selected tuned runs:

```text
expiry_penalty = 0
```

NAV is:

```text
NAV = cash + current_mark_to_market_straddle_value
```

Only one position is allowed at a time. A position can be manually sold before expiry or force-closed at expiry / end of data.

## DQN Model Design

The model uses Stable-Baselines3 DQN with:

```text
policy = MlpPolicy
```

DQN was appropriate for the prototype because the action space is small and discrete. The network architecture was not manually customized, so it uses the Stable-Baselines3 default MLP policy architecture.

Initial RL4 default hyperparameters:

| Parameter | Value |
|---|---:|
| `total_timesteps` | `10000` |
| `learning_rate` | `0.001` |
| `batch_size` | `32` |
| `buffer_size` | `50000` |
| `gamma` | `0.99` |
| `train_freq` | `1` |
| `gradient_steps` | `1` |
| `exploration_fraction` | `0.2` |
| `seed` | `7` |

Round 1 best tuned hyperparameters:

| Parameter | Value |
|---|---:|
| `total_timesteps` | `30000` |
| `learning_rate` | `0.0001` |
| `batch_size` | `32` |
| `buffer_size` | `100000` |
| `gamma` | `0.99` |
| `train_freq` | `1` |
| `gradient_steps` | `1` |
| `exploration_fraction` | `0.35` |
| `expiry_penalty` | `0.0` |
| `seed` | `7` |

Round 2 best tuned hyperparameters:

| Parameter | Value |
|---|---:|
| `total_timesteps` | `50000` |
| `learning_rate` | `0.00005` |
| `batch_size` | `32` |
| `buffer_size` | `100000` |
| `gamma` | `0.99` |
| `train_freq` | `1` |
| `gradient_steps` | `1` |
| `exploration_fraction` | `0.25` |
| `expiry_penalty` | `0.0` |
| `seed` | `7` |

## Training and Evaluation Pipeline

Main RL4 entry point:

```text
run_straddle_rl_4.py
```

This calls:

```text
straddle_rl_4.train.main()
train_and_evaluate()
```

Configuration is represented by:

```text
TrainConfig
```

Each training run creates a timestamped artifact directory containing:

- Saved DQN model: `dqn_tesla_straddle.zip`
- `summary.json`
- NAV CSV files
- action CSV files
- trade CSV files

The model is evaluated separately on train, validation, and test splits using the same evaluation code.

Baselines implemented:

- Always flat
- Always long straddle
- Random valid action
- Tesla buy-and-hold stock

The most important baseline for financial interpretation is arguably Tesla buy-and-hold stock, while always-flat is important for confirming that the agent is not merely avoiding all risk.

## Evaluation Metrics

Metrics computed:

- final NAV
- cumulative return
- daily volatility
- max drawdown
- Sharpe-like ratio
- number of trades
- average trade PnL
- win rate
- average holding period
- profit factor
- invalid action count

The Sharpe-like ratio is:

```text
sqrt(252) * mean(daily_returns) / std(daily_returns)
```

It is called Sharpe-like because the implementation does not subtract a risk-free rate.

One trade is one open-close straddle cycle.

## Results to Report

Recommended official result for the report:

`artifacts/straddle_rl_4_tesla_tuning_round2/lr5e5_exp25_buf100k_pen0_50k/20260510_152135`

This run is not the highest validation NAV overall, but it is a useful candidate because it performs strongly on validation and test, makes many trades, and reflects the second focused tuning round.

### Initial RL4 Default Run

Artifact:

`artifacts/straddle_rl_4_more_option_state/20260506_151632`

| Split | Final NAV | Sharpe-like | Max drawdown | Trades |
|---|---:|---:|---:|---:|
| Train | `43.1970` | `1.5589` | `-0.2666` | `353` |
| Validation | `25.8534` | `1.7997` | `-0.9411` | `33` |
| Test | `1.0000` | `0.0000` | `0.0000` | `0` |

Interpretation: the initial model learned profitable behavior on train and validation, but failed to trade on the 2021 test split.

### Round 1 Best Tuned Run

Artifact:

`artifacts/straddle_rl_4_tesla_tuning/lr1e4_exp35_buf100k_pen0/20260510_151041`

| Split | Final NAV | Sharpe-like | Max drawdown | Trades |
|---|---:|---:|---:|---:|
| Train | `53.7274` | `1.9469` | `-0.2263` | `289` |
| Validation | `72.7464` | `2.7571` | `-0.7576` | `33` |
| Test | `69.9428` | `1.2714` | `-2.1652` | `54` |

Interpretation: this run produced the strongest validation NAV and no longer collapsed to a flat policy on test.

### Round 2 Best Tuned Run

Artifact:

`artifacts/straddle_rl_4_tesla_tuning_round2/lr5e5_exp25_buf100k_pen0_50k/20260510_152135`

| Split | Final NAV | Sharpe-like | Max drawdown | Trades |
|---|---:|---:|---:|---:|
| Train | `56.0927` | `1.7469` | `-0.2477` | `320` |
| Validation | `60.0576` | `2.5236` | `-0.6818` | `80` |
| Test | `79.5073` | `1.1289` | `-12.1127` | `117` |

Interpretation: this run had lower validation NAV than the round 1 winner, but higher test NAV and much more active trading. However, test drawdown was extremely large, so the result should be reported carefully.

### Test Baselines for the Tuned Run

For the round 2 best tuned run:

| Policy | Final NAV | Sharpe-like | Max drawdown | Trades |
|---|---:|---:|---:|---:|
| DQN agent | `79.5073` | `1.1289` | `-12.1127` | `117` |
| Always flat | `1.0000` | `0.0000` | `0.0000` | `0` |
| Always long straddle | `37.9192` | `-0.9693` | `-1.6461` | `54` |
| Random valid | `19.2018` | `-0.6257` | `-27.8899` | `71` |
| Tesla buy-and-hold stock | `1.4920` | `0.9909` | `-0.3801` | `1` |

The DQN strongly outperformed these baselines on final NAV in the synthetic environment, but the drawdown and missing market frictions mean this should not be interpreted as proof of real-world profitability.

## Additional Robustness and Ablation Experiments

After the main hyperparameter tuning, three follow-up checks were run because they are important for the report:

1. Multi-seed robustness for the selected tuned configuration.
2. Feature ablation: news+numerical features vs numerical-only features.
3. Multi-ticker generalization using the existing RL5 experiments.

### Multi-Seed Robustness

The selected round 2 tuned configuration was rerun with seeds `7`, `21`, and `42`:

| Parameter | Value |
|---|---:|
| `total_timesteps` | `50000` |
| `learning_rate` | `0.00005` |
| `buffer_size` | `100000` |
| `exploration_fraction` | `0.25` |
| `expiry_penalty` | `0.0` |

Results for the full news+numerical feature set:

| Seed | Validation NAV | Validation Sharpe-like | Validation trades | Test NAV | Test Sharpe-like | Test max drawdown | Test trades |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `7` | `60.0576` | `2.5236` | `80` | `79.5073` | `1.1289` | `-12.1127` | `117` |
| `21` | `18.8975` | `2.0861` | `35` | `1.0000` | `0.0000` | `0.0000` | `0` |
| `42` | `20.7081` | `2.0684` | `45` | `48.8042` | `-0.9712` | `-2.3375` | `50` |

Mean/std across seeds:

| Metric | Mean | Std |
|---|---:|---:|
| Validation NAV | `33.2211` | `23.2587` |
| Validation Sharpe-like | `2.2260` | `0.2578` |
| Test NAV | `43.1038` | `39.5628` |
| Test Sharpe-like | `0.0526` | `1.0510` |
| Test trades | `55.6667` | `58.7055` |

Interpretation: the tuned policy is **not seed-stable**. Seed `7` produced a strong test NAV, seed `42` traded but had poor risk-adjusted behavior, and seed `21` collapsed to a flat test policy. This should be reported as a limitation. The correct claim is not that the final configuration is robust, but that tuning improved some runs while revealing instability that needs further work.

Artifacts:

- `artifacts/straddle_rl_4_ablation_full_vs_numeric/ablation_seed_results.csv`
- `artifacts/straddle_rl_4_ablation_full_vs_numeric/ablation_seed_summary.csv`

### News Feature Ablation

To test whether news features improved performance, a numerical-only Tesla dataset was created:

`outputs/tesla_merged_features_numeric_only_rl.csv`

This removed 45 daily news aggregate columns:

- `has_news`
- all `news_*` columns

The numerical-only run kept 20 normalized RL feature columns after the base OHLCV columns were excluded from the observation feature list. The full feature set used 65 normalized RL feature columns.

The same tuned hyperparameters were run across seeds `7`, `21`, and `42`.

Full news+numerical feature results:

| Seed | Validation NAV | Test NAV | Test Sharpe-like | Test max drawdown | Test trades |
|---:|---:|---:|---:|---:|---:|
| `7` | `60.0576` | `79.5073` | `1.1289` | `-12.1127` | `117` |
| `21` | `18.8975` | `1.0000` | `0.0000` | `0.0000` | `0` |
| `42` | `20.7081` | `48.8042` | `-0.9712` | `-2.3375` | `50` |

Numerical-only feature results:

| Seed | Validation NAV | Test NAV | Test Sharpe-like | Test max drawdown | Test trades |
|---:|---:|---:|---:|---:|---:|
| `7` | `-6.5409` | `115.2005` | `0.9235` | `-1.6461` | `53` |
| `21` | `73.6702` | `28.3404` | `1.5261` | `-20.0744` | `121` |
| `42` | `23.6304` | `-35.6553` | `0.7821` | `-88.3991` | `60` |

Mean/std comparison:

| Feature set | Validation NAV mean | Validation NAV std | Test NAV mean | Test NAV std | Test Sharpe mean | Test drawdown mean |
|---|---:|---:|---:|---:|---:|---:|
| News+numerical | `33.2211` | `23.2587` | `43.1038` | `39.5628` | `0.0526` | `-4.8167` |
| Numerical-only | `30.2533` | `40.5136` | `35.9619` | `75.7161` | `1.0772` | `-36.7065` |

Interpretation:

- The ablation does **not** prove that news features reliably improve performance.
- The full feature set had slightly higher mean validation NAV and test NAV over three seeds.
- The numerical-only feature set produced the single highest test NAV, but also the worst failure case with negative test NAV and extremely large drawdown.
- Both feature sets are unstable, so the strongest conclusion is that news features remain promising but unproven in this RL setup.

Safe report wording:

> A preliminary ablation compared news+numerical features against numerical-only features using the same tuned DQN hyperparameters across three random seeds. The full feature set achieved slightly higher mean validation and test NAV, but both settings showed high variance and occasional policy collapse. Therefore, the experiment does not establish a statistically robust benefit from news features, but it suggests that feature fusion remains worth studying with more seeds, stronger risk constraints, and more stable RL algorithms.

### Multi-Ticker Generalization and RL5

Generalization across multiple tickers was explored in RL5 using TSLA, BA, WMT, and XOM. The goal was to test whether a single DQN policy could learn a reusable long-straddle timing strategy across different equities.

Existing RL5 multi-ticker results were mixed:

| Run / case | Final NAV |
|---|---:|
| `TSLA_RL5_MULTI_SYNTH` | `1.0000` |
| `BA_RL5_MULTI_SYNTH` | `12.5789` |
| `WMT_RL5_MULTI_SYNTH` | `3.2831` |
| `XOM_RL5_MULTI_SYNTH` | `-1.6064` |
| `TSLA_RL5_30K_SYNTH` | `72.8857` |
| `BA_RL5_30K_SYNTH` | `-10.4483` |
| `WMT_RL5_30K_SYNTH` | `5.7126` |
| `XOM_RL5_30K_SYNTH` | `1.2849` |
| `TSLA_RL5_100K_SYNTH` | `-37.2439` |
| `BA_RL5_100K_SYNTH` | `-13.5824` |
| `WMT_RL5_100K_SYNTH` | `6.3887` |
| `XOM_RL5_100K_SYNTH` | `-5.2316` |

Interpretation:

- RL5 did not produce consistent cross-asset generalization.
- Some ticker/run combinations performed well, but others collapsed or became strongly negative.
- Increasing training timesteps did not reliably improve all assets.
- TSLA behavior was especially unstable: one 30k synthetic run performed very well, while 100k performed poorly.

A formal way to phrase the suspected issue:

> The multi-ticker DQN experiments suggest possible policy interference across assets. Because a single Q-network is updated from experience generated by several heterogeneous assets, gradient updates that improve action values for one asset or volatility regime may degrade action values useful for another. This resembles catastrophic forgetting or destructive interference in continual and multi-task reinforcement learning, where newly sampled experience can overwrite previously learned behavior. The current experiments do not prove this mechanism, but the unstable ticker-by-ticker performance is consistent with that interpretation.

This is better than saying "the model forgot the first stock" in the report. Use "policy interference", "destructive interference", or "catastrophic forgetting-like behavior" and make clear it is a hypothesis.

Recommended report wording:

> RL5 extended the single-asset setup toward multi-ticker training. However, the results were less stable than the tuned Tesla-only RL4 runs. Performance varied sharply by ticker and by training length, suggesting that a single DQN policy may struggle to preserve useful behavior across heterogeneous assets. This may reflect policy interference in the shared Q-network, where updates from one ticker or volatility regime reduce performance on another. Future work should test asset embeddings, balanced sampling, separate output heads, replay stratification, or multi-task RL methods.

## Available Plots and Artifacts

Useful plot:

`artifacts/straddle_rl_4_nav_comparisons/rl4_tesla_nav_initial_vs_tuned.png`

Useful tuning result tables:

- `artifacts/straddle_rl_4_tesla_tuning/tuning_results.csv`
- `artifacts/straddle_rl_4_tesla_tuning_round2/tuning_results_round2.csv`

Each run artifact folder also contains:

- `agent_train_nav.csv`
- `agent_validation_nav.csv`
- `agent_test_nav.csv`
- `agent_*_actions.csv`
- `agent_*_trades.csv`
- baseline NAV/action/trade CSVs
- `summary.json`
- `dqn_tesla_straddle.zip`

## Interpretation of Agent Behavior

From the tuned runs, the agent learned to actively trade synthetic straddles rather than always remaining flat. The tuned round 2 agent made 117 test trades with an average holding period of about 1.20 days, suggesting short-term, frequent straddle timing behavior.

The behavior is consistent with attempting to capture short-term volatility or large daily moves. However, it may also exploit simplifications in the synthetic environment, especially the lack of capital constraints, transaction costs, bid-ask spread, and realistic option-chain microstructure.

## Main Limitations

Key limitations that should be included in the report:

- Synthetic options were used instead of real historical option prices.
- Black-Scholes pricing was simplified and used realized volatility as a proxy.
- Implied volatility, skew, smile, and real option-chain dynamics were not modeled.
- Bid-ask spreads, transaction costs, slippage, commissions, and liquidity constraints were not modeled.
- Capital constraints and realistic position sizing were not enforced.
- The strategy was tested mainly on Tesla, making results asset-specific.
- The test period is only one calendar year.
- Hyperparameter tuning used a limited search and mostly one seed.
- The reward optimized raw NAV change rather than risk-adjusted return.
- Large drawdowns indicate the learned strategy is risky.
- Results should be interpreted as proof of concept, not evidence of deployable profitability.

## Things Not Yet Considered but Worth Mentioning

These were not fully addressed in the current implementation, but they are important for a strong methodology or future-work section:

- Add transaction costs and bid-ask spread.
- Add explicit capital constraints so the agent cannot open unrealistic positions.
- Use real historical option-chain data.
- Replace realized volatility proxy with implied volatility when real options data is available.
- Allow the agent to choose strike, expiry, and position size.
- Add risk-aware reward terms, such as drawdown penalty or log-return reward.
- Compare DQN with PPO, A2C, or recurrent policies.
- Add a more formal volatility-regime analysis for train, validation, and test years.

## Questions That Are Outside Current Scope

The question list includes many production or live-trading topics. These are too far from the current prototype and should not dominate the report:

- Live trading deployment design.
- Paper trading thresholds.
- Broker integration.
- Monitoring dashboards for production.
- Position sizing for real capital.
- Portfolio-level risk management.
- Live execution safety controls.

These can be mentioned briefly as long-term future work, but the current DQN module is a simulation prototype.

## Safest Report Wording

Use wording like:

> The DQN long-straddle module was implemented as a proof-of-concept simulation for volatility-based trading. It used synthetic Black-Scholes straddle prices and daily Tesla features to evaluate whether a discrete-action RL agent could learn meaningful open/hold/close behavior. Hyperparameter tuning substantially improved some synthetic validation and test runs relative to the initial configuration, but follow-up seed and ablation tests showed that the policy remains unstable. The results remain preliminary because real option-chain prices, transaction costs, bid-ask spreads, and capital constraints were not included.

Avoid wording like:

- "The model is profitable."
- "The strategy is ready for trading."
- "The DQN proves options trading alpha."

Better final claim:

> The experiment supports feasibility of the RL environment and suggests the agent can learn volatility-sensitive behavior under simplified synthetic assumptions. Further validation with realistic option data and market frictions is required before any financial conclusion can be made.
