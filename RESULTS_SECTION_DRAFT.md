# Results Section Draft and Visualization Plan

This file gives a ready-to-use Results section for the FinSight AI report. It is written around the saved DQN long-straddle artifacts in this repository, especially the RL4 Tesla tuning runs and follow-up robustness checks.

## Recommended Results Subsections

Use these subsections in the report:

1. **Experimental Setup Recap**
   Briefly remind the reader what was evaluated: a DQN agent trading synthetic Tesla long straddles using daily market and news-derived features.

2. **Main Tesla Synthetic Backtest Results**
   Show the initial model, the tuned model, and the strongest selected run.

3. **Benchmark Comparison**
   Compare the tuned DQN against always flat, always long straddle, random valid actions, and Tesla stock buy-and-hold.

4. **Training Stability and Robustness**
   Show seed-to-seed variation. This is important because one seed performed very well, one traded poorly, and one collapsed to no test trades.

5. **News Feature Ablation**
   Compare the full news+numerical feature set against numerical-only features.

6. **Multi-Ticker Generalization**
   Summarize RL5 experiments on TSLA, BA, WMT, and XOM.

7. **Limitations of the Results**
   State clearly that results are from a synthetic option-pricing environment and are not evidence of deployable profitability.

## Visualization Plan

Include four to six visuals. That is enough to make the Results section convincing without overloading it.

| Figure | What to Show | Why It Matters | Suggested File |
|---|---|---|---|
| Figure 1 | Test NAV curve: initial RL4 vs tuned RL4 | Shows that tuning changed the agent from a flat/no-trade test policy into an active policy | `artifacts/straddle_rl_4_nav_comparisons/rl4_tesla_nav_initial_vs_tuned.png` |
| Figure 2 | Tuned DQN vs baselines on 2021 test NAV | Shows the DQN's synthetic outperformance relative to simple policies | Use table below or plot from `agent_test_nav.csv` and baseline NAV CSVs in the tuned run folder |
| Figure 3 | Train/validation/test NAV for the selected tuned run | Shows whether performance is only in-sample or also appears out-of-sample | `artifacts/straddle_rl_4_tesla_tuning_round2/lr5e5_exp25_buf100k_pen0_50k/20260510_152135/chart_agent_nav_by_split.png` |
| Figure 4 | Trade return histogram for the tuned run | Shows that the policy is active but risky, with uneven trade outcomes | `artifacts/straddle_rl_4_tesla_tuning_round2/lr5e5_exp25_buf100k_pen0_50k/20260510_152135/chart_agent_return_histograms.png` |
| Figure 5 | Feature ablation bar chart: full vs numerical-only mean test NAV and drawdown | Shows that news features are promising but not proven robust | Build from `artifacts/straddle_rl_4_ablation_full_vs_numeric/ablation_seed_summary.csv` |
| Figure 6 | Multi-ticker final NAV comparison | Shows that cross-asset generalization is unstable | Build from `artifacts/multi_stock_synthetic_results/rl5_30k_comparison/rl5_10k_vs_30k_vs_100k_side_by_side.txt` |

For the final report, the most important visuals are Figure 1, Figure 2, Figure 3, and Figure 5. Figure 6 is useful if the report discusses multi-ticker generalization.

## Draft Results Section

### Experimental Setup

The reinforcement learning component was evaluated as a proof-of-concept volatility trading simulation. The agent was trained to trade a synthetic long-straddle position on Tesla using a discrete action space: stay flat, buy/open a straddle, hold an existing straddle, or sell/close the position. Each episode followed a chronological market split, with training on 2015-2019, validation on 2020, and testing on 2021. The initial portfolio NAV was normalized to 1.0.

The environment used Black-Scholes-style synthetic straddle prices rather than historical option-chain prices. The observation state combined normalized market features with daily aggregated news features, including sentiment, impact, novelty, horizon, trust, and article-volume variables. The selected full-feature setup used 65 normalized daily features plus 13 portfolio-state variables.

Because the experiment used synthetic options and omitted transaction costs, bid-ask spreads, slippage, liquidity limits, and strict capital constraints, the results should be interpreted as evidence that the RL environment can learn non-trivial timing behavior, not as evidence of a deployable trading strategy.

### Main Tesla Synthetic Results

The first RL4 run showed that the DQN could learn profitable behavior on the training and validation splits, but it did not generalize to the 2021 test split. On test, the initial agent made no trades and ended with NAV equal to 1.0000.

| Model / run | Split | Final NAV | Sharpe-like | Max drawdown | Trades |
|---|---|---:|---:|---:|---:|
| Initial RL4 | Train | 43.1970 | 1.5589 | -0.2666 | 353 |
| Initial RL4 | Validation | 25.8534 | 1.7997 | -0.9411 | 33 |
| Initial RL4 | Test | 1.0000 | 0.0000 | 0.0000 | 0 |

Hyperparameter tuning substantially improved the behavior of the agent. The selected tuned run used 50,000 training timesteps, a learning rate of 0.00005, a replay buffer size of 100,000, and an exploration fraction of 0.25. This model remained active on the test set and achieved a much higher synthetic final NAV.

| Model / run | Split | Final NAV | Sharpe-like | Max drawdown | Trades |
|---|---|---:|---:|---:|---:|
| Tuned RL4 | Train | 56.0927 | 1.7469 | -0.2477 | 320 |
| Tuned RL4 | Validation | 60.0576 | 2.5236 | -0.6818 | 80 |
| Tuned RL4 | Test | 79.5073 | 1.1289 | -12.1127 | 117 |

The tuned model therefore improved the test final NAV from 1.0000 to 79.5073 and changed the learned behavior from no test trades to 117 test trades. This suggests that, under the synthetic assumptions, the DQN learned an active short-term straddle timing policy. However, the test drawdown of -12.1127 is very large relative to the starting NAV, so the result is better understood as high-risk synthetic performance rather than stable profitability.

### Benchmark Comparison

The tuned DQN agent was compared with simple baseline policies on the 2021 test split. The always-flat policy represents no trading, the always-long-straddle policy repeatedly holds straddles mechanically, the random-valid policy chooses random valid actions, and the buy-and-hold benchmark holds Tesla stock.

| Policy | Final NAV | Sharpe-like | Max drawdown | Trades |
|---|---:|---:|---:|---:|
| DQN agent | 79.5073 | 1.1289 | -12.1127 | 117 |
| Always flat | 1.0000 | 0.0000 | 0.0000 | 0 |
| Always long straddle | 37.9192 | -0.9693 | -1.6461 | 54 |
| Random valid | 19.2018 | -0.6257 | -27.8899 | 71 |
| Tesla buy-and-hold stock | 1.4920 | 0.9909 | -0.3801 | 1 |

In the synthetic environment, the DQN achieved the highest final NAV among the tested policies. The comparison indicates that the DQN did more than simply remain permanently exposed to straddles: it produced higher final NAV than both the always-long-straddle and random-valid policies. At the same time, the DQN had much larger drawdown than the stock buy-and-hold baseline, which reinforces that the learned policy is aggressive and risk-sensitive evaluation is needed.

### Training Stability

To test robustness, the selected tuned configuration was rerun with three random seeds. The results were highly variable.

| Seed | Validation NAV | Validation Sharpe-like | Validation trades | Test NAV | Test Sharpe-like | Test max drawdown | Test trades |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 60.0576 | 2.5236 | 80 | 79.5073 | 1.1289 | -12.1127 | 117 |
| 21 | 18.8975 | 2.0861 | 35 | 1.0000 | 0.0000 | 0.0000 | 0 |
| 42 | 20.7081 | 2.0684 | 45 | 48.8042 | -0.9712 | -2.3375 | 50 |

Across seeds, the mean test NAV was 43.1038 with a standard deviation of 39.5628. This large variance shows that the tuned DQN is not seed-stable. One run performed very strongly, one produced active but poor risk-adjusted behavior, and one collapsed to a flat test policy. The correct conclusion is therefore not that the strategy is robust, but that the prototype can learn useful behavior in some runs while remaining unstable.

### News Feature Ablation

A preliminary ablation compared the full news+numerical feature set against a numerical-only feature set. The full feature set used 65 normalized daily features, while the numerical-only setting used 20 normalized features after removing the daily news aggregates.

| Feature set | Validation NAV mean | Validation NAV std | Test NAV mean | Test NAV std | Test Sharpe mean | Test drawdown mean |
|---|---:|---:|---:|---:|---:|---:|
| News+numerical | 33.2211 | 23.2587 | 43.1038 | 39.5628 | 0.0526 | -4.8167 |
| Numerical-only | 30.2533 | 40.5136 | 35.9619 | 75.7161 | 1.0772 | -36.7065 |

The full feature set produced slightly higher mean validation NAV and mean test NAV across the three seeds, while the numerical-only setting produced both the single best test NAV and the worst failure case. The numerical-only setting also had much worse average drawdown. These results do not prove that news features reliably improve performance, but they suggest that combining news and numerical features remains promising because the full feature set was less extreme and slightly better on average.

### Multi-Ticker Generalization

The RL5 experiments explored whether a single DQN policy could generalize across multiple equities, including TSLA, BA, WMT, and XOM. The results were mixed and unstable.

| Case | RL5 10k final NAV | RL5 30k final NAV | RL5 100k final NAV |
|---|---:|---:|---:|
| BA synthetic | 12.5789 | -10.4483 | -13.5824 |
| TSLA synthetic | 1.0000 | 72.8857 | -37.2439 |
| WMT synthetic | 3.2831 | 5.7126 | 6.3887 |
| XOM synthetic | -1.6064 | 1.2849 | -5.2316 |

The multi-ticker results do not show consistent cross-asset generalization. Some ticker and training-length combinations performed well, while others became negative or collapsed. Increasing training timesteps did not reliably improve performance. This may indicate policy interference in the shared Q-network: updates that improve behavior for one asset or volatility regime may degrade behavior for another. Future work should test asset embeddings, balanced replay sampling, separate output heads, or other multi-task reinforcement learning methods.

### Interpretation

Overall, the results show that the DQN agent can learn active long-straddle timing behavior in a simplified synthetic environment. The strongest tuned Tesla run substantially outperformed the tested synthetic baselines on final NAV and made frequent short-term trades, with an average holding period of approximately 1.20 days. This is consistent with a policy trying to capture short-horizon volatility or event-driven price movement.

However, the strategy remains fragile. The seed tests showed large variation, the ablation did not establish a statistically robust news-feature advantage, and the multi-ticker experiments did not generalize consistently. The large drawdowns also show that final NAV alone is not enough to judge the model. A realistic trading version would need real option-chain data, implied volatility, bid-ask spreads, transaction costs, liquidity constraints, and risk-aware rewards before any financial conclusion could be made.

### Results Summary

The DQN long-straddle module should be presented as a successful research prototype rather than a finished trading system. It demonstrates that reinforcement learning can learn meaningful open/hold/close behavior from market and news-derived features in a synthetic options environment. Hyperparameter tuning improved out-of-sample behavior on Tesla, but robustness checks revealed high variance and instability. The most defensible conclusion is that FinSight AI's feature pipeline and RL environment are feasible foundations for future option-trading research, while the current results remain preliminary.

## Short Version for the Report

If the Results section needs to be shorter, use this condensed version:

> The DQN long-straddle agent was evaluated on a synthetic Tesla options environment using daily market and news-derived features. The initial RL4 model achieved strong train and validation NAV but collapsed to a no-trade policy on the 2021 test split, ending with NAV of 1.0000. After hyperparameter tuning, the selected RL4 model achieved test NAV of 79.5073 with 117 trades, outperforming always-flat, always-long-straddle, random-valid, and Tesla buy-and-hold baselines in the synthetic environment. However, the tuned model also had a large test drawdown of -12.1127, indicating high risk.
>
> Robustness checks showed that performance was not stable across seeds. Across three seeds, test NAV ranged from 1.0000 to 79.5073, with mean 43.1038 and standard deviation 39.5628. A feature ablation found that news+numerical features slightly improved mean validation and test NAV compared with numerical-only features, but both settings remained unstable. Multi-ticker RL5 experiments across TSLA, BA, WMT, and XOM also showed inconsistent generalization. Therefore, the results support the feasibility of the RL environment and feature pipeline, but they should be interpreted as preliminary proof-of-concept evidence rather than evidence of real-world trading profitability.

