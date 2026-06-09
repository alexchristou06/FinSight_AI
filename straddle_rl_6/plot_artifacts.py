from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _read_nav(run_dir: Path, file_name: str) -> pd.DataFrame:
    path = run_dir / file_name
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def plot_agent_nav_by_split(run_dir: Path) -> Path:
    files = {
        "Train": "agent_train_nav.csv",
        "Validation": "agent_validation_nav.csv",
        "Test": "agent_test_nav.csv",
    }
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
    for axis, (label, file_name) in zip(axes, files.items()):
        frame = _read_nav(run_dir, file_name)
        axis.plot(frame["date"], frame["nav"], linewidth=1.4)
        axis.set_title(f"{label} NAV")
        axis.set_ylabel("NAV")
        axis.grid(alpha=0.3)
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    output_path = run_dir / "chart_agent_nav_by_split.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_test_baseline_navs(run_dir: Path) -> Path:
    files = {
        "DQN Agent": "agent_test_nav.csv",
        "Always Flat": "always_flat_nav.csv",
        "Always Long Straddle": "always_long_straddle_nav.csv",
        "Random Valid": "random_valid_nav.csv",
        "Tesla Buy/Hold Stock": "tesla_buy_and_hold_stock_nav.csv",
    }
    fig, axis = plt.subplots(figsize=(12, 5))
    for label, file_name in files.items():
        frame = _read_nav(run_dir, file_name)
        axis.plot(frame["date"], frame["nav"], label=label, linewidth=1.3)
    axis.set_title("Test NAV Comparison")
    axis.set_xlabel("Date")
    axis.set_ylabel("NAV")
    axis.grid(alpha=0.3)
    axis.legend(loc="best")
    fig.tight_layout()
    output_path = run_dir / "chart_test_nav_baselines.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_test_cumulative_returns(run_dir: Path) -> Path:
    files = {
        "DQN Agent": "agent_test_nav.csv",
        "Always Flat": "always_flat_nav.csv",
        "Random Valid": "random_valid_nav.csv",
        "Tesla Buy/Hold Stock": "tesla_buy_and_hold_stock_nav.csv",
    }
    cumulative_by_label: dict[str, pd.Series] = {}
    dates_by_label: dict[str, pd.Series] = {}
    for label, file_name in files.items():
        frame = _read_nav(run_dir, file_name).copy()
        start = float(frame["nav"].iloc[0])
        if abs(start) < 1e-12:
            cumulative = pd.Series(np.zeros(len(frame), dtype=np.float64), index=frame.index)
        else:
            cumulative = (frame["nav"] - start) / start
        cumulative_by_label[label] = cumulative
        dates_by_label[label] = frame["date"]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    full_axis = axes[0]
    zoom_axis = axes[1]

    for label in files:
        full_axis.plot(dates_by_label[label], cumulative_by_label[label], label=label, linewidth=1.3)
        zoom_axis.plot(dates_by_label[label], cumulative_by_label[label], label=label, linewidth=1.3)

    full_axis.set_title("Test Cumulative Return Comparison (Full Scale)")
    full_axis.set_ylabel("Cumulative Return")
    full_axis.grid(alpha=0.3)
    full_axis.legend(loc="best")

    # Zoomed view keeps stock buy-and-hold movement visible when other curves are extreme.
    zoom_axis.set_title("Test Cumulative Return Comparison (Zoomed to [-1, 1])")
    zoom_axis.set_xlabel("Date")
    zoom_axis.set_ylabel("Cumulative Return")
    zoom_axis.set_ylim(-1.0, 1.0)
    zoom_axis.grid(alpha=0.3)
    fig.tight_layout()
    output_path = run_dir / "chart_test_cumulative_returns.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print("Final test cumulative returns by strategy:")
    for label in files:
        final_value = float(cumulative_by_label[label].iloc[-1])
        print(f"  {label}: {final_value:.4f}")

    return output_path


def plot_daily_return_distributions(run_dir: Path) -> Path:
    files = {
        "Train": "agent_train_nav.csv",
        "Validation": "agent_validation_nav.csv",
        "Test": "agent_test_nav.csv",
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for axis, (label, file_name) in zip(axes, files.items()):
        frame = _read_nav(run_dir, file_name)
        returns = frame["nav"].pct_change().dropna()
        axis.hist(returns, bins=50)
        axis.set_title(f"{label} Daily Returns")
        axis.set_xlabel("Return")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("Frequency")
    fig.tight_layout()
    output_path = run_dir / "chart_agent_return_histograms.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def print_test_trade_report(run_dir: Path, max_trades: int | None = None) -> None:
    trades_path = run_dir / "agent_test_trades.csv"
    if not trades_path.exists():
        print(f"Missing trade file: {trades_path}")
        return

    trades = pd.read_csv(trades_path)
    if trades.empty:
        print("No test trades found.")
        return

    total = len(trades)
    limit = total if max_trades is None else min(max_trades, total)
    print(f"Test trade report ({limit}/{total} shown)")
    print("-" * 120)
    for idx, row in trades.head(limit).iterrows():
        pnl = float(row["trade_pnl"])
        outcome = "WIN" if pnl > 0 else "LOSS" if pnl < 0 else "FLAT"
        print(
            " | ".join(
                [
                    f"trade#{idx + 1}",
                    f"entry={row['entry_date']}",
                    f"exit={row['exit_date']}",
                    f"days={int(row['holding_period'])}",
                    f"strike={float(row['strike']):.4f}",
                    f"entry_val={float(row['entry_straddle_value']):.4f}",
                    f"exit_val={float(row['exit_straddle_value']):.4f}",
                    f"pnl={pnl:.4f}",
                    f"reason={row['close_reason']}",
                    f"result={outcome}",
                ]
            )
        )

    if limit < total:
        print(f"... {total - limit} additional trades not shown")


def _parse_max_trades(raw: str) -> int | None:
    if raw.lower() == "all":
        return None
    value = int(raw)
    if value <= 0:
        raise ValueError("--max-trades must be a positive integer or 'all'.")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate plots for a straddle RL run directory.")
    parser.add_argument("--run-dir", required=True, help="Path to a timestamped run directory with CSV artifacts.")
    parser.add_argument(
        "--print-test-trades",
        action="store_true",
        help="Print a human-readable trade-by-trade report from agent_test_trades.csv.",
    )
    parser.add_argument(
        "--max-trades",
        default="all",
        help="Number of test trades to print when --print-test-trades is used; use 'all' for every trade.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    outputs = [
        plot_agent_nav_by_split(run_dir),
        plot_test_baseline_navs(run_dir),
        plot_test_cumulative_returns(run_dir),
        plot_daily_return_distributions(run_dir),
    ]
    for output in outputs:
        print(output)

    if args.print_test_trades:
        max_trades = _parse_max_trades(args.max_trades)
        print_test_trade_report(run_dir, max_trades=max_trades)


if __name__ == "__main__":
    main()