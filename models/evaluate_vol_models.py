#!/usr/bin/env python3
"""Evaluate and compare baseline vs full volatility models."""

import argparse
import json
from pathlib import Path
from typing import Dict, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_predictions(path: Path) -> pd.DataFrame:
    """Load predictions CSV."""
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    return df


def validate_alignment(baseline_df: pd.DataFrame, full_df: pd.DataFrame) -> None:
    """Ensure prediction files correspond to the same test set."""
    # Check test set alignment
    baseline_test = baseline_df[baseline_df['split'] == 'test']
    full_test = full_df[full_df['split'] == 'test']

    if len(baseline_test) != len(full_test):
        raise ValueError(f"Test set sizes don't match: baseline={len(baseline_test)}, full={len(full_test)}")

    if not baseline_test['date'].equals(full_test['date']):
        raise ValueError("Test set dates don't match between models")

    if not np.allclose(baseline_test['y_true'], full_test['y_true']):
        raise ValueError("Test set targets don't match between models")

    print(f"✅ Validation passed: {len(baseline_test)} aligned test samples")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression metrics."""
    return {
        'mae': mean_absolute_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'r2': r2_score(y_true, y_pred),
        'corr': np.corrcoef(y_true, y_pred)[0, 1]
    }


def create_comparison_table(baseline_df: pd.DataFrame, full_df: pd.DataFrame) -> pd.DataFrame:
    """Create comparison metrics table."""
    baseline_test = baseline_df[baseline_df['split'] == 'test']
    full_test = full_df[full_df['split'] == 'test']

    baseline_metrics = compute_metrics(baseline_test['y_true'], baseline_test['y_pred'])
    full_metrics = compute_metrics(full_test['y_true'], full_test['y_pred'])

    comparison = pd.DataFrame({
        'model': ['baseline_numerical', 'full_numerical_news'],
        'n_test': [len(baseline_test), len(full_test)],
        'mae': [baseline_metrics['mae'], full_metrics['mae']],
        'rmse': [baseline_metrics['rmse'], full_metrics['rmse']],
        'r2': [baseline_metrics['r2'], full_metrics['r2']],
        'corr': [baseline_metrics['corr'], full_metrics['corr']]
    })

    return comparison


def plot_actual_vs_pred(baseline_df: pd.DataFrame, full_df: pd.DataFrame, output_path: Path) -> None:
    """Plot actual vs predicted volatility for both models."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    for i, (df, name, color) in enumerate([(baseline_df, 'Baseline (Numerical)', 'blue'),
                                          (full_df, 'Full (Numerical + News)', 'red')]):
        test_df = df[df['split'] == 'test'].copy()
        test_df = test_df.sort_values('date')

        ax = axes[i]
        ax.plot(test_df['date'], test_df['y_true'], label='Actual', color='black', linewidth=1)
        ax.plot(test_df['date'], test_df['y_pred'], label='Predicted', color=color, linewidth=1, alpha=0.8)
        ax.set_title(f'{name} - Actual vs Predicted Volatility')
        ax.set_ylabel('Volatility')
        ax.legend()
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Date')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved plot: {output_path}")


def plot_error_comparison(baseline_df: pd.DataFrame, full_df: pd.DataFrame, output_path: Path) -> None:
    """Plot error distributions and time series."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    baseline_test = baseline_df[baseline_df['split'] == 'test'].copy()
    full_test = full_df[full_df['split'] == 'test'].copy()

    baseline_test['error'] = baseline_test['y_pred'] - baseline_test['y_true']
    full_test['error'] = full_test['y_pred'] - full_test['y_true']

    # Error time series
    axes[0].plot(baseline_test['date'], baseline_test['error'],
                 label='Baseline', color='blue', alpha=0.7)
    axes[0].plot(full_test['date'], full_test['error'],
                 label='Full', color='red', alpha=0.7)
    axes[0].set_title('Prediction Errors Over Time')
    axes[0].set_xlabel('Date')
    axes[0].set_ylabel('Error (Predicted - Actual)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Error distributions
    axes[1].hist(baseline_test['error'], bins=50, alpha=0.7, label='Baseline',
                 color='blue', density=True)
    axes[1].hist(full_test['error'], bins=50, alpha=0.7, label='Full',
                 color='red', density=True)
    axes[1].set_title('Error Distributions')
    axes[1].set_xlabel('Error')
    axes[1].set_ylabel('Density')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved plot: {output_path}")


def create_summary_markdown(comparison_df: pd.DataFrame, baseline_meta: Dict, full_meta: Dict,
                          output_path: Path) -> None:
    """Create a summary markdown file."""
    baseline_row = comparison_df.iloc[0]
    full_row = comparison_df.iloc[1]

    improvement_mae = (baseline_row['mae'] - full_row['mae']) / baseline_row['mae'] * 100
    improvement_rmse = (baseline_row['rmse'] - full_row['rmse']) / baseline_row['rmse'] * 100
    improvement_r2 = full_row['r2'] - baseline_row['r2']

    winner = "Full Model" if full_row['mae'] < baseline_row['mae'] else "Baseline Model"

    summary = f"""# Volatility Prediction Model Comparison

## Overview
Comparison of numerical-only baseline vs numerical + news features for predicting forward 5-day volatility.

## Test Set
- **Samples**: {int(baseline_row['n_test'])}
- **Date Range**: {baseline_meta['test_date_range'][0]} → {baseline_meta['test_date_range'][1]}
- **Target**: {baseline_meta['target_column']}

## Model Comparison

| Model | Features | MAE | RMSE | R² | Correlation |
|-------|----------|-----|------|----|-------------|
| Baseline | {baseline_meta['feature_count']} numerical | {baseline_row['mae']:.4f} | {baseline_row['rmse']:.4f} | {baseline_row['r2']:.4f} | {baseline_row['corr']:.4f} |
| Full | {full_meta['numerical_feature_count']} numerical + {full_meta['news_feature_count']} news | {full_row['mae']:.4f} | {full_row['rmse']:.4f} | {full_row['r2']:.4f} | {full_row['corr']:.4f} |

## Key Insights
- **Best Model**: {winner} (lower MAE)
- **MAE Improvement**: {improvement_mae:+.1f}%
- **RMSE Improvement**: {improvement_rmse:+.1f}%
- **R² Improvement**: {improvement_r2:+.4f}

## Feature Counts
- **Numerical Features**: {baseline_meta['feature_count']}
- **News Features**: {full_meta['news_feature_count']}
- **Total Features (Full)**: {full_meta['total_feature_count']}

## Notes
- Models trained on chronological splits to prevent data leakage
- Same RidgeCV algorithm used for fair comparison
- News features include sentiment, impact, novelty, trust, and horizon metrics
"""

    with open(output_path, 'w') as f:
        f.write(summary)

    print(f"Saved summary: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Compare baseline vs full volatility models')
    parser.add_argument('--baseline-predictions', type=Path, required=True,
                       help='Path to baseline predictions CSV')
    parser.add_argument('--full-predictions', type=Path, required=True,
                       help='Path to full model predictions CSV')
    parser.add_argument('--baseline-metadata', type=Path,
                       help='Path to baseline metadata JSON (optional)')
    parser.add_argument('--full-metadata', type=Path,
                       help='Path to full metadata JSON (optional)')
    parser.add_argument('--output-dir', type=Path, required=True,
                       help='Output directory for comparison results')

    args = parser.parse_args()

    print("Comparing volatility prediction models...")
    print(f"Baseline: {args.baseline_predictions}")
    print(f"Full: {args.full_predictions}")
    print(f"Output: {args.output_dir}")
    print()

    # Load predictions
    baseline_df = load_predictions(args.baseline_predictions)
    full_df = load_predictions(args.full_predictions)

    # Validate alignment
    validate_alignment(baseline_df, full_df)

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Generate comparison table
    comparison_df = create_comparison_table(baseline_df, full_df)
    comparison_df.to_csv(args.output_dir / 'comparison_metrics.csv', index=False)
    with open(args.output_dir / 'comparison_metrics.json', 'w') as f:
        json.dump(comparison_df.to_dict('records'), f, indent=2)

    # Load metadata if available
    baseline_meta = {}
    full_meta = {}
    if args.baseline_metadata and args.baseline_metadata.exists():
        with open(args.baseline_metadata) as f:
            baseline_meta = json.load(f)
    if args.full_metadata and args.full_metadata.exists():
        with open(args.full_metadata) as f:
            full_meta = json.load(f)

    # Create plots
    plot_actual_vs_pred(baseline_df, full_df, args.output_dir / 'plot_actual_vs_pred.png')
    plot_error_comparison(baseline_df, full_df, args.output_dir / 'plot_error_comparison.png')

    # Create summary
    create_summary_markdown(comparison_df, baseline_meta, full_meta,
                          args.output_dir / 'summary.md')

    print(f"✅ Comparison complete. Results saved to {args.output_dir}")


if __name__ == '__main__':
    main()