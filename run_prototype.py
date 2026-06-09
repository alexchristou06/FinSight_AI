#!/usr/bin/env python3
"""Run the complete supervised volatility prediction prototype."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_command(cmd: list[str], description: str) -> None:
    """Run a command and handle errors."""
    print(f"\n🔄 {description}")
    print(f"Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("✅ Success")
        return result.stdout
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed with exit code {e.returncode}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        raise


def build_dataset_if_needed(args: argparse.Namespace) -> Path:
    """Build dataset if requested or if path doesn't exist."""
    if args.rebuild_dataset or not args.dataset_path.exists():
        print("Building dataset...")

        # Use the existing dataset builder
        cmd = [
            sys.executable, "-m", "dataset_builder.build_daily_dataset",
            "--symbol", args.asset,
            "--start", "2015-01-01",
            "--end", "2025-12-31",
            "--output-dir", str(args.dataset_output_dir)
        ]

        run_command(cmd, "Building daily dataset")

        # Find the output file
        output_files = list(args.dataset_output_dir.glob("daily_state_*.parquet"))
        if not output_files:
            raise FileNotFoundError("Dataset build completed but no output file found")

        dataset_path = output_files[0]
        print(f"Dataset built: {dataset_path}")
    else:
        dataset_path = args.dataset_path
        print(f"Using existing dataset: {dataset_path}")

    return dataset_path


def train_baseline(dataset_path: Path, output_base: Path, target: str, test_fraction: float) -> Path:
    """Train the baseline model."""
    baseline_dir = output_base / "baseline"

    cmd = [
        sys.executable, "models/train_vol_baseline.py",
        "--dataset-path", str(dataset_path),
        "--target", target,
        "--test-fraction", str(test_fraction),
        "--output-dir", str(output_base)
    ]

    run_command(cmd, "Training baseline model")
    return baseline_dir


def train_full(dataset_path: Path, output_base: Path, target: str, test_fraction: float) -> Path:
    """Train the full model."""
    full_dir = output_base / "full"

    cmd = [
        sys.executable, "models/train_vol_full.py",
        "--dataset-path", str(dataset_path),
        "--target", target,
        "--test-fraction", str(test_fraction),
        "--output-dir", str(output_base)
    ]

    run_command(cmd, "Training full model")
    return full_dir


def evaluate_models(baseline_dir: Path, full_dir: Path, output_base: Path) -> Path:
    """Evaluate and compare the models."""
    comparison_dir = output_base / "comparison"

    cmd = [
        sys.executable, "models/evaluate_vol_models.py",
        "--baseline-predictions", str(baseline_dir / "predictions.csv"),
        "--full-predictions", str(full_dir / "predictions.csv"),
        "--baseline-metadata", str(baseline_dir / "metadata.json"),
        "--full-metadata", str(full_dir / "metadata.json"),
        "--output-dir", str(comparison_dir)
    ]

    run_command(cmd, "Evaluating models")
    return comparison_dir


def create_manifest(output_base: Path, dataset_path: Path, baseline_dir: Path,
                   full_dir: Path, comparison_dir: Path, args: argparse.Namespace) -> None:
    """Create a manifest file documenting the run."""
    manifest = {
        "run_timestamp": output_base.name,
        "dataset_path": str(dataset_path),
        "target": args.target,
        "test_fraction": args.test_fraction,
        "asset": args.asset,
        "outputs": {
            "baseline": {
                "directory": str(baseline_dir),
                "model": str(baseline_dir / "model.joblib"),
                "predictions": str(baseline_dir / "predictions.csv"),
                "metadata": str(baseline_dir / "metadata.json")
            },
            "full": {
                "directory": str(full_dir),
                "model": str(full_dir / "model.joblib"),
                "predictions": str(full_dir / "predictions.csv"),
                "metadata": str(full_dir / "metadata.json")
            },
            "comparison": {
                "directory": str(comparison_dir),
                "metrics_csv": str(comparison_dir / "comparison_metrics.csv"),
                "metrics_json": str(comparison_dir / "comparison_metrics.json"),
                "summary": str(comparison_dir / "summary.md"),
                "plot_actual_vs_pred": str(comparison_dir / "plot_actual_vs_pred.png"),
                "plot_error_comparison": str(comparison_dir / "plot_error_comparison.png")
            }
        }
    }

    manifest_path = output_base / "run_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"📋 Manifest saved: {manifest_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Run supervised volatility prediction prototype',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  # Use existing dataset
  python run_prototype.py --dataset-path outputs/daily_state_tsla.parquet

  # Build dataset and run
  python run_prototype.py --rebuild-dataset --asset TSLA

  # Custom parameters
  python run_prototype.py --dataset-path data.parquet --target y_vol_fwd_5d --test-fraction 0.3
        """
    )
    parser.add_argument(
        '--dataset-path', type=Path,
        default=Path('outputs/daily_state_tsla.parquet'),
        help='Path to existing dataset (parquet or CSV)'
    )
    parser.add_argument(
        '--rebuild-dataset', action='store_true',
        help='Rebuild dataset using dataset_builder'
    )
    parser.add_argument(
        '--dataset-output-dir', type=Path,
        default=Path('outputs'),
        help='Output directory for built dataset'
    )
    parser.add_argument(
        '--asset', type=str, default='TSLA',
        help='Asset symbol for dataset building'
    )
    parser.add_argument(
        '--target', type=str, default='y_vol_fwd_5d',
        help='Target column name'
    )
    parser.add_argument(
        '--test-fraction', type=float, default=0.2,
        help='Fraction of data for testing (chronological split)'
    )
    parser.add_argument(
        '--output-dir', type=Path,
        default=Path('artifacts/prototype_eval'),
        help='Base output directory'
    )

    args = parser.parse_args()

    print("🚀 FinSight AI Supervised Volatility Prototype")
    print("=" * 50)
    print(f"Asset: {args.asset}")
    print(f"Target: {args.target}")
    print(f"Test fraction: {args.test_fraction}")
    print()

    # Create timestamped output directory
    import pandas as pd
    timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    output_base = args.output_dir / timestamp
    output_base.mkdir(parents=True, exist_ok=True)

    try:
        # Step 1: Get/build dataset
        dataset_path = build_dataset_if_needed(args)

        # Step 2: Train baseline
        baseline_dir = train_baseline(dataset_path, output_base, args.target, args.test_fraction)

        # Step 3: Train full model
        full_dir = train_full(dataset_path, output_base, args.target, args.test_fraction)

        # Step 4: Evaluate and compare
        comparison_dir = evaluate_models(baseline_dir, full_dir, output_base)

        # Step 5: Create manifest
        create_manifest(output_base, dataset_path, baseline_dir, full_dir, comparison_dir, args)

        print("\n🎉 Prototype complete!")
        print(f"Results: {output_base}")
        print(f"Summary: {comparison_dir / 'summary.md'}")

    except Exception as e:
        print(f"\n💥 Prototype failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()