"""Generate Tesla numerical features CSV from OHLCV input.

Uses the existing repository pipeline:
    numerical_features.feature_builder.build_features

Default input expects the repo's TSLA_daily.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from numerical_features.feature_builder import build_features


REQUIRED_OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def _normalize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common lowercase OHLCV names to canonical column names."""
    rename_map = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
    }
    existing = {c: rename_map[c] for c in df.columns if c in rename_map}
    return df.rename(columns=existing)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Tesla features CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("TSLA_daily.csv"),
        help="Path to input OHLCV CSV (default: TSLA_daily.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/tesla_features.csv"),
        help="Path to output features CSV (default: outputs/tesla_features.csv)",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = _normalize_ohlcv_columns(df)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")

    missing = [c for c in REQUIRED_OHLCV if c not in df.columns]
    if missing:
        raise ValueError(
            f"Input is missing required OHLCV columns: {missing}. "
            f"Expected at least {REQUIRED_OHLCV}."
        )

    features = build_features(df.copy())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output, index=True)

    print(f"Saved features: {args.output}")
    print(f"Rows: {len(features)}")
    print(f"Columns: {len(features.columns)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())