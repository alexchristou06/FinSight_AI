#!/usr/bin/env python3
"""Train a numerical + news volatility model."""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_dataset(path: Path) -> pd.DataFrame:
    """Load dataset from parquet or CSV."""
    if path.suffix == '.parquet':
        df = pd.read_parquet(path)
    elif path.suffix == '.csv':
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    print(f"Loaded dataset: {len(df)} rows × {len(df.columns)} columns")
    return df


def select_features(df: pd.DataFrame, target_col: str) -> Tuple[list[str], pd.DataFrame]:
    """Select numerical + news features."""
    # Exclude known non-feature columns
    exclude_patterns = [
        'date', 'ticker', 'num_missing',
        target_col,
        # Exclude other forward labels to prevent leakage
        'y_ret_fwd_1d', 'y_vol_fwd_5d', 'y_',
        # Exclude raw OHLCV if present
        'open', 'high', 'low', 'close', 'volume',
        # Exclude text/raw data
        'headline', 'article', 'text', 'source'
    ]

    feature_cols = []
    for col in df.columns:
        if not any(pattern in col for pattern in exclude_patterns):
            feature_cols.append(col)

    print(f"Selected {len(feature_cols)} features (numerical + news): {feature_cols[:5]}{'...' if len(feature_cols) > 5 else ''}")

    # Filter to rows with valid target
    df_clean = df.dropna(subset=[target_col]).copy()
    print(f"After target filtering: {len(df_clean)} rows")

    return feature_cols, df_clean


def create_time_split(df: pd.DataFrame, test_fraction: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split data chronologically."""
    n_test = int(len(df) * test_fraction)
    n_train = len(df) - n_test

    train_df = df.iloc[:n_train].copy()
    test_df = df.iloc[n_train:].copy()

    print(f"Train: {len(train_df)} rows ({train_df['date'].min()} → {train_df['date'].max()})")
    print(f"Test: {len(test_df)} rows ({test_df['date'].min()} → {test_df['date'].max()})")

    return train_df, test_df


def create_model() -> Pipeline:
    """Create the full model pipeline."""
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', RidgeCV(alphas=np.logspace(-3, 3, 7)))
    ])


def train_and_predict(model: Pipeline, train_df: pd.DataFrame, test_df: pd.DataFrame,
                     feature_cols: list[str], target_col: str) -> Tuple[np.ndarray, np.ndarray]:
    """Train model and generate predictions."""
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    print(f"Training on {len(X_train)} samples with {len(feature_cols)} features")
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    return y_pred_train, y_pred_test


def save_outputs(output_dir: Path, model: Pipeline, train_df: pd.DataFrame, test_df: pd.DataFrame,
                y_pred_train: np.ndarray, y_pred_test: np.ndarray,
                feature_cols: list[str], target_col: str, dataset_path: Path) -> None:
    """Save all outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save model
    joblib.dump(model, output_dir / 'model.joblib')

    # Create predictions DataFrame
    pred_df = pd.DataFrame({
        'date': pd.concat([train_df['date'], test_df['date']]),
        'y_true': np.concatenate([train_df[target_col], test_df[target_col]]),
        'y_pred': np.concatenate([y_pred_train, y_pred_test]),
        'split': ['train'] * len(train_df) + ['test'] * len(test_df),
        'model_name': 'full_numerical_news'
    })
    pred_df.to_csv(output_dir / 'predictions.csv', index=False)

    # Count feature types
    numerical_features = [c for c in feature_cols if not c.startswith('news_')]
    news_features = [c for c in feature_cols if c.startswith('news_')]

    # Save metadata
    metadata = {
        'dataset_path': str(dataset_path),
        'target_column': target_col,
        'feature_columns': feature_cols,
        'numerical_feature_count': len(numerical_features),
        'news_feature_count': len(news_features),
        'total_feature_count': len(feature_cols),
        'train_samples': len(train_df),
        'test_samples': len(test_df),
        'train_date_range': [str(train_df['date'].min()), str(train_df['date'].max())],
        'test_date_range': [str(test_df['date'].min()), str(test_df['date'].max())],
        'model_type': 'RidgeCV',
        'preprocessing': ['SimpleImputer(median)', 'StandardScaler']
    }

    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"Saved outputs to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Train numerical + news volatility model')
    parser.add_argument('--dataset-path', type=Path, required=True,
                       help='Path to dataset (parquet or CSV)')
    parser.add_argument('--target', type=str, default='y_vol_fwd_5d',
                       help='Target column name')
    parser.add_argument('--test-fraction', type=float, default=0.2,
                       help='Fraction of data for testing')
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts/prototype_eval'),
                       help='Output directory')

    args = parser.parse_args()

    # Create timestamped output directory
    timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    output_dir = args.output_dir / timestamp / 'full'
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training numerical + news full model")
    print(f"Dataset: {args.dataset_path}")
    print(f"Target: {args.target}")
    print(f"Output: {output_dir}")
    print()

    # Load and prepare data
    df = load_dataset(args.dataset_path)
    feature_cols, df_clean = select_features(df, args.target)

    # Time-based split
    train_df, test_df = create_time_split(df_clean, args.test_fraction)

    # Train model
    model = create_model()
    y_pred_train, y_pred_test = train_and_predict(model, train_df, test_df, feature_cols, args.target)

    # Save outputs
    save_outputs(output_dir, model, train_df, test_df, y_pred_train, y_pred_test,
                feature_cols, args.target, args.dataset_path)

    print("✅ Full model training complete")


if __name__ == '__main__':
    main()