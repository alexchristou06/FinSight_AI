"""Batch processing utilities for feature engineering.

Provides functions to process multiple tickers/datasets efficiently.
"""
from typing import Dict, List, Optional
from datetime import datetime
import pandas as pd

from .feature_builder import build_features
from .data_fetcher import fetch_yahoo_finance, fetch_multiple_tickers
from .config import FeatureConfig


def build_features_for_tickers(
    tickers: List[str],
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    config: Optional[FeatureConfig] = None,
    verbose: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Build features for multiple tickers.
    
    Args:
        tickers: List of ticker symbols.
        start_date: Start date for data fetching.
        end_date: End date for data fetching.
        config: FeatureConfig instance. If None, uses default.
        verbose: Print progress information.
    
    Returns:
        Dictionary mapping ticker -> features DataFrame.
    
    Example:
        >>> features = build_features_for_tickers(['AAPL', 'MSFT'], verbose=True)
        >>> print(features['AAPL'].shape)
    """
    if config is None:
        config = FeatureConfig()
    
    if verbose:
        print(f"\nFetching data for {len(tickers)} tickers...")
    
    # Fetch OHLCV data
    ohlcv_data = fetch_multiple_tickers(tickers, start_date, end_date)
    
    # Build features for each ticker
    features_result = {}
    for ticker, ohlcv_df in ohlcv_data.items():
        if verbose:
            print(f"Building features for {ticker}...", end=" ")
        
        try:
            features_df = build_features(ohlcv_df.copy())
            features_result[ticker] = features_df
            
            if verbose:
                print(f"✓ ({len(features_df)} rows, {len(features_df.columns)} features)")
        except Exception as e:
            if verbose:
                print(f"✗ Error: {e}")
    
    if verbose:
        print(f"\nSuccessfully built features for {len(features_result)}/{len(tickers)} tickers.\n")
    
    return features_result


def combine_features_with_targets(
    features_dict: Dict[str, pd.DataFrame],
    targets_dict: Dict[str, pd.DataFrame],
    align_dates: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Combine feature DataFrames with target DataFrames for supervised learning.
    
    Args:
        features_dict: Dictionary mapping ticker -> features DataFrame.
        targets_dict: Dictionary mapping ticker -> targets DataFrame.
        align_dates: If True, align indices by date intersection.
    
    Returns:
        Dictionary mapping ticker -> combined DataFrame (features + targets).
    
    Example:
        >>> features = build_features_for_tickers(['AAPL'])
        >>> targets = get_price_targets(['AAPL'])  # Must have same index
        >>> combined = combine_features_with_targets(features, targets)
    """
    result = {}
    
    for ticker in features_dict.keys():
        if ticker not in targets_dict:
            print(f"Warning: No targets for {ticker}, skipping.")
            continue
        
        features_df = features_dict[ticker]
        targets_df = targets_dict[ticker]
        
        if align_dates:
            # Align by date intersection
            common_index = features_df.index.intersection(targets_df.index)
            features_df = features_df.loc[common_index]
            targets_df = targets_df.loc[common_index]
        
        # Combine
        combined_df = pd.concat([features_df, targets_df], axis=1)
        result[ticker] = combined_df
    
    return result


def save_features(
    features_dict: Dict[str, pd.DataFrame],
    output_dir: str,
) -> None:
    """Save computed features to CSV files.
    
    Args:
        features_dict: Dictionary mapping ticker -> features DataFrame.
        output_dir: Directory to save CSV files (will be created if doesn't exist).
    
    Example:
        >>> features = build_features_for_tickers(['AAPL', 'MSFT'])
        >>> save_features(features, 'data/features/')
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    for ticker, df in features_dict.items():
        filepath = os.path.join(output_dir, f"{ticker}_features.csv")
        df.to_csv(filepath)
        print(f"Saved {ticker} features to {filepath}")


def load_features(
    output_dir: str,
    tickers: List[str],
) -> Dict[str, pd.DataFrame]:
    """Load computed features from CSV files.
    
    Args:
        output_dir: Directory containing saved feature CSV files.
        tickers: List of ticker symbols to load.
    
    Returns:
        Dictionary mapping ticker -> features DataFrame.
    
    Example:
        >>> features = load_features('data/features/', ['AAPL', 'MSFT'])
    """
    result = {}
    
    for ticker in tickers:
        filepath = f"{output_dir}/{ticker}_features.csv"
        try:
            df = pd.read_csv(filepath, index_col=0, parse_dates=True)
            result[ticker] = df
            print(f"Loaded {ticker} from {filepath}")
        except FileNotFoundError:
            print(f"Warning: Feature file not found for {ticker} at {filepath}")
    
    return result
