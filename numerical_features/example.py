"""End-to-end example: Build numerical features from market data.

This script demonstrates the complete workflow:
1. Fetch OHLCV data (real or synthetic)
2. Build technical features
3. Monitor feature quality
4. Save for downstream use

Run:
    python -m numerical_features.example
    
Or import and use functions directly:
    from numerical_features.example import run_example
"""
from datetime import datetime, timedelta
import pandas as pd

from .data_fetcher import fetch_yahoo_finance, create_sample_data
from .feature_builder import build_features
from .config import FeatureConfig, FeatureConfigProfiles
from .monitor import FeatureMonitor, generate_feature_report
from .batch import build_features_for_tickers, save_features


def example_single_ticker():
    """Example 1: Build features for a single ticker using real data."""
    print("\n" + "="*80)
    print("EXAMPLE 1: Single Ticker (Real Data from Yahoo Finance)")
    print("="*80)
    
    ticker = "AAPL"
    print(f"\nFetching {ticker} data from Yahoo Finance...")
    
    try:
        # Fetch last 1 year of data
        end_date = datetime.today()
        start_date = end_date - timedelta(days=365)
        
        df = fetch_yahoo_finance(ticker, start_date, end_date)
        print(f"✓ Fetched {len(df)} trading days")
        print(f"  Date range: {df.index[0].date()} to {df.index[-1].date()}")
        print(f"  Price range: ${df['Close'].min():.2f} - ${df['Close'].max():.2f}")
        
        # Build features
        print(f"\nBuilding features using default configuration...")
        features_df = build_features(df.copy())
        print(f"✓ Built {len(features_df.columns)} features")
        
        # Display sample
        print("\nSample output (last 5 rows):")
        print(features_df.tail())
        
        # Monitor
        print("\nFeature quality report:")
        FeatureMonitor.print_feature_stats(features_df)
        
        return features_df
    
    except ImportError:
        print("⚠ yfinance not installed. Install with: pip install yfinance")
        print("Falling back to synthetic data example...\n")
        return None


def example_synthetic_data():
    """Example 2: Build features using synthetic data (no internet required)."""
    print("\n" + "="*80)
    print("EXAMPLE 2: Synthetic Data (For Testing)")
    print("="*80)
    
    # Create synthetic OHLCV data
    print("\nGenerating 250 days of synthetic market data...")
    df = create_sample_data(ticker="SYNTHETIC", periods=250)
    print(f"✓ Generated {len(df)} rows")
    print(f"  Price range: ${df['Close'].min():.2f} - ${df['Close'].max():.2f}")
    
    # Build features with default config
    print("\nBuilding features with default configuration...")
    features_df = build_features(df.copy())
    print(f"✓ Built {len(features_df.columns)} features")
    
    # Display sample
    print("\nSample features (first 5 rows):")
    print(features_df.head())
    
    # Show feature statistics
    print("\nFeature statistics:")
    FeatureMonitor.print_feature_stats(features_df)
    
    # Show anomalies
    print("Checking for anomalies...")
    anomalies = FeatureMonitor.detect_anomalies(features_df)
    if anomalies:
        print(f"Found anomalies in: {list(anomalies.keys())}")
    else:
        print("No anomalies detected (3-sigma threshold).")
    
    return features_df


def example_different_configs():
    """Example 3: Compare features built with different configurations."""
    print("\n" + "="*80)
    print("EXAMPLE 3: Different Configuration Profiles")
    print("="*80)
    
    # Create synthetic data
    df = create_sample_data(periods=250)
    
    # Build with different configs
    configs = {
        'high_frequency': FeatureConfigProfiles.high_frequency(),
        'swing_trading': FeatureConfigProfiles.swing_trading(),
        'position_trading': FeatureConfigProfiles.position_trading(),
    }
    
    for name, config in configs.items():
        print(f"\n{name.upper()}")
        print(f"  RSI period: {config.rsi_period}")
        print(f"  EMA periods: {config.ema_periods}")
        print(f"  Z-score window: {config.zscore_window}")
        
        # Note: Current feature_builder doesn't accept config parameter
        # This shows where config would be integrated
        features_df = build_features(df.copy())
        print(f"  Features: {len(features_df.columns)}")


def example_multiple_tickers():
    """Example 4: Build features for multiple tickers."""
    print("\n" + "="*80)
    print("EXAMPLE 4: Multiple Tickers")
    print("="*80)
    
    tickers = ['AAPL', 'MSFT', 'GOOG']
    
    print(f"\nBuilding features for {len(tickers)} tickers...")
    
    try:
        # Fetch and build features
        end_date = datetime.today()
        start_date = end_date - timedelta(days=180)
        
        features = build_features_for_tickers(
            tickers,
            start_date=start_date,
            end_date=end_date,
            verbose=True
        )
        
        # Show summary
        print("\nFeature Summary:")
        for ticker, df in features.items():
            print(f"  {ticker}: {len(df)} rows × {len(df.columns)} features")
        
        # Save to CSV
        print("\nSaving features to CSV...")
        save_features(features, 'numerical_features/output/')
        
        return features
    
    except ImportError:
        print("⚠ yfinance not installed. Using synthetic data instead...")
        
        # Create synthetic data for each ticker
        features = {}
        for ticker in tickers:
            df = create_sample_data(ticker, periods=180)
            features[ticker] = build_features(df.copy())
            print(f"  {ticker}: {len(features[ticker])} rows × {len(features[ticker].columns)} features")
        
        return features


def example_feature_report():
    """Example 5: Generate comprehensive feature quality report."""
    print("\n" + "="*80)
    print("EXAMPLE 5: Feature Quality Report")
    print("="*80)
    
    # Create synthetic data
    df = create_sample_data(periods=250)
    features_df = build_features(df.copy())
    
    # Generate report
    print("\nGenerating feature quality report...")
    report = generate_feature_report(features_df, output_path='numerical_features/output/feature_report.txt')
    
    print(report)
    print("Report saved to: numerical_features/output/feature_report.txt")


def run_example(which: str = 'all'):
    """Run example(s).
    
    Args:
        which: 'all', '1', '2', '3', '4', or '5'
    """
    examples = {
        '1': example_single_ticker,
        '2': example_synthetic_data,
        '3': example_different_configs,
        '4': example_multiple_tickers,
        '5': example_feature_report,
    }
    
    if which == 'all':
        # Try real data first, fallback to synthetic
        result = example_single_ticker()
        if result is None:
            example_synthetic_data()
        
        example_different_configs()
        example_multiple_tickers()
        example_feature_report()
    else:
        if which in examples:
            examples[which]()
        else:
            print(f"Invalid example number: {which}")
            print(f"Valid options: all, 1, 2, 3, 4, 5")


if __name__ == '__main__':
    import sys
    
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    run_example(which)
    
    print("\n" + "="*80)
    print("Examples complete!")
    print("="*80 + "\n")
