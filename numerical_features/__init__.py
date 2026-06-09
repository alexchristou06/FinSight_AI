"""Numerical features module for FinSight AI.

Provides technical indicator feature engineering from OHLCV market data.

Quick start:
    from numerical_features import build_features, fetch_yahoo_finance
    
    df = fetch_yahoo_finance('AAPL', start_date='2024-01-01')
    features = build_features(df)
"""

from .feature_builder import build_features
from .data_fetcher import fetch_yahoo_finance, fetch_multiple_tickers, create_sample_data
from .config import FeatureConfig, FeatureConfigProfiles
from .monitor import FeatureMonitor, generate_feature_report
from .batch import build_features_for_tickers, combine_features_with_targets, save_features, load_features

__version__ = '0.1.0'
__all__ = [
    'build_features',
    'fetch_yahoo_finance',
    'fetch_multiple_tickers',
    'create_sample_data',
    'FeatureConfig',
    'FeatureConfigProfiles',
    'FeatureMonitor',
    'generate_feature_report',
    'build_features_for_tickers',
    'combine_features_with_targets',
    'save_features',
    'load_features',
]
