"""Dataset builder package for FinSight AI.

Combines daily-aggregated news features (from new_news_pipeline) and
numerical OHLCV features (from numerical_features) into a panel dataset
of (date, ticker) rows suitable for RL training and quant research.

Run:
    python -m dataset_builder.build_daily_dataset --symbol SPY --start 2015-01-01 --end 2025-12-31

See dataset_builder/README.md or BuildConfig for options.
"""
from .config import BuildConfig

__all__ = ["BuildConfig"]
