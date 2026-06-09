"""Configuration for numerical feature engineering.

Defines tunable parameters for technical indicators and feature computation.
This allows easy adjustment without modifying feature_builder.py.
"""
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class FeatureConfig:
    """Configuration for feature builder parameters."""
    
    # Momentum & Price
    rsi_period: int = 14
    rsi_min_periods: int = 20
    
    # EMA parameters
    ema_periods: Optional[List[int]] = None
    
    # Bollinger Bands
    bb_period: int = 20
    bb_std_dev: float = 2.0
    
    # Volatility
    rv_periods: Optional[List[int]] = None
    atr_period: int = 14
    volatility_annualization: float = 252.0  # sqrt(252) for daily to annual
    
    # Volume
    volume_lookback: int = 60
    volume_min_periods: int = 20
    
    # Normalization
    zscore_window: int = 252
    zscore_min_periods: int = 20
    
    # Data handling
    fill_method: str = "forward"  # forward, zero, interpolate
    
    def __post_init__(self):
        """Set defaults for list fields."""
        if self.ema_periods is None:
            self.ema_periods = [10, 20, 50]
        if self.rv_periods is None:
            self.rv_periods = [5, 21]


class FeatureConfigProfiles:
    """Preset configurations for different use cases."""
    
    @staticmethod
    def default() -> FeatureConfig:
        """Default configuration for standard use."""
        return FeatureConfig()
    
    @staticmethod
    def high_frequency() -> FeatureConfig:
        """Configuration for high-frequency trading (shorter windows)."""
        return FeatureConfig(
            rsi_period=7,
            ema_periods=[5, 10, 20],
            bb_period=10,
            rv_periods=[2, 5],
            zscore_window=60,
        )
    
    @staticmethod
    def swing_trading() -> FeatureConfig:
        """Configuration for swing trading (medium-term windows)."""
        return FeatureConfig(
            rsi_period=14,
            ema_periods=[10, 20, 50],
            bb_period=20,
            rv_periods=[5, 21],
            zscore_window=252,
        )
    
    @staticmethod
    def position_trading() -> FeatureConfig:
        """Configuration for position/trend trading (longer windows)."""
        return FeatureConfig(
            rsi_period=21,
            ema_periods=[20, 50, 200],
            bb_period=30,
            rv_periods=[21, 63],
            zscore_window=500,
        )
