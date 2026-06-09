# FinSight AI - Numerical Feature Engineering

## Overview

This module provides a comprehensive feature engineering pipeline for building machine learning features from financial market data (OHLCV candlesticks). Features are designed to feed into a reinforcement learning agent for algorithmic trading.

## Features

The `build_features()` function computes ~25 quantitative features across 6 categories:

1. **Momentum & Price** (8 features)
   - Returns: 1-day, 5-day, 21-day log returns
   - EMA gaps: 10, 20, 50-day exponential moving averages
   - RSI(14), Bollinger %B

2. **Volatility** (3 features)
   - Realized volatility: 5-day, 21-day rolling standard deviation
   - ATR(14) as percentage of close price

3. **Liquidity** (4 features)
   - Volume z-scores: 1-day, 5-day rolling
   - Dollar volume z-score
   - High-Low range percentage

4. **Options** (2 features, optional)
   - IV-Realized Volatility spread
   - Put/Call ratio (z-scored)

5. **Market & VIX** (4 features, optional)
   - Market index returns (z-scored)
   - Market realized volatility (z-scored)
   - VIX level (z-scored)
   - VIX 1-day change (z-scored)

6. **Calendar & Agent State** (3+ features)
   - Day-of-week encoding (sine, cosine)
   - PnL z-score (optional)

## Installation

```bash
pip install -r ../requirements.txt
```

### Requirements
- Python 3.7+
- numpy >= 1.20.0
- pandas >= 1.3.0
- TA-Lib >= 0.4.24
- yfinance >= 0.2.0

**Note**: TA-Lib requires special installation. On macOS:
```bash
brew install ta-lib
pip install TA-Lib
```

On Linux:
```bash
sudo apt-get install ta-lib
pip install TA-Lib
```

## Usage

### Quick Start: Fetch Data & Build Features

```python
from numerical_features import build_features, fetch_yahoo_finance
from datetime import datetime, timedelta

# Fetch 1 year of Apple stock data
ticker = 'AAPL'
end_date = datetime.today()
start_date = end_date - timedelta(days=365)

df = fetch_yahoo_finance(ticker, start_date, end_date)
print(f"Fetched {len(df)} trading days")

# Build features
features_df = build_features(df)
print(f"Built {len(features_df.columns)} features")
print(features_df.head())
```

### With Synthetic Data (No Internet Required)

```python
from numerical_features import build_features, create_sample_data

# Create synthetic OHLCV data for testing
df = create_sample_data(periods=250)

# Build features
features_df = build_features(df)
print(features_df.head())
```

### Multiple Tickers

```python
from numerical_features import build_features_for_tickers

# Fetch and build features for multiple stocks
tickers = ['AAPL', 'MSFT', 'GOOG']
features = build_features_for_tickers(tickers, verbose=True)

# Access individual ticker features
print(features['AAPL'].shape)
print(features['MSFT'].head())
```

### Monitor Feature Quality

```python
from numerical_features import FeatureMonitor

# Compute statistics
stats = FeatureMonitor.compute_feature_stats(features_df)
for feature, stat in stats.items():
    print(f"{feature}: mean={stat['mean']:.4f}, std={stat['std']:.4f}")

# Detect anomalies
anomalies = FeatureMonitor.detect_anomalies(features_df)
print(f"Found anomalies in: {list(anomalies.keys())}")

# Generate full report
from numerical_features import generate_feature_report
report = generate_feature_report(features_df, output_path='feature_report.txt')
```

### Different Configuration Profiles

```python
from numerical_features import FeatureConfigProfiles

# Use preset configurations for different trading styles
hf_config = FeatureConfigProfiles.high_frequency()  # Shorter windows
swing_config = FeatureConfigProfiles.swing_trading()  # Medium windows
lt_config = FeatureConfigProfiles.position_trading()  # Longer windows

# Note: feature_builder doesn't yet accept config parameter
# This is available for future extension
```

### Run Interactive Examples

```bash
# Run all examples
python -m numerical_features.example

# Run specific example
python -m numerical_features.example 1  # Single ticker
python -m numerical_features.example 2  # Synthetic data
python -m numerical_features.example 4  # Multiple tickers
python -m numerical_features.example 5  # Feature report
```

### Input Requirements
- **Required OHLCV columns**: `Open`, `High`, `Low`, `Close`, `Volume`
- **Optional columns** (if not present, features are skipped):
  - `iv30` - 30-day implied volatility
  - `putcall_ratio` - Put/Call ratio
  - `mkt_ret_1d` - Market index returns
  - `mkt_rv_21d` - Market realized volatility
  - `vix_level` - VIX level
  - `vix_chg_1d` - VIX 1-day change
  - `pnl_daily_z` - Daily PnL (already z-scored)

### Output Features
- All numeric features with missing values imputed to 0
- `missing_mask` - Binary indicator of where original NaNs existed
- Features are normalized (mostly z-scored) for RL agent input

## Integration with Main Branch

### For the News Data Pipeline
The Numerical branch is designed as a **parallel feature engineering module** to be used alongside the existing `new_news_pipeline` in main:

```
Main Branch (new_news_pipeline):
  ├── Market sentiment analysis
  ├── News impact models
  └── Volatility predictions

Numerical Branch (feature_builder):
  ├── Technical indicators
  ├── Market microstructure
  └── Normalized numeric features

Combined Pipeline:
  Sentiment + Technical Features → RL Agent
```

### Data Flow
```
Market Data (OHLCV) ─┬─→ News Pipeline ─┐
                     │                    ├─→ RL Agent
                     └─→ Feature Builder ─┘
```

## Feature Schema

See `feature_schema.json` for detailed documentation of each feature including:
- Mathematical definitions
- Calculation windows
- Normalization methods

## Notes

- **Missing Data Handling**: The `missing_mask` column indicates where original NaNs existed before imputation. Use this for training robust models that can handle missing values.
- **Normalization**: Most features use z-score normalization over rolling windows (60-252 days). This may need adjustment based on your RL agent's architecture.
- **Stationarity**: Log returns and volatility features are designed to be stationary for stable RL training.
