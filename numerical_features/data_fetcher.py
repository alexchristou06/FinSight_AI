"""Data fetching module for OHLCV market data.

Provides utilities to fetch historical price data from various sources.
Currently supports Yahoo Finance (free, no API key required).
"""
from typing import Optional, List
from datetime import datetime, timedelta
import pandas as pd
import numpy as np


def fetch_yahoo_finance(
    ticker: str,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """Fetch OHLCV data from Yahoo Finance.
    
    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'MSFT')
        start_date: Start date for historical data. If None, defaults to 1 year ago.
        end_date: End date for historical data. If None, defaults to today.
        interval: Data interval ('1d', '1h', '5m', etc.). Default is daily.
    
    Returns:
        pd.DataFrame with columns: Open, High, Low, Close, Volume
        Index is datetime (timezone-naive).
    
    Raises:
        ImportError: If yfinance is not installed.
        ValueError: If ticker is invalid or no data found.
    
    Example:
        >>> df = fetch_yahoo_finance('AAPL', start_date=datetime(2024, 1, 1))
        >>> print(df.head())
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError(
            "yfinance is required for fetching data. Install with: pip install yfinance"
        )
    
    # Set defaults
    if end_date is None:
        end_date = datetime.today()
    if start_date is None:
        start_date = end_date - timedelta(days=365)
    
    # Fetch data
    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval=interval,
        progress=False,
    )
    
    if df is None or df.empty:
        raise ValueError(f"No data found for ticker '{ticker}' in date range {start_date} to {end_date}")
    
    # Standardize column names (yfinance uses capitalized names)
    df.columns = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']  # type: ignore
    
    # Remove Adj Close (we don't need it)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    
    # Ensure index is timezone-naive datetime
    if hasattr(df.index, 'tz') and df.index.tz is not None:  # type: ignore
        df.index = df.index.tz_localize(None)  # type: ignore
    
    return df


def fetch_multiple_tickers(
    tickers: List[str],
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
) -> dict:
    """Fetch OHLCV data for multiple tickers.
    
    Args:
        tickers: List of ticker symbols.
        start_date: Start date for historical data.
        end_date: End date for historical data.
    
    Returns:
        Dictionary mapping ticker -> pd.DataFrame with OHLCV data.
    
    Example:
        >>> data = fetch_multiple_tickers(['AAPL', 'MSFT', 'GOOG'])
        >>> print(data['AAPL'].head())
    """
    result = {}
    for ticker in tickers:
        try:
            print(f"Fetching {ticker}...", end=" ")
            df = fetch_yahoo_finance(ticker, start_date, end_date)
            result[ticker] = df
            print(f"✓ ({len(df)} rows)")
        except Exception as e:
            print(f"✗ Error: {e}")
    
    return result


def create_sample_data(ticker: str = "AAPL", periods: int = 100) -> pd.DataFrame:
    """Create synthetic OHLCV data for testing.
    
    Useful for testing feature_builder without requiring real data.
    
    Args:
        ticker: Ticker symbol (used for naming, not actual data).
        periods: Number of trading days to generate.
    
    Returns:
        pd.DataFrame with synthetic OHLCV data.
    
    Example:
        >>> df = create_sample_data(periods=250)
        >>> df.head()
    """
    dates = pd.date_range(end=datetime.today(), periods=periods, freq='B')  # B = business days
    
    # Generate realistic synthetic data
    np.random.seed(42)
    close_prices = 100 + np.cumsum(np.random.randn(periods) * 2)
    
    df = pd.DataFrame({
        'Open': close_prices + np.random.uniform(-1, 1, periods),
        'High': close_prices + np.random.uniform(1, 3, periods),
        'Low': close_prices - np.random.uniform(1, 3, periods),
        'Close': close_prices,
        'Volume': np.random.randint(1000000, 10000000, periods),
    }, index=dates)
    
    return df
