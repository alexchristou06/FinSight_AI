"""Market data loading and numerical feature computation.

v1 implementation:
* Download OHLCV via ``yfinance`` (guarded import).
* Fall back to cached Parquet in ``data/market/<SYMBOL>_daily.parquet``.
* Delegate to ``numerical_features.feature_builder.build_features`` for
  the ~25 z-scored technical features.
"""
from __future__ import annotations

import sys
from pathlib import Path
from datetime import date as _date
from typing import Optional

import numpy as np
import pandas as pd

from .config import BuildConfig


# ---------------------------------------------------------------------------
# OHLCV loading
# ---------------------------------------------------------------------------

def load_or_download_ohlcv(
    symbol: str,
    start: _date,
    end: _date,
    cache_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Return a DataFrame with DatetimeIndex and columns
    ``Open, High, Low, Close, Volume``.

    Strategy:
    1. Try ``yfinance`` download.
    2. Else read from ``<cache_dir>/<SYMBOL>_daily.parquet``.
    3. Raise if both fail.
    """
    if cache_dir is None:
        cache_dir = Path(__file__).resolve().parents[1] / "data" / "market"
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = cache_dir / f"{symbol}_daily.parquet"

    # --- attempt yfinance -------------------------------------------------
    try:
        import yfinance as yf  # type: ignore

        # Add buffer for rolling-window warm-up (60 trading days ≈ 3 months)
        buffer_start = pd.Timestamp(start) - pd.tseries.offsets.BDay(80)
        ticker = yf.Ticker(symbol)
        df = ticker.history(
            start=buffer_start.strftime("%Y-%m-%d"),
            end=(pd.Timestamp(end) + pd.tseries.offsets.BDay(5)).strftime("%Y-%m-%d"),
            # auto_adjust=True → yfinance returns split- and dividend-
            # adjusted prices in the "Close" column (i.e. what would
            # normally be "Adj Close").  This is the *correct* price for
            # computing forward return labels and technical indicators
            # because it accounts for corporate actions.  Verified
            # empirically: e.g. AAPL 2024-01-02 raw Close=185.64,
            # auto_adjust Close=183.90 == Adj Close.
            auto_adjust=True,
        )
        if df.empty:
            raise ValueError(f"yfinance returned empty data for {symbol}")

        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.dropna(subset=["Close"], inplace=True)

        # Cache for next time
        df.to_parquet(parquet_path)
        print(f"[INFO] market_data: downloaded {symbol} via yfinance ({len(df)} rows, cached)")
        return df

    except Exception as exc:
        print(f"[WARN] market_data: yfinance unavailable or failed for {symbol}: {exc}")

    # --- fall back to parquet cache ----------------------------------------
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        print(f"[INFO] market_data: loaded {symbol} from cache ({len(df)} rows)")
        return df

    raise FileNotFoundError(
        f"No OHLCV data available for {symbol}.  "
        f"Install yfinance (`pip install yfinance`) or place a Parquet "
        f"file at {parquet_path}."
    )


# ---------------------------------------------------------------------------
# Numerical features
# ---------------------------------------------------------------------------

def compute_numeric_features(
    ohlcv: pd.DataFrame,
    start: _date,
    end: _date,
) -> pd.DataFrame:
    """Run the repo's ``numerical_features.feature_builder.build_features``
    and return the result trimmed to ``[start, end]`` with a ``num_`` prefix
    on every column.
    """
    try:
        from numerical_features.feature_builder import build_features  # type: ignore
    except ImportError:
        print(
            "[WARN] market_data: numerical_features.feature_builder not importable — "
            "returning empty DataFrame.  Check that TA-Lib is installed.",
            file=sys.stderr,
        )
        return pd.DataFrame(index=ohlcv.index)

    # build_features mutates in-place so work on a copy
    df = ohlcv.copy()
    features = build_features(df)

    # Prefix columns with num_
    features.columns = [f"num_{c}" if not c.startswith("num_") else c for c in features.columns]

    # Trim to requested window
    mask = (features.index >= pd.Timestamp(start)) & (features.index <= pd.Timestamp(end))
    features = features.loc[mask].copy()

    # Make date a plain column for downstream joins
    features.index.name = "date"
    return features
