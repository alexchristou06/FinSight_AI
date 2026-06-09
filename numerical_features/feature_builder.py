import numpy as np
import pandas as pd

try:
    import talib as ta  # type: ignore
    _HAVE_TALIB = True
except ImportError:
    _HAVE_TALIB = False

def zscore_rolling(series, window):
    """Compute rolling z-score."""
    mean = series.rolling(window, min_periods=20).mean()
    std = series.rolling(window, min_periods=20).std()
    return (series - mean) / std

def _compute_rsi_fallback(close, period=14):
    """Fallback RSI computation without TA-Lib."""
    delta = close.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def _compute_atr_fallback(high, low, close, period=14):
    """Fallback ATR computation without TA-Lib."""
    tr1 = high - low
    tr2 = np.abs(high - close.shift())
    tr3 = np.abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period, min_periods=period).mean()
    return atr

def build_features(df):
    """
    Build numeric observation features for RL agent.

    Args:
        df (pd.DataFrame): DataFrame with OHLCV and other inputs.

    Returns:
        pd.DataFrame: DataFrame with computed features.
    """
    # Price/returns & momentum
    df['ret_1d'] = np.log(df['Close']).diff()
    df['ret_5d'] = np.log(df['Close']).diff(5)
    df['ret_21d'] = np.log(df['Close']).diff(21)
    df['ema_gap_10'] = (df['Close'] - df['Close'].ewm(span=10, adjust=False).mean()) / df['Close']
    df['ema_gap_20'] = (df['Close'] - df['Close'].ewm(span=20, adjust=False).mean()) / df['Close']
    df['ema_gap_50'] = (df['Close'] - df['Close'].ewm(span=50, adjust=False).mean()) / df['Close']
    df['rsi_14'] = (_compute_rsi_fallback(df['Close'], 14) if not _HAVE_TALIB else ta.RSI(df['Close'], timeperiod=14)) / 100
    df['bb_pctb'] = (df['Close'] - df['Close'].rolling(20).mean()) / (2 * df['Close'].rolling(20).std())

    # Volatility
    df['rv_5d'] = df['ret_1d'].rolling(5).std() * np.sqrt(252)
    df['rv_21d'] = df['ret_1d'].rolling(21).std() * np.sqrt(252)
    df['atr_14_pct'] = (_compute_atr_fallback(df['High'], df['Low'], df['Close'], 14) if not _HAVE_TALIB else ta.ATR(df['High'], df['Low'], df['Close'], timeperiod=14)) / df['Close']

    # Liquidity
    df['volu_1d_z'] = zscore_rolling(np.log1p(df['Volume']), window=60)
    df['volu_5d_z'] = zscore_rolling(np.log1p(df['Volume'].rolling(5).mean()), window=60)
    df['dollar_volu_1d_z'] = zscore_rolling(np.log1p(df['Close'] * df['Volume']), window=60)
    df['hl_range_pct'] = (df['High'] - df['Low']) / df['Close']

    # Options
    if 'iv30' in df.columns and 'rv_21d' in df.columns:
        df['iv_realized_spread'] = df['iv30'] - df['rv_21d']
    if 'putcall_ratio' in df.columns:
        df['putcall_ratio'] = zscore_rolling(df['putcall_ratio'], window=60)

    # Market (only add if columns exist)
    if 'mkt_ret_1d' in df.columns:
        df['mkt_ret_1d'] = zscore_rolling(df['mkt_ret_1d'], window=252)
    if 'mkt_rv_21d' in df.columns:
        df['mkt_rv_21d'] = zscore_rolling(df['mkt_rv_21d'], window=252)
    if 'vix_level' in df.columns:
        df['vix_level'] = zscore_rolling(df['vix_level'], window=252)
    if 'vix_chg_1d' in df.columns:
        df['vix_chg_1d'] = zscore_rolling(df['vix_chg_1d'], window=252)

    # Calendar
    df['dow_sin'] = np.sin(2 * np.pi * df.index.weekday / 5)
    df['dow_cos'] = np.cos(2 * np.pi * df.index.weekday / 5)

    # Agent state
    if 'pnl_daily_z' in df.columns:
        df['pnl_daily_z'] = zscore_rolling(df['pnl_daily_z'], window=60)

    # Create missing mask BEFORE imputation to capture NaN locations
    feature_columns = [col for col in df.columns if col not in ['Open', 'High', 'Low', 'Close', 'Volume']]
    df['missing_mask'] = df[feature_columns].isnull().any(axis=1).astype(int)
    
    # Fill missing values with 0
    df[feature_columns] = df[feature_columns].fillna(0)

    return df[feature_columns]

# Example usage
# df = pd.read_csv('your_data.csv', index_col=0, parse_dates=True)
# features = build_features(df)
# print(features.head())