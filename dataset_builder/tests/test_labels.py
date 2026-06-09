"""Tests for forward-label correctness (no look-ahead)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dataset_builder.build_daily_dataset import add_forward_labels


def _make_df(closes: list[float], ticker: str = "AAPL") -> pd.DataFrame:
    """Helper: build a minimal DataFrame with sequential dates."""
    dates = pd.bdate_range("2023-01-02", periods=len(closes))
    df = pd.DataFrame({
        "date": dates.date,
        "ticker": ticker,
        "close": closes,
    })
    return df


class TestAddForwardLabels:
    def test_ret_fwd_1d_values(self):
        closes = [100.0, 105.0, 110.0, 108.0, 112.0]
        df = add_forward_labels(_make_df(closes))
        # y_ret_fwd_1d[0] = log(105/100) ≈ 0.04879
        expected_0 = np.log(105.0 / 100.0)
        assert pytest.approx(df["y_ret_fwd_1d"].iloc[0], abs=1e-5) == expected_0

    def test_last_row_is_nan(self):
        """Last row must have NaN label (future is unknown)."""
        closes = [100.0, 102.0, 104.0]
        df = add_forward_labels(_make_df(closes))
        assert np.isnan(df["y_ret_fwd_1d"].iloc[-1])

    def test_vol_fwd_5d_tail_nans(self):
        """Last 5 rows of y_vol_fwd_5d must be NaN."""
        closes = list(range(100, 120))  # 20 data points
        df = add_forward_labels(_make_df(closes))
        assert df["y_vol_fwd_5d"].iloc[-5:].isna().all()

    def test_no_leakage_single_ticker(self):
        """y_ret_fwd_1d at row t should be log(close[t+1]/close[t])."""
        closes = [100.0, 110.0, 105.0, 115.0, 120.0, 118.0, 125.0]
        df = add_forward_labels(_make_df(closes))
        for i in range(len(closes) - 1):
            expected = np.log(closes[i + 1] / closes[i])
            actual = df["y_ret_fwd_1d"].iloc[i]
            assert pytest.approx(actual, abs=1e-6) == expected, f"Mismatch at row {i}"

    def test_multi_ticker_independence(self):
        """Labels must not leak across tickers."""
        df1 = _make_df([100, 200, 300], ticker="AAPL")
        df2 = _make_df([50, 55, 60], ticker="MSFT")
        combined = pd.concat([df1, df2], ignore_index=True)
        result = add_forward_labels(combined)
        # AAPL last row NaN
        aapl = result[result["ticker"] == "AAPL"]
        assert np.isnan(aapl["y_ret_fwd_1d"].iloc[-1])
        # MSFT last row NaN
        msft = result[result["ticker"] == "MSFT"]
        assert np.isnan(msft["y_ret_fwd_1d"].iloc[-1])
        # MSFT row 0 label = log(55/50)
        assert pytest.approx(msft["y_ret_fwd_1d"].iloc[0], abs=1e-5) == np.log(55 / 50)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
