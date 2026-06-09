"""Tests for hardening features: has_news, link_count, link_weight_sum,
num_missing, and master calendar reindexing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dataset_builder.build_daily_dataset import add_forward_labels
from dataset_builder.news_features import aggregate_daily
from dataset_builder.qa import run_qa
from datetime import date


# -----------------------------------------------------------------------
# aggregate_daily → link_count & link_weight_sum
# -----------------------------------------------------------------------

class TestAggregateDailyNewCols:
    """Verify aggregate_daily emits link_count and link_weight_sum."""

    @staticmethod
    def _make_articles() -> pd.DataFrame:
        """3 articles for AAPL on the same day, 1 for MSFT."""
        return pd.DataFrame([
            {
                "effective_date": date(2023, 6, 15),
                "ticker": "AAPL",
                "link_confidence": 0.9,
                "sentiment": 0.5,
                "sentiment_neg": 0.1,
                "sentiment_neu": 0.3,
                "sentiment_pos": 0.6,
                "impact": 0.4,
                "impact_conf": 0.3,
                "novelty": 0.7,
                "horizon": 0.5,
                "trust": 0.6,
                "length_tokens": 100,
            },
            {
                "effective_date": date(2023, 6, 15),
                "ticker": "AAPL",
                "link_confidence": 0.6,
                "sentiment": -0.2,
                "sentiment_neg": 0.5,
                "sentiment_neu": 0.3,
                "sentiment_pos": 0.2,
                "impact": 0.8,
                "impact_conf": 0.5,
                "novelty": 0.3,
                "horizon": 0.8,
                "trust": 0.4,
                "length_tokens": 200,
            },
            {
                "effective_date": date(2023, 6, 15),
                "ticker": "AAPL",
                "link_confidence": 1.0,
                "sentiment": 0.1,
                "sentiment_neg": 0.2,
                "sentiment_neu": 0.5,
                "sentiment_pos": 0.3,
                "impact": 0.2,
                "impact_conf": 0.1,
                "novelty": 0.9,
                "horizon": 0.3,
                "trust": 0.8,
                "length_tokens": 50,
            },
            {
                "effective_date": date(2023, 6, 15),
                "ticker": "MSFT",
                "link_confidence": 0.7,
                "sentiment": 0.3,
                "sentiment_neg": 0.2,
                "sentiment_neu": 0.5,
                "sentiment_pos": 0.3,
                "impact": 0.5,
                "impact_conf": 0.4,
                "novelty": 0.6,
                "horizon": 0.4,
                "trust": 0.5,
                "length_tokens": 150,
            },
        ])

    def test_link_count_column_exists(self):
        agg = aggregate_daily(self._make_articles())
        assert "news_link_count" in agg.columns

    def test_link_weight_sum_column_exists(self):
        agg = aggregate_daily(self._make_articles())
        assert "news_link_weight_sum" in agg.columns

    def test_link_count_values(self):
        agg = aggregate_daily(self._make_articles())
        aapl = agg[agg["ticker"] == "AAPL"]
        msft = agg[agg["ticker"] == "MSFT"]
        assert aapl["news_link_count"].iloc[0] == 3
        assert msft["news_link_count"].iloc[0] == 1

    def test_link_weight_sum_values(self):
        agg = aggregate_daily(self._make_articles())
        aapl = agg[agg["ticker"] == "AAPL"]
        msft = agg[agg["ticker"] == "MSFT"]
        assert pytest.approx(aapl["news_link_weight_sum"].iloc[0]) == 0.9 + 0.6 + 1.0
        assert pytest.approx(msft["news_link_weight_sum"].iloc[0]) == 0.7


# -----------------------------------------------------------------------
# has_news (integration-level: simulated merge in Step 4)
# -----------------------------------------------------------------------

class TestHasNews:
    """has_news is derived after the left-join in Step 4.
    We test the derivation logic here (not the full pipeline).
    """

    def test_has_news_binary_flag(self):
        """Simulate merge: some rows have news_count>0, others 0."""
        df = pd.DataFrame({
            "date": [date(2023, 6, 15)] * 3,
            "ticker": ["AAPL", "MSFT", "GOOG"],
            "news_count": [5.0, 0.0, 2.0],
        })
        df["has_news"] = (df["news_count"] > 0).astype(int)
        assert list(df["has_news"]) == [1, 0, 1]

    def test_has_news_all_zeros(self):
        df = pd.DataFrame({
            "date": [date(2023, 6, 15)] * 2,
            "ticker": ["AAPL", "MSFT"],
            "news_count": [0.0, 0.0],
        })
        df["has_news"] = (df["news_count"] > 0).astype(int)
        assert df["has_news"].sum() == 0


# -----------------------------------------------------------------------
# num_missing flag
# -----------------------------------------------------------------------

class TestNumMissing:
    """Ensure num_missing flag is set correctly when reindexing to
    a master trading calendar.
    """

    def test_reindex_adds_missing_flag(self):
        """Simulate master calendar reindex: ticker missing on some days."""
        master_dates = pd.bdate_range("2023-06-12", "2023-06-16")  # 5 business days
        # Ticker only has data for 3 of those 5 days
        ticker_dates = pd.to_datetime(["2023-06-12", "2023-06-14", "2023-06-16"])
        feat = pd.DataFrame(
            {"num_close": [100, 102, 105]},
            index=ticker_dates,
        )
        feat["ticker"] = "AAPL"

        original_dates = set(feat.index.normalize())
        feat = feat.reindex(master_dates)
        feat["ticker"] = "AAPL"
        feat["num_missing"] = (~feat.index.isin(original_dates)).astype(int)

        assert len(feat) == 5
        assert feat["num_missing"].sum() == 2  # 2 missing days
        # The days WITH data should have num_missing=0
        assert feat.loc["2023-06-12", "num_missing"] == 0
        assert feat.loc["2023-06-14", "num_missing"] == 0
        assert feat.loc["2023-06-16", "num_missing"] == 0
        # The days WITHOUT data should have num_missing=1
        assert feat.loc["2023-06-13", "num_missing"] == 1
        assert feat.loc["2023-06-15", "num_missing"] == 1

    def test_no_missing_when_all_dates_present(self):
        master_dates = pd.bdate_range("2023-06-12", "2023-06-14")  # 3 days
        feat = pd.DataFrame(
            {"num_close": [100, 101, 102]},
            index=master_dates,
        )
        feat["ticker"] = "AAPL"
        original_dates = set(feat.index.normalize())
        feat = feat.reindex(master_dates)
        feat["ticker"] = "AAPL"
        feat["num_missing"] = (~feat.index.isin(original_dates)).astype(int)
        assert feat["num_missing"].sum() == 0


# -----------------------------------------------------------------------
# QA report: new fields
# -----------------------------------------------------------------------

class TestQANewFields:
    """Ensure run_qa reports has_news_pct and num_missing_pct."""

    def test_qa_reports_has_news_pct(self):
        df = pd.DataFrame({
            "date": [date(2023, 6, 15)] * 4,
            "ticker": ["AAPL", "MSFT", "GOOG", "TSLA"],
            "has_news": [1, 0, 1, 0],
            "news_count": [3, 0, 1, 0],
            "y_ret_fwd_1d": [0.01, 0.02, np.nan, np.nan],
        })
        report = run_qa(df, date(2023, 1, 1), date(2023, 12, 31))
        assert "has_news_pct" in report
        assert report["has_news_pct"] == 50.0

    def test_qa_reports_num_missing_pct(self):
        df = pd.DataFrame({
            "date": [date(2023, 6, 15)] * 4,
            "ticker": ["AAPL", "MSFT", "GOOG", "TSLA"],
            "num_missing": [0, 0, 0, 1],
        })
        report = run_qa(df, date(2023, 1, 1), date(2023, 12, 31))
        assert "num_missing_pct" in report
        assert report["num_missing_pct"] == 25.0

    def test_qa_warns_high_num_missing(self):
        df = pd.DataFrame({
            "date": [date(2023, 6, 15)] * 10,
            "ticker": [f"T{i}" for i in range(10)],
            "num_missing": [1] * 10,  # 100% missing
        })
        report = run_qa(df, date(2023, 1, 1), date(2023, 12, 31))
        assert any("num_missing" in w for w in report["warnings"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
