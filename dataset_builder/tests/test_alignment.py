"""Tests for news_alignment: parse_extra_fields and effective_trading_day."""
from __future__ import annotations

import pytest

from dataset_builder.news_alignment import (
    parse_extra_fields,
    effective_trading_day,
    reset_parse_error_count,
    get_parse_error_count,
)
from datetime import date


# -----------------------------------------------------------------------
# parse_extra_fields
# -----------------------------------------------------------------------

class TestParseExtraFields:
    def setup_method(self):
        reset_parse_error_count()

    def test_valid_json(self):
        out = parse_extra_fields('{"source": "reuters", "time_precision": "day"}')
        assert out == {"source": "reuters", "time_precision": "day"}

    def test_empty_string(self):
        assert parse_extra_fields("") == {}
        assert parse_extra_fields("{}") == {}
        assert parse_extra_fields("None") == {}
        assert parse_extra_fields("null") == {}

    def test_malformed_json_counts_error(self):
        reset_parse_error_count()
        result = parse_extra_fields("{not valid json!!")
        assert result == {}
        assert get_parse_error_count() == 1

    def test_non_dict_json(self):
        # JSON array → treated as empty
        assert parse_extra_fields("[1,2,3]") == {}

    def test_nested_dict(self):
        out = parse_extra_fields('{"a": {"b": 1}, "c": 2}')
        assert out["a"] == {"b": 1}
        assert out["c"] == 2

    def test_multiple_errors_accumulate(self):
        reset_parse_error_count()
        parse_extra_fields("bad1")
        parse_extra_fields("bad2")
        assert get_parse_error_count() == 2


# -----------------------------------------------------------------------
# effective_trading_day
# -----------------------------------------------------------------------

class TestEffectiveTradingDay:
    def test_day_precision_with_date_trading(self):
        extra = {"time_precision": "day", "date_trading": "2023-06-15"}
        result = effective_trading_day("2023-06-14", extra)
        # Should use date_trading, not the top-level date
        assert result == date(2023, 6, 15)

    def test_day_precision_without_date_trading(self):
        extra = {"time_precision": "day"}
        result = effective_trading_day("2023-06-14", extra)
        # Falls back to top-level date
        assert result == date(2023, 6, 14)

    def test_minute_precision_uses_top_level(self):
        extra = {"time_precision": "minute"}
        result = effective_trading_day("2023-06-14T14:30:00", extra)
        assert result == date(2023, 6, 14)

    def test_no_extra_uses_top_level(self):
        result = effective_trading_day("2023-06-14", {})
        assert result == date(2023, 6, 14)

    def test_iso_datetime_parsing(self):
        result = effective_trading_day("2023-06-14T23:59:59", {})
        assert result == date(2023, 6, 14)

    def test_unparseable_date(self):
        result = effective_trading_day("not-a-date", {})
        assert result is None

    def test_empty_date(self):
        result = effective_trading_day("", {})
        assert result is None

    def test_date_trading_overrides_even_different_toplevel(self):
        """date_trading should be the anchor when time_precision is day."""
        extra = {"time_precision": "day", "date_trading": "2023-12-25"}
        result = effective_trading_day("2023-12-20", extra)
        assert result == date(2023, 12, 25)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
