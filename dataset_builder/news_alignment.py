"""Date alignment utilities for news → trading-day mapping.

Key rules:
* If the HF row has ``time_precision == "day"`` and provides
  ``date_trading``, use that directly — it is the dataset author's
  intended anchor.
* Otherwise fall back to parsing the top-level ``date`` column and
  taking the UTC date.
* A configurable cut-off hour (ET) can push late-evening articles to
  the next business day, but for v1 the simple rules above suffice.
"""
from __future__ import annotations

import json
from datetime import date as _date, datetime
from typing import Any, Dict, Optional, Tuple

# Counters for observability — reset between runs if needed.
_PARSE_ERROR_COUNT: int = 0


def get_parse_error_count() -> int:
    """Return how many ``extra_fields`` parse failures have occurred."""
    return _PARSE_ERROR_COUNT


def reset_parse_error_count() -> None:
    global _PARSE_ERROR_COUNT
    _PARSE_ERROR_COUNT = 0


# ---------------------------------------------------------------------------
# extra_fields parsing
# ---------------------------------------------------------------------------

def parse_extra_fields(raw: str) -> Dict[str, Any]:
    """Robustly parse the ``extra_fields`` JSON string.

    Returns an empty dict and increments an internal counter on failure.
    """
    global _PARSE_ERROR_COUNT
    if not raw or raw in ("", "{}", "None", "null", "nan"):
        return {}
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
        return {}
    except (json.JSONDecodeError, TypeError, ValueError):
        _PARSE_ERROR_COUNT += 1
        return {}


# ---------------------------------------------------------------------------
# Trading-day mapping
# ---------------------------------------------------------------------------

def _parse_date_str(date_str: str) -> Optional[_date]:
    """Best-effort parse of an ISO-ish date string to a ``date``."""
    if not date_str:
        return None
    # Try full ISO datetime first, then plain date.
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%d %H:%M:%S%z", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(date_str.strip()[:26], fmt)
            return dt.date()
        except ValueError:
            continue
    # Last resort: take first 10 chars
    try:
        return _date.fromisoformat(date_str.strip()[:10])
    except ValueError:
        return None


def effective_trading_day(
    date_str: str,
    extra: Dict[str, Any],
) -> Optional[_date]:
    """Map a news row to its effective trading day.

    Priority:
    1. If ``extra["time_precision"] == "day"`` **and** ``extra["date_trading"]``
       exists, use it.
    2. Else parse the top-level ``date_str`` to a UTC date.

    Returns ``None`` if parsing fails entirely.
    """
    # --- path 1: day-level with explicit anchor ---
    time_prec = extra.get("time_precision", "")
    if str(time_prec).lower() == "day":
        anchor = extra.get("date_trading")
        if anchor:
            d = _parse_date_str(str(anchor))
            if d is not None:
                return d

    # --- path 2: fall back to top-level date ---
    return _parse_date_str(date_str)
