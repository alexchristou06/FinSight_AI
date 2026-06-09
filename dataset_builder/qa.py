"""Quality-assurance checks for the final dataset.

``run_qa`` produces a JSON-serialisable report dict that is written next
to the output Parquet.
"""
from __future__ import annotations

from datetime import date as _date
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def run_qa(
    df: pd.DataFrame,
    start: _date,
    end: _date,
    symbol: str = "ALL",
) -> Dict[str, Any]:
    """Run QA checks on the final merged DataFrame.

    Returns a dict with keys:
        symbol, rows, date_range, duplicate_dates,
        missing_news_pct, missing_numeric_pct,
        label_shift_ok, warnings
    """
    warnings: List[str] = []

    # --- basic counts ---
    n_rows = len(df)
    date_range = (
        str(df["date"].min()) if "date" in df.columns else "N/A",
        str(df["date"].max()) if "date" in df.columns else "N/A",
    )

    # --- duplicate dates ---
    if "date" in df.columns and "ticker" in df.columns:
        dup_count = int(df.duplicated(subset=["date", "ticker"]).sum())
    elif "date" in df.columns:
        dup_count = int(df.duplicated(subset=["date"]).sum())
    else:
        dup_count = -1
    if dup_count > 0:
        warnings.append(f"Found {dup_count} duplicate (date, ticker) rows")

    # --- missing-ness ---
    news_cols = [c for c in df.columns if c.startswith("news_")]
    num_cols = [c for c in df.columns if c.startswith("num_")]
    label_cols = [c for c in df.columns if c.startswith("y_")]

    def _pct_missing(cols: List[str]) -> float:
        if not cols or n_rows == 0:
            return 0.0
        total_cells = n_rows * len(cols)
        missing_cells = int(df[cols].isna().sum().sum())
        return round(missing_cells / total_cells * 100, 2)

    missing_news_pct = _pct_missing(news_cols)
    missing_num_pct = _pct_missing(num_cols)
    missing_label_pct = _pct_missing(label_cols)

    if missing_news_pct > 80:
        warnings.append(f"News coverage very low ({missing_news_pct:.1f}% missing)")
    if missing_num_pct > 5:
        warnings.append(f"Numeric features have {missing_num_pct:.1f}% missing")

    # --- has_news / num_missing stats ---
    has_news_pct = 0.0
    if "has_news" in df.columns and n_rows > 0:
        has_news_pct = round(df["has_news"].sum() / n_rows * 100, 2)

    num_missing_pct = 0.0
    if "num_missing" in df.columns and n_rows > 0:
        num_missing_pct = round(df["num_missing"].sum() / n_rows * 100, 2)
        if num_missing_pct > 10:
            warnings.append(
                f"{num_missing_pct:.1f}% of (date,ticker) rows have no price data "
                "(num_missing=1) — check for delistings / ticker changes"
            )

    # --- label shift sanity ---
    label_shift_ok = True
    if "y_ret_fwd_1d" in df.columns and "date" in df.columns:
        # The label at row t should NOT equal the return at row t
        # (it should be the *next* day's return).  A simple check:
        # if the label column has NaN in the last row of each ticker,
        # that is a good sign (no future leakage on the last day).
        if "ticker" in df.columns:
            last_rows = df.groupby("ticker").tail(1)
        else:
            last_rows = df.tail(1)
        n_non_null_last = last_rows["y_ret_fwd_1d"].notna().sum()
        if n_non_null_last > 0:
            # Could be fine if we trimmed differently, but flag it
            warnings.append(
                "y_ret_fwd_1d is non-null on the last date(s) — verify no leakage"
            )
            label_shift_ok = False

    # --- date range coverage ---
    if "date" in df.columns:
        actual_min = pd.Timestamp(df["date"].min())
        actual_max = pd.Timestamp(df["date"].max())
        req_start = pd.Timestamp(start)
        req_end = pd.Timestamp(end)
        if actual_min > req_start + pd.Timedelta(days=7):
            warnings.append(
                f"Actual start {actual_min.date()} is >7 days after requested {start}"
            )
        if actual_max < req_end - pd.Timedelta(days=7):
            warnings.append(
                f"Actual end {actual_max.date()} is >7 days before requested {end}"
            )

    report: Dict[str, Any] = {
        "symbol": symbol,
        "rows": n_rows,
        "date_range": date_range,
        "duplicate_dates": dup_count,
        "news_columns": len(news_cols),
        "numeric_columns": len(num_cols),
        "label_columns": len(label_cols),
        "missing_news_pct": missing_news_pct,
        "missing_numeric_pct": missing_num_pct,
        "missing_label_pct": missing_label_pct,
        "has_news_pct": has_news_pct,
        "num_missing_pct": num_missing_pct,
        "label_shift_ok": label_shift_ok,
        "warnings": warnings,
    }
    return report
