"""CLI orchestrator: build the daily (date, ticker) panel dataset.

Run examples:
    # Single symbol, full history
    python -m dataset_builder.build_daily_dataset --symbol SPY --start 2015-01-01 --end 2025-12-31

    # Dev mode (cap news rows for speed)
    python -m dataset_builder.build_daily_dataset --symbol SPY --start 2020-01-01 --end 2020-12-31 --max-news 50000

    # Full S&P 500 panel
    python -m dataset_builder.build_daily_dataset --symbol sp500 --start 2015-01-01 --end 2025-12-31

Steps:
    1. Load OHLCV for each ticker → compute numerical features.
    2. Stream HF news → align dates → link tickers → compute article
       features → accumulate per (date, ticker) article rows.
       Write intermediate Parquet partitions by year.
    3. Aggregate article rows into daily news features per (date, ticker).
    4. Left-join numerical + news on (date, ticker).
    5. Add forward labels (log-return 1d, vol 5d).
    6. Write final Parquet + schema JSON + QA JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date as _date
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import BuildConfig
from .news_io import iter_news_rows
from .news_alignment import (
    parse_extra_fields,
    effective_trading_day,
    reset_parse_error_count,
    get_parse_error_count,
)
from .news_features import (
    compute_article_features,
    link_tickers,
    aggregate_daily,
    init_ticker_linker,
)
from .ticker_profiles import (
    get_ticker_filter_terms,
    article_matches_ticker_profile,
)
from .market_data import load_or_download_ohlcv, compute_numeric_features
from .qa import run_qa


# ---------------------------------------------------------------------------
# Forward labels  (NO look-ahead: uses shift(-1) on *sorted* data)
# ---------------------------------------------------------------------------

def add_forward_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``y_ret_fwd_1d`` and ``y_vol_fwd_5d`` per ticker group.

    * ``y_ret_fwd_1d``: log(Close[t+1] / Close[t])  — the return
      realised on day t+1.  Known only *after* t+1 close.
    * ``y_vol_fwd_5d``: rolling 5-day std of 1-day log-returns, shifted
      so row t contains the vol realised over [t+1 … t+5].

    Both columns are NaN-tailed (last 1 / last 5 rows per ticker)
    because the future is unknown.
    """
    df = df.sort_values(["ticker", "date"]).copy()

    if "close" not in df.columns:
        df["y_ret_fwd_1d"] = np.nan
        df["y_vol_fwd_5d"] = np.nan
        return df

    # Per-ticker log returns (shift within group to avoid cross-ticker leakage)
    log_ret = np.log(df["close"] / df.groupby("ticker")["close"].shift(1))

    # Forward 1-day return: shift(-1) within each ticker
    df["y_ret_fwd_1d"] = log_ret.groupby(df["ticker"]).shift(-1)

    # Forward 5-day realised vol: rolling(5).std() then shift(-5)
    df["y_vol_fwd_5d"] = (
        log_ret.groupby(df["ticker"])
        .apply(lambda s: s.rolling(5).std().shift(-5))
        .droplevel(0)  # drop ticker group level from MultiIndex
    )

    return df


# ---------------------------------------------------------------------------
# Schema generation
# ---------------------------------------------------------------------------

def _build_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate a JSON-serialisable column schema for the dataset."""
    schema: Dict[str, Any] = {"columns": {}}
    for col in df.columns:
        dtype = str(df[col].dtype)
        entry: Dict[str, Any] = {"dtype": dtype}
        if col.startswith("news_"):
            entry["source"] = "news_pipeline"
        elif col.startswith("num_"):
            entry["source"] = "numerical_features"
        elif col.startswith("y_"):
            entry["source"] = "forward_label"
        elif col in ("has_news",):
            entry["source"] = "derived_flag"
        else:
            entry["source"] = "meta"
        schema["columns"][col] = entry
    schema["total_columns"] = len(df.columns)
    schema["total_rows"] = len(df)
    return schema


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def build(cfg: BuildConfig) -> Path:
    """Run the full build pipeline.  Returns path to the final Parquet."""
    t0 = time.time()
    symbols = cfg.resolve_symbols()
    print(f"[INFO] Building dataset for {len(symbols)} symbol(s): "
          f"{symbols[:5]}{'...' if len(symbols) > 5 else ''}")
    print(f"[INFO] Date range: {cfg.start_date} → {cfg.end_date}")
    if cfg.is_dev_mode:
        print(f"[INFO] DEV MODE: max_news_rows = {cfg.max_news_rows:,}")

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir = cfg.output_dir / "_intermediate"
    intermediate_dir.mkdir(parents=True, exist_ok=True)

    # ==================================================================
    # Step 1: Numerical features for every ticker
    # ==================================================================
    print("\n" + "=" * 70)
    print("STEP 1 / 4: Load OHLCV & compute numerical features")
    print("=" * 70)

    # --- 1a. Build a master trading calendar from SPY ---
    # SPY is the most liquid ETF and trades every US market day.
    # We use its date index as the canonical set of trading days,
    # then reindex every other ticker to it.  Days where a ticker
    # has no price data get num_missing=1 (and NaN numeric features).
    try:
        spy_ohlcv = load_or_download_ohlcv("SPY", cfg.start_date, cfg.end_date, cfg.market_data_dir)
        master_dates = sorted(
            spy_ohlcv.loc[
                (spy_ohlcv.index >= pd.Timestamp(cfg.start_date))
                & (spy_ohlcv.index <= pd.Timestamp(cfg.end_date))
            ].index.normalize().unique()
        )
        print(f"[INFO] Master trading calendar: {len(master_dates)} days "
              f"({master_dates[0].date()} → {master_dates[-1].date()})")
    except Exception as exc:
        print(f"[WARN] Could not build SPY master calendar ({exc}); "
              "falling back to per-ticker dates only.")
        master_dates = None

    # --- 1b. Load OHLCV + compute features per ticker ---
    numeric_frames: List[pd.DataFrame] = []
    close_frames: List[pd.DataFrame] = []  # keep close for labels

    for sym in symbols:
        try:
            ohlcv = load_or_download_ohlcv(sym, cfg.start_date, cfg.end_date, cfg.market_data_dir)
        except FileNotFoundError as exc:
            print(f"[WARN] Skipping {sym}: {exc}")
            continue

        feat = compute_numeric_features(ohlcv, cfg.start_date, cfg.end_date)
        feat["ticker"] = sym

        # Keep close prices for labelling later
        close_series = ohlcv.loc[feat.index, "Close"] if "Close" in ohlcv.columns else pd.Series(dtype=float)
        close_df = pd.DataFrame({"close": close_series, "ticker": sym}, index=feat.index)

        # --- reindex to master calendar ---
        if master_dates is not None:
            master_idx = pd.DatetimeIndex(master_dates)
            # Mark which dates the ticker originally had data for
            original_dates = set(feat.index.normalize())
            feat = feat.reindex(master_idx)
            feat["ticker"] = sym
            feat["num_missing"] = (~feat.index.isin(original_dates)).astype(int)

            close_df = close_df.reindex(master_idx)
            close_df["ticker"] = sym
        else:
            feat["num_missing"] = 0

        close_frames.append(close_df)

        feat = feat.reset_index()
        feat.rename(columns={"index": "date"}, inplace=True)
        feat["date"] = pd.to_datetime(feat["date"]).dt.date
        numeric_frames.append(feat)

    if not numeric_frames:
        print("[ERROR] No OHLCV data loaded for any symbol — aborting.")
        sys.exit(1)

    numeric_df = pd.concat(numeric_frames, ignore_index=True)
    close_all = pd.concat(close_frames).reset_index()
    if "index" in close_all.columns:
        close_all.rename(columns={"index": "date_ts"}, inplace=True)
    elif "Date" in close_all.columns:
        close_all.rename(columns={"Date": "date_ts"}, inplace=True)
    elif "date" in close_all.columns:
        close_all.rename(columns={"date": "date_ts"}, inplace=True)
    elif len(close_all.columns) > 0:
        # Fallback: first column after reset_index() is the index values.
        close_all.rename(columns={close_all.columns[0]: "date_ts"}, inplace=True)
    close_all["date"] = pd.to_datetime(close_all["date_ts"]).dt.date
    print(f"[INFO] Numeric features: {len(numeric_df):,} rows × {len(numeric_df.columns)} cols "
          f"for {numeric_df['ticker'].nunique()} ticker(s)")

    # ==================================================================
    # Step 2: Stream news → article features  (partitioned by year)
    # ==================================================================
    print("\n" + "=" * 70)
    print("STEP 2 / 4: Stream news, link tickers, compute article features")
    print("=" * 70)

    reset_parse_error_count()
    symbol_set = set(symbols)

    # Init ticker linker once (heavy pre-computation)
    init_ticker_linker(device=cfg.device, universe_tickers=symbols)

    article_buffer: List[Dict[str, Any]] = []
    skipped = 0
    processed = 0
    current_year: Optional[int] = None
    flush_counter = 0
    profile_match_count = 0
    profile_no_match_count = 0
    fallback_linker_attempt_count = 0
    fallback_linker_success_count = 0
    skipped_no_profile_or_linker_match_count = 0
    matched_terms_by_category: Dict[str, int] = {}

    # Single-symbol profile-aware prefiltering.
    single_symbol = symbols[0] if len(symbols) == 1 else None
    ticker_terms: Optional[Dict[str, Any]] = None
    if single_symbol is not None:
        if cfg.use_ticker_profiles:
            ticker_terms = get_ticker_filter_terms(
                ticker=single_symbol,
                company_name=cfg.single_symbol_company_name,
                cli_aliases=cfg.single_symbol_aliases,
                profiles_dir=cfg.ticker_profiles_dir,
            )
        else:
            fallback_aliases = [single_symbol]
            if cfg.single_symbol_company_name:
                fallback_aliases.append(cfg.single_symbol_company_name)
            if cfg.single_symbol_aliases:
                fallback_aliases.extend(cfg.single_symbol_aliases)
            ticker_terms = {
                "ticker": single_symbol,
                "profile_found": False,
                "strong_terms": fallback_aliases,
                "sector_terms": [],
                "ambiguous_terms": [],
                "exclude_terms": [],
                "terms_by_category": {
                    "ticker": [single_symbol],
                    "company_name": [cfg.single_symbol_company_name] if cfg.single_symbol_company_name else [],
                    "cli_aliases": cfg.single_symbol_aliases or [],
                },
            }
        print(
            f"[INFO] single-symbol terms loaded for {single_symbol}: "
            f"profile_found={ticker_terms.get('profile_found', False)} "
            f"strong_terms={len(ticker_terms.get('strong_terms', []))}"
        )

    def _bump_category_counts(match_debug: Dict[str, Any]) -> None:
        categories = match_debug.get("matched_categories", {}) or {}
        for cat, terms in categories.items():
            matched_terms_by_category[cat] = matched_terms_by_category.get(cat, 0) + len(terms)

    def _flush_year(year: int, buf: List[Dict[str, Any]]) -> None:
        nonlocal flush_counter
        if not buf:
            return
        flush_counter += 1
        out = intermediate_dir / f"articles_{year}_{flush_counter:06d}.parquet"
        pd.DataFrame(buf).to_parquet(out, index=False)
        print(f"  → flushed {len(buf):,} article rows to {out.name}")

    for raw_row in iter_news_rows(cfg):
        text = raw_row["text"]
        if not text or len(text.strip()) < 10:
            skipped += 1
            continue

        extra = parse_extra_fields(raw_row["extra_fields"])
        eday = effective_trading_day(raw_row["date"], extra)
        if eday is None:
            skipped += 1
            continue

        # Date-range filter
        if eday < cfg.start_date or eday > cfg.end_date:
            skipped += 1
            continue

        # Ticker linking
        if single_symbol is not None:
            if ticker_terms is None:
                skipped += 1
                skipped_no_profile_or_linker_match_count += 1
                continue

            matched, match_debug = article_matches_ticker_profile(text, ticker_terms)
            if matched:
                profile_match_count += 1
                _bump_category_counts(match_debug)
                linked = [(single_symbol, 1.0)]
            else:
                profile_no_match_count += 1
                if cfg.single_symbol_fallback_to_linker:
                    fallback_linker_attempt_count += 1
                    linked = [
                        (t, s)
                        for t, s in link_tickers(text, extra, min_conf=cfg.ticker_link_min_conf)
                        if t == single_symbol
                    ]
                    if linked:
                        fallback_linker_success_count += 1
                    else:
                        skipped += 1
                        skipped_no_profile_or_linker_match_count += 1
                        continue
                else:
                    skipped += 1
                    skipped_no_profile_or_linker_match_count += 1
                    continue
        else:
            linked = link_tickers(text, extra, min_conf=cfg.ticker_link_min_conf)
        if not linked:
            # Treat as market-wide: assign to ALL symbols with low confidence
            # (v1 fallback for articles that can't be linked)
            skipped += 1
            continue

        # Compute features (once per article, shared across tickers)
        source = str(extra.get("source", ""))
        feats = compute_article_features(text, extra, source=source, device=cfg.device)

        # Create one row per (article, ticker)
        for ticker, conf in linked:
            row = {
                "effective_date": eday,
                "ticker": ticker,
                "link_confidence": conf,
                **feats,
            }
            article_buffer.append(row)

        processed += 1

        # Partition flush by year
        if current_year is None:
            current_year = eday.year
        if eday.year != current_year:
            _flush_year(current_year, article_buffer)
            article_buffer = []
            current_year = eday.year

        if processed % cfg.batch_log_interval == 0:
            print(f"  articles processed: {processed:,}  |  skipped: {skipped:,}")

    # Flush remaining
    if article_buffer and current_year is not None:
        _flush_year(current_year, article_buffer)

    print(f"[INFO] Articles: {processed:,} processed, {skipped:,} skipped, "
          f"{get_parse_error_count()} JSON parse errors")
    if single_symbol is not None:
        print(
            "[INFO] single-symbol filter stats: "
            f"profile_match_count={profile_match_count:,} "
            f"profile_no_match_count={profile_no_match_count:,} "
            f"fallback_linker_attempt_count={fallback_linker_attempt_count:,} "
            f"fallback_linker_success_count={fallback_linker_success_count:,} "
            f"skipped_no_profile_or_linker_match_count={skipped_no_profile_or_linker_match_count:,}"
        )
        if matched_terms_by_category:
            print(f"[INFO] matched terms by category: {matched_terms_by_category}")

    # ==================================================================
    # Step 3: Load partitions → aggregate daily
    # ==================================================================
    print("\n" + "=" * 70)
    print("STEP 3 / 4: Aggregate article features into daily (date, ticker)")
    print("=" * 70)

    part_files = sorted(intermediate_dir.glob("articles_*.parquet"))
    if part_files:
        all_articles = pd.concat(
            [pd.read_parquet(f) for f in part_files], ignore_index=True
        )
        print(f"[INFO] Total article rows loaded: {len(all_articles):,}")
        news_daily = aggregate_daily(all_articles)
        print(f"[INFO] Aggregated news: {len(news_daily):,} (date, ticker) rows")
    else:
        print("[WARN] No article partitions found — news_daily will be empty.")
        news_daily = pd.DataFrame(columns=["date", "ticker"])

    # ==================================================================
    # Step 4: Merge numerical + news + labels → final dataset
    # ==================================================================
    print("\n" + "=" * 70)
    print("STEP 4 / 4: Merge and add forward labels")
    print("=" * 70)

    # Ensure consistent date type
    numeric_df["date"] = pd.to_datetime(numeric_df["date"]).dt.date
    if not news_daily.empty:
        news_daily["date"] = pd.to_datetime(news_daily["date"]).dt.date

    # Left join: every (date, ticker) from numeric gets news if available
    final = numeric_df.merge(news_daily, on=["date", "ticker"], how="left")

    # Fill missing news columns with zeros
    news_cols = [c for c in final.columns if c.startswith("news_")]
    for c in news_cols:
        final[c] = final[c].fillna(0.0)

    # has_news: binary flag (1 = at least one article linked that day)
    if "news_count" in final.columns:
        final["has_news"] = (final["news_count"] > 0).astype(int)
    else:
        final["has_news"] = 0

    # Attach close prices for label computation
    close_lookup = close_all.set_index(["date", "ticker"])["close"]
    final["close"] = final.set_index(["date", "ticker"]).index.map(
        lambda idx: close_lookup.get(idx, np.nan)
    )

    # Forward labels
    final = add_forward_labels(final)

    # Drop helper close column
    final.drop(columns=["close"], inplace=True, errors="ignore")

    # Sort
    final.sort_values(["ticker", "date"], inplace=True)
    final.reset_index(drop=True, inplace=True)

    print(f"[INFO] Final dataset: {len(final):,} rows × {len(final.columns)} cols")

    # --- Write outputs -----------------------------------------------------
    tag = "panel" if len(symbols) > 1 else symbols[0]
    out_pq = cfg.output_dir / f"daily_state_{tag}.parquet"
    out_schema = cfg.output_dir / f"daily_state_{tag}_schema.json"
    out_qa = cfg.output_dir / f"daily_state_{tag}_qa.json"

    final.to_parquet(out_pq, index=False)
    print(f"[INFO] Wrote {out_pq}")

    schema = _build_schema(final)
    with open(out_schema, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, default=str)
    print(f"[INFO] Wrote {out_schema}")

    qa_report = run_qa(final, cfg.start_date, cfg.end_date, symbol=tag)
    qa_report["single_symbol_filter"] = {
        "profile_match_count": profile_match_count,
        "profile_no_match_count": profile_no_match_count,
        "fallback_linker_attempt_count": fallback_linker_attempt_count,
        "fallback_linker_success_count": fallback_linker_success_count,
        "skipped_no_profile_or_linker_match_count": skipped_no_profile_or_linker_match_count,
        "matched_terms_by_category": matched_terms_by_category,
    }
    with open(out_qa, "w", encoding="utf-8") as f:
        json.dump(qa_report, f, indent=2, default=str)
    print(f"[INFO] Wrote {out_qa}")

    elapsed = time.time() - t0
    print(f"\n✅  Done in {elapsed:.1f}s.  Output: {out_pq}")

    if qa_report["warnings"]:
        print("\n⚠  QA warnings:")
        for w in qa_report["warnings"]:
            print(f"   • {w}")

    return out_pq


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str] | None = None) -> BuildConfig:
    parser = argparse.ArgumentParser(
        description="Build a daily (date, ticker) panel dataset for RL/quant research."
    )
    parser.add_argument(
        "--symbol", "-s",
        nargs="+",
        default=["SPY"],
        help='Ticker symbol(s) or "sp500" for full S&P 500 universe.',
    )
    parser.add_argument("--start", default="2015-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default="2025-12-31", help="End date YYYY-MM-DD")
    parser.add_argument("--out", default=None, help="Output directory")
    parser.add_argument("--max-news", type=int, default=0, help="Cap on news rows (0=unlimited)")
    parser.add_argument("--device", default="cpu", help="PyTorch device")
    parser.add_argument("--hf-dataset", default=None, help="Override HF dataset name")
    parser.add_argument("--hf-subsets", nargs="*", default=None, help="HF config/split names")
    parser.add_argument("--local-news-dataset-path", default=None, help="Path to local Arrow dataset (if set, overrides HF dataset)")
    parser.add_argument("--company-name", default=None, help="Optional company name used for single-symbol prefiltering")
    parser.add_argument("--aliases", default=None, help="Optional comma-separated aliases used for single-symbol prefiltering")
    parser.add_argument("--ticker-profiles-dir", default=None, help="Optional override directory for ticker profile JSON files")
    parser.add_argument("--disable-ticker-profiles", action="store_true", help="Disable ticker profile matching in single-symbol mode")
    parser.add_argument("--disable-single-symbol-fallback-linker", action="store_true", help="Disable fallback to general linker when profile match fails")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cfg = BuildConfig(
        symbols=args.symbol,
        start_date=_date.fromisoformat(args.start),
        end_date=_date.fromisoformat(args.end),
        max_news_rows=args.max_news,
        device=args.device,
        seed=args.seed,
        single_symbol_company_name=args.company_name,
        single_symbol_aliases=[a.strip() for a in args.aliases.split(",")] if args.aliases else None,
        ticker_profiles_dir=Path(args.ticker_profiles_dir) if args.ticker_profiles_dir else None,
        use_ticker_profiles=not args.disable_ticker_profiles,
        single_symbol_fallback_to_linker=not args.disable_single_symbol_fallback_linker,
    )
    if args.out:
        cfg.output_dir = Path(args.out)
    if args.hf_dataset:
        cfg.hf_dataset_name = args.hf_dataset
    if args.hf_subsets is not None:
        cfg.hf_subsets = args.hf_subsets
    if args.local_news_dataset_path:
        cfg.local_news_dataset_path = Path(args.local_news_dataset_path)

    return cfg


def main() -> None:
    cfg = _parse_args()
    build(cfg)


if __name__ == "__main__":
    main()
