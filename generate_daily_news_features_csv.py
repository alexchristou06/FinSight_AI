"""Generate historical daily news-features CSV for a single ticker.

This script mirrors the TSLA HPC workflow used in this repository:
1. Build daily_state_<TICKER>.parquet via dataset_builder.
2. Export [date, ticker, has_news] + all news_* columns to CSV.
3. Validate output structure and coverage.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_builder.build_daily_dataset import build
from dataset_builder.config import BuildConfig


def _repo_root() -> Path:
	return Path(__file__).resolve().parent


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Generate historical daily news-features CSV for one ticker.")
	parser.add_argument("--ticker", required=True, help="Ticker symbol, e.g. TSLA, XOM, BA, WMT")
	parser.add_argument("--company-name", required=True, help="Company name used by single-ticker relevance filtering")
	parser.add_argument("--aliases", default="", help="Optional comma-separated aliases used by single-ticker relevance filtering")
	parser.add_argument("--output", required=True, help="Output CSV path")
	parser.add_argument("--start-date", default="2015-01-01", help="Inclusive start date (YYYY-MM-DD)")
	parser.add_argument("--end-date", default="2025-12-31", help="Inclusive end date (YYYY-MM-DD)")
	parser.add_argument("--out-dir", default=None, help="Builder output directory for parquet/schema/qa")
	parser.add_argument("--device", default="cpu", help="Torch device for feature models")
	parser.add_argument("--local-news-dataset-path", default=None, help="Local Arrow dataset path used in the TSLA HPC workflow")
	parser.add_argument("--ticker-profiles-dir", default=None, help="Optional override directory for ticker profile JSON files")
	parser.add_argument("--disable-ticker-profiles", action="store_true", help="Disable ticker profile matching in single-symbol mode")
	parser.add_argument(
		"--disable-single-symbol-fallback-linker",
		action="store_true",
		help="Disable fallback to general linker when profile match fails",
	)
	parser.add_argument(
		"--local-news-sampling-mode",
		default="random",
		choices=["random", "head"],
		help="How to cap local Arrow datasets when max-news is set (random spreads across the full corpus).",
	)
	parser.add_argument("--max-news", type=int, default=1_000_000, help="Maximum news rows to process")
	parser.add_argument("--market-csv", default=None, help="Optional OHLCV CSV path used to seed data/market/<TICKER>_daily.parquet")
	parser.add_argument(
		"--reference-schema-csv",
		default=None,
		help="Optional reference CSV whose header defines the required output schema",
	)
	return parser.parse_args()


def _ensure_market_cache(repo: Path, ticker: str, market_csv: str | None) -> None:
	market_dir = repo / "data" / "market"
	market_dir.mkdir(parents=True, exist_ok=True)
	parquet_path = market_dir / f"{ticker}_daily.parquet"
	if parquet_path.exists():
		print(f"[INFO] market cache exists: {parquet_path}")
		return

	csv_path = Path(market_csv) if market_csv else (repo / f"{ticker}_daily.csv")
	if not csv_path.exists():
		print(
			f"[WARN] no OHLCV CSV found at {csv_path}; will rely on yfinance/cache fallback for {ticker}",
			file=sys.stderr,
		)
		return

	df = pd.read_csv(csv_path)
	rename = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
	df = df.rename(columns={c: rename[c] for c in df.columns if c in rename})
	if "Date" in df.columns:
		df["Date"] = pd.to_datetime(df["Date"])
		df = df.set_index("Date")
	cols = ["Open", "High", "Low", "Close", "Volume"]
	missing = [c for c in cols if c not in df.columns]
	if missing:
		raise ValueError(f"{csv_path} missing required columns for cache: {missing}")
	df = df[cols].copy()
	df.to_parquet(parquet_path)
	print(f"[INFO] wrote market cache: {parquet_path}")


def _build_sp500_kb() -> None:
	subprocess.run([sys.executable, "-m", "new_news_pipeline.tools.build_sp500_kb"], check=True)


def _align_to_reference_schema(out: pd.DataFrame, reference_schema_path: Path | None) -> pd.DataFrame:
	if not reference_schema_path or not reference_schema_path.exists():
		return out

	ref_cols = list(pd.read_csv(reference_schema_path, nrows=0).columns)
	aligned = out.copy()
	for c in ref_cols:
		if c in aligned.columns:
			continue
		if c == "date":
			aligned[c] = ""
		elif c == "ticker":
			aligned[c] = ""
		elif c == "has_news":
			aligned[c] = 0
		else:
			aligned[c] = 0.0

	aligned = aligned[ref_cols]
	return aligned


def _validate_output(
	out: pd.DataFrame,
	output_path: Path,
	reference_schema_path: Path | None,
	ticker: str,
	company_name: str,
) -> None:
	errors: list[str] = []
	warnings: list[str] = []

	if not output_path.exists():
		errors.append(f"output file missing: {output_path}")
	if len(out) == 0:
		errors.append("output CSV is empty")

	if "date" not in out.columns:
		errors.append("output is missing 'date' column")

	if "ticker" in out.columns:
		unique_tickers = sorted(set(out["ticker"].dropna().astype(str).str.upper()))
		if unique_tickers and unique_tickers != [ticker]:
			errors.append(f"unexpected ticker values in output: {unique_tickers}")

	if reference_schema_path and reference_schema_path.exists():
		ref_cols = list(pd.read_csv(reference_schema_path, nrows=0).columns)
		out_cols = list(out.columns)
		if out_cols != ref_cols:
			errors.append(
				"output columns do not match reference schema "
				f"({reference_schema_path}); got {len(out_cols)} cols vs {len(ref_cols)}"
			)
	elif reference_schema_path:
		warnings.append(f"reference schema CSV not found: {reference_schema_path}")

	article_count = int(out["news_count"].sum()) if "news_count" in out.columns else 0
	news_days = int((out["has_news"] > 0).sum()) if "has_news" in out.columns else 0

	if article_count == 0:
		warnings.append(
			f"no linked articles found for {ticker}/{company_name} in the selected range; "
			"writing structurally valid CSV with no-news rows"
		)

	if "has_news" in out.columns and news_days > 0:
		rows_with_news = out[out["has_news"] > 0]
		check_cols = [
			c
			for c in out.columns
			if c.startswith("news_") and c not in {"news_count", "news_link_count", "news_link_weight_sum"}
		]
		for c in check_cols:
			s = rows_with_news[c]
			if s.isna().all():
				warnings.append(f"feature column all-NaN on news days: {c}")
				continue
			if np.isclose(s.fillna(0.0).to_numpy(dtype=float), 0.0).all():
				warnings.append(f"feature column all-zero on news days: {c}")

	date_min = out["date"].min() if "date" in out.columns and len(out) else "n/a"
	date_max = out["date"].max() if "date" in out.columns and len(out) else "n/a"
	print("[INFO] validation summary")
	print(f"[INFO] rows={len(out):,}")
	print(f"[INFO] linked_article_count={article_count:,}")
	print(f"[INFO] news_days={news_days:,}")
	print(f"[INFO] date_range={date_min} -> {date_max}")
	print(f"[INFO] output_path={output_path}")

	for w in warnings:
		print(f"[WARN] {w}")

	if errors:
		for err in errors:
			print(f"[ERROR] {err}", file=sys.stderr)
		raise SystemExit(1)


def main() -> None:
	args = _parse_args()
	repo = _repo_root()

	ticker = args.ticker.strip().upper()
	aliases = [a.strip() for a in args.aliases.split(",") if a.strip()]
	output_path = Path(args.output)
	if not output_path.is_absolute():
		output_path = repo / output_path

	out_dir = Path(args.out_dir) if args.out_dir else (repo / "outputs" / f"{ticker.lower()}_news_daily_builder")
	if not out_dir.is_absolute():
		out_dir = repo / out_dir

	local_dataset = args.local_news_dataset_path
	if local_dataset is None:
		local_dataset = str(Path("/home") / os.environ.get("USER", "") / "finsight_persist" / "hf_full_train_saved")

	os.environ["FINSIGHT_USE_IMPACT_STUDENT"] = "1"
	os.environ.setdefault("PYTHONUNBUFFERED", "1")

	_ensure_market_cache(repo, ticker=ticker, market_csv=args.market_csv)
	_build_sp500_kb()

	cfg = BuildConfig(
		symbols=[ticker],
		start_date=_date.fromisoformat(args.start_date),
		end_date=_date.fromisoformat(args.end_date),
		output_dir=out_dir,
		device=args.device,
		max_news_rows=args.max_news,
		local_news_dataset_path=Path(local_dataset),
		local_news_sampling_mode=args.local_news_sampling_mode,
		single_symbol_company_name=args.company_name,
		single_symbol_aliases=aliases,
		ticker_profiles_dir=args.ticker_profiles_dir,
		use_ticker_profiles=not args.disable_ticker_profiles,
		single_symbol_fallback_to_linker=not args.disable_single_symbol_fallback_linker,
	)

	parquet_path = build(cfg)
	df = pd.read_parquet(parquet_path)
	news_cols = [c for c in df.columns if c.startswith("news_")]
	base_cols = [c for c in ["date", "ticker", "has_news"] if c in df.columns]
	out = df[base_cols + news_cols].copy()

	if args.reference_schema_csv:
		ref_schema_path = Path(args.reference_schema_csv)
		if not ref_schema_path.is_absolute():
			ref_schema_path = repo / ref_schema_path
	else:
		default_ref = repo / "outputs" / "tesla_daily_news_features.csv"
		ref_schema_path = default_ref if default_ref.exists() else None

	out = _align_to_reference_schema(out, ref_schema_path)

	output_path.parent.mkdir(parents=True, exist_ok=True)
	out.to_csv(output_path, index=False)
	print(f"[INFO] wrote CSV: {output_path}")

	_validate_output(
		out=out,
		output_path=output_path,
		reference_schema_path=ref_schema_path,
		ticker=ticker,
		company_name=args.company_name,
	)


if __name__ == "__main__":
	main()
