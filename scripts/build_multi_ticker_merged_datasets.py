from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from numerical_features.feature_builder import build_features
from straddle_rl_3.data import prepare_datasets


TICKER_CONFIG = {
    "TSLA": {
        "ohlcv": Path("TSLA_daily.csv"),
        "news": Path("outputs/tesla_daily_news_features.csv"),
    },
    "BA": {
        "ohlcv": None,
        "news": Path("outputs/ba_features.csv"),
    },
    "WMT": {
        "ohlcv": None,
        "news": Path("outputs/wmt_features.csv"),
    },
    "XOM": {
        "ohlcv": None,
        "news": Path("outputs/xom_features.csv"),
    },
}

REQUIRED_RL_COLUMNS = ["Date", "open", "high", "low", "close", "volume"]


def normalize_ohlcv_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [str(col[0]) for col in frame.columns]
    rename = {
        "date": "Date",
        "Open": "Open",
        "High": "High",
        "Low": "Low",
        "Close": "Close",
        "Volume": "Volume",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
    }
    frame = frame.rename(columns={col: rename[col] for col in frame.columns if col in rename})
    if "Date" not in frame.columns:
        frame = frame.reset_index()
        frame = frame.rename(columns={frame.columns[0]: "Date"})
    frame["Date"] = pd.to_datetime(frame["Date"]).dt.tz_localize(None)
    return frame[["Date", "Open", "High", "Low", "Close", "Volume"]].sort_values("Date")


def fetch_yahoo_ohlcv(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("yfinance is required to fetch missing OHLCV data.") from exc

    data = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if data is None or data.empty:
        raise ValueError(f"No OHLCV data returned for {ticker}.")
    return normalize_ohlcv_columns(data)


def load_or_fetch_ohlcv(
    ticker: str,
    news: pd.DataFrame,
    configured_path: Path | None,
    output_dir: Path,
) -> pd.DataFrame:
    if configured_path is not None and configured_path.exists():
        return normalize_ohlcv_columns(pd.read_csv(configured_path))

    min_news_date = pd.to_datetime(news["date"]).min()
    max_news_date = pd.to_datetime(news["date"]).max()
    # Warm up rolling indicators before the first news date.
    fetch_start = min_news_date - timedelta(days=450)
    ohlcv = fetch_yahoo_ohlcv(ticker, fetch_start, max_news_date)
    ohlcv_path = output_dir / f"{ticker.lower()}_ohlcv.csv"
    ohlcv.to_csv(ohlcv_path, index=False)
    return ohlcv


def build_numerical_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    canonical = ohlcv.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    )
    features_input = canonical.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]]
    features = build_features(features_input.copy())
    features = features.reset_index().rename(columns={"index": "Date"})
    features["Date"] = pd.to_datetime(features["Date"])
    return features


def merge_ticker(ticker: str, output_dir: Path) -> dict[str, object]:
    config = TICKER_CONFIG[ticker]
    news_path = Path(config["news"])
    if not news_path.exists():
        raise FileNotFoundError(f"Missing news feature file for {ticker}: {news_path}")

    news = pd.read_csv(news_path)
    news["date"] = pd.to_datetime(news["date"])
    ohlcv = load_or_fetch_ohlcv(ticker, news, config["ohlcv"], output_dir)

    numerical = build_numerical_features(ohlcv)
    news_merge = news.rename(columns={"date": "Date"}).drop(columns=["ticker"], errors="ignore")

    merged = numerical.merge(news_merge, on="Date", how="inner").sort_values("Date").reset_index(drop=True)
    ohlcv_rl = ohlcv.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    rl_ready = ohlcv_rl.merge(merged, on="Date", how="inner").sort_values("Date").reset_index(drop=True)
    numeric_columns = rl_ready.select_dtypes(include=[np.number]).columns
    rl_ready[numeric_columns] = rl_ready[numeric_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    output_dir.mkdir(parents=True, exist_ok=True)
    numerical_path = output_dir / f"{ticker.lower()}_financial_features.csv"
    merged_path = output_dir / f"{ticker.lower()}_merged_features.csv"
    rl_path = output_dir / f"{ticker.lower()}_merged_features_rl.csv"
    numerical.to_csv(numerical_path, index=False)
    merged.to_csv(merged_path, index=False)
    rl_ready.to_csv(rl_path, index=False)

    return {
        "ticker": ticker,
        "ohlcv_rows": len(ohlcv),
        "news_rows": len(news),
        "financial_rows": len(numerical),
        "merged_rows": len(merged),
        "rl_rows": len(rl_ready),
        "rl_columns": len(rl_ready.columns),
        "rl_path": rl_path,
        "numerical_path": numerical_path,
        "merged_path": merged_path,
        "date_min": str(rl_ready["Date"].min().date()) if not rl_ready.empty else None,
        "date_max": str(rl_ready["Date"].max().date()) if not rl_ready.empty else None,
    }


def sanity_check(output_dir: Path, reference_path: Path) -> list[str]:
    messages: list[str] = []
    reference = pd.read_csv(reference_path, nrows=5)
    reference_columns = reference.columns.tolist()

    for ticker in TICKER_CONFIG:
        path = output_dir / f"{ticker.lower()}_merged_features_rl.csv"
        frame = pd.read_csv(path)
        missing = [column for column in REQUIRED_RL_COLUMNS if column not in frame.columns]
        extra_schema = frame.columns.tolist() != reference_columns
        numeric = frame.select_dtypes(include=[np.number])
        nan_count = int(numeric.isna().sum().sum())
        inf_count = int(np.isinf(numeric.to_numpy()).sum())
        try:
            prepared = prepare_datasets(path)
            split_sizes = {name: len(split.market_frame) for name, split in prepared.splits.items()}
            loader_msg = f"loader_ok split_sizes={split_sizes}"
        except Exception as exc:
            loader_msg = f"loader_failed error={exc}"
        messages.append(
            " | ".join(
                [
                    ticker,
                    f"rows={len(frame)}",
                    f"cols={len(frame.columns)}",
                    f"missing_required={missing}",
                    f"same_columns_as_reference={not extra_schema}",
                    f"numeric_nan={nan_count}",
                    f"numeric_inf={inf_count}",
                    loader_msg,
                ]
            )
        )
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(description="Build merged financial+news RL datasets for TSLA, BA, WMT, and XOM.")
    parser.add_argument("--output-dir", default="outputs/multi_ticker_merged")
    parser.add_argument("--reference-rl-csv", default="outputs/tesla_merged_features_rl.csv")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    summaries = [merge_ticker(ticker, output_dir) for ticker in TICKER_CONFIG]
    report_lines = ["MULTI-TICKER MERGED DATASET REPORT", ""]
    for summary in summaries:
        report_lines.append(
            f"{summary['ticker']}: rl_rows={summary['rl_rows']}, rl_columns={summary['rl_columns']}, "
            f"dates={summary['date_min']}..{summary['date_max']}, path={summary['rl_path']}"
        )
    report_lines.extend(["", "SANITY CHECKS:"])
    report_lines.extend(sanity_check(output_dir, Path(args.reference_rl_csv)))

    report_path = output_dir / "build_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print("\n".join(report_lines))
    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
