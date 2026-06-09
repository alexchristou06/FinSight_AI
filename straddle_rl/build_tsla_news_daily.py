from __future__ import annotations

import argparse
import re
import sys
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

try:
    from zoneinfo import ZoneInfo
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Python 3.9+ with zoneinfo support is required.") from exc


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


TESLA_PREFILTER_PATTERN = r"(?:\btesla\b|\btsla\b|\btesla\s+motors\b|\belon\s+musk\b|\bmusk\b|\bgigafactory\b|\bmodel\s+3\b|\bmodel\s+y\b|\bmodel\s+s\b|\bmodel\s+x\b|\bcybertruck\b|\broadster\b|\btesla\s+semi\b|\bsemi\s+truck\b|\bsupercharger\b|\bautopilot\b|\bfull\s+self-driving\b|\bfsd\b|\brobotaxi\b|\boptimus\b|\bdojo\b|\b4680\b)"


BROAD_EV_PREFILTER_PATTERN = r"(?:\belectric\s+vehicle\b|\belectric\s+vehicles\b|\belectric\s+car\b|\belectric\s+cars\b|\bev\b|\bevs\b|\bbattery\b|\bbattery\s+cell\b|\bbattery\s+cells\b|\bcharging\b|\bcharging\s+network\b|\bautonomous\s+driving\b|\bself-driving\b|\blithium\b)"


@dataclass
class CandidateArticle:
    timestamp_utc: pd.Timestamp
    original_timestamp: str
    source: str
    text: str
    assigned_trading_day: pd.Timestamp


@dataclass
class DailyAccumulator:
    count: int = 0
    sentiment_sum: float = 0.0
    sentiment_sumsq: float = 0.0
    impact_sum: float = 0.0
    impact_max: float = float("-inf")
    novelty_sum: float = 0.0
    novelty_max: float = float("-inf")
    horizon_sum: float = 0.0
    trust_sum: float = 0.0

    def update(self, sentiment: float, impact: float, novelty: float, horizon: float, trust: float) -> None:
        self.count += 1
        self.sentiment_sum += sentiment
        self.sentiment_sumsq += sentiment * sentiment
        self.impact_sum += impact
        self.impact_max = max(self.impact_max, impact)
        self.novelty_sum += novelty
        self.novelty_max = max(self.novelty_max, novelty)
        self.horizon_sum += horizon
        self.trust_sum += trust


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build daily TSLA news features aligned to TSLA trading dates.")
    parser.add_argument("--dataset-path", required=True, help="Path to Hugging Face dataset saved via load_from_disk().")
    parser.add_argument(
        "--dataset-format",
        default="hf_disk",
        choices=["hf_disk"],
        help="Input dataset format. Currently supports: hf_disk",
    )
    parser.add_argument("--tsla-daily-path", default="TSLA_daily.csv", help="Path to TSLA daily CSV.")
    parser.add_argument("--output-path", default="artifacts/tsla_news_daily.csv", help="Output CSV path.")
    parser.add_argument("--start-date", default=None, help="Optional inclusive start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", default=None, help="Optional inclusive end date (YYYY-MM-DD).")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of raw rows to inspect (0 = no limit).")
    parser.add_argument("--timezone", default="America/New_York", help="Timezone for market-close assignment.")
    parser.add_argument("--market-close-hour", type=int, default=16, help="Market close hour in local timezone.")
    parser.add_argument(
        "--prefilter-tesla-regex",
        type=int,
        default=1,
        choices=[0, 1],
        help="Whether to run cheap Tesla regex prefilter before heavy pipeline.",
    )
    parser.add_argument("--recall-mode", default="max", choices=["strict", "max"], help="Recall mode: strict (TSLA link only) or max (regex + link).")
    parser.add_argument("--linker-top-k", type=int, default=50, help="Top-k candidates for ticker linker (higher = more recall).")
    parser.add_argument("--fuzzy-threshold", type=float, default=0.4, help="Fuzzy match threshold for ticker linker (lower = more recall).")
    parser.add_argument("--sim-threshold", type=float, default=0.05, help="Similarity threshold for ticker linker (lower = more recall).")
    parser.add_argument("--accept-broad-ev-regex", type=int, default=1, choices=[0, 1], help="Accept articles matching broad EV regex.")
    parser.add_argument("--accept-direct-regex-without-tsla-link", type=int, default=1, choices=[0, 1], help="Accept articles matching direct Tesla regex even without TSLA link.")
    parser.add_argument("--verbose", action="store_true", help="Print extra diagnostics and sample accepted articles.")
    return parser.parse_args()


def _pick_split(ds_obj: Any) -> Any:
    """Return a concrete dataset split from a Dataset or DatasetDict."""
    if hasattr(ds_obj, "column_names"):
        return ds_obj

    if hasattr(ds_obj, "keys"):
        keys = list(ds_obj.keys())
        if not keys:
            raise ValueError("DatasetDict has no splits.")
        if "train" in ds_obj:
            return ds_obj["train"]
        first_key = keys[0]
        print(f"[WARN] No 'train' split found; using split '{first_key}'.")
        return ds_obj[first_key]

    raise TypeError("Unsupported dataset object type from load_from_disk().")


def _choose_column(columns: list[str], exact_priority: list[str], fuzzy_tokens: list[str], label: str) -> str | None:
    lower_map = {c.lower(): c for c in columns}
    for name in exact_priority:
        if name in lower_map:
            return lower_map[name]

    fuzzy_matches = [c for c in columns if any(token in c.lower() for token in fuzzy_tokens)]
    if len(fuzzy_matches) == 1:
        return fuzzy_matches[0]
    if len(fuzzy_matches) > 1:
        raise ValueError(
            f"Ambiguous {label} column candidates: {fuzzy_matches}. "
            f"Please normalize dataset schema or extend script mapping explicitly."
        )
    return None


def detect_schema(dataset_split: Any) -> dict[str, str | None]:
    columns = list(dataset_split.column_names)
    if not columns:
        raise ValueError("Dataset has no columns.")

    timestamp_col = _choose_column(
        columns,
        exact_priority=["timestamp", "published_at", "datetime", "date", "created_at", "time"],
        fuzzy_tokens=["timestamp", "publish", "date", "time", "created"],
        label="timestamp",
    )
    if timestamp_col is None:
        raise ValueError(f"Could not detect timestamp column from dataset columns: {columns}")

    text_col = _choose_column(
        columns,
        exact_priority=["text", "content", "body", "article", "article_text"],
        fuzzy_tokens=["text", "content", "body", "article"],
        label="text/body",
    )
    title_col = _choose_column(
        columns,
        exact_priority=["title", "headline", "news_title"],
        fuzzy_tokens=["title", "headline"],
        label="title/headline",
    )
    source_col = _choose_column(
        columns,
        exact_priority=["source", "publisher", "domain", "site"],
        fuzzy_tokens=["source", "publisher", "domain", "site", "outlet"],
        label="source",
    )

    if text_col is None and title_col is None:
        raise ValueError(
            "Could not detect text/title columns. Expected one of text/content/body/article/title/headline variants."
        )

    return {
        "timestamp_col": timestamp_col,
        "text_col": text_col,
        "title_col": title_col,
        "source_col": source_col,
    }


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def build_article_text(row: dict[str, Any], text_col: str | None, title_col: str | None) -> str:
    text_part = _safe_text(row.get(text_col, "")) if text_col else ""
    title_part = _safe_text(row.get(title_col, "")) if title_col else ""

    if text_part and title_part:
        if text_part == title_part:
            return text_part
        return f"{title_part}\n\n{text_part}"
    if text_part:
        return text_part
    return title_part


def load_trading_days(tsla_daily_path: str, start_date: str | None, end_date: str | None) -> list[pd.Timestamp]:
    frame = pd.read_csv(tsla_daily_path)
    frame.columns = [c.strip().lower() for c in frame.columns]
    if "date" not in frame.columns:
        raise ValueError(f"{tsla_daily_path} must contain a Date column.")

    dates = pd.to_datetime(frame["date"], errors="coerce").dropna().dt.normalize()
    unique_dates = sorted(pd.Series(dates.unique()).tolist())

    if start_date:
        start_ts = pd.Timestamp(start_date).normalize()
        unique_dates = [d for d in unique_dates if d >= start_ts]
    if end_date:
        end_ts = pd.Timestamp(end_date).normalize()
        unique_dates = [d for d in unique_dates if d <= end_ts]

    if not unique_dates:
        raise ValueError("No trading dates available after applying optional date filters.")
    return unique_dates


def next_trading_day(trading_days: list[pd.Timestamp], date_local: pd.Timestamp, strictly_after: bool) -> pd.Timestamp | None:
    target = date_local.normalize()
    idx = bisect_right(trading_days, target) if strictly_after else bisect_left(trading_days, target)
    if idx >= len(trading_days):
        return None
    return trading_days[idx]


def assign_trading_day(
    timestamp_utc: pd.Timestamp,
    trading_days: list[pd.Timestamp],
    local_tz: ZoneInfo,
    market_close_hour: int,
) -> pd.Timestamp | None:
    local_ts = timestamp_utc.tz_convert(local_tz)
    # Convert to naive local calendar day so it can be compared against
    # the tz-naive trading-day index loaded from TSLA_daily.csv.
    local_date = local_ts.tz_localize(None).normalize()
    hour = int(local_ts.hour)

    if local_date in set(trading_days):
        if hour < market_close_hour:
            return local_date
        return next_trading_day(trading_days, local_date, strictly_after=True)

    return next_trading_day(trading_days, local_date, strictly_after=False)


def build_output_frame(trading_days: list[pd.Timestamp], stats: dict[pd.Timestamp, DailyAccumulator]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for day in trading_days:
        acc = stats.get(day)
        if acc is None or acc.count == 0:
            rows.append(
                {
                    "date": day.date().isoformat(),
                    "tsla_news_count": 0,
                    "tsla_sentiment_mean": np.nan,
                    "tsla_sentiment_std": np.nan,
                    "tsla_impact_mean": np.nan,
                    "tsla_impact_max": np.nan,
                    "tsla_novelty_mean": np.nan,
                    "tsla_novelty_max": np.nan,
                    "tsla_horizon_mean": np.nan,
                    "tsla_trust_mean": np.nan,
                }
            )
            continue

        sentiment_mean = acc.sentiment_sum / acc.count
        sentiment_std = np.nan
        if acc.count >= 2:
            variance = max((acc.sentiment_sumsq - (acc.sentiment_sum * acc.sentiment_sum) / acc.count) / (acc.count - 1), 0.0)
            sentiment_std = float(np.sqrt(variance))

        rows.append(
            {
                "date": day.date().isoformat(),
                "tsla_news_count": int(acc.count),
                "tsla_sentiment_mean": float(sentiment_mean),
                "tsla_sentiment_std": sentiment_std,
                "tsla_impact_mean": float(acc.impact_sum / acc.count),
                "tsla_impact_max": float(acc.impact_max),
                "tsla_novelty_mean": float(acc.novelty_sum / acc.count),
                "tsla_novelty_max": float(acc.novelty_max),
                "tsla_horizon_mean": float(acc.horizon_sum / acc.count),
                "tsla_trust_mean": float(acc.trust_sum / acc.count),
            }
        )

    return pd.DataFrame(rows)


def print_summary(
    output_df: pd.DataFrame,
    raw_seen: int,
    prefilter_passed: int,
    parsed_ok: int,
    skipped_bad_timestamp: int,
    tsla_linked: int,
    regex_accepted: int,
    total_accepted: int,
    first_accepted_ts: pd.Timestamp | None,
    last_accepted_ts: pd.Timestamp | None,
) -> None:
    trading_days_total = len(output_df)
    trading_days_nonzero = int((output_df["tsla_news_count"] > 0).sum())
    sparsity = (trading_days_total - trading_days_nonzero) / trading_days_total if trading_days_total > 0 else 0.0
    coverage = trading_days_nonzero / trading_days_total if trading_days_total > 0 else 0.0

    print("\n=== Build Summary ===")
    print(f"total raw articles seen: {raw_seen:,}")
    print(f"raw articles passing cheap prefilter: {prefilter_passed:,}")
    print(f"articles successfully parsed: {parsed_ok:,}")
    print(f"articles skipped due to bad timestamp: {skipped_bad_timestamp:,}")
    print(f"articles accepted via explicit TSLA link: {tsla_linked:,}")
    print(f"articles accepted via regex (fallback): {regex_accepted:,}")
    print(f"articles accepted total: {total_accepted:,}")
    print(f"first accepted article timestamp: {str(first_accepted_ts) if first_accepted_ts is not None else 'None'}")
    print(f"last accepted article timestamp: {str(last_accepted_ts) if last_accepted_ts is not None else 'None'}")
    print(f"number of trading days in final output: {trading_days_total:,}")
    print(f"number of trading days with at least 1 TSLA article: {trading_days_nonzero:,}")
    print(f"sparsity (days with 0 articles): {sparsity:.1%}")
    print(f"coverage (days with >=1 articles): {coverage:.1%}")
    print("NaN counts per output column:")
    for column, nan_count in output_df.isna().sum().items():
        print(f"  {column}: {int(nan_count):,}")


def main() -> None:
    args = parse_args()

    local_tz = ZoneInfo(args.timezone)
    prefilter_re = re.compile(TESLA_PREFILTER_PATTERN, flags=re.IGNORECASE)

    trading_days = load_trading_days(args.tsla_daily_path, args.start_date, args.end_date)
    trading_day_set = set(trading_days)

    from datasets import load_from_disk  # type: ignore

    ds_obj = load_from_disk(args.dataset_path)
    dataset = _pick_split(ds_obj)
    schema = detect_schema(dataset)

    if args.verbose:
        print("Detected dataset schema:")
        print(schema)
        print(f"Using timezone={args.timezone}, market_close_hour={args.market_close_hour}")
        print(f"Trading days loaded: {len(trading_days):,} ({trading_days[0].date()} -> {trading_days[-1].date()})")

    raw_seen = 0
    prefilter_passed = 0
    parsed_ok = 0
    skipped_bad_timestamp = 0
    skipped_out_of_range = 0

    candidates: list[CandidateArticle] = []

    for row in dataset:
        raw_seen += 1
        if args.limit > 0 and raw_seen > args.limit:
            break

        text = build_article_text(row, schema["text_col"], schema["title_col"])
        if not text:
            continue

        if args.prefilter_tesla_regex == 1 and prefilter_re.search(text) is None:
            continue
        prefilter_passed += 1

        raw_ts = _safe_text(row.get(schema["timestamp_col"], ""))
        parsed_ts = pd.to_datetime(raw_ts, utc=True, errors="coerce")
        if pd.isna(parsed_ts):
            skipped_bad_timestamp += 1
            continue

        parsed_ok += 1
        assigned_day = assign_trading_day(
            parsed_ts,
            trading_days=trading_days,
            local_tz=local_tz,
            market_close_hour=args.market_close_hour,
        )
        if assigned_day is None or assigned_day not in trading_day_set:
            skipped_out_of_range += 1
            continue

        source = ""
        if schema["source_col"]:
            source = _safe_text(row.get(schema["source_col"], ""))

        candidates.append(
            CandidateArticle(
                timestamp_utc=parsed_ts,
                original_timestamp=raw_ts,
                source=source,
                text=text,
                assigned_trading_day=assigned_day,
            )
        )

    candidates.sort(key=lambda item: item.timestamp_utc)

    # Build pipeline with configurable linker for max recall
    from new_news_pipeline.backbone import HuggingFaceBackbone, DummyBackbone
    from new_news_pipeline.features.sentiment_models import FinBertSentimentModelV2, DummySentimentModel
    from new_news_pipeline.features.impact_model import make_impact_model
    from new_news_pipeline.features.novelty import NoveltyEngine
    from new_news_pipeline.config import ArticleEncoderConfig
    from new_news_pipeline.article_encoder import ArticleEncoder
    from new_news_pipeline.features.ticker_linker_v2 import TickerLinkerV2, TickerLinkerV2Config
    from new_news_pipeline.pipeline import NewsPipeline
    import os

    # Backbone
    try:
        backbone = HuggingFaceBackbone("sentence-transformers/all-MiniLM-L6-v2", pooling="mean", device="cpu")
    except Exception:
        backbone = DummyBackbone(d_model=32)

    # Sentiment
    try:
        sentiment_model = FinBertSentimentModelV2(device="cpu")
    except Exception:
        sentiment_model = DummySentimentModel()

    # Impact
    _use_student = os.environ.get("FINSIGHT_USE_IMPACT_STUDENT", "") == "1"
    _ckpt_override = os.environ.get("FINSIGHT_IMPACT_CKPT")
    _device = os.environ.get("FINSIGHT_DEVICE", "cpu")
    impact_model = make_impact_model(use_student=_use_student, checkpoint_path=_ckpt_override, device=_device)

    # Horizon Model: Use trained model if available, otherwise fall back to heuristic
    _use_trained_horizon = os.environ.get("FINSIGHT_USE_TRAINED_HORIZON", "") == "1"
    if _use_trained_horizon:
        try:
            from new_news_pipeline.features.horizon_model import TrainedHorizonModel
            horizon_model = TrainedHorizonModel()
            if args.verbose:
                print("✓ Using trained Horizon model")
        except (ImportError, FileNotFoundError) as e:
            print(f"⚠ Failed to load trained Horizon model: {e}")
            print("  Falling back to heuristic model")
            from new_news_pipeline.features.horizon_model import HeuristicHorizonModel
            horizon_model = HeuristicHorizonModel()
    else:
        from new_news_pipeline.features.horizon_model import HeuristicHorizonModel
        horizon_model = HeuristicHorizonModel()
    
    # Trust Model: Use trained model if available, otherwise fall back to simple model
    _use_trained_trust = os.environ.get("FINSIGHT_USE_TRAINED_TRUST", "") == "1"
    if _use_trained_trust:
        try:
            from new_news_pipeline.features.trust_model import TrainedTrustModel
            trust_model = TrainedTrustModel()
            if args.verbose:
                print("✓ Using trained Trust model")
        except (ImportError, FileNotFoundError) as e:
            print(f"⚠ Failed to load trained Trust model: {e}")
            print("  Falling back to simple heuristic model")
            from new_news_pipeline.features.trust_model import SimpleTrustModel
            trust_model = SimpleTrustModel()
    else:
        from new_news_pipeline.features.trust_model import SimpleTrustModel
        trust_model = SimpleTrustModel()
    
    novelty_engine = NoveltyEngine()

    # Loosen linker for max recall
    kb_path = Path(__file__).resolve().parents[1] / "new_news_pipeline" / "assets" / "sp500_ticker_kb.json"
    if kb_path.exists():
        linker_cfg = TickerLinkerV2Config(
            top_k=args.linker_top_k,
            sim_threshold=args.sim_threshold,
            fuzzy_threshold=args.fuzzy_threshold,
            use_embeddings=True
        )
        ticker_linker = TickerLinkerV2(backbone=backbone, config=linker_cfg, kb_path=kb_path)
    else:
        from new_news_pipeline.features.ticker_linker import TickerLinker, TickerLinkerConfig
        universe = ["AAPL", "MSFT", "GOOG", "TSLA", "XOM"]
        descriptions = {
            "AAPL": "Apple consumer electronics and services company",
            "MSFT": "Microsoft enterprise software and cloud provider",
            "GOOG": "Google search ads AI cloud services",
            "TSLA": "Tesla electric vehicles batteries autonomy",
            "XOM": "ExxonMobil energy oil gas petrochemicals",
        }
        linker_cfg = TickerLinkerConfig(universe=universe, top_k=args.linker_top_k, sim_threshold=args.sim_threshold)
        ticker_linker = TickerLinker(backbone=backbone, ticker_descriptions=descriptions, config=linker_cfg)

    enc_cfg = ArticleEncoderConfig(
        backbone=backbone,
        sentiment_model=sentiment_model,
        impact_model=impact_model,
        horizon_model=horizon_model,
        trust_model=trust_model,
        novelty_engine=novelty_engine,
    )
    article_encoder = ArticleEncoder(config=enc_cfg)
    pipeline = NewsPipeline(ticker_linker=ticker_linker, article_encoder=article_encoder)

    # Compile regexes for acceptance
    direct_tesla_re = re.compile(TESLA_PREFILTER_PATTERN, flags=re.IGNORECASE)
    broad_ev_re = re.compile(BROAD_EV_PREFILTER_PATTERN, flags=re.IGNORECASE)

    stats: dict[pd.Timestamp, DailyAccumulator] = {}
    tsla_linked = 0
    regex_accepted = 0
    total_accepted = 0
    first_accepted_ts: pd.Timestamp | None = None
    last_accepted_ts: pd.Timestamp | None = None
    accepted_samples: list[dict[str, str]] = []

    for idx, item in enumerate(candidates, start=1):
        features_by_ticker = pipeline.process_raw_text(
            text=item.text,
            timestamp=item.timestamp_utc.to_pydatetime(),
            source=item.source or "unknown",
            news_type="article",
        )

        # Max recall acceptance logic
        direct_match = direct_tesla_re.search(item.text) is not None
        broad_match = broad_ev_re.search(item.text) is not None if args.accept_broad_ev_regex else False
        tsla_explicitly_linked = "TSLA" in features_by_ticker

        accept = tsla_explicitly_linked or (args.recall_mode == "max" and (
            (direct_match and args.accept_direct_regex_without_tsla_link) or broad_match
        ))

        if not accept:
            continue

        total_accepted += 1
        if tsla_explicitly_linked:
            tsla_linked += 1
            tsla_feats = features_by_ticker["TSLA"]
        else:
            regex_accepted += 1
            # Fallback: force encode features for TSLA even if not linked
            # This provides features for TSLA based on the article content
            from new_news_pipeline.data_models import NewsItem
            news_item = NewsItem(
                asset_id="TSLA",
                timestamp=item.timestamp_utc.to_pydatetime(),
                text=item.text,
                source=item.source or "unknown",
                news_type="article",
            )
            tsla_feats = article_encoder.encode_item(news_item)
            # Preserve linked tickers for diagnostics
            tsla_feats.tickers_linked = list(features_by_ticker.keys())

        if first_accepted_ts is None:
            first_accepted_ts = item.timestamp_utc
        last_accepted_ts = item.timestamp_utc

        acc = stats.get(item.assigned_trading_day)
        if acc is None:
            acc = DailyAccumulator()
            stats[item.assigned_trading_day] = acc
        acc.update(
            sentiment=float(tsla_feats.sentiment),
            impact=float(tsla_feats.impact),
            novelty=float(tsla_feats.novelty),
            horizon=float(tsla_feats.horizon),
            trust=float(tsla_feats.trust),
        )

        if args.verbose and len(accepted_samples) < 5:
            snippet = " ".join(item.text.split())[:160]
            linked = tsla_feats.tickers_linked if tsla_feats.tickers_linked is not None else []
            reason = "tsla_link" if tsla_explicitly_linked else ("direct_regex" if direct_match else "broad_ev_regex")
            accepted_samples.append(
                {
                    "reason": reason,
                    "snippet": snippet,
                    "original_timestamp": item.original_timestamp,
                    "assigned_day": item.assigned_trading_day.date().isoformat(),
                    "linked_tickers": str(linked),
                }
            )

        if args.verbose and idx % 500 == 0:
            print(f"Processed {idx:,}/{len(candidates):,} prefiltered candidates... accepted so far: {total_accepted:,} (linked: {tsla_linked:,}, regex: {regex_accepted:,})")

    output_df = build_output_frame(trading_days, stats)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)

    if args.verbose:
        print("\nAccepted sample articles:")
        if not accepted_samples:
            print("  (none)")
        for i, sample in enumerate(accepted_samples, start=1):
            print(f"  [{i}] snippet={sample['snippet']}")
            print(f"      original_timestamp={sample['original_timestamp']}")
            print(f"      assigned_trading_day={sample['assigned_day']}")
            print(f"      linked_tickers={sample['linked_tickers']}")

    print_summary(
        output_df=output_df,
        raw_seen=raw_seen,
        prefilter_passed=prefilter_passed,
        parsed_ok=parsed_ok,
        skipped_bad_timestamp=skipped_bad_timestamp,
        tsla_linked=tsla_linked,
        regex_accepted=regex_accepted,
        total_accepted=total_accepted,
        first_accepted_ts=first_accepted_ts,
        last_accepted_ts=last_accepted_ts,
    )
    print(f"articles skipped due to out-of-range/next-day overflow: {skipped_out_of_range:,}")
    print(f"saved output: {output_path}")


if __name__ == "__main__":
    main()