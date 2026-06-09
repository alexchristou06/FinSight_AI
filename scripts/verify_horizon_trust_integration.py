"""Verify trained horizon/trust model integration."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify horizon/trust trained artifacts.")
    parser.add_argument(
        "--labels",
        default="data/labels/article_horizon_trust_labels.jsonl",
        help="Consolidated label JSONL.",
    )
    parser.add_argument(
        "--articles-csv",
        default="data/labels/real_news_labeling_sample.csv",
        help="CSV with article text/metadata.",
    )
    parser.add_argument(
        "--models-dir",
        default="models/news",
        help="Directory containing horizon_model.joblib and trust_model.joblib.",
    )
    parser.add_argument("--n", type=int, default=8, help="Number of sample articles to print.")
    return parser


def _repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else REPO_ROOT / path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_samples(labels_path: Path, articles_csv: Path, n: int) -> pd.DataFrame:
    labels = pd.DataFrame(_read_jsonl(labels_path))
    articles = pd.read_csv(articles_csv, dtype=str).fillna("")
    df = labels.merge(articles, on="article_id", how="inner")
    if df.empty:
        raise ValueError("Could not join labels to articles for verification")
    return df.head(n).copy()


def _smoke_test_aggregation() -> list[str]:
    from dataset_builder.news_features import aggregate_daily

    rows = pd.DataFrame(
        [
            {
                "effective_date": "2024-01-02",
                "ticker": "AAPL",
                "link_confidence": 1.0,
                "sentiment": 0.1,
                "sentiment_neg": 0.2,
                "sentiment_neu": 0.5,
                "sentiment_pos": 0.3,
                "impact": 0.4,
                "impact_conf": 0.7,
                "novelty": 0.2,
                "horizon": 0.5,
                "trust": 1.0,
                "length_tokens": 20.0,
            },
            {
                "effective_date": "2024-01-02",
                "ticker": "AAPL",
                "link_confidence": 0.5,
                "sentiment": -0.2,
                "sentiment_neg": 0.5,
                "sentiment_neu": 0.4,
                "sentiment_pos": 0.1,
                "impact": 0.8,
                "impact_conf": 0.8,
                "novelty": 0.3,
                "horizon": 1.0,
                "trust": 0.5,
                "length_tokens": 30.0,
            },
        ]
    )
    out = aggregate_daily(rows)
    required = {
        "date",
        "ticker",
        "news_horizon_mean",
        "news_horizon_std",
        "news_trust_mean",
        "news_trust_std",
        "news_sentiment_mean",
        "news_impact_mean",
    }
    missing = required - set(out.columns)
    if missing:
        raise AssertionError(f"Aggregation schema missing columns: {sorted(missing)}")
    return sorted(out.columns)


def _smoke_test_fallback() -> None:
    from new_news_pipeline.features.horizon_model import SupervisedHorizonModel
    from new_news_pipeline.features.trust_model import SimpleTrustModel

    missing_dir = REPO_ROOT / "models" / "news" / "__missing_for_verify__"
    dummy_emb = np.zeros(1, dtype=np.float32)
    horizon = SupervisedHorizonModel(model_path=missing_dir / "horizon_model.joblib")
    trust = SimpleTrustModel(model_path=missing_dir / "trust_model.joblib")
    if horizon.model_available or trust.model_available:
        raise AssertionError("Fallback smoke test unexpectedly loaded a trained model")

    h = horizon.predict_details("Short headline", dummy_emb, source="Unknown")
    t = trust.predict_details("Unknown", "Short headline", dummy_emb)
    if h["model_used"] != "heuristic" or t["model_used"] != "heuristic":
        raise AssertionError("Fallback smoke test did not use heuristic paths")
    if not (0.0 <= h["value"] <= 1.0 and 0.0 <= t["value"] <= 1.0):
        raise AssertionError("Fallback values are outside [0, 1]")


def _smoke_test_article_encoder(horizon_model: Any, trust_model: Any) -> None:
    from new_news_pipeline.article_encoder import ArticleEncoder
    from new_news_pipeline.backbone import DummyBackbone
    from new_news_pipeline.config import ArticleEncoderConfig
    from new_news_pipeline.data_models import NewsItem
    from new_news_pipeline.features.impact_model import HeuristicImpactModel
    from new_news_pipeline.features.novelty import NoveltyEngine
    from new_news_pipeline.features.sentiment_models import DummySentimentModel

    backbone = DummyBackbone(d_model=8)
    encoder = ArticleEncoder(
        ArticleEncoderConfig(
            backbone=backbone,
            sentiment_model=DummySentimentModel(),
            impact_model=HeuristicImpactModel(),
            horizon_model=horizon_model,
            trust_model=trust_model,
            novelty_engine=NoveltyEngine(),
        )
    )
    item = NewsItem(
        asset_id="AAPL",
        timestamp=datetime(2024, 1, 2),
        text="Apple reports stronger revenue and raises its outlook.",
        source="Reuters",
        news_type="headline",
    )
    features = encoder.encode_item(item)
    if not (0.0 <= features.horizon <= 1.0 and 0.0 <= features.trust <= 1.0):
        raise AssertionError("ArticleEncoder horizon/trust outputs are outside [0, 1]")


def main() -> None:
    args = _build_parser().parse_args()
    labels_path = _repo_path(args.labels)
    articles_csv = _repo_path(args.articles_csv)
    models_dir = _repo_path(args.models_dir)

    horizon_path = models_dir / "horizon_model.joblib"
    trust_path = models_dir / "trust_model.joblib"
    missing_artifacts = [
        str(path) for path in (horizon_path, trust_path) if not path.exists()
    ]
    if missing_artifacts:
        raise FileNotFoundError(
            "Missing trained artifacts: "
            + ", ".join(missing_artifacts)
            + ". Run scripts/train_horizon_trust_models.py first."
        )

    from new_news_pipeline.features.horizon_model import SupervisedHorizonModel
    from new_news_pipeline.features.trust_model import SimpleTrustModel

    horizon_model = SupervisedHorizonModel(model_path=horizon_path)
    trust_model = SimpleTrustModel(model_path=trust_path)

    print(f"Horizon artifact exists: {horizon_path.exists()} ({horizon_path})")
    print(f"Trust artifact exists: {trust_path.exists()} ({trust_path})")
    print(f"Horizon model active: {horizon_model.is_active}")
    print(f"Trust model active: {trust_model.is_active}")
    if not horizon_model.is_active or not trust_model.is_active:
        raise RuntimeError("At least one trained model did not load; fallback is active.")

    samples = _load_samples(labels_path, articles_csv, args.n)
    dummy_emb = np.zeros(1, dtype=np.float32)
    for _, row in samples.iterrows():
        text = f"{row.get('title', '')}\n{row.get('text', '')}"
        source = str(row.get("source", ""))
        ticker = str(row.get("ticker_or_company", ""))
        h = horizon_model.predict_details(text, dummy_emb, source=source, ticker_or_company=ticker)
        t = trust_model.predict_details(source, text, dummy_emb, ticker_or_company=ticker)
        print("\n---")
        print(f"article_id: {row['article_id']}")
        print(f"title: {row.get('title', '')}")
        print(f"source: {source}")
        print(
            f"horizon: label={h['label']} confidence={h['confidence']:.3f} value={h['value']:.3f}"
        )
        print(
            f"trust:   label={t['label']} confidence={t['confidence']:.3f} value={t['value']:.3f}"
        )

    schema_cols = _smoke_test_aggregation()
    _smoke_test_fallback()
    _smoke_test_article_encoder(horizon_model, trust_model)
    print("\nAggregation smoke test passed.")
    print("Fallback smoke test passed.")
    print("ArticleEncoder smoke test passed.")
    print("Existing scalar schema preserved for horizon/trust aggregation.")
    print(f"Aggregated columns checked: {len(schema_cols)} columns")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
