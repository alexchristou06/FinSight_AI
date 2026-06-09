"""Per-article feature extraction and daily aggregation.

Delegates to the *existing* ``new_news_pipeline`` models for all heavy
lifting so we don't duplicate any ML logic.

Data flow:
    raw row → compute_article_features() → scalar dict per article
    list[scalar dicts] → aggregate_daily() → one row per (date, ticker)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime, date as _date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Lazy singleton for pipeline components (expensive to init)
# ---------------------------------------------------------------------------

@dataclass
class _PipelineComponents:
    """Holds shared, reusable pipeline objects."""
    backbone: Any = None
    sentiment_model: Any = None
    impact_model: Any = None
    horizon_model: Any = None
    trust_model: Any = None
    novelty_engine: Any = None
    ticker_linker: Any = None
    # Set of tickers in universe for fast membership check
    universe_set: Optional[set] = None


_COMPONENTS: Optional[_PipelineComponents] = None


def _get_components(device: str = "cpu") -> _PipelineComponents:
    """Lazily initialise the shared pipeline components (once per process)."""
    global _COMPONENTS
    if _COMPONENTS is not None:
        return _COMPONENTS

    from new_news_pipeline.backbone import HuggingFaceBackbone, DummyBackbone
    from new_news_pipeline.features.sentiment_models import (
        FinBertSentimentModelV2,
        DummySentimentModel,
    )
    from new_news_pipeline.features.impact_model import make_impact_model
    from new_news_pipeline.features.horizon_model import SupervisedHorizonModel
    from new_news_pipeline.features.trust_model import SimpleTrustModel
    from new_news_pipeline.features.novelty import NoveltyEngine

    comp = _PipelineComponents()

    # Backbone
    try:
        comp.backbone = HuggingFaceBackbone(
            "sentence-transformers/all-MiniLM-L6-v2",
            pooling="mean",
            device=device,
        )
        print("[INFO] news_features: HuggingFace backbone loaded")
    except Exception as exc:
        print(f"[WARN] news_features: DummyBackbone fallback ({exc})")
        comp.backbone = DummyBackbone(d_model=384)

    # Sentiment
    try:
        comp.sentiment_model = FinBertSentimentModelV2(device=device)
        print("[INFO] news_features: FinBERT V2 loaded")
    except Exception as exc:
        print(f"[WARN] news_features: DummySentimentModel fallback ({exc})")
        comp.sentiment_model = DummySentimentModel()

    # Impact (honours FINSIGHT_USE_IMPACT_STUDENT env-var internally)
    import os

    comp.impact_model = make_impact_model(
        use_student=os.environ.get("FINSIGHT_USE_IMPACT_STUDENT", "") == "1",
        device=device,
    )
    print(f"[INFO] news_features: impact model = {type(comp.impact_model).__name__}")

    comp.horizon_model = SupervisedHorizonModel()
    comp.trust_model = SimpleTrustModel()
    comp.novelty_engine = NoveltyEngine()

    _COMPONENTS = comp
    return _COMPONENTS


def init_ticker_linker(
    device: str = "cpu",
    universe_tickers: Optional[List[str]] = None,
) -> None:
    """Initialise the TickerLinkerV2 (once).  Called by the builder before
    the article loop so the heavy KB + embedding pre-computation is
    amortised.
    """
    comp = _get_components(device)
    if comp.ticker_linker is not None:
        return

    from new_news_pipeline.features.ticker_linker_v2 import (
        TickerLinkerV2,
        TickerLinkerV2Config,
    )

    kb_path = Path(__file__).resolve().parents[1] / "new_news_pipeline" / "assets" / "sp500_ticker_kb.json"
    if not kb_path.exists():
        print(
            "[WARN] news_features: S&P 500 KB not found — run "
            "`python -m new_news_pipeline.tools.build_sp500_kb` first.  "
            "Ticker linking will be disabled.",
            file=sys.stderr,
        )
        return

    cfg = TickerLinkerV2Config(
        top_k=10,  # over-fetch then filter to universe
        sim_threshold=0.20,
        fuzzy_threshold=0.70,
        use_embeddings=True,
    )
    comp.ticker_linker = TickerLinkerV2(
        backbone=comp.backbone,
        config=cfg,
        kb_path=kb_path,
    )
    comp.universe_set = set(universe_tickers) if universe_tickers else None
    print(f"[INFO] news_features: TickerLinkerV2 loaded ({kb_path.name})")


# ---------------------------------------------------------------------------
# Per-article feature computation
# ---------------------------------------------------------------------------

def link_tickers(
    text: str,
    extra: Dict[str, Any],
    min_conf: float = 0.30,
) -> List[Tuple[str, float]]:
    """Return ``[(ticker, confidence), ...]`` for an article.

    Priority:
    1. Tickers already present in ``extra`` (from the HF dataset).
    2. Else use ``TickerLinkerV2``.
    3. Filter to universe.
    """
    comp = _get_components()

    # --- try extra_fields first ---
    linked: List[Tuple[str, float]] = []
    extra_tickers = extra.get("tickers") or extra.get("ticker") or extra.get("symbols")
    if extra_tickers:
        if isinstance(extra_tickers, str):
            extra_tickers = [t.strip() for t in extra_tickers.replace(",", " ").split() if t.strip()]
        if isinstance(extra_tickers, list):
            for t in extra_tickers:
                t = str(t).strip().upper()
                if t:
                    linked.append((t, 1.0))

    # --- fall back to linker ---
    if not linked and comp.ticker_linker is not None:
        try:
            raw = comp.ticker_linker.link(text)
            linked = [(t, float(s)) for t, s in raw if float(s) >= min_conf]
        except Exception:
            pass

    # --- filter to universe ---
    if comp.universe_set:
        linked = [(t, s) for t, s in linked if t in comp.universe_set]

    return linked


def compute_article_features(
    text: str,
    extra: Dict[str, Any],
    source: str = "",
    device: str = "cpu",
) -> Dict[str, float]:
    """Compute scalar news features for a single article.

    Returns a flat dict with keys:
        sentiment, sentiment_neg, sentiment_neu, sentiment_pos,
        impact, impact_conf, novelty, horizon, trust, length_tokens
    """
    comp = _get_components(device)

    # Embedding (used by impact/novelty/horizon/trust)
    emb = comp.backbone.encode(text)

    # Sentiment
    try:
        score, probs = comp.sentiment_model.predict(text)
    except Exception:
        score = 0.0
        probs = np.array([0.33, 0.34, 0.33], dtype=np.float32)

    # Impact
    try:
        impact = comp.impact_model.predict("", text, emb, score)
    except Exception:
        impact = 0.0

    impact_conf: float = 0.0
    try:
        _plp = getattr(comp.impact_model, "predict_label_probs", None)
        if callable(_plp):
            _lbl, _probs, _cf = _plp(text)
            impact_conf = float(_cf)
    except Exception:
        pass

    # Novelty (uses a generic asset_id for market-wide; per-ticker novelty
    # would need separate engines, left for v2).
    try:
        novelty = comp.novelty_engine.compute_novelty(
            "MARKET", datetime.utcnow(), emb
        )
    except Exception:
        novelty = 0.0

    # Horizon
    ticker_hint = str(
        extra.get("ticker_or_company")
        or extra.get("ticker")
        or extra.get("tickers")
        or extra.get("symbols")
        or ""
    )

    try:
        horizon = comp.horizon_model.predict(
            text,
            emb,
            source=source,
            ticker_or_company=ticker_hint,
        )
    except Exception:
        horizon = 0.5

    # Trust
    if not source:
        source = str(extra.get("source", ""))
    try:
        trust = comp.trust_model.predict(
            source,
            text,
            emb,
            ticker_or_company=ticker_hint,
        )
    except Exception:
        trust = 0.5

    length_tokens = max(len(text.split()), 1)

    return {
        "sentiment": float(score),
        "sentiment_neg": float(probs[0]),
        "sentiment_neu": float(probs[1]),
        "sentiment_pos": float(probs[2]),
        "impact": float(impact),
        "impact_conf": float(impact_conf),
        "novelty": float(novelty),
        "horizon": float(horizon),
        "trust": float(trust),
        "length_tokens": float(length_tokens),
    }


# ---------------------------------------------------------------------------
# Daily aggregation
# ---------------------------------------------------------------------------

_AGG_COLS = [
    "sentiment",
    "sentiment_neg",
    "sentiment_neu",
    "sentiment_pos",
    "impact",
    "impact_conf",
    "novelty",
    "horizon",
    "trust",
    "length_tokens",
]


def aggregate_daily(
    rows: pd.DataFrame,
    date_col: str = "effective_date",
    ticker_col: str = "ticker",
    confidence_col: str = "link_confidence",
) -> pd.DataFrame:
    """Aggregate per-article features into one row per ``(date, ticker)``.

    Articles are weighted by ``link_confidence`` (from the ticker linker).
    If all confidences are 1.0 this degenerates to an unweighted mean.

    Columns produced (all prefixed ``news_``):
        news_count, news_link_count, news_link_weight_sum,
        news_<feat>_mean, news_<feat>_std,
        news_<feat>_min, news_<feat>_max, news_sentiment_p90
    """
    if rows.empty:
        return pd.DataFrame()

    group_keys = [date_col, ticker_col]

    # Weight each feature value by confidence
    weight = rows[confidence_col].clip(lower=0.01)
    for c in _AGG_COLS:
        if c in rows.columns:
            rows[f"_w_{c}"] = rows[c] * weight

    def _agg_group(g: pd.DataFrame) -> Dict[str, Any]:
        w_sum = g[confidence_col].clip(lower=0.01).sum()
        result: Dict[str, Any] = {
            "news_count": len(g),
            "news_link_count": len(g),  # articles contributing to this (date, ticker)
            "news_link_weight_sum": float(g[confidence_col].sum()),
        }
        for c in _AGG_COLS:
            vals = g[c]
            result[f"news_{c}_mean"] = float(g[f"_w_{c}"].sum() / w_sum) if w_sum > 0 else 0.0
            result[f"news_{c}_std"] = float(vals.std()) if len(vals) > 1 else 0.0
            result[f"news_{c}_min"] = float(vals.min())
            result[f"news_{c}_max"] = float(vals.max())
        # Extra: 90th percentile sentiment
        if "sentiment" in g.columns and len(g) >= 2:
            result["news_sentiment_p90"] = float(np.percentile(g["sentiment"], 90))
        else:
            result["news_sentiment_p90"] = result.get("news_sentiment_mean", 0.0)
        return result

    agg = (
        rows.groupby(group_keys, sort=True)
        .apply(_agg_group, include_groups=False)
        .apply(pd.Series)
        .reset_index()
    )
    agg.rename(columns={date_col: "date", ticker_col: "ticker"}, inplace=True)
    return agg
