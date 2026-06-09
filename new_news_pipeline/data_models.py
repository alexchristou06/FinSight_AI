"""Core data model definitions for the new interpretable news pipeline.

These dataclasses describe raw input items and processed per-asset
article features consisting only of interpretable scalar quantities.

TODO: Extend ArticleFeatures with optional confidence intervals once
    probabilistic heads are introduced (e.g., impact uncertainty).
TODO: Consider adding an optional original_text_hash for deduplication
    in large ingestion pipelines.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List, Literal, Optional, Dict, Tuple
import numpy as np

NewsType = Literal["headline", "article", "tweet"]


@dataclass
class NewsItem:
    """Raw news item (per asset after asset routing).

    Attributes:
        asset_id: Target ticker / symbol (e.g. "AAPL", "SPY").
        timestamp: When the article was published.
        text: Raw headline or short body snippet.
        source: Source identifier (e.g. "Reuters", "FT", "Reddit").
        news_type: 'headline', 'article', or 'tweet'.
        url: Optional URL to the full article.
    """
    asset_id: str
    timestamp: datetime
    text: str
    source: str
    news_type: NewsType
    url: Optional[str] = None


@dataclass
class ArticleFeatures:
    """Processed, interpretable features for a single (news, asset) pair.

    Attributes:
        sentiment: Scalar sentiment score in [-1, 1].
        sentiment_probs: Probabilities [p_neg, p_neu, p_pos], shape (3,).
        novelty: Novelty score >= 0 (semantic + temporal).
        impact: Estimated economic impact for this asset in [0, 1].
        impact_label: Categorical label from trained classifier (LOW/MEDIUM/HIGH), or None.
        impact_probs: Class probabilities [LOW, MEDIUM, HIGH] shape (3,), or None.
        impact_conf: Classifier confidence (max prob) in [0, 1], or None.
        horizon: Time horizon relevance in [0, 1] (0 = very short-term, 1 = very long-term).
        trust: Source/content trustworthiness in [0, 1].
        tickers_linked: Full ticker linking output [(ticker, score), ...], or None.
        length_tokens: Number of whitespace-delimited tokens in the text.
    """
    sentiment: float
    sentiment_probs: np.ndarray
    novelty: float
    impact: float
    horizon: float
    trust: float
    length_tokens: int
    # --- Optional extended fields (backward-compatible defaults) ---
    impact_label: Optional[str] = None
    impact_probs: Optional[np.ndarray] = None
    impact_conf: Optional[float] = None
    tickers_linked: Optional[List[Tuple[str, float]]] = None


@dataclass
class NoveltyState:
    """Tracks semantic centroids per asset to compute novelty over time.

    Attributes:
        centroids: Map from asset_id to normalized embedding centroid.
        counts: Map from asset_id to number of articles seen.
        last_timestamp: Optional map from asset_id to most recent article timestamp.
    """
    centroids: Dict[str, np.ndarray]
    counts: Dict[str, int]
    last_timestamp: Dict[str, datetime] | None = None
