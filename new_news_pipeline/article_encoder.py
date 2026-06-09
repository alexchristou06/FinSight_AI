"""Article encoder converting `NewsItem` -> `ArticleFeatures`.

Central orchestrator pulling together backbone, model heads, and novelty
engine. All produced fields are interpretable scalars.

TODO: Add batch encode_item_list for throughput on large news bursts.
TODO: Support optional return of intermediate artifacts (embeddings,
      raw model logits) for debugging when a flag is set.
"""
from __future__ import annotations

from typing import Optional
import numpy as np

from .data_models import NewsItem, ArticleFeatures, NoveltyState
from .config import ArticleEncoderConfig


class ArticleEncoder:
    """Encodes raw per-asset news items into interpretable features.

    Args:
        config: ArticleEncoderConfig bundling backbone + model components.
        novelty_state: Optional externally provided NoveltyState for state restoration.
    """
    def __init__(self, config: ArticleEncoderConfig, novelty_state: Optional[NoveltyState] = None) -> None:
        self.config = config
        if novelty_state is not None:
            # Replace engine state if provided
            self.config.novelty_engine.set_state(novelty_state)

    def encode_item(self, item: NewsItem) -> ArticleFeatures:
        """Encode a single news item.

        Steps:
            1. Text embedding via backbone
            2. Sentiment model prediction
            3. Impact model prediction
            4. Novelty computation & state update
            5. Horizon model prediction
            6. Trust model prediction
            7. Token length (simple whitespace tokenization)
        """
        emb = self.config.backbone.encode(item.text)
        sentiment, sentiment_probs = self.config.sentiment_model.predict(item.text)
        impact = self.config.impact_model.predict(item.asset_id, item.text, emb, sentiment)

        # Attempt to get categorical impact breakdown
        impact_label = None
        impact_probs = None
        impact_conf = None
        _predict_lp = getattr(self.config.impact_model, "predict_label_probs", None)
        if callable(_predict_lp):
            impact_label, impact_probs, impact_conf = _predict_lp(
                item.text, asset_id=item.asset_id, text_emb=emb, sentiment=sentiment,
            )

        novelty = self.config.novelty_engine.compute_novelty(item.asset_id, item.timestamp, emb)
        horizon = self.config.horizon_model.predict(
            item.text,
            emb,
            source=item.source,
            ticker_or_company=item.asset_id,
        )
        trust = self.config.trust_model.predict(
            item.source,
            item.text,
            emb,
            ticker_or_company=item.asset_id,
        )
        length_tokens = len(item.text.split())
        return ArticleFeatures(
            sentiment=sentiment,
            sentiment_probs=sentiment_probs,
            novelty=novelty,
            impact=impact,
            horizon=horizon,
            trust=trust,
            length_tokens=length_tokens,
            impact_label=impact_label,
            impact_probs=impact_probs,
            impact_conf=impact_conf,
        )
        # TODO: Consider adding token_length_bins feature if downstream model benefits.

    def get_novelty_state(self) -> NoveltyState:
        """Return current novelty state."""
        return self.config.novelty_engine.get_state()

    def set_novelty_state(self, state: NoveltyState) -> None:
        """Replace novelty state (e.g., from checkpoint)."""
        self.config.novelty_engine.set_state(state)
