"""Configuration dataclass for ArticleEncoder dependencies.

Groups together model components so swapping implementations becomes
trivial (e.g. replacing heuristics with trained PyTorch heads).

TODO: Provide factory functions to build common presets (heuristic vs
    production, lightweight vs high-accuracy) to reduce boilerplate.
TODO: Add validation routine ensuring all models expose required
    interfaces and performing a dry-run encode to catch issues early.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .backbone import TextBackbone
from .features.sentiment_models import SentimentModel
from .features.impact_model import ImpactModel
from .features.horizon_model import HorizonModel
from .features.trust_model import TrustModel
from .features.novelty import NoveltyEngine


@dataclass
class ArticleEncoderConfig:
    """Bundles required sub-components for the ArticleEncoder.

    Attributes:
        backbone: TextBackbone used for all text embedding operations.
        sentiment_model: SentimentModel implementation.
        impact_model: ImpactModel implementation.
        horizon_model: HorizonModel implementation.
        trust_model: TrustModel implementation.
        novelty_engine: NoveltyEngine instance tracking centroid state.
    """
    backbone: TextBackbone
    sentiment_model: SentimentModel
    impact_model: ImpactModel
    horizon_model: HorizonModel
    trust_model: TrustModel
    novelty_engine: NoveltyEngine
