"""New interpretable news encoding pipeline scaffolding.

Exports the primary public interfaces for consumption by other
FinSight_AI components. This package is intentionally minimal and
opinionated toward readability and future extensibility.

TODO: Provide packaging utilities (e.g. setup for selective import) once
    the pipeline stabilizes and we decide on distribution strategy.
TODO: Add serialization helpers for ArticleEncoderConfig and NoveltyState
    to persist state between RL episodes / backtests.
"""
from .data_models import NewsItem, ArticleFeatures, NoveltyState
from .backbone import TextBackbone, HuggingFaceBackbone
from .features.ticker_linker import TickerLinker, TickerLinkerConfig
from .features.sentiment_models import SentimentModel, FinBertSentimentModel, FinBertSentimentModelV2, DummySentimentModel
from .features.impact_model import ImpactModel, SupervisedImpactModel, HeuristicImpactModel, StudentImpactModel, make_impact_model
from .features.horizon_model import HorizonModel, SupervisedHorizonModel, HeuristicHorizonModel, TrainedHorizonModel
from .features.trust_model import TrustModel, SimpleTrustModel, TrainedTrustModel
from .features.novelty import NoveltyEngine
from .config import ArticleEncoderConfig
from .article_encoder import ArticleEncoder
from .pipeline import NewsPipeline

__all__ = [
    "NewsItem",
    "ArticleFeatures",
    "NoveltyState",
    "TextBackbone",
    "HuggingFaceBackbone",
    "TickerLinker",
    "TickerLinkerConfig",
    "SentimentModel",
    "FinBertSentimentModel",
    "FinBertSentimentModelV2",
    "DummySentimentModel",
    "ImpactModel",
    "HeuristicImpactModel",
    "StudentImpactModel",
    "make_impact_model",
    "HorizonModel",
    "SupervisedHorizonModel",
    "HeuristicHorizonModel",
    "TrainedHorizonModel",
    "TrustModel",
    "SimpleTrustModel",
    "TrainedTrustModel",
    "NoveltyEngine",
    "ArticleEncoderConfig",
    "ArticleEncoder",
    "NewsPipeline",
]
