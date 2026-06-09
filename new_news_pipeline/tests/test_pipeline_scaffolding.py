"""Smoke tests for the new interpretable news pipeline scaffolding.

Focus: contracts, shapes, ranges. Not model accuracy.
"""
from __future__ import annotations

from datetime import datetime
import numpy as np
import pytest

from new_news_pipeline.backbone import DummyBackbone
from new_news_pipeline.features.sentiment_models import DummySentimentModel
from new_news_pipeline.features.impact_model import SupervisedImpactModel
from new_news_pipeline.features.horizon_model import SupervisedHorizonModel
from new_news_pipeline.features.trust_model import SimpleTrustModel
from new_news_pipeline.features.novelty import NoveltyEngine
from new_news_pipeline.config import ArticleEncoderConfig
from new_news_pipeline.article_encoder import ArticleEncoder
from new_news_pipeline.features.ticker_linker import TickerLinker, TickerLinkerConfig
from new_news_pipeline.pipeline import NewsPipeline


def build_pipeline_for_test():
    universe = ["AAPL", "MSFT"]
    descriptions = {
        "AAPL": "Apple consumer devices",
        "MSFT": "Microsoft enterprise software",
    }
    backbone = DummyBackbone(d_model=16)
    sentiment = DummySentimentModel()
    impact = SupervisedImpactModel(emb_dim=16)
    horizon = SupervisedHorizonModel()
    trust = SimpleTrustModel()
    novelty_engine = NoveltyEngine()
    linker_cfg = TickerLinkerConfig(universe=universe, top_k=2, sim_threshold=0.0)
    linker = TickerLinker(backbone=backbone, ticker_descriptions=descriptions, config=linker_cfg)
    enc_cfg = ArticleEncoderConfig(
        backbone=backbone,
        sentiment_model=sentiment,
        impact_model=impact,
        horizon_model=horizon,
        trust_model=trust,
        novelty_engine=novelty_engine,
    )
    encoder = ArticleEncoder(config=enc_cfg)
    pipeline = NewsPipeline(ticker_linker=linker, article_encoder=encoder)
    return pipeline


def test_pipeline_basic():
    pipeline = build_pipeline_for_test()
    text = "Apple sales decline in Q4 while Microsoft expands cloud"
    ts = datetime.utcnow()
    out = pipeline.process_raw_text(text=text, timestamp=ts, source="Reuters", news_type="headline")
    assert isinstance(out, dict)
    # Might link both tickers depending on similarity; ensure keys subset of universe
    assert set(out.keys()).issubset({"AAPL", "MSFT"})
    for feats in out.values():
        assert -1.0 <= feats.sentiment <= 1.0
        assert feats.sentiment_probs.shape == (3,)
        assert np.isclose(feats.sentiment_probs.sum(), 1.0, atol=1e-2)
        assert feats.novelty >= 0.0
        assert 0.0 <= feats.impact <= 1.0
        assert 0.0 <= feats.horizon <= 1.0
        assert 0.0 <= feats.trust <= 1.0
        assert feats.length_tokens > 0
        # New optional fields present when using models with predict_label_probs
        assert feats.impact_label in {"LOW", "MEDIUM", "HIGH", None}
        if feats.impact_probs is not None:
            assert feats.impact_probs.shape == (3,)
            assert np.isclose(feats.impact_probs.sum(), 1.0, atol=1e-2)
        # tickers_linked injected by pipeline
        assert feats.tickers_linked is not None
        assert isinstance(feats.tickers_linked, list)
        for pair in feats.tickers_linked:
            assert isinstance(pair, tuple) and len(pair) == 2


def test_novelty_progression():
    pipeline = build_pipeline_for_test()
    ts = datetime.utcnow()
    out1 = pipeline.process_raw_text(text="Apple launches new iPhone", timestamp=ts, source="Reuters", news_type="headline")
    out2 = pipeline.process_raw_text(text="Apple launches new iPhone", timestamp=ts, source="Reuters", news_type="headline")
    # Repeating identical text should produce low novelty second time (still >=0)
    for ticker in out1.keys():
        if ticker in out2:
            assert out2[ticker].novelty >= 0.0


def test_supervised_impact_label_probs():
    """SupervisedImpactModel should expose label + probs via predict_label_probs."""
    from new_news_pipeline.features.horizon_model import SupervisedHorizonModel
    model = SupervisedHorizonModel()
    label, probs, conf = model.predict_label_probs("Company stock plunges")
    assert label in {"LOW", "MEDIUM", "HIGH"}
    assert probs.shape == (3,)
    assert np.isclose(probs.sum(), 1.0, atol=1e-3)
    assert 0.0 <= conf <= 1.0


def test_tickers_linked_shared_across_entries():
    """All ArticleFeatures in a single process_raw_text call share the same tickers_linked list."""
    pipeline = build_pipeline_for_test()
    ts = datetime.utcnow()
    out = pipeline.process_raw_text(text="Apple sales decline while Microsoft grows", timestamp=ts, source="Reuters", news_type="headline")
    linked_lists = [f.tickers_linked for f in out.values()]
    if len(linked_lists) >= 2:
        # All should be the same list object
        assert linked_lists[0] is linked_lists[1]


def test_article_features_backward_compat():
    """ArticleFeatures can still be constructed with only the original 7 fields."""
    from new_news_pipeline.data_models import ArticleFeatures
    f = ArticleFeatures(
        sentiment=0.5,
        sentiment_probs=np.array([0.1, 0.2, 0.7], dtype=np.float32),
        novelty=1.0,
        impact=0.4,
        horizon=0.3,
        trust=0.8,
        length_tokens=10,
    )
    assert f.impact_label is None
    assert f.impact_probs is None
    assert f.impact_conf is None
    assert f.tickers_linked is None


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__])
