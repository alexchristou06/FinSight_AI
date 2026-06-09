"""Interactive playground for the new interpretable news pipeline.

Run:
    python -m new_news_pipeline.playground

Then enter headline text to inspect per-ticker feature outputs.

TODO: Add command-line arguments for selecting backbone model, enabling
    FinBERT vs dummy, adjusting similarity threshold, and toggling
    verbose diagnostics.
TODO: Expand universe with dynamic load from configuration file; current
    universe is minimal and needs sector/ETF coverage.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import numpy as np

from .backbone import HuggingFaceBackbone, DummyBackbone
from .features.sentiment_models import FinBertSentimentModelV2, DummySentimentModel
from .features.impact_model import SupervisedImpactModel, make_impact_model
from .features.horizon_model import SupervisedHorizonModel
from .features.trust_model import SimpleTrustModel
from .features.novelty import NoveltyEngine
from .config import ArticleEncoderConfig
from .article_encoder import ArticleEncoder
from .features.ticker_linker import TickerLinker, TickerLinkerConfig
from .features.ticker_linker_v2 import TickerLinkerV2, TickerLinkerV2Config
from .pipeline import NewsPipeline


def build_pipeline() -> NewsPipeline:
    # Universe and simple descriptions (fallback)
    universe = ["AAPL", "MSFT", "GOOG", "TSLA", "XOM"]
    descriptions = {
        "AAPL": "Apple consumer electronics and services company",
        "MSFT": "Microsoft enterprise software and cloud provider",
        "GOOG": "Google search ads AI cloud services",
        "TSLA": "Tesla electric vehicles batteries autonomy",
        "XOM": "ExxonMobil energy oil gas petrochemicals",
    }
    # TODO: Add more tickers (banks, semiconductors, commodities, indices, ETFs) and richer descriptions.

    USE_SP500 = True

    # Backbone (try HF else dummy)
    try:
        backbone = HuggingFaceBackbone("sentence-transformers/all-MiniLM-L6-v2", pooling="mean", device="cpu")
        print("[INFO] Using HuggingFace backbone")
    except Exception as e:
        print(f"[WARN] Falling back to DummyBackbone ({e})")
        backbone = DummyBackbone(d_model=32)

    # Sentiment model (FinBERT -> fallback)
    try:
        sentiment_model = FinBertSentimentModelV2(device="cpu")
        print("[INFO] Using FinBERT sentiment model (V2)")
    except Exception as e:
        print(f"[WARN] Falling back to DummySentimentModel ({e})")
        sentiment_model = DummySentimentModel()

    # Minimal sanity check (sign direction only; not a test)
    try:
        pos_score, _ = sentiment_model.predict("Company beats earnings expectations")
        neg_score, _ = sentiment_model.predict("Company under investigation for fraud")
        print(f"[INFO] Sanity check sentiment scores: pos={pos_score:.3f} neg={neg_score:.3f}")
    except Exception as e:
        print(f"[WARN] Sanity check skipped ({e})")

    # V2 diagnostics (label mapping + chunking check)
    if isinstance(sentiment_model, FinBertSentimentModelV2):
        try:
            print(f"[INFO] FinBERT id2label: {sentiment_model.model.config.id2label}")
            print(f"[INFO] FinBERT inferred label indices: {sentiment_model._label_indices}")
            print(
                f"[INFO] V2 settings: max_length={sentiment_model.max_length} "
                f"stride={sentiment_model.stride} enable_chunking={sentiment_model.enable_chunking}"
            )

            # Ordering sanity: probs are [neg, neu, pos]
            s_score, s_probs = sentiment_model.predict("Company beats earnings expectations")
            print(
                f"[INFO] Ordering sanity: score={s_score:.3f} "
                f"probs[neg,neu,pos]={np.round(s_probs, 4)} sum={s_probs.sum():.4f}"
            )

            # Force chunking: long text
            long_text = "Company beats earnings expectations. " * 400
            _score, _probs, chunk_probs = sentiment_model.predict_with_chunks(long_text)
            print(f"[INFO] Chunking check: chunk_probs shape = {chunk_probs.shape}")

            if chunk_probs.shape[0] <= 1 and sentiment_model.enable_chunking:
                print("[WARN] Chunking did not trigger (text may be shorter than max_length).")
        except Exception as e:
            print(f"[WARN] V2 diagnostics skipped ({e})")

    import os
    _use_student = os.environ.get("FINSIGHT_USE_IMPACT_STUDENT", "") == "1"
    _ckpt_override = os.environ.get("FINSIGHT_IMPACT_CKPT")
    _device = os.environ.get("FINSIGHT_DEVICE", "cpu")
    impact_model = make_impact_model(
        use_student=_use_student,
        checkpoint_path=_ckpt_override,
        device=_device,
    )
    print(f"[INFO] Impact model: {type(impact_model).__name__}")
    horizon_model = SupervisedHorizonModel()
    trust_model = SimpleTrustModel()
    novelty_engine = NoveltyEngine()

    if USE_SP500:
        kb_path = Path(__file__).resolve().parents[0] / "assets" / "sp500_ticker_kb.json"
        if not kb_path.exists():
            print(
                "[WARN] S&P 500 KB not found. Run: python -m new_news_pipeline.tools.build_sp500_kb"
            )
            print("[WARN] Falling back to toy universe.")
            linker_cfg = TickerLinkerConfig(universe=universe, top_k=5, sim_threshold=0.2)
            ticker_linker = TickerLinker(backbone=backbone, ticker_descriptions=descriptions, config=linker_cfg)
        else:
            linker_cfg = TickerLinkerV2Config(top_k=5, sim_threshold=0.2, fuzzy_threshold=0.75, use_embeddings=True)
            ticker_linker = TickerLinkerV2(backbone=backbone, config=linker_cfg, kb_path=kb_path)
            print(f"[INFO] Using S&P 500 KB from {kb_path}")
    else:
        linker_cfg = TickerLinkerConfig(universe=universe, top_k=5, sim_threshold=0.2)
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
    return pipeline


def main() -> int:
    pipeline = build_pipeline()
    print("\n=== Interpretable News Pipeline Playground ===")
    print("Enter empty line or 'q' to quit.\n")
    source = "Reuters"
    news_type = "headline"
    while True:
        text = input("News text> ").strip()
        if not text or text.lower() in {"q", "quit"}:
            print("Exiting.")
            break
        ts = datetime.utcnow()
        result = pipeline.process_raw_text(text=text, timestamp=ts, source=source, news_type=news_type)
        if not result:
            print("[INFO] No tickers linked (try including company names).\n")
            continue
        print(f"Timestamp: {ts.isoformat()} | Linked tickers: {list(result.keys())}")
        for ticker, feats in result.items():
            print(f"\nTicker: {ticker}")
            print(f"  Sentiment: {feats.sentiment:.4f}  Probs: {feats.sentiment_probs.round(4)}")
            print(f"  Novelty: {feats.novelty:.4f}")
            print(f"  Impact: {feats.impact:.4f}  Label: {feats.impact_label}  Conf: {feats.impact_conf}")
            if feats.impact_probs is not None:
                print(f"  Impact probs [L,M,H]: {feats.impact_probs.round(4)}")
            print(f"  Horizon: {feats.horizon:.4f}")
            print(f"  Trust: {feats.trust:.4f}")
            print(f"  Length tokens: {feats.length_tokens}")
            if feats.tickers_linked:
                top5 = feats.tickers_linked[:5]
                print(f"  Tickers linked (top 5): {[(t, round(s, 3)) for t, s in top5]}")
        print()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
