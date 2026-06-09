"""Manual verification script for FinBertSentimentModelV2.

Run:
    python verify_sentiment_v2.py
"""
from __future__ import annotations

import sys
import numpy as np


def _fail(msg: str) -> None:
    print(f"[ERROR] {msg}")
    raise SystemExit(1)


def main() -> int:
    try:
        from new_news_pipeline.features.sentiment_models import FinBertSentimentModelV2
    except Exception as e:
        print(f"[ERROR] Import failed: {e}")
        return 1

    try:
        model = FinBertSentimentModelV2(device="cpu", max_length=256, stride=128, enable_chunking=True)
    except Exception as e:
        print(f"[ERROR] Model init failed (torch/transformers missing?): {e}")
        return 1

    print("[INFO] FinBERT id2label:", model.model.config.id2label)
    print("[INFO] FinBERT inferred label indices:", model._label_indices)
    print(
        f"[INFO] V2 settings: max_length={model.max_length} "
        f"stride={model.stride} enable_chunking={model.enable_chunking}"
    )

    # Short sanity texts
    pos_text = "Company beats earnings expectations and raises guidance"
    neg_text = "Company under investigation for fraud and accounting issues"
    neu_text = "Company announces a new board appointment"

    for text in [pos_text, neg_text]:
        score, probs = model.predict(text)
        probs_rounded = np.round(probs, 4)
        score_check = float(probs[2] - probs[0])
        print("\n[INFO] Text:", text)
        print(f"[INFO] Score: {score:.4f} probs[neg,neu,pos]={probs_rounded} sum={probs.sum():.4f}")
        print(f"[INFO] Score check (pos-neg): {score_check:.6f}")
        if not np.isfinite(score):
            _fail("Score is not finite")
        if probs.shape != (3,):
            _fail(f"Probs shape mismatch: {probs.shape}")
        if not np.isclose(score, score_check, atol=1e-4):
            _fail("Score does not match pos-neg")

    # Long-text chunking test
    long_text = "Company beats earnings expectations. " * 400
    score, probs, chunk_probs = model.predict_with_chunks(long_text)
    print(f"\n[INFO] Chunking check: chunk_probs shape = {chunk_probs.shape}")
    if chunk_probs.ndim != 2 or chunk_probs.shape[1] != 3:
        _fail(f"Chunk probs shape invalid: {chunk_probs.shape}")
    if chunk_probs.shape[0] <= 1:
        _fail("Chunking did not trigger (expected >1 chunks)")

    # Batch inference test (mix short + long)
    texts = [pos_text, neg_text, neu_text, long_text]
    scores, probs = model.predict_batch(texts)
    print(f"\n[INFO] Batch scores shape: {scores.shape}")
    print(f"[INFO] Batch probs shape: {probs.shape}")
    print(f"[INFO] Batch probs sample rows: {np.round(probs[:2], 4)}")
    if probs.shape != (len(texts), 3):
        _fail(f"Batch probs shape mismatch: {probs.shape}")
    if scores.shape != (len(texts),):
        _fail(f"Batch scores shape mismatch: {scores.shape}")

    print("\n✅ FinBertSentimentModelV2 manual checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
