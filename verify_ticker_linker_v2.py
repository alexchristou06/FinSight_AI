"""Manual verification script for TickerLinkerV2.

Run:
    python verify_ticker_linker_v2.py
"""
from __future__ import annotations

import sys
from pathlib import Path


def _fail(msg: str) -> None:
    print(f"[ERROR] {msg}")
    raise SystemExit(1)


def main() -> int:
    try:
        from new_news_pipeline.backbone import HuggingFaceBackbone, DummyBackbone
        from new_news_pipeline.features.ticker_linker_v2 import TickerLinkerV2, TickerLinkerV2Config
    except Exception as e:
        print(f"[ERROR] Import failed: {e}")
        return 1

    kb_path = Path("new_news_pipeline/assets/sp500_ticker_kb.json")
    if not kb_path.exists():
        _fail("KB missing. Run: python -m new_news_pipeline.tools.build_sp500_kb")

    # Backbone (try HF else dummy)
    try:
        backbone = HuggingFaceBackbone("sentence-transformers/all-MiniLM-L6-v2", pooling="mean", device="cpu")
        print("[INFO] Using HuggingFace backbone")
    except Exception as e:
        print(f"[WARN] Falling back to DummyBackbone ({e})")
        backbone = DummyBackbone(d_model=32)

    cfg = TickerLinkerV2Config(top_k=5, sim_threshold=0.2, fuzzy_threshold=0.75, use_embeddings=True)
    linker = TickerLinkerV2(backbone=backbone, config=cfg, kb_path=kb_path)

    tests = [
        "Apple beats earnings expectations and raises guidance",
        "Microsoft Azure outage impacts enterprise customers",
        "Exxon reports higher oil production",
        "Berkshire Hathaway earnings",
    ]

    print("\n[INFO] Top-k ticker links")
    for text in tests:
        results = linker.link(text)
        print("\nText:", text)
        print("Links:", results)
        if not results:
            _fail("No tickers linked; check thresholds or KB.")

    print("\n[INFO] Debug example")
    debug = linker.link_debug("Berkshire Hathaway earnings")
    print(debug)
    if not debug:
        _fail("Debug results empty; expected at least one candidate.")

    print("\n✅ TickerLinkerV2 manual checks completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
