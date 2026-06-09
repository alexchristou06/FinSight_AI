"""Quick demo: encode headlines through the full pipeline and print all features.

Uses NewsPipeline.process_raw_text() for end-to-end ticker linking + encoding.

Run:
    set FINSIGHT_USE_IMPACT_STUDENT=1
    python verify_features_vector.py
"""
from __future__ import annotations

import os
import sys
import numpy as np
from datetime import datetime

os.environ.setdefault("FINSIGHT_USE_IMPACT_STUDENT", "1")

# Re-use the playground builder for a fully-configured pipeline
from new_news_pipeline.playground import build_pipeline


def main() -> int:
    pipeline = build_pipeline()
    impact_model = pipeline.article_encoder.config.impact_model

    # --- Test headlines ---
    headlines = [
        ("Apple beats earnings expectations and raises guidance for next quarter", "Reuters"),
        ("Tesla recalls 500000 vehicles over safety defect concerns", "Bloomberg"),
        ("Federal Reserve signals potential rate cut amid slowing inflation", "WSJ"),
        ("Microsoft Azure suffers global outage impacting enterprise customers", "CNBC"),
        ("Berkshire Hathaway reports record quarterly profit driven by insurance", "Reuters"),
        ("Nvidia stock surges on strong AI chip demand and data center growth", "Bloomberg"),
        ("Board appoints new CEO effective immediately", "MarketWatch"),
    ]

    LABELS = ["sentiment", "impact", "impact_label", "novelty", "horizon", "trust", "length"]

    print()
    print("=" * 110)
    print("FEATURE VECTOR OUTPUT (via NewsPipeline.process_raw_text)")
    print(f"  Fields: [{', '.join(LABELS)}]")
    print(f"  Impact model: {type(impact_model).__name__}")
    print("=" * 110)

    for text, source in headlines:
        ts = datetime.utcnow()
        result = pipeline.process_raw_text(
            text=text, timestamp=ts, source=source, news_type="headline",
        )
        if not result:
            print(f"\n  TEXT:      {text}")
            print("  ** No tickers linked **")
            continue

        for ticker, f in result.items():
            print()
            print(f"  TEXT:      {text}")
            print(f"  SOURCE:    {source}")
            print(f"  TICKER:    {ticker}")
            # Core vector
            vec = [f.sentiment, f.impact, f.novelty, f.horizon, f.trust, f.length_tokens]
            print(f"  VECTOR:    [{', '.join(f'{v:.4f}' if isinstance(v, float) else str(v) for v in vec)}]")
            # Sentiment probs
            print(f"  SENT_PROBS:  neg={f.sentiment_probs[0]:.4f}  neu={f.sentiment_probs[1]:.4f}  pos={f.sentiment_probs[2]:.4f}")
            # Impact details
            label_str = f.impact_label if f.impact_label else "N/A"
            conf_str = f"{f.impact_conf:.4f}" if f.impact_conf is not None else "N/A"
            if f.impact_probs is not None:
                ip = f.impact_probs
                probs_str = f"LOW={ip[0]:.4f}  MED={ip[1]:.4f}  HIGH={ip[2]:.4f}  sum={ip.sum():.4f}"
            else:
                probs_str = "N/A"
            print(f"  IMPACT:      scalar={f.impact:.4f}  label={label_str}  conf={conf_str}")
            print(f"  IMPACT_PROBS: {probs_str}")
            # Other features
            print(f"  NOVELTY:   {f.novelty:.4f}   HORIZON: {f.horizon:.4f}   TRUST: {f.trust:.4f}   LEN: {f.length_tokens}")
            # Tickers linked
            if f.tickers_linked:
                top5 = f.tickers_linked[:5]
                linked_str = ", ".join(f"{t}({s:.3f})" for t, s in top5)
                print(f"  TICKERS_LINKED (top 5): {linked_str}")
            else:
                print("  TICKERS_LINKED: N/A")

    print()
    print("=" * 110)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
