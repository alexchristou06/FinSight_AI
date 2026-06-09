"""
Interactive playground for testing the news encoder.

Run this script to manually test the news encoding pipeline with your own text.
"""

print("❌ This script is quarantined due to broken imports.")
print("   Use 'python -m new_news_pipeline.playground' instead.")
exit(1)

# from datetime import datetime
# import numpy as np
# from news_pipeline import NewsItem, NewsEncoder, make_lm_backbone
# from news_pipeline.article_encoder import ArticleEncoderConfig


def create_backbone():
    """
    Create an LM backbone for the encoder.
    
    Tries to use HuggingFace transformer first, falls back to dummy_hash if unavailable.
    
    Returns:
        LMBackbone instance (either HuggingFace or dummy)
    """
    try:
        lm = make_lm_backbone(
            kind="hf",
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            pooling="mean",
            max_length=128,
            device="cpu",
        )
        print("[INFO] Using HuggingFace backbone (sentence-transformers/all-MiniLM-L6-v2)")
        return lm
    except Exception:
        print("[WARN] HuggingFace backbone not available, falling back to dummy_hash.")
        lm = make_lm_backbone(kind="dummy_hash", d_model=384)
        print("[INFO] Using dummy_hash backbone (d_model=384)")
        return lm


def interactive_loop():
    """
    Run an interactive REPL for encoding news items.
    
    Prompts user for news details, encodes them, and prints diagnostics.
    Press Ctrl+C or enter 'q' to exit.
    """
    try:
        print("=" * 70)
        print("NEWS ENCODER PLAYGROUND")
        print("=" * 70)
        print()
        
        # Create backend
        lm = create_backbone()

        # Collect head mode selections before constructing encoder
        print("Select sentiment mode: 'heuristic' (default) or 'finbert'.")
        sent_input = input("Sentiment mode [heuristic]: ").strip().lower()
        if sent_input not in ("", "heuristic", "finbert"):
            print("[WARN] Invalid selection; defaulting to heuristic.")
            sent_input = ""
        sentiment_mode = "finbert" if sent_input == "finbert" else "heuristic"

        print("Select impact mode: 'heuristic' (default) or 'ml'.")
        imp_input = input("Impact mode [heuristic]: ").strip().lower()
        if imp_input not in ("", "heuristic", "ml"):
            print("[WARN] Invalid selection; defaulting to heuristic.")
            imp_input = ""
        impact_mode = "ml" if imp_input == "ml" else "heuristic"
        impact_model_path = None
        if impact_mode == "ml":
            impact_model_path = input("Path to impact model (.pt) [<skip>]: ").strip()
            if not impact_model_path:
                print("[WARN] No impact model path provided; will fall back to heuristic.")

        print("Select horizon mode: 'heuristic' (default) or 'ml'.")
        hor_input = input("Horizon mode [heuristic]: ").strip().lower()
        if hor_input not in ("", "heuristic", "ml"):
            print("[WARN] Invalid selection; defaulting to heuristic.")
            hor_input = ""
        horizon_mode = "ml" if hor_input == "ml" else "heuristic"
        horizon_model_path = None
        if horizon_mode == "ml":
            horizon_model_path = input("Path to horizon model (.pt) [<skip>]: ").strip()
            if not horizon_model_path:
                print("[WARN] No horizon model path provided; will fall back to heuristic.")

        cfg = ArticleEncoderConfig(
            sentiment_mode=sentiment_mode,
            impact_mode=impact_mode,
            horizon_mode=horizon_mode,
            impact_model_path=impact_model_path or None,
            horizon_model_path=horizon_model_path or None,
        )
        encoder = NewsEncoder(lm_backbone=lm, m_hidden=32, config=cfg)
        print(f"[INFO] Sentiment mode: {cfg.sentiment_mode}")
        print(f"[INFO] Impact mode: {cfg.impact_mode}")
        print(f"[INFO] Horizon mode: {cfg.horizon_mode}")
        
        print(f"Encoder output dimension: {encoder.get_output_dim()}")
        print()
        print("Instructions:")
        print("  - Enter news details when prompted")
        print("  - Press Enter to use defaults")
        print("  - Type 'q' or 'quit' or empty text to exit")
        print()
        print("-" * 70)
        print()
        
        while True:
            # Get asset_id
            asset_input = input("Asset ID [AAPL]: ").strip()
            asset_id = asset_input if asset_input else "AAPL"
            
            # Get source
            source_input = input("Source [Reuters]: ").strip()
            source = source_input if source_input else "Reuters"
            
            # Get news_type with validation
            while True:
                news_type_input = input("News type (headline/article/tweet) [headline]: ").strip().lower()
                if not news_type_input:
                    news_type = "headline"
                    break
                elif news_type_input in ("headline", "article", "tweet"):
                    news_type = news_type_input
                    break
                else:
                    print(f"  [ERROR] Invalid news type: '{news_type_input}'. Must be 'headline', 'article', or 'tweet'.")
            
            # Get text
            print("Enter news text (single line). Empty line or 'q' to exit.")
            text_input = input("> ").strip()
            
            # Exit conditions
            if not text_input or text_input.lower() in ("q", "quit"):
                print("\nExiting.")
                break
            
            # Build NewsItem
            item = NewsItem(
                asset_id=asset_id,
                timestamp=datetime.now(),
                text=text_input,
                source=source,
                news_type=news_type,
            )
            
            # Encode
            as_of_time = datetime.now()
            z_t = encoder.encode_window([item], as_of_time)
            
            # Print diagnostics
            print()
            print(f"✓ Encoded 1 news item for asset {asset_id}.")
            print(f"  Output shape: {z_t.shape}")
            print(f"  dtype: {z_t.dtype}")
            print(f"  Sentiment mode: {encoder.article_encoder.config.sentiment_mode}")
            print(f"  Impact mode: {encoder.article_encoder.config.impact_mode}")
            print(f"  Horizon mode: {encoder.article_encoder.config.horizon_mode}")
            print(f"  First 10 features: {np.round(z_t[:10], 4)}")
            print(f"  Mean: {float(z_t.mean()):.6f}, Min: {float(z_t.min()):.6f}, Max: {float(z_t.max()):.6f}")
            print()
            # Interpretable labeled output
            print("  Labeled feature vector (rounded):")

            # Summary feature labels (indices 0–59)
            summary_labels = [
                # 0–5 Basic counts
                "count_total",
                "count_negative",
                "count_positive",
                "frac_negative",
                "frac_positive",
                "scaled_count",
                # 6–11 News type distribution (0=headline,1=article,2=tweet)
                "count_type_0",
                "count_type_1",
                "count_type_2",
                "frac_type_0",
                "frac_type_1",
                "frac_type_2",
                # 12–17 Source tier distribution (0=top,1=mid,2=low)
                "count_tier_0",
                "count_tier_1",
                "count_tier_2",
                "frac_tier_0",
                "frac_tier_1",
                "frac_tier_2",
                # 18–21 Sentiment stats
                "mean_sentiment",
                "std_sentiment",
                "min_sentiment",
                "max_sentiment",
                # 22–24 Novelty stats
                "mean_novelty",
                "max_novelty",
                "top3_mean_novelty",
                # 25–27 Impact stats
                "sum_impact",
                "max_impact",
                "count_high_impact",
                # 28–30 Horizon stats
                "mean_horizon",
                "frac_short",
                "frac_long",
                # 31–38 Recency profile (counts + mean sentiments for 4 buckets)
                "count_bucket_0",
                "count_bucket_1",
                "count_bucket_2",
                "count_bucket_3",
                "mean_sent_bucket_0",
                "mean_sent_bucket_1",
                "mean_sent_bucket_2",
                "mean_sent_bucket_3",
                # 39–41 Sentiment quantiles
                "sentiment_q25",
                "sentiment_q50",
                "sentiment_q75",
                # 42–44 Novelty quantiles
                "novelty_q25",
                "novelty_q50",
                "novelty_q75",
                # 45–47 Impact quantiles
                "impact_q25",
                "impact_q50",
                "impact_q75",
                # 48–50 Horizon quantiles
                "horizon_q25",
                "horizon_q50",
                "horizon_q75",
                # 51–53 Cross-feature interactions
                "corr_sentiment_impact",
                "corr_sentiment_novelty",
                "corr_impact_novelty",
                # 54–59 Weighted, proxies, diversity
                "mean_sentiment_weighted_impact",
                "abs_sentiment_weighted_impact_sum",
                "impact_std",
                "horizon_std",
                "source_tier_diversity",
                "news_type_diversity",
            ]

            # Deep Sets learned embedding sizes
            m_hidden = getattr(encoder, "m_hidden", 32)
            deep_mean_labels = [f"deepsets_mean_{i}" for i in range(m_hidden)]
            deep_max_labels = [f"deepsets_max_{i}" for i in range(m_hidden)]

            labels = summary_labels + deep_mean_labels + deep_max_labels

            # Align labels with actual vector length (safety)
            if len(labels) < len(z_t):
                labels += [f"extra_{i}" for i in range(len(z_t) - len(labels))]
            elif len(labels) > len(z_t):
                labels = labels[: len(z_t)]

            for idx, val in enumerate(z_t):
                print(f"    {labels[idx]}: {round(float(val), 6)}")
            print()
            print("-" * 70)
            print()
    
    except KeyboardInterrupt:
        print("\n\nExiting.")


if __name__ == "__main__":
    interactive_loop()
