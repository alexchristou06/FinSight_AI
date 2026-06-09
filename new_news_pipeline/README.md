# New Interpretable News Pipeline

Current horizon/trust behavior: `SupervisedHorizonModel` and `SimpleTrustModel` load supervised TF-IDF + balanced LogisticRegression artifacts from `models/news/` when present. If an artifact, `joblib`, or scikit-learn is unavailable, they log a warning and fall back to the lightweight heuristic/source-prior implementations. The exported `horizon` and `trust` fields remain scalar and backward compatible for RL features.

This directory (`new_news_pipeline/`) contains a **clean, minimal, and extensible** architecture for transforming raw news text into **interpretable per-ticker features** suitable for quant research, RL agents, and downstream predictive models. It uses S&P 500 ticker linking (fuzzy + embedding similarity), FinBERT sentiment analysis, a trained 3-class impact classifier, and transparent heuristics for novelty, horizon, and trust — surfacing only interpretable scalar outputs.

---
## Design Objectives

1. **Interpretability First**: Every output feature is a scalar with a clear semantic meaning (sentiment, novelty, impact, horizon, trust, length_tokens). No unlabeled hidden embeddings are surfaced outside the backbone.
2. **Modularity / Swappability**: Each functional area (sentiment, impact, horizon, trust, novelty, ticker linking, text encoding) has a defined interface that can be replaced with specialized or learned implementations later.
3. **Minimal Dependencies**: Heavy ML libraries (transformers, torch) are optional. Dummy fallbacks enable rapid prototyping where those libs are unavailable.
4. **Stateful Where Needed**: Novelty tracking maintains evolving semantic centroids per asset; everything else is stateless prediction logic.
5. **Future-Proofing via TODOs**: Explicit TODO markers highlight where more sophisticated logic will be slotted (trained regressors/classifiers, caching, calibration, universe expansion, etc.).

---
## High-Level Data Flow

```
Raw Text + Metadata
        │
        ▼
TickerLinkerV2 (fuzzy + embedding vs S&P 500 KB)
  → linked: List[(ticker, score)]
        │
        │  For each (text, ticker)
        ▼
┌──────────────────────────────────────────────────────────┐
│ ArticleEncoder                                           │
│  - Backbone.encode(text) → embedding (hidden, internal) │
│  - SentimentModel.predict(text) → score + probs          │
│  - ImpactModel.predict(...) → scalar [0,1]               │
│  - ImpactModel.predict_label_probs(text)                 │
│    → (label, probs[3], conf)                             │
│  - NoveltyEngine.compute_novelty(asset_id, ts, emb)     │
│  - HorizonModel.predict(text, emb)                      │
│  - TrustModel.predict(source, text, emb)                │
│  - Length token count                                   │
└──────────────────────────────────────────────────────────┘
                                │
                                ▼
                ArticleFeatures (interpretable scalars)
                + tickers_linked = linked (full linking output)
                                │
                                ▼
                Dict[ticker → ArticleFeatures]
```

---
## Module Overview

| Module | Responsibility | Key Interfaces | Replace Later With |
|--------|----------------|----------------|---------------------|
| `data_models.py` | Dataclasses (NewsItem, ArticleFeatures, NoveltyState) | Simple typed records | Extend with confidence intervals, hashes |
| `backbone.py` | Text encoding | `TextBackbone`, `HuggingFaceBackbone`, `DummyBackbone` | More efficient embedding service, quantized models |
| `features/ticker_linker.py` | V1 ticker linking (embedding similarity) | `TickerLinker`, `TickerLinkerConfig` | Superseded by V2 |
| `features/ticker_linker_v2.py` | V2 ticker linking (fuzzy + embedding vs S&P 500 KB) | `TickerLinkerV2`, `TickerLinkerV2Config` | NER/entity resolution, learned linker |
| `features/sentiment_models.py` | Sentiment scoring | `SentimentModel`, `FinBertSentimentModelV2`, `DummySentimentModel` | Calibrated ensemble sentiment, domain adaptation |
| `features/impact_model.py` | Impact estimation (heuristic + trained student) | `ImpactModel`, `HeuristicImpactModel`, `StudentImpactModel`, `make_impact_model()` | End-to-end regression on realized returns |
| `features/horizon_model.py` | Temporal relevance | `HorizonModel`, `SupervisedHorizonModel` | Calibrated horizon classifier + decay curve fitting |
| `features/trust_model.py` | Source/content credibility | `TrustModel`, `SimpleTrustModel` | Calibrated reliability classifier, anomaly detection |
| `features/novelty.py` | Semantic novelty tracking | `NoveltyEngine` | Multi-scale novelty, temporal decay weighting |
| `tools/build_sp500_kb.py` | Build S&P 500 ticker knowledge base from Wikipedia | CLI script | Dynamic universe from portfolio service |
| `assets/sp500_ticker_kb.json` | Generated S&P 500 KB (502 tickers with aliases) | JSON file | Auto-refresh, multi-index coverage |
| `config.py` | Dependency bundle | `ArticleEncoderConfig` | Preset factories (heuristic vs prod) |
| `article_encoder.py` | Per (news, asset) feature synthesis | `ArticleEncoder` | Batch encoding, intermediate artifact output |
| `pipeline.py` | Orchestration (text → dict[ticker: features]) | `NewsPipeline` | Async ingestion, caching, streaming connectors |
| `playground.py` | Interactive manual test CLI | Simple REPL | Rich CLI with args, JSON output, logging |
| `tests/` | Contract & unit tests (12 tests) | pytest | Extended validation + performance benchmarks |

---
## Core Dataclasses

### `NewsItem`
Represents a single news instance tied to one asset post-linking.

### `ArticleFeatures`
Interpretable scalar outputs:
| Field | Range | Meaning |
|-------|-------|---------|
| `sentiment` | [-1, 1] | Polarity (pos − neg probability) |
| `sentiment_probs` | (3,) sums≈1 | `[p_neg, p_neu, p_pos]` distribution |
| `novelty` | ≥0 | Semantic distance from asset centroid (cosine distance) |
| `impact` | [0, 1] | Economic significance (continuous scalar) |
| `impact_label` | {LOW, MEDIUM, HIGH} ∣ None | Categorical impact class (from trained model or heuristic adapter) |
| `impact_probs` | (3,) sums≈1 ∣ None | `[p_LOW, p_MEDIUM, p_HIGH]` class distribution |
| `impact_conf` | [0, 1] ∣ None | Impact classifier confidence (max probability) |
| `horizon` | [0, 1] | Temporal relevance (0=short-term, 1=long-term) |
| `trust` | [0, 1] | Source/content credibility |
| `tickers_linked` | List[(ticker,score)] ∣ None | Full ticker linking output with confidence scores |
| `length_tokens` | int>0 | Token count for context richness |

New optional fields default to `None`, so all existing code constructing `ArticleFeatures` without them continues to work.

### `NoveltyState`
Maintains per-asset centroid, counts, and timestamps for novelty evolution.

---
## Interfaces & Extensibility

All model interfaces use simple method contracts (`predict(...) -> scalar or tuple`). Horizon/trust already use lightweight supervised sklearn baselines when artifacts are present. Replacing other heuristics with ML follows the same pattern:

1. Train PyTorch model externally.
2. Wrap inference call inside existing interface implementation.
3. Swap instance in `ArticleEncoderConfig`.

No changes required to orchestrator code.

---
## Ticker Linking Strategy

### V1 (`TickerLinker`)
Cosine similarity between encoded text and each ticker description embedding against a small hardcoded universe. Simple but limited.

### V2 (`TickerLinkerV2`) — Current Default
Two-stage matching against the S&P 500 knowledge base (502 tickers):
1. **Fuzzy matching**: Named entities extracted from text are compared against ticker aliases (name, common abbreviations) using `difflib.SequenceMatcher`.
2. **Embedding similarity**: Text embedding is compared against precomputed alias embeddings via cosine similarity.
3. Final score = `max(fuzzy_score, emb_score)`. A ticker is linked if either exceeds its respective threshold.

The KB is built from Wikipedia via `python -m new_news_pipeline.tools.build_sp500_kb` and stored at `assets/sp500_ticker_kb.json`.

Features:
* Stopword entity filtering to reduce false positives.
* KB validation with graceful error on corrupt/missing files.
* `link_debug()` method for inspecting per-entity scoring breakdown.

Future enhancements:
* Financial NER + alias dictionary.
* Confidence scoring with threshold auto-tuning.
* Multi-index universe (ETFs, commodities, crypto).
* Dynamic updates from portfolio service.

---
## Novelty Computation

Present formula:
```
novelty = max(0, 1 - dot(emb, centroid))
centroid_new = normalize(alpha * emb + (1 - alpha) * centroid_old)
```

Planned enhancements:
* Temporal decay factor: `novelty *= exp(-Δt / τ)`.
* Multi-scale centroids (short-term vs long-term memory).
* Separate semantic vs temporal novelty exposures.

---
## Sentiment Mapping

FinBERT logits softmax ⇒ `[p_neg, p_neu, p_pos]`. Scalar sentiment defined as `p_pos - p_neg`. Neutral region refined later via calibration.

**FinBertSentimentModelV2** adds production-grade handling:
* Robust label-order inference using `id2label`/`label2id` (no hardcoded order assumptions).
* Configurable `max_length` (default 256) with token-space chunking for long text.
* Optional `predict_batch()` for batched inference without breaking `predict()`.

TODO items for sentiment:
* Probability calibration (Platt / temperature scaling).
* Multi-lingual extension.
* Batch inference throughput.

---
## Impact Model

### Heuristic (`HeuristicImpactModel`)
Signmoidal transformation of |sentiment| and text length as surrogate for potential effect magnitude. Also exposes `predict_label_probs()` which maps the scalar to categorical {LOW, MEDIUM, HIGH} via thresholds and returns a peaked probability vector.

### Trained Student Classifier (`StudentImpactModel`)
A 3-class classifier loaded from `models/impact_student_cpu/best.pt`:
- Architecture: `all-MiniLM-L6-v2` encoder + mean pooling + linear head (3 classes)
- Classes: LOW (0), MEDIUM (1), HIGH (2)
- Scalar mapping: `base = {LOW: 0.15, MEDIUM: 0.50, HIGH: 0.85}`, adjusted by confidence:
  ```
  impact = clip(base + (conf − 1/3) × conf_scale, 0, 1)
  ```
- `predict_label_probs(text)` returns `(label, probs_np[3], conf)` with probs guaranteed in [LOW, MEDIUM, HIGH] order.
- LRU-style cache (default 50k entries) for repeated texts.

### Factory (`make_impact_model`)
Selects implementation based on environment variables:
- `FINSIGHT_USE_IMPACT_STUDENT=1` → attempt StudentImpactModel
- `FINSIGHT_IMPACT_CKPT` → override checkpoint path
- `FINSIGHT_DEVICE` → PyTorch device
- Falls back to `HeuristicImpactModel` if checkpoint missing or loading fails.

---
## Horizon Model

`SupervisedHorizonModel` is the canonical horizon implementation. It loads `models/news/horizon_model.joblib` by default and predicts `SHORT`, `MEDIUM`, or `LONG` from TF-IDF text features with a balanced LogisticRegression classifier. The scalar exposed to downstream code remains RL-compatible:

- `SHORT -> 0.0`
- `MEDIUM -> 0.5`
- `LONG -> 1.0`

If the artifact, `joblib`, or scikit-learn runtime is missing or corrupted, the class logs a warning and falls back to `HeuristicHorizonModel`. `model_available` and `is_active` expose whether the trained artifact is active.

---
## Trust Model

`SimpleTrustModel` is retained as the public class name for compatibility, but now loads `models/news/trust_model.joblib` by default. The trained baseline predicts `LOW`, `MEDIUM`, or `HIGH` from source, ticker, title/text-style fields using TF-IDF + balanced LogisticRegression. The scalar exposed to downstream code remains:

- `LOW -> 0.0`
- `MEDIUM -> 0.5`
- `HIGH -> 1.0`

If the artifact, `joblib`, or scikit-learn runtime is missing or corrupted, the class logs a warning and falls back to source priors plus a small length bonus. `model_available` and `is_active` expose whether the trained artifact is active.

Training labels live at `data/labels/article_horizon_trust_labels.jsonl`; artifacts and metrics live under `models/news/`.

```bash
python scripts/train_horizon_trust_models.py
python scripts/verify_horizon_trust_integration.py
```

Run the verification command after pulling on HPC and before launching full daily feature generation. The verification script is intentionally cheap and does not load the full news corpus.

---
## Configuration Layer

`ArticleEncoderConfig` centralizes dependency injection, enabling easy environment presets:
* `heuristic_default()` – all fallbacks (future factory TODO).
* `production_finbert()` – FinBERT + learned heads.

This allows rapid A/B testing of model stack changes without rewriting orchestration logic.

---
## Pipeline Orchestration

`NewsPipeline.process_raw_text(...)` returns a mapping `{ticker: ArticleFeatures}`. This is intentionally simple:
* Input: raw text + metadata.
* Output: interpretable features per linked ticker.
* Each `ArticleFeatures` carries `tickers_linked` — the full linking output `List[(ticker, score)]` — so consumers know all linked tickers and their confidence scores even when looking at a single entry.

Future expansions:
* Async ingestion (Kafka / websockets) → queue of texts.
* Mini-batch processing for latency amortization.
* Caching / deduplication of identical headlines.

---
## Playground

Interactive test harness for manual exploration. Includes V2 diagnostics (label mapping + chunking check). Enhancements planned:
* CLI flags (`--model-name`, `--use-finbert`, `--threshold`).
* JSON / CSV export for rapid prototyping.
* Expanded universe (banks, semiconductors, commodities, indices, ETFs). (TODO added)

---
## Manual Verification

Root-level scripts for quick end-to-end checks:

```bash
# Full pipeline: ticker linking → all features → new fields
set FINSIGHT_USE_IMPACT_STUDENT=1
python verify_features_vector.py

# TickerLinkerV2 standalone
python verify_ticker_linker_v2.py

# FinBERT V2 (imports, label mapping, chunking, batch)
python verify_sentiment_v2.py

# HuggingFace backbone integration
python verify_hf_integration.py
```

---
## Testing Philosophy

Current test suite (12 tests across 2 files):

**`test_pipeline_scaffolding.py`** (5 tests):
* Pipeline contract — shapes, types, value ranges for all `ArticleFeatures` fields
* New optional fields — `impact_label`, `impact_probs`, `impact_conf`, `tickers_linked` present and valid
* Backward compatibility — `ArticleFeatures` constructable with original 7 fields only
* `tickers_linked` shared across entries in single `process_raw_text` call
* Novelty non-negativity on repeated text

**`test_impact_model.py`** (7 tests):
* Heuristic impact range and factory
* Student model loading, prediction range, `predict_label_probs` (shape, sum≈1, conf=max)
* Empty text handling
* Factory fallback on missing checkpoint

Future tests:
* Performance benchmarks (encode latency per batch size).
* Determinism under fixed seed.
* Serialization / deserialization of `NoveltyState`.
* Calibration metrics for sentiment (ECE / Brier score) once training integrated.

---
## TODO Summary (Aggregated)

| Area | Status | TODO |
|------|--------|------|
| Universe | ✅ Done | S&P 500 KB (502 tickers) via Wikipedia builder |
| Ticker Linking | ✅ Done | V2 fuzzy + embedding matching with stopword filter |
| Sentiment | ✅ Done | FinBERT V2 with robust label inference + chunking |
| Impact | ✅ Done | Trained 3-class StudentImpactModel + label/probs/conf exposed |
| Feature Schema | ✅ Done | impact_label, impact_probs, impact_conf, tickers_linked added |
| Horizon | Baseline | Supervised TF-IDF + balanced LogisticRegression; decay modeling future |
| Trust | Baseline | Supervised TF-IDF + balanced LogisticRegression; calibration/anomaly detection future |
| Novelty | ⬜ Pending | Temporal decay, multi-scale centroids, component decomposition |
| Backbone | ⬜ Pending | Caching, batching, mixed precision, quantization |
| Config | ⬜ Pending | Factory presets, validation routine, serialization helpers |
| ArticleEncoder | ⬜ Pending | Batch encode list, debug artifact output |
| Pipeline | ⬜ Pending | Async ingestion, caching, confidence summaries |
| Playground | ⬜ Pending | CLI flags, export formats |
| Persistence | ⬜ Pending | Save/load NoveltyState & model configurations |
| Monitoring | ⬜ Pending | Logging hooks and metrics (latency, cache hits) |
| Calibration | ⬜ Pending | Probability calibration (Platt / temperature scaling) |

---
## Example Usage

```python
from datetime import datetime
from new_news_pipeline.playground import build_pipeline

# build_pipeline() wires up all components:
#   HuggingFace backbone, FinBERT V2, StudentImpactModel (if env var set),
#   TickerLinkerV2 with S&P 500 KB, supervised horizon/trust if artifacts exist, novelty engine
pipeline = build_pipeline()

text = "Apple launches new AI-powered Mac while Microsoft expands Azure cloud"
ts = datetime.utcnow()
features_map = pipeline.process_raw_text(
    text=text, timestamp=ts, source="Reuters", news_type="headline"
)
for ticker, feats in features_map.items():
    print(f"{ticker}:")
    print(f"  sentiment={feats.sentiment:.3f}  probs={feats.sentiment_probs.round(3)}")
    print(f"  impact={feats.impact:.3f}  label={feats.impact_label}  conf={feats.impact_conf}")
    if feats.impact_probs is not None:
        print(f"  impact_probs [L,M,H]={feats.impact_probs.round(3)}")
    print(f"  novelty={feats.novelty:.3f}  horizon={feats.horizon:.3f}  trust={feats.trust:.3f}")
    print(f"  tickers_linked={feats.tickers_linked}")
```

Or with minimal dummy components (no model downloads):

```python
from datetime import datetime
from new_news_pipeline import (
    DummyBackbone, DummySentimentModel, HeuristicImpactModel,
    HeuristicHorizonModel, SimpleTrustModel, NoveltyEngine,
    TickerLinker, TickerLinkerConfig, ArticleEncoderConfig,
    ArticleEncoder, NewsPipeline
)

backbone = DummyBackbone(d_model=32)
linker_cfg = TickerLinkerConfig(universe=["AAPL", "MSFT"], top_k=2, sim_threshold=0.0)
descriptions = {"AAPL": "Apple devices", "MSFT": "Microsoft software"}
linker = TickerLinker(backbone=backbone, ticker_descriptions=descriptions, config=linker_cfg)
enc_cfg = ArticleEncoderConfig(
    backbone=backbone, sentiment_model=DummySentimentModel(),
    impact_model=HeuristicImpactModel(), horizon_model=HeuristicHorizonModel(),
    trust_model=SimpleTrustModel(), novelty_engine=NoveltyEngine(),
)
pipeline = NewsPipeline(ticker_linker=linker, article_encoder=ArticleEncoder(config=enc_cfg))

result = pipeline.process_raw_text(
    text="Apple launches new iPhone", timestamp=datetime.utcnow(),
    source="Reuters", news_type="headline"
)
for ticker, feats in result.items():
    print(ticker, feats.sentiment, feats.impact, feats.impact_label, feats.tickers_linked)
```

---
## Future Serialization Plan

* `NoveltyState` → JSON (centroid arrays base64 or compressed npz).
* Model configs → dataclass `.to_dict()` snapshots.
* Potential addition of version tag for backward compatibility in persisted artifacts.

---
## Governance & Evolution

This scaffolding will evolve toward production readiness in stages:
1. Replace heuristics with trained heads.
2. Add calibration & evaluation suite.
3. Introduce streaming ingestion adapters.
4. Implement persistence & warm-start for RL episodes.
5. Integrate monitoring dashboards.

Each migration should preserve interpretability contract of `ArticleFeatures`.

---
## License / Attribution

Internal research scaffolding. External distribution considerations (license, attribution for third-party models like FinBERT) will be addressed before packaging. (TODO)

---
## Questions / Next Steps

If you need a training example stub or want to prioritize a specific head (impact vs horizon), see the aggregated TODO table and start with the highest downstream ROI (often impact for return modeling).

---
*End of README.*
