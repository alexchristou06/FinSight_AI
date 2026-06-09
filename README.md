# FinSight AI

A modular feature-engineering platform for **algorithmic trading research**. It combines two parallel pipelines — **interpretable news features** (NLP) and **numerical market features** (technical analysis) — designed to feed into an RL agent or downstream predictive model.

---

## High-Level Architecture

```
                    ┌─────────────────────────────────┐
  Financial News ──►│  new_news_pipeline/              │
   (headlines,      │  FinBERT sentiment, impact       │──► ArticleFeatures
    articles)       │  classifier, novelty, ticker     │    (per-ticker scalars)
                    │  linking vs S&P 500              │
                    └────────────────┬────────────────┘
                                     │
                                     ├──► Combined Feature Set ──► RL Agent
                                     │
                    ┌────────────────┴────────────────┐
  Market Data ─────►│  numerical_features/             │
   (OHLCV)          │  Returns, volatility, liquidity, │──► ~25 numeric features
                    │  momentum, calendar features     │    (z-scored scalars)
                    └─────────────────────────────────┘
```

Both pipelines output **interpretable, normalized scalar features** suitable for stable RL training.

---

## Quick Start

```bash
# 1. Create & activate virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# 2. Install dependencies for prototype demo
pip install -r requirements-prototype.txt

# 3. Build the S&P 500 ticker knowledge base (one-time)
python -m new_news_pipeline.tools.build_sp500_kb

# 4. Run the supervised prototype comparison (NEW)
python run_prototype.py --dataset-path outputs/daily_state_tsla.parquet

# 5. Legacy: Run the interactive news playground
python -m new_news_pipeline.playground

# 6. Legacy: Run the end-to-end feature verification script (may have broken imports)
set FINSIGHT_USE_IMPACT_STUDENT=1          # Windows
# export FINSIGHT_USE_IMPACT_STUDENT=1     # Linux / macOS
python verify_features_vector.py

# 6. Run tests
python -m pytest new_news_pipeline/tests/ -v
```

---

## Historical Daily News Features (TSLA/XOM/BA/WMT)

The historical daily news-features workflow now uses a reusable script:

```bash
python generate_daily_news_features_csv.py \
        --ticker TSLA \
        --company-name "Tesla" \
        --aliases "Tesla,Tesla Inc,Tesla Motors,Elon Musk" \
        --output outputs/tesla_daily_news_features.csv \
        --start-date 2015-01-01 \
        --end-date 2025-12-31 \
        --out-dir outputs/tsla_news_daily_builder \
        --max-news 100000 \
        --local-news-sampling-mode random \
        --local-news-dataset-path /home/$USER/finsight_persist/hf_full_train_saved
```

For the additional companies:

```bash
python generate_daily_news_features_csv.py --ticker XOM --company-name "Exxon Mobil" --aliases "Exxon Mobil,ExxonMobil,Exxon,Mobil,Exxon Mobil Corporation" --output outputs/xom_features.csv --start-date 2015-01-01 --end-date 2025-12-31 --out-dir outputs/xom_news_daily_builder --local-news-dataset-path /home/$USER/finsight_persist/hf_full_train_saved
python generate_daily_news_features_csv.py --ticker BA  --company-name "Boeing"      --aliases "Boeing,The Boeing Company,Boeing Co" --output outputs/ba_features.csv  --start-date 2015-01-01 --end-date 2025-12-31 --out-dir outputs/ba_news_daily_builder  --local-news-dataset-path /home/$USER/finsight_persist/hf_full_train_saved
python generate_daily_news_features_csv.py --ticker WMT --company-name "Walmart"     --aliases "Walmart,Wal-Mart,Walmart Inc,Wal-Mart Stores" --output outputs/wmt_features.csv --start-date 2015-01-01 --end-date 2025-12-31 --out-dir outputs/wmt_news_daily_builder --local-news-dataset-path /home/$USER/finsight_persist/hf_full_train_saved
```

HPC jobs:

```bash
# Existing TSLA job (now uses the generic script)
sbatch jobs/generate_tsla_daily_news_features.sbatch

# Parameterized single-ticker job via env vars
sbatch --export=ALL,TICKER=XOM,COMPANY_NAME="Exxon Mobil",ALIASES="Exxon Mobil,ExxonMobil,Exxon,Mobil,Exxon Mobil Corporation",OUTPUT_CSV=/home/$USER/finsight_persist/FinSight_AI/outputs/xom_features.csv,MAX_NEWS=100000 jobs/generate_daily_news_features.sbatch

# One job that generates XOM + BA + WMT sequentially
sbatch jobs/generate_xom_ba_wmt_features.sbatch
```

Notes:
- The generator enforces `FINSIGHT_USE_IMPACT_STUDENT=1`.
- Horizon/trust scoring uses supervised TF-IDF + balanced LogisticRegression models from `models/news/` when those artifacts are present. Missing or unloadable artifacts fall back to heuristic scorers with warnings.
- Output CSV schema is validated against `outputs/tesla_daily_news_features.csv` when available.
- If coverage is low/zero for a ticker, the script prints warnings and still writes a structurally valid CSV.

Before generating daily feature CSVs on the HPC after pulling `main`, run the cheap integration check:

```bash
python scripts/verify_horizon_trust_integration.py
```

Train or refresh the supervised horizon/trust artifacts separately:

```bash
python scripts/train_horizon_trust_models.py
python scripts/verify_horizon_trust_integration.py
```

The consolidated labels live at `data/labels/article_horizon_trust_labels.jsonl`. The trained artifacts are:

- `models/news/horizon_model.joblib`
- `models/news/trust_model.joblib`
- `models/news/horizon_trust_metrics.json`

Full daily news-feature generation is intentionally separate from this integration check. Later HPC outputs should include supervised daily news-feature CSVs for TSLA, XOM, BA, and WMT.

---

## Project Structure

```
FinSight_AI/
├── README.md                              ← This file
├── requirements.txt                       ← Python dependencies (news pipeline)
├── VENV_SETUP.md                          ← Virtual environment setup notes
├── .gitignore
│
├── models/
│   └── impact_student_cpu/
│       └── best.pt                        ← Trained StudentImpactModel checkpoint
│
│
│  ═══════════════════════════════════════════════════════════
│  NEWS PIPELINE  (NLP-based features from financial text)
│  ═══════════════════════════════════════════════════════════
│
├── new_news_pipeline/                     ← Core news pipeline package
│   ├── __init__.py
│   ├── data_models.py                     ← NewsItem, ArticleFeatures, NoveltyState
│   ├── backbone.py                        ← Text embedding (HuggingFace / Dummy)
│   ├── config.py                          ← ArticleEncoderConfig (dependency bundle)
│   ├── article_encoder.py                 ← Per-(news, ticker) feature synthesis
│   ├── pipeline.py                        ← Orchestration: text → Dict[ticker, features]
│   ├── playground.py                      ← Interactive REPL for manual testing
│   ├── README.md                          ← Detailed pipeline design docs
│   │
│   ├── features/                          ← Modular feature models
│   │   ├── sentiment_models.py            ← FinBERT V2 + Dummy fallback
│   │   ├── impact_model.py                ← Heuristic + trained StudentImpactModel
│   │   ├── horizon_model.py               ← Supervised horizon scorer + heuristic fallback
│   │   ├── trust_model.py                 ← Supervised trust scorer + source-prior fallback
│   │   ├── novelty.py                     ← Semantic novelty via evolving centroids
│   │   ├── ticker_linker.py               ← V1 embedding-similarity ticker linker
│   │   └── ticker_linker_v2.py            ← V2 fuzzy + embedding S&P 500 linker
│   │
│   ├── tools/
│   │   └── build_sp500_kb.py              ← Builds S&P 500 ticker KB from Wikipedia
│   │
│   ├── assets/
│   │   └── sp500_ticker_kb.json           ← Generated knowledge base (502 tickers)
│   │
│   └── tests/
│       ├── test_pipeline_scaffolding.py   ← Pipeline contract & integration tests
│       └── test_impact_model.py           ← Impact model unit tests
│
│
│  ═══════════════════════════════════════════════════════════
│  NUMERICAL FEATURES  (Technical features from OHLCV data)
│  ═══════════════════════════════════════════════════════════
│
├── numerical_features/                    ← Quantitative feature engineering
│   ├── feature_builder.py                 ← build_features() → ~25 numeric features
│   ├── feature_schema.json                ← Feature definitions & normalization docs
│   └── README.md                          ← Detailed numerical module docs
│
│
│  ═══════════════════════════════════════════════════════════
│  VERIFICATION & SCRIPTS
│  ═══════════════════════════════════════════════════════════
│
├── verify_features_vector.py              ← End-to-end news feature demo (via pipeline)
├── verify_ticker_linker_v2.py             ← TickerLinkerV2 standalone tests
├── verify_sentiment_v2.py                 ← FinBERT V2 standalone tests
├── verify_hf_integration.py              ← HuggingFace backbone integration tests
└── news_playground.py                     ← Legacy playground script
```

---

## Module 1: News Pipeline (`new_news_pipeline/`)

Transforms raw financial news text into **interpretable per-ticker features**.

### Data Flow

```
Raw Text + Metadata
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  TickerLinkerV2 (fuzzy + embedding vs S&P 500 KB)       │
│  → List[(ticker, score)]                                │
└────────────────┬────────────────────────────────────────┘
                 │  for each linked ticker
                 ▼
┌─────────────────────────────────────────────────────────┐
│  ArticleEncoder.encode_item(NewsItem)                   │
│  ├── backbone.encode(text) → emb (384-dim, internal)    │
│  ├── sentiment_model.predict(text) → score + probs      │
│  ├── impact_model.predict(...)    → scalar [0,1]        │
│  ├── impact_model.predict_label_probs(text)              │
│  │   → (label, probs[3], conf)                          │
│  ├── novelty_engine.compute_novelty(...) → score ≥0     │
│  ├── horizon_model.predict(text, emb)   → [0,1]         │
│  ├── trust_model.predict(src, text, emb) → [0,1]        │
│  └── len(text.split())               → int              │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
         ArticleFeatures (per ticker)
         + tickers_linked (full linking output)
                 │
                 ▼
         Dict[ticker → ArticleFeatures]
```

### Output Schema (`ArticleFeatures`)

| Field | Type | Range / Shape | Description |
|-------|------|---------------|-------------|
| `sentiment` | `float` | [-1, 1] | Polarity score (p_pos − p_neg) |
| `sentiment_probs` | `np.ndarray` | (3,) [neg, neu, pos] | Class probability distribution |
| `impact` | `float` | [0, 1] | Estimated economic significance |
| `impact_label` | `str \| None` | {LOW, MEDIUM, HIGH} | Categorical impact class |
| `impact_probs` | `np.ndarray \| None` | (3,) [L, M, H] | Impact class probabilities |
| `impact_conf` | `float \| None` | [0, 1] | Classifier confidence |
| `novelty` | `float` | ≥ 0 | Semantic distance from asset centroid |
| `horizon` | `float` | [0, 1] | Temporal relevance (0=short, 1=long) |
| `trust` | `float` | [0, 1] | Source credibility |
| `tickers_linked` | `list \| None` | [(ticker, score), …] | Full linking output |
| `length_tokens` | `int` | > 0 | Token count |

### Key Components

| Component | Implementation | Description |
|-----------|----------------|-------------|
| **Backbone** | `all-MiniLM-L6-v2` (384-dim) | Shared text encoder; DummyBackbone fallback |
| **Sentiment** | `FinBertSentimentModelV2` | FinBERT with chunking + batch; DummySentimentModel fallback |
| **Impact** | `StudentImpactModel` | Trained 3-class classifier (best.pt); HeuristicImpactModel fallback |
| **Ticker Linking** | `TickerLinkerV2` | Fuzzy + embedding matching vs S&P 500 KB (502 tickers) |
| **Novelty** | `NoveltyEngine` | Evolving per-asset semantic centroids |
| **Horizon** | `SupervisedHorizonModel` | TF-IDF + balanced LogisticRegression when `models/news/horizon_model.joblib` exists; heuristic fallback |
| **Trust** | `SimpleTrustModel` | TF-IDF + balanced LogisticRegression when `models/news/trust_model.joblib` exists; source-prior fallback |

→ See [new_news_pipeline/README.md](new_news_pipeline/README.md) for design objectives, formulas, and full TODO roadmap.

---

## Module 2: Numerical Features (`numerical_features/`)

Computes **~25 quantitative features** from OHLCV market data for RL agent input.

### Feature Categories

| Category | # Features | Examples |
|----------|-----------|----------|
| **Momentum & Price** | 8 | Log returns (1d/5d/21d), EMA gaps, RSI(14), Bollinger %B |
| **Volatility** | 3 | Realized vol (5d/21d), ATR(14) % |
| **Liquidity** | 4 | Volume z-scores, dollar volume, high-low range |
| **Options** | 2 | IV-RV spread, put/call ratio (optional) |
| **Market & VIX** | 4 | Market returns, VIX level/change (optional) |
| **Calendar** | 2+ | Day-of-week (sin/cos), PnL z-score (optional) |

### Usage

```python
import pandas as pd
from numerical_features.feature_builder import build_features

df = pd.read_csv('market_data.csv', index_col=0, parse_dates=True)
features = build_features(df)  # → DataFrame with ~25 z-scored features
```

- **Input**: DataFrame with `Open`, `High`, `Low`, `Close`, `Volume` columns
- **Output**: Normalized features with `missing_mask` for NaN tracking
- **Requires**: `numpy`, `pandas`, `TA-Lib`

→ See [numerical_features/README.md](numerical_features/README.md) for full feature definitions and schema.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `FINSIGHT_USE_IMPACT_STUDENT` | `""` | Set to `"1"` to use trained StudentImpactModel |
| `FINSIGHT_IMPACT_CKPT` | Auto-detected | Override path to `best.pt` checkpoint |
| `FINSIGHT_DEVICE` | `"cpu"` | PyTorch device for inference |

---

## Tests

```bash
# News pipeline tests (12 tests)
python -m pytest new_news_pipeline/tests/ -v

# Verification scripts
python verify_features_vector.py       # Full pipeline end-to-end
python verify_ticker_linker_v2.py      # Ticker linking
python verify_sentiment_v2.py          # FinBERT V2
python verify_hf_integration.py        # HuggingFace backbone
```

---

## Dependencies

### News Pipeline
- **numpy** ≥ 1.20
- **torch** ≥ 1.9
- **transformers** ≥ 4.0
- **sentencepiece** ≥ 0.1.96
- **pandas** + **lxml** (for KB builder only)

### Numerical Features
- **numpy** ≥ 1.20
- **pandas** ≥ 1.3
- **TA-Lib** ≥ 0.4.24

---

## Roadmap

| Area | Status | Next Steps |
|------|--------|------------|
| Sentiment (FinBERT V2) | ✅ Done | Probability calibration, multi-lingual |
| Impact classifier | ✅ Done | End-to-end regression on realized returns |
| S&P 500 ticker linking | ✅ Done | Multi-index (ETFs, crypto), dynamic refresh |
| Feature output schema | ✅ Done | Confidence intervals, deduplication hashes |
| Numerical features | ✅ Done | Streaming/online mode, GPU acceleration |
| Horizon model | ✅ Baseline | Supervised TF-IDF + balanced LogisticRegression; decay curves future |
| Trust model | ✅ Baseline | Supervised TF-IDF + balanced LogisticRegression; calibration/anomaly detection future |
| Novelty engine | ⬜ Pending | Temporal decay, multi-scale centroids |
| Pipeline fusion | ⬜ Pending | Combined news + numerical → RL agent |
| RL agent integration | ⬜ Pending | Agent consuming unified feature vector |
