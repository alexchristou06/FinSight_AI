"""Configuration dataclass for the dataset builder.

All tuneable knobs for dataset construction live here, keeping the
builder functions free of magic constants.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import List, Optional


_REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class BuildConfig:
    """Central configuration for ``build_daily_dataset``.

    Attributes:
        symbols: Tickers to build dataset for. ``["SPY"]`` by default.
            Use ``"sp500"`` as a shorthand to load full S&P 500 universe
            from ``data/universe/sp500.csv``.
        start_date: Inclusive start date for the dataset.
        end_date: Inclusive end date for the dataset.
        hf_dataset_name: Hugging Face dataset identifier for news.
        hf_subsets: Optional list of dataset config/split names.
        output_dir: Root directory for all output artefacts.
        news_streaming: Whether to stream the HF dataset (saves RAM).
        max_news_rows: Cap on news rows to ingest (0 = unlimited).
            Set to e.g. 50_000 for fast dev-mode runs.
        local_news_sampling_mode: Sampling strategy for local Arrow datasets.
            ``random`` spreads capped runs across the whole corpus.
        seed: Random seed for reproducibility.
        market_data_dir: Fallback directory for cached OHLCV parquets.
        universe_path: Path to the S&P 500 CSV universe file.
        news_cutoff_hour_et: Hour (ET) after which news maps to the
            *next* trading day.  Default ``18`` (6 pm ET) — conservative.
        ticker_link_top_k: Max tickers linked per article.
        ticker_link_min_conf: Minimum confidence for a ticker link.
        device: PyTorch device string (``"cpu"`` or ``"cuda"``).
        batch_log_interval: Print progress every N articles.
    """

    # ---- universe / date range -------------------------------------------
    symbols: List[str] = field(default_factory=lambda: ["SPY"])
    start_date: date = date(2015, 1, 1)
    end_date: date = date(2025, 12, 31)

    # ---- HF news dataset -------------------------------------------------
    hf_dataset_name: str = "Brianferrell787/financial-news-multisource"
    hf_subsets: Optional[List[str]] = None
    news_streaming: bool = True
    max_news_rows: int = 0  # 0 = unlimited
    local_news_dataset_path: Optional[Path] = None  # Use local Arrow dataset if provided
    local_news_sampling_mode: str = "random"

    # ---- output -----------------------------------------------------------
    output_dir: Path = field(default_factory=lambda: _REPO_ROOT / "data" / "datasets")
    market_data_dir: Path = field(default_factory=lambda: _REPO_ROOT / "data" / "market")
    universe_path: Path = field(default_factory=lambda: _REPO_ROOT / "data" / "universe" / "sp500.csv")

    # ---- alignment --------------------------------------------------------
    news_cutoff_hour_et: int = 18

    # ---- ticker linking ---------------------------------------------------
    ticker_link_top_k: int = 5
    ticker_link_min_conf: float = 0.30
    single_symbol_company_name: Optional[str] = None
    single_symbol_aliases: Optional[List[str]] = None
    # ---- ticker profiles ----------------------------------------------------
    use_ticker_profiles: bool = True
    ticker_profiles_dir: Optional[Path] = None
    single_symbol_fallback_to_linker: bool = True

    # ---- model / runtime --------------------------------------------------
    device: str = "cpu"
    seed: int = 42
    batch_log_interval: int = 5_000

    # ---- helpers ----------------------------------------------------------

    def resolve_symbols(self) -> List[str]:
        """Expand ``"sp500"`` shorthand into the full ticker list."""
        if self.symbols == ["sp500"] or self.symbols == ["SP500"]:
            return _load_sp500_universe(self.universe_path)
        return list(self.symbols)

    @property
    def is_dev_mode(self) -> bool:
        return self.max_news_rows > 0


def _load_sp500_universe(path: Path) -> List[str]:
    """Read one-column CSV of S&P 500 tickers."""
    if not path.exists():
        raise FileNotFoundError(
            f"S&P 500 universe file not found at {path}.  "
            "Create it or run: python -m dataset_builder.build_daily_dataset --help"
        )
    import csv

    tickers: List[str] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if row:
                tickers.append(row[0].strip())
    return tickers
