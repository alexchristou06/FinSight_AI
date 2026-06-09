"""Ticker linking via embedding similarity.

Maps raw news text to candidate tickers in a predefined universe by
comparing the text embedding to precomputed ticker description
embeddings. This is a lightweight heuristic meant to be replaced by a
trained classifier or entity resolver in the future.

TODO: Integrate a named entity recognition / financial NER model for
    more precise ticker extraction and to disambiguate synonyms.
TODO: Support multi-lingual descriptions and dynamic universe updates
    triggered from upstream portfolio configuration.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Dict
import numpy as np

from ..backbone import TextBackbone


@dataclass
class TickerLinkerConfig:
    """Configuration for the ticker linker.

    Attributes:
        universe: List of ticker symbols to consider.
        top_k: Maximum number of tickers to return.
        sim_threshold: Minimum cosine similarity required to include a ticker.
    """
    universe: List[str]
    top_k: int = 5
    sim_threshold: float = 0.3
    # TODO: Add field for minimum token length / quality gate if spam filtering required.


class TickerLinker:
    """Embeds ticker descriptions and performs similarity-based linking.

    Args:
        backbone: Shared text backbone used to embed descriptions & queries.
        ticker_descriptions: Mapping from ticker to short natural language description.
        config: TickerLinkerConfig controlling ranking and filtering.
    """
    def __init__(
        self,
        backbone: TextBackbone,
        ticker_descriptions: Dict[str, str],
        config: TickerLinkerConfig,
    ) -> None:
        self.backbone = backbone
        self.config = config
        self.ticker_descriptions = ticker_descriptions
        self._embeddings: Dict[str, np.ndarray] = {}
        self._precompute()

    def _precompute(self) -> None:
        """Precompute normalized embeddings for each ticker description."""
        for ticker, desc in self.ticker_descriptions.items():
            emb = self.backbone.encode(desc)
            self._embeddings[ticker] = emb
        # TODO: Persist these embeddings to disk for cold-start speed ups.

    def link(self, text: str) -> List[Tuple[str, float]]:
        """Link raw text to candidate tickers.

        Steps:
            1. Encode text using backbone.
            2. Compute cosine similarity vs each ticker description embedding.
            3. Filter by threshold and take top_k.

        Args:
            text: Raw news text.

        Returns:
            List of (ticker, similarity) sorted by descending similarity.
        """
        query = self.backbone.encode(text)
        # Cosine similarity since embeddings are normalized
        sims: List[Tuple[str, float]] = []
        for ticker, emb in self._embeddings.items():
            sim = float(np.dot(query, emb))
            if sim >= self.config.sim_threshold:
                sims.append((ticker, sim))
        sims.sort(key=lambda x: x[1], reverse=True)
        return sims[: self.config.top_k]
        # TODO: Return also raw embeddings or debug info when in verbose mode.
