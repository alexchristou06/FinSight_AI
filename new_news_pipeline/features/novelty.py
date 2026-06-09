"""Novelty computation engine.

Computes a semantic novelty score for each (asset, article) pair by
tracking normalized embedding centroids over time. Optionally a time
decay can be incorporated to emphasize recency; for now we focus purely
on semantic distance.

TODO: Incorporate temporal decay factor combining time since last event
    (e.g. novelty *= exp(-delta_t / tau)).
TODO: Track multi-scale centroids (short-term vs long-term memory) for
    more nuanced novelty decomposition.
TODO: Add ability to compute novelty components (semantic vs temporal)
    separately for downstream interpretability metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional
import numpy as np

from ..data_models import NoveltyState


@dataclass
class NoveltyEngine:
    """Maintains and updates novelty state.

    Args:
        state: Optional existing NoveltyState. If None, a fresh state is created.
        ema_alpha: Exponential moving average coefficient for centroid updates.
    """
    ema_alpha: float = 0.5
    state: Optional[NoveltyState] = None

    def __post_init__(self) -> None:
        if self.state is None:
            self.state = NoveltyState(centroids={}, counts={}, last_timestamp={})
        if self.state.last_timestamp is None:
            self.state.last_timestamp = {}

    def compute_novelty(self, asset_id: str, timestamp: datetime, emb: np.ndarray) -> float:
        """Compute novelty and update centroid.

        Steps:
            - If first article: novelty = 0, initialize centroid.
            - Else cosine distance = 1 - dot(emb, centroid).
            - Update centroid with EMA: new = alpha*emb + (1-alpha)*old.

        Args:
            asset_id: Asset identifier.
            timestamp: Article timestamp.
            emb: Normalized embedding vector (L2 norm ~1).

        Returns:
            Novelty score (>=0).
        """
        assert self.state is not None
        centroids = self.state.centroids
        counts = self.state.counts
        last_ts = self.state.last_timestamp

        if asset_id not in centroids:
            centroids[asset_id] = emb.copy()
            counts[asset_id] = 1
            last_ts[asset_id] = timestamp
            return 0.0

        centroid = centroids[asset_id]
        cosine_sim = float(np.dot(emb, centroid))
        novelty = max(0.0, 1.0 - cosine_sim)
        # TODO: Apply optional temporal scaling here once delta_t features added.

        # EMA update
        new_centroid = self.ema_alpha * emb + (1.0 - self.ema_alpha) * centroid
        norm = np.linalg.norm(new_centroid)
        if norm > 1e-8:
            new_centroid /= norm
        centroids[asset_id] = new_centroid
        counts[asset_id] += 1
        last_ts[asset_id] = timestamp

        return novelty
        # TODO: Return also raw cosine similarity for diagnostics if needed.

    def get_state(self) -> NoveltyState:
        """Return current novelty state."""
        assert self.state is not None
        return self.state

    def set_state(self, state: NoveltyState) -> None:
        """Replace novelty state (e.g., for restoring from checkpoint)."""
        self.state = state
        if self.state.last_timestamp is None:
            self.state.last_timestamp = {}
