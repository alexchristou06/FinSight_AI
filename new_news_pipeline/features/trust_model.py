"""Trust / credibility model interface with trained-model fallback.

The pipeline consumes a scalar trust value:
    LOW -> 0.0, MEDIUM -> 0.5, HIGH -> 1.0

If ``models/news/trust_model.joblib`` is present, ``SimpleTrustModel`` uses
the trained sklearn text classifier.  If loading or inference fails, it falls
back to source-prior heuristics.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

LABEL_TO_VALUE = {"LOW": 0.0, "MEDIUM": 0.5, "HIGH": 1.0}


class TrustModel(Protocol):
    """Interface for trust / credibility models."""

    def predict(
        self,
        source: str,
        text: str,
        text_emb: np.ndarray,
        ticker_or_company: str = "",
    ) -> float:  # pragma: no cover - interface
        """Predict trust score in [0,1]."""
        ...


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_model_path() -> Path:
    return _repo_root() / "models" / "news" / "trust_model.joblib"


def _combine_text(source: str, text: str, ticker_or_company: str = "") -> str:
    parts = [
        f"source: {source or ''}",
        f"ticker: {ticker_or_company or ''}",
        f"text: {text or ''}",
    ]
    return "\n".join(part for part in parts if part.strip())


def _confidence_from_estimator(model: Any, model_text: str) -> float:
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([model_text])[0]
        return float(np.max(probs))
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function([model_text])).reshape(-1)
        if raw.size == 0:
            return 0.5
        margin = float(np.max(raw) - np.partition(raw, -2)[-2]) if raw.size > 1 else abs(float(raw[0]))
        return float(np.clip(0.5 + margin / 10.0, 0.5, 0.95))
    return 0.5


class _SourcePriorTrustModel:
    PRIORS = {
        "reuters": 0.9,
        "bloomberg": 0.9,
        "financial times": 0.85,
        "ft": 0.85,
        "wsj": 0.85,
        "wall street journal": 0.85,
        "cnbc": 0.75,
        "marketwatch": 0.65,
        "seeking alpha": 0.6,
        "benzinga": 0.55,
        "twitter": 0.3,
        "reddit": 0.25,
    }

    def __init__(self, default_prior: float = 0.5) -> None:
        self.default_prior = default_prior

    def predict(self, source: str, text: str, text_emb: np.ndarray) -> float:
        prior = self.PRIORS.get((source or "").lower(), self.default_prior)
        length_adj = min(len(text or "") / 400.0, 0.05)
        return float(np.clip(prior + length_adj, 0.0, 1.0))

    def predict_details(
        self,
        source: str,
        text: str,
        text_emb: np.ndarray,
        ticker_or_company: str = "",
    ) -> dict[str, Any]:
        value = self.predict(source, text, text_emb)
        if value < 0.25:
            label = "LOW"
        elif value > 0.75:
            label = "HIGH"
        else:
            label = "MEDIUM"
        return {
            "label": label,
            "value": value,
            "confidence": 0.5,
            "model_used": "heuristic",
        }


class SimpleTrustModel:
    """Trust predictor with trained model support and source-prior fallback.

    The class name is retained for compatibility with existing code.
    """

    def __init__(
        self,
        default_prior: float = 0.5,
        model_path: str | Path | None = None,
    ) -> None:
        self.default_prior = default_prior
        self.model_path = Path(model_path) if model_path is not None else _default_model_path()
        self.fallback = _SourcePriorTrustModel(default_prior=default_prior)
        self.artifact: dict[str, Any] | None = None
        self.model: Any | None = None
        self.label_to_value = dict(LABEL_TO_VALUE)
        self.model_available = False
        self.load_error: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            self.load_error = f"model file not found: {self.model_path}"
            logger.warning("Trust model fallback active: %s", self.load_error)
            return
        try:
            import joblib

            loaded = joblib.load(self.model_path)
            if isinstance(loaded, dict):
                self.artifact = loaded
                self.model = loaded.get("pipeline")
                self.label_to_value = {
                    str(k).upper(): float(v)
                    for k, v in loaded.get("label_to_value", LABEL_TO_VALUE).items()
                }
            else:
                self.model = loaded
                self.artifact = {"pipeline": loaded}
            if self.model is None:
                raise ValueError("artifact did not contain a pipeline")
            self.model_available = True
            logger.info("Loaded trust model from %s", self.model_path)
        except Exception as exc:  # pragma: no cover - defensive fallback
            self.model_available = False
            self.load_error = str(exc)
            logger.warning("Trust model fallback active: %s", exc)

    @property
    def is_active(self) -> bool:
        """True when the trained artifact loaded and is being used."""
        return self.model_available

    def predict(
        self,
        source: str,
        text: str,
        text_emb: np.ndarray,
        ticker_or_company: str = "",
    ) -> float:
        return float(
            self.predict_details(
                source,
                text,
                text_emb,
                ticker_or_company=ticker_or_company,
            )["value"]
        )

    def predict_details(
        self,
        source: str,
        text: str,
        text_emb: np.ndarray,
        ticker_or_company: str = "",
    ) -> dict[str, Any]:
        if not self.model_available or self.model is None:
            return self.fallback.predict_details(source, text, text_emb, ticker_or_company)
        try:
            model_text = _combine_text(source, text, ticker_or_company=ticker_or_company)
            label = str(self.model.predict([model_text])[0]).upper()
            value = float(self.label_to_value.get(label, 0.5))
            confidence = _confidence_from_estimator(self.model, model_text)
            return {
                "label": label,
                "value": float(np.clip(value, 0.0, 1.0)),
                "confidence": float(np.clip(confidence, 0.0, 1.0)),
                "model_used": "trained",
            }
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning("Trust inference failed; using heuristic fallback: %s", exc)
            return self.fallback.predict_details(source, text, text_emb, ticker_or_company)


class TrainedTrustModel(SimpleTrustModel):
    """Backward-compatible alias for the trained trust predictor."""
