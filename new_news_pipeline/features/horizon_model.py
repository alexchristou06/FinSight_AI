"""Horizon model interface with trained-model fallback.

The pipeline consumes a scalar horizon value:
    SHORT -> 0.0, MEDIUM -> 0.5, LONG -> 1.0

If ``models/news/horizon_model.joblib`` is present, ``SupervisedHorizonModel``
uses the trained sklearn text classifier.  If loading or inference fails, it
falls back to the original lightweight heuristic behavior.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

LABEL_TO_VALUE = {"SHORT": 0.0, "MEDIUM": 0.5, "LONG": 1.0}
VALUE_TO_LABEL = {0.0: "SHORT", 0.5: "MEDIUM", 1.0: "LONG"}
LABEL_ORDER = ("SHORT", "MEDIUM", "LONG")
LEGACY_LABEL_ORDER = ("LOW", "MEDIUM", "HIGH")
LEGACY_LABEL_MAP = {"SHORT": "LOW", "MEDIUM": "MEDIUM", "LONG": "HIGH"}


class HorizonModel(Protocol):
    """Interface for horizon models."""

    def predict(
        self,
        text: str,
        text_emb: np.ndarray,
        source: str = "",
        ticker_or_company: str = "",
    ) -> float:  # pragma: no cover - interface
        """Predict horizon relevance in [0, 1]."""
        ...


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_model_path() -> Path:
    return _repo_root() / "models" / "news" / "horizon_model.joblib"


def _combine_text(text: str, source: str = "", ticker_or_company: str = "") -> str:
    parts = [
        f"source: {source}",
        f"ticker: {ticker_or_company}",
        f"text: {text or ''}",
    ]
    return "\n".join(part for part in parts if part.strip())


def _confidence_from_estimator(model: Any, model_text: str, label: str) -> float:
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([model_text])[0]
        return float(np.max(probs))
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function([model_text]))
        raw = raw.reshape(-1)
        if raw.size == 0:
            return 0.5
        margin = float(np.max(raw) - np.partition(raw, -2)[-2]) if raw.size > 1 else abs(float(raw[0]))
        return float(np.clip(0.5 + margin / 10.0, 0.5, 0.95))
    return 0.5


def _peaked_probs(label: str, labels: tuple[str, ...], confidence: float) -> np.ndarray:
    confidence = float(np.clip(confidence, 1.0 / len(labels), 1.0))
    remaining = max(0.0, 1.0 - confidence)
    probs = np.full(len(labels), remaining / max(1, len(labels) - 1), dtype=np.float32)
    if label in labels:
        probs[labels.index(label)] = confidence
    total = float(probs.sum())
    return probs / total if total > 0 else np.full(len(labels), 1.0 / len(labels), dtype=np.float32)


def _class_probs(model: Any, model_text: str) -> np.ndarray | None:
    if not hasattr(model, "predict_proba"):
        return None
    raw_probs = np.asarray(model.predict_proba([model_text])[0], dtype=np.float32)
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        classes = getattr(model.named_steps.get("clf"), "classes_", None)
    if classes is None:
        return None

    probs = np.zeros(len(LABEL_ORDER), dtype=np.float32)
    for cls, prob in zip(classes, raw_probs):
        cls_name = str(cls).upper()
        if cls_name in LABEL_ORDER:
            probs[LABEL_ORDER.index(cls_name)] = float(prob)
    total = float(probs.sum())
    return probs / total if total > 0 else None


class HeuristicHorizonModel:
    """Heuristic horizon model using text length."""

    def predict(self, text: str, text_emb: np.ndarray) -> float:
        text_length = len(text.split()) if text else 0
        raw_score = min(1.0, text_length / 200.0)
        return float(1.0 / (1.0 + np.exp(-raw_score)))

    def predict_details(
        self,
        text: str,
        text_emb: np.ndarray,
        source: str = "",
        ticker_or_company: str = "",
    ) -> dict[str, Any]:
        value = self.predict(text, text_emb)
        if value < 0.25:
            label = "SHORT"
        elif value > 0.75:
            label = "LONG"
        else:
            label = "MEDIUM"
        return {
            "label": label,
            "value": value,
            "confidence": 0.5,
            "model_used": "heuristic",
        }


class SupervisedHorizonModel:
    """Model-backed horizon predictor with heuristic fallback.

    The name is retained for compatibility with existing imports in
    ``dataset_builder.news_features``.
    """

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path is not None else _default_model_path()
        self.fallback = HeuristicHorizonModel()
        self.artifact: dict[str, Any] | None = None
        self.model: Any | None = None
        self.label_to_value = dict(LABEL_TO_VALUE)
        self.model_available = False
        self.load_error: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            self.load_error = f"model file not found: {self.model_path}"
            logger.warning("Horizon model fallback active: %s", self.load_error)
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
            logger.info("Loaded horizon model from %s", self.model_path)
        except Exception as exc:  # pragma: no cover - defensive fallback
            self.model_available = False
            self.load_error = str(exc)
            logger.warning("Horizon model fallback active: %s", exc)

    @property
    def is_active(self) -> bool:
        """True when the trained artifact loaded and is being used."""
        return self.model_available

    def predict(
        self,
        text: str,
        text_emb: np.ndarray,
        source: str = "",
        ticker_or_company: str = "",
    ) -> float:
        return float(
            self.predict_details(
                text,
                text_emb,
                source=source,
                ticker_or_company=ticker_or_company,
            )["value"]
        )

    def predict_details(
        self,
        text: str,
        text_emb: np.ndarray,
        source: str = "",
        ticker_or_company: str = "",
    ) -> dict[str, Any]:
        if not self.model_available or self.model is None:
            return self.fallback.predict_details(text, text_emb, source, ticker_or_company)
        try:
            model_text = _combine_text(text, source=source, ticker_or_company=ticker_or_company)
            label = str(self.model.predict([model_text])[0]).upper()
            value = float(self.label_to_value.get(label, 0.5))
            confidence = _confidence_from_estimator(self.model, model_text, label)
            return {
                "label": label,
                "value": float(np.clip(value, 0.0, 1.0)),
                "confidence": float(np.clip(confidence, 0.0, 1.0)),
                "model_used": "trained",
            }
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning("Horizon inference failed; using heuristic fallback: %s", exc)
            return self.fallback.predict_details(text, text_emb, source, ticker_or_company)

    def predict_label_probs(
        self,
        text: str,
        text_emb: np.ndarray | None = None,
        source: str = "",
        ticker_or_company: str = "",
        **_: Any,
    ) -> tuple[str, np.ndarray, float]:
        """Return legacy LOW/MEDIUM/HIGH probabilities for old smoke tests.

        The horizon model's primary labels remain SHORT/MEDIUM/LONG.  This
        method maps those labels to LOW/MEDIUM/HIGH because an older pipeline
        contract test calls this method on the horizon class by mistake.
        """
        emb = text_emb if text_emb is not None else np.zeros(1, dtype=np.float32)
        details = self.predict_details(
            text,
            emb,
            source=source,
            ticker_or_company=ticker_or_company,
        )
        horizon_label = str(details["label"]).upper()
        legacy_label = LEGACY_LABEL_MAP.get(horizon_label, "MEDIUM")

        probs: np.ndarray | None = None
        if self.model_available and self.model is not None:
            try:
                model_text = _combine_text(text, source=source, ticker_or_company=ticker_or_company)
                probs = _class_probs(self.model, model_text)
            except Exception:  # pragma: no cover - compatibility path only
                probs = None

        if probs is None:
            probs = _peaked_probs(horizon_label, LABEL_ORDER, float(details.get("confidence", 0.5)))
        confidence = float(np.clip(np.max(probs), 0.0, 1.0))
        return legacy_label, probs.astype(np.float32), confidence


class TrainedHorizonModel(SupervisedHorizonModel):
    """Backward-compatible alias for the trained horizon predictor."""
