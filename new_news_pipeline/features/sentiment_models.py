"""Sentiment model interfaces and implementations.

Provides a generic `SentimentModel` interface plus concrete FinBERT-based
and dummy implementations. FinBERT usage is optional and guarded behind
transformers import checks for lightweight environments.

TODO: Calibrate sentiment probabilities using historical label
    distributions (e.g., Platt scaling or temperature scaling).
TODO: Add support for multilingual finance sentiment models.
TODO: Provide batch predict interface for throughput.
"""
from __future__ import annotations

from typing import Tuple, Dict, List, Literal, Union
import numpy as np

try:  # pragma: no cover - optional dependency path
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    _HAVE_TRANSFORMERS = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    AutoModelForSequenceClassification = None  # type: ignore
    _HAVE_TRANSFORMERS = False


class SentimentModel:
    """Abstract sentiment model interface."""
    def predict(self, text: str) -> Tuple[float, np.ndarray]:  # pragma: no cover - interface
        """Predict sentiment for text.

        Returns:
            (sentiment_score, sentiment_probs)
            sentiment_score: float in [-1, 1]
            sentiment_probs: np.ndarray shape (3,) => [p_neg, p_neu, p_pos]
        """
        raise NotImplementedError


class DummySentimentModel(SentimentModel):
    """Fallback sentiment model returning neutral scores."""
    def predict(self, text: str) -> Tuple[float, np.ndarray]:
        probs = np.array([0.33, 0.34, 0.33], dtype=np.float32)
        return 0.0, probs
        # TODO: Allow injection of random slight perturbations for stress testing.


class FinBertSentimentModel(SentimentModel):
    """FinBERT-based sentiment classification.

    Maps raw logits to probabilities via softmax and converts to a
    scalar sentiment in [-1, 1] using: score = p_pos - p_neg.
    """
    def __init__(self, model_name: str = "yiyanghkust/finbert-tone", device: str | None = None):
        if not _HAVE_TRANSFORMERS:
            raise ImportError("transformers/torch not available; cannot init FinBertSentimentModel.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        if device is None:
            device = "cuda" if torch and torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(self.device)
        # TODO: Consider loading with torch.compile() for performance (PyTorch 2.x).

    def predict(self, text: str) -> Tuple[float, np.ndarray]:
        assert _HAVE_TRANSFORMERS, "FinBertSentimentModel requires transformers/torch"
        with torch.no_grad():
            tokens = self.tokenizer(text, truncation=True, max_length=128, return_tensors="pt")
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            logits = self.model(**tokens).logits.squeeze(0)
            probs_t = torch.softmax(logits, dim=-1)
            probs = probs_t.cpu().numpy().astype(np.float32)
        # Assume order: [negative, neutral, positive]
        p_neg, p_neu, p_pos = probs.tolist()
        score = float(p_pos - p_neg)  # in [-1, 1] as a rough mapping
        return score, probs
        # TODO: Add neutral threshold tuning based on validation set.


class FinBertSentimentModelV2(SentimentModel):
    """FinBERT-based sentiment classification with robust label mapping and chunking.

    Key differences vs V1:
        - Infers label order from model.config.id2label/label2id.
        - Supports configurable max_length and optional token-space chunking.
        - Adds optional batch inference via predict_batch().
    """
    def __init__(
        self,
        model_name: str = "yiyanghkust/finbert-tone",
        device: str | None = None,
        max_length: int = 256,
        stride: int = 128,
        enable_chunking: bool = True,
        chunk_agg: Literal["mean"] = "mean",
        max_chunks: int = 32,
    ) -> None:
        if not _HAVE_TRANSFORMERS:
            raise ImportError("transformers/torch not available; cannot init FinBertSentimentModelV2.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        if device is None:
            device = "cuda" if torch and torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(self.device)
        self.max_length = max_length
        self.stride = stride if stride > 0 else max(1, max_length // 2)
        self.enable_chunking = enable_chunking
        self.chunk_agg = chunk_agg
        self.max_chunks = max_chunks
        self._label_indices = self._infer_label_indices()

    def _normalize_label(self, label: str) -> str:
        return label.lower().replace("_", "").replace("-", "").replace(" ", "")

    def _infer_label_indices(self) -> Dict[str, int]:
        id2label = getattr(self.model.config, "id2label", None)
        label2id = getattr(self.model.config, "label2id", None)

        if not id2label and label2id:
            id2label = {v: k for k, v in label2id.items()}

        indices: Dict[str, int] = {}
        if isinstance(id2label, dict):
            for idx, raw in id2label.items():
                norm = self._normalize_label(str(raw))
                if "neg" in norm and "neg" not in indices:
                    indices["neg"] = int(idx)
                if ("neu" in norm or "neutral" in norm) and "neu" not in indices:
                    indices["neu"] = int(idx)
                if "pos" in norm and "pos" not in indices:
                    indices["pos"] = int(idx)

        if set(indices.keys()) != {"neg", "neu", "pos"}:
            print(
                "[WARN] FinBertSentimentModelV2: could not infer label order from id2label; "
                "falling back to assumed order [neg, neu, pos]."
            )
            return {"neg": 0, "neu": 1, "pos": 2}

        return indices

    def _logits_to_ordered_probs(self, logits_tensor) -> np.ndarray:
        probs_t = torch.softmax(logits_tensor, dim=-1)
        probs = probs_t.detach().cpu().numpy().astype(np.float32)
        idx_neg = self._label_indices["neg"]
        idx_neu = self._label_indices["neu"]
        idx_pos = self._label_indices["pos"]
        ordered = np.array([probs[idx_neg], probs[idx_neu], probs[idx_pos]], dtype=np.float32)
        return ordered

    def _encode_single_truncated(self, text: str) -> np.ndarray:
        tokens = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        logits = self.model(**tokens).logits.squeeze(0)
        return self._logits_to_ordered_probs(logits)

    def _encode_single_chunked(
        self,
        text: str,
        return_chunk_probs: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        raw = self.tokenizer(
            text,
            truncation=False,
            add_special_tokens=True,
            return_tensors="pt",
        )
        input_ids = raw["input_ids"].squeeze(0).tolist()

        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id

        if cls_id is not None and len(input_ids) > 0 and input_ids[0] == cls_id:
            input_ids = input_ids[1:]
        if sep_id is not None and len(input_ids) > 0 and input_ids[-1] == sep_id:
            input_ids = input_ids[:-1]

        max_inner = max(1, self.max_length - 2)
        stride = min(self.stride, max_inner)

        chunks: List[List[int]] = []
        truncated = False
        start = 0
        while start < len(input_ids):
            if len(chunks) >= self.max_chunks:
                truncated = True
                break
            end = min(start + max_inner, len(input_ids))
            window = input_ids[start:end]
            if cls_id is not None:
                window = [cls_id] + window
            if sep_id is not None:
                window = window + [sep_id]
            chunks.append(window)
            if end == len(input_ids):
                break
            start = max(0, end - stride)

        if truncated:
            print("[WARN] FinBertSentimentModelV2: max_chunks cap reached; truncating chunk evaluation.")

        chunk_probs: List[np.ndarray] = []
        for ids in chunks:
            ids_t = torch.tensor([ids], dtype=torch.long, device=self.device)
            mask_t = torch.ones_like(ids_t, device=self.device)
            logits = self.model(input_ids=ids_t, attention_mask=mask_t).logits.squeeze(0)
            chunk_probs.append(self._logits_to_ordered_probs(logits))

        stacked = np.stack(chunk_probs, axis=0)
        if self.chunk_agg == "mean":
            mean_probs = stacked.mean(axis=0).astype(np.float32)
        else:
            mean_probs = stacked.mean(axis=0).astype(np.float32)

        if return_chunk_probs:
            return mean_probs, stacked.astype(np.float32)
        return mean_probs

    def predict(self, text: str) -> Tuple[float, np.ndarray]:
        assert _HAVE_TRANSFORMERS, "FinBertSentimentModelV2 requires transformers/torch"
        with torch.no_grad():
            if not self.enable_chunking:
                probs = self._encode_single_truncated(text)
            else:
                raw = self.tokenizer(text, truncation=False, add_special_tokens=True)
                length = len(raw.get("input_ids", []))
                if length <= self.max_length:
                    probs = self._encode_single_truncated(text)
                else:
                    probs = self._encode_single_chunked(text)
        p_neg, p_neu, p_pos = probs.tolist()
        score = float(p_pos - p_neg)
        return score, probs

    def predict_batch(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        assert _HAVE_TRANSFORMERS, "FinBertSentimentModelV2 requires transformers/torch"
        if len(texts) == 0:
            return np.array([], dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        lengths = self.tokenizer(texts, truncation=False, add_special_tokens=True)["input_ids"]
        any_long = any(len(ids) > self.max_length for ids in lengths)
        if any_long and self.enable_chunking:
            scores: List[float] = []
            probs_list: List[np.ndarray] = []
            for t in texts:
                score, probs = self.predict(t)
                scores.append(score)
                probs_list.append(probs)
            return np.array(scores, dtype=np.float32), np.stack(probs_list, axis=0)

        with torch.no_grad():
            tokens = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            logits = self.model(**tokens).logits
            probs_list = []
            for i in range(logits.shape[0]):
                probs_list.append(self._logits_to_ordered_probs(logits[i]))

        probs_arr = np.stack(probs_list, axis=0)
        scores = (probs_arr[:, 2] - probs_arr[:, 0]).astype(np.float32)
        return scores, probs_arr

    def predict_with_chunks(self, text: str) -> Tuple[float, np.ndarray, np.ndarray]:
        """Return (score, probs, chunk_probs) for diagnostics."""
        assert _HAVE_TRANSFORMERS, "FinBertSentimentModelV2 requires transformers/torch"
        with torch.no_grad():
            raw = self.tokenizer(text, truncation=False, add_special_tokens=True)
            length = len(raw.get("input_ids", []))
            if length <= self.max_length or not self.enable_chunking:
                probs = self._encode_single_truncated(text)
                chunk_probs = probs.reshape(1, 3)
            else:
                probs, chunk_probs = self._encode_single_chunked(text, return_chunk_probs=True)

        p_neg, p_neu, p_pos = probs.tolist()
        score = float(p_pos - p_neg)
        return score, probs, chunk_probs
