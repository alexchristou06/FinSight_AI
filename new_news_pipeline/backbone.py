"""Text backbone abstractions for the interpretable news pipeline.

Provides a minimal interface (`TextBackbone`) and a HuggingFace
implementation (`HuggingFaceBackbone`). The backbone is responsible for
turning raw text into a single fixed-size embedding vector. No model
heads or projection MLPs are included here.

TODO: Add caching layer for repeated headline encodes during intraday
    streaming (e.g., memoization keyed by normalized text).
TODO: Support batched encode interface for throughput improvements.
TODO: Evaluate mixed precision (fp16) and quantization for latency gains.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional
import numpy as np

# Optional heavy imports guarded to keep lightweight environments usable.
try:  # pragma: no cover - optional dependency path
    import torch
    from transformers import AutoTokenizer, AutoModel
    _HAVE_TRANSFORMERS = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    AutoModel = None  # type: ignore
    _HAVE_TRANSFORMERS = False


class TextBackbone:
    """Abstract-ish backbone interface.

    Concrete implementations must set `d_model` and implement `encode`.
    """
    d_model: int

    def encode(self, text: str) -> np.ndarray:  # pragma: no cover - interface
        """Encode text into a normalized embedding vector.

        Args:
            text: Raw input string.
        Returns:
            L2-normalized embedding (float32) of shape (d_model,).
        """
        raise NotImplementedError


@dataclass
class DummyBackbone(TextBackbone):
    """Deterministic dummy backbone useful for tests.

    Produces a hash-based pseudo-embedding with fixed dimensionality.
    """
    d_model: int = 32

    def encode(self, text: str) -> np.ndarray:
        # Simple reversible hash -> integer stream
        h = abs(hash(text))
        vals = [(h >> (i * 8)) & 0xFF for i in range(self.d_model)]
        arr = np.array(vals, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if norm > 1e-8:
            arr /= norm
        return arr
        # TODO: Add optional deterministic salt parameter for scenario analysis.


class HuggingFaceBackbone(TextBackbone):
    """HuggingFace-based backbone with simple CLS/mean pooling.

    Args:
        model_name: HuggingFace model identifier.
        device: Torch device string ("cuda" | "cpu") or None for auto.
        max_length: Max sequence length for tokenizer truncation.
        pooling: "cls" or "mean" pooling strategy.

    Raises:
        ImportError: If transformers/torch are not available.
    """
    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        max_length: int = 128,
        pooling: Literal["cls", "mean"] = "cls",
    ) -> None:
        if not _HAVE_TRANSFORMERS:
            raise ImportError("transformers/torch not available; cannot init HuggingFaceBackbone.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        if device is None:
            device = "cuda" if torch and torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(self.device)
        self.max_length = max_length
        self.pooling = pooling
        self.d_model = self.model.config.hidden_size

    def encode(self, text: str) -> np.ndarray:
        assert _HAVE_TRANSFORMERS, "HuggingFaceBackbone requires transformers/torch"
        with torch.no_grad():
            tokens = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            out = self.model(**tokens)
            if self.pooling == "cls":
                emb = out.last_hidden_state[:, 0, :]
            else:  # mean pooling over valid tokens
                mask = tokens["attention_mask"].unsqueeze(-1)
                summed = (out.last_hidden_state * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1)
                emb = summed / counts
            arr = emb.squeeze(0).cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(arr)
        if norm > 1e-8:
            arr /= norm
        return arr
