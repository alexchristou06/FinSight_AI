"""Impact model interface, heuristic placeholder, and trained student classifier.

The impact model estimates expected economic or price impact for a
(news, asset) pair.  Three implementations:

* ``HeuristicImpactModel`` – lightweight rule-based placeholder.
* ``StudentImpactModel``   – trained 3-class student classifier loaded
  from a ``best.pt`` checkpoint.  Predicts {LOW, MEDIUM, HIGH} then maps
  to a continuous scalar in [0, 1].

Both satisfy the ``ImpactModel`` Protocol so callers need not change.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, AutoModel  # ← add this
    _HAVE_TORCH = True
except Exception:
    torch = None   # type: ignore[assignment]
    nn = None      # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    AutoModel = None      # type: ignore[assignment]
    _HAVE_TORCH = False


# ---------------------------------------------------------------------------
# PyTorch module
# ---------------------------------------------------------------------------

if _HAVE_TORCH:
    class _FusionMLP(nn.Module):
        """Concat(text_emb, sentiment, asset_emb) → scalar impact ∈ [0,1]."""

        def __init__(
            self,
            emb_dim: int,
            num_assets: int,
            asset_emb_dim: int = 16,
            hidden: int = 256,
            dropout: float = 0.2,
        ) -> None:
            super().__init__()

            # Learned per-asset bias vector; index 0 = "unknown asset"
            self.asset_embedding = nn.Embedding(
                num_embeddings=num_assets + 1,   # +1 for the unknown bucket
                embedding_dim=asset_emb_dim,
                padding_idx=0,                   # zero-initialised, not trained
            )

            in_dim = emb_dim + 1 + asset_emb_dim   # text + sentiment + asset
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden // 2),
                nn.ReLU(),
                nn.Linear(hidden // 2, 1),
                nn.Sigmoid(),
            )

        def forward(
            self,
            text_emb: "torch.Tensor",    # (B, D)
            sentiment: "torch.Tensor",   # (B, 1)
            asset_idx: "torch.Tensor",   # (B,)  long tensor
        ) -> "torch.Tensor":             # (B, 1)
            a_emb = self.asset_embedding(asset_idx)          # (B, E)
            x = torch.cat([text_emb, sentiment, a_emb], dim=-1)
            return self.net(x)
        
    class _StudentClassifier(nn.Module):
        """Encoder + mean-pooling + linear head."""

        def __init__(self, encoder: nn.Module, hidden_size: int, num_labels: int) -> None:
            super().__init__()
            self.encoder = encoder
            self.head = nn.Linear(hidden_size, num_labels)

        def forward(self, input_ids, attention_mask=None, token_type_ids=None, **kwargs):
            enc_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
            if token_type_ids is not None:
                try:
                    out = self.encoder(**enc_kwargs, token_type_ids=token_type_ids)
                except TypeError:
                    out = self.encoder(**enc_kwargs)
            else:
                out = self.encoder(**enc_kwargs)
            hidden = out.last_hidden_state
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            else:
                pooled = hidden.mean(dim=1)
            return self.head(pooled)
else:
    _StudentClassifier = None  # type: ignore[assignment, misc]


# ---------------------------------------------------------------------------
# Asset ID → vocabulary index helper
# ---------------------------------------------------------------------------

class _AssetVocab:
    """Maps string asset IDs to integer indices in [1, num_assets].

    Index 0 is reserved for unseen / unknown assets (maps to zero embedding).
    Assets are hashed deterministically so the mapping is consistent across
    processes without needing to serialise the vocabulary.
    """

    def __init__(self, num_assets: int = 4096) -> None:
        self.num_assets = num_assets

    def __call__(self, asset_id: str) -> int:
        if not asset_id:
            return 0  # unknown
        h = int(hashlib.md5(asset_id.encode()).hexdigest(), 16)
        # Map to [1, num_assets] — never 0, that's reserved for unknown
        return (h % self.num_assets) + 1

# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

class ImpactModel(Protocol):  # Structural typing for flexibility
    """Interface for impact models."""
    def predict(self, asset_id: str, text: str, text_emb: np.ndarray, sentiment: float) -> float:  # pragma: no cover - interface
        """Predict impact in [0,1]."""
        ...



# ---------------------------------------------------------------------------
# Public model class
# ---------------------------------------------------------------------------

class SupervisedImpactModel:
    """Supervised regression model satisfying the ImpactModel Protocol.

    Can be used in three ways:

    1.  **Inference only** — load a saved checkpoint::

            model = SupervisedImpactModel.from_checkpoint("impact_mlp.pt")
            score = model.predict(asset_id, text, text_emb, sentiment)

    2.  **Fresh training** — create, train, save::

            model = SupervisedImpactModel(emb_dim=384)
            model.fit(train_samples, val_samples)
            model.save("impact_mlp.pt")

    3.  **Drop-in replacement** — satisfies ``ImpactModel`` Protocol, so
        existing callers need zero changes.

    Training sample format
    ----------------------
    Each sample is a dict::

        {
            "asset_id":  str,           # ticker / ISIN / any string key
            "text_emb":  np.ndarray,    # shape (D,), float32
            "sentiment": float,         # scalar in [-1, 1]
            "target":    float,         # impact label in [0, 1]
        }

    Typical targets: normalised |return| clipped to [0,1], or analyst labels
    mapped LOW→0.15, MEDIUM→0.50, HIGH→0.85.
    """

    def __init__(
        self,
        emb_dim: int = 384,
        num_assets: int = 4096,
        asset_emb_dim: int = 16,
        hidden: int = 256,
        dropout: float = 0.2,
        device: str = "cpu",
    ) -> None:
        if not _HAVE_TORCH:
            raise ImportError("torch is required. Install with: pip install torch")

        self.emb_dim = emb_dim
        self.num_assets = num_assets
        self.device = device
        self._vocab = _AssetVocab(num_assets)

        self._model = _FusionMLP(
            emb_dim=emb_dim,
            num_assets=num_assets,
            asset_emb_dim=asset_emb_dim,
            hidden=hidden,
            dropout=dropout,
        ).to(device)

    # ------------------------------------------------------------------
    # ImpactModel Protocol
    # ------------------------------------------------------------------

    def predict(
        self,
        asset_id: str,
        text: str,           # accepted for Protocol compatibility; unused
        text_emb: np.ndarray,
        sentiment: float,
    ) -> float:
        """Return impact scalar in [0, 1]."""
        self._model.eval()
        with torch.inference_mode():
            emb_t = torch.tensor(text_emb, dtype=torch.float32, device=self.device).unsqueeze(0)
            sent_t = torch.tensor([[sentiment]], dtype=torch.float32, device=self.device)
            idx_t = torch.tensor([self._vocab(asset_id)], dtype=torch.long, device=self.device)
            out = self._model(emb_t, sent_t, idx_t)  # (1, 1)
        return float(out.squeeze())

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        train_samples: List[Dict],
        val_samples: Optional[List[Dict]] = None,
        *,
        epochs: int = 20,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 5,
        loss: str = "huber",   # "huber" | "mse"
    ) -> Dict[str, List[float]]:
        """Train the fusion MLP.

        Returns a history dict with ``train_loss`` and ``val_loss`` lists.
        Early stopping is applied when *val_samples* is provided.
        """
        criterion = nn.HuberLoss() if loss == "huber" else nn.MSELoss()
        optimiser = torch.optim.AdamW(
            self._model.parameters(), lr=lr, weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        best_val, no_improve = float("inf"), 0
        best_state = None

        for epoch in range(epochs):
            self._model.train()
            train_loss = self._run_epoch(
                train_samples, criterion, optimiser, batch_size, training=True
            )
            scheduler.step()
            history["train_loss"].append(train_loss)

            val_loss = 0.0
            if val_samples:
                self._model.eval()
                with torch.inference_mode():
                    val_loss = self._run_epoch(
                        val_samples, criterion, None, batch_size, training=False
                    )
                history["val_loss"].append(val_loss)

                if val_loss < best_val:
                    best_val = val_loss
                    no_improve = 0
                    best_state = {
                        k: v.clone() for k, v in self._model.state_dict().items()
                    }
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        print(f"[INFO] Early stop at epoch {epoch+1} (best val={best_val:.5f})")
                        break

            print(
                f"  Epoch {epoch+1:>3}/{epochs}  "
                f"train={train_loss:.5f}"
                + (f"  val={val_loss:.5f}" if val_samples else "")
            )

        # Restore best weights
        if best_state is not None:
            self._model.load_state_dict(best_state)

        return history

    def _run_epoch(
        self,
        samples: List[Dict],
        criterion: "nn.Module",
        optimiser: "Optional[torch.optim.Optimizer]",
        batch_size: int,
        training: bool,
    ) -> float:
        """Single pass over *samples*; returns mean loss."""
        indices = np.random.permutation(len(samples)) if training else np.arange(len(samples))
        total_loss, n_batches = 0.0, 0

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            batch = [samples[i] for i in batch_idx]

            emb = torch.tensor(
                np.stack([s["text_emb"] for s in batch]), dtype=torch.float32, device=self.device
            )
            sent = torch.tensor(
                [[s["sentiment"]] for s in batch], dtype=torch.float32, device=self.device
            )
            asset = torch.tensor(
                [self._vocab(s["asset_id"]) for s in batch], dtype=torch.long, device=self.device
            )
            target = torch.tensor(
                [[s["target"]] for s in batch], dtype=torch.float32, device=self.device
            )

            pred = self._model(emb, sent, asset)
            loss = criterion(pred, target)

            if training and optimiser is not None:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=1.0)
                optimiser.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save model weights and hyperparameters to *path* (.pt file)."""
        torch.save(
            {
                "state_dict":     self._model.state_dict(),
                "emb_dim":        self.emb_dim,
                "num_assets":     self.num_assets,
                "asset_emb_dim":  self._model.asset_embedding.embedding_dim,
                "hidden":         self._model.net[0].out_features,
                "dropout":        self._model.net[2].p,
            },
            str(path),
        )
        print(f"[INFO] SupervisedImpactModel saved to {path}")

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: str = "cpu"
    ) -> "SupervisedImpactModel":
        """Load a previously saved model."""
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        obj = cls(
            emb_dim=ckpt["emb_dim"],
            num_assets=ckpt["num_assets"],
            asset_emb_dim=ckpt["asset_emb_dim"],
            hidden=ckpt["hidden"],
            dropout=ckpt["dropout"],
            device=device,
        )
        obj._model.load_state_dict(ckpt["state_dict"])
        obj._model.to(device)
        print(f"[INFO] SupervisedImpactModel loaded from {path}")
        return obj

# ---------------------------------------------------------------------------
# Trained student classifier
# ---------------------------------------------------------------------------

_DEFAULT_LABEL2ID: Dict[str, int] = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
_LABEL_TO_BASE: Dict[str, float] = {"LOW": 0.15, "MEDIUM": 0.50, "HIGH": 0.85}


class HeuristicImpactModel:
    """Heuristic impact model using sentiment and text length.

    Computes impact as sigmoid(|sentiment| * length_factor), where
    length_factor = min(1.0, text_length / 100). This provides a
    simple surrogate for potential economic impact.
    """

    def __init__(self) -> None:
        pass

    def predict(self, asset_id: str, text: str, text_emb: np.ndarray, sentiment: float) -> float:
        """Predict impact in [0, 1] using heuristic."""
        text_length = len(text.split()) if text else 0
        length_factor = min(1.0, text_length / 100.0)
        raw_score = abs(sentiment) * length_factor
        # Sigmoid to map to [0, 1]
        return 1.0 / (1.0 + np.exp(-raw_score))

    def predict_label_probs(self, text: str, asset_id: str, text_emb: np.ndarray, sentiment: float) -> Tuple[str, np.ndarray, float]:
        """Return (label, probs [LOW, MEDIUM, HIGH], confidence)."""
        impact = self.predict(asset_id, text, text_emb, sentiment)
        if impact < 0.3:
            label = "LOW"
            probs = np.array([0.8, 0.15, 0.05])
        elif impact < 0.7:
            label = "MEDIUM"
            probs = np.array([0.1, 0.8, 0.1])
        else:
            label = "HIGH"
            probs = np.array([0.05, 0.15, 0.8])
        conf = float(probs.max())
        return label, probs, conf


class StudentImpactModel:
    """Trained 3-class student classifier for news impact.

    Loads a ``best.pt`` checkpoint containing:
        * ``state_dict`` (or top-level weight keys)
        * optional ``model_name`` / ``encoder_name``
        * optional ``label2id`` / ``id2label``

    Maps predicted class to a base scalar then adjusts by confidence::

        adj   = (conf - 1/3) * conf_scale
        impact = clip(base + adj, 0, 1)

    Satisfies the ``ImpactModel`` Protocol.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "cpu",
        max_length: int = 192,
        conf_scale: float = 0.20,
        cache_size: int = 50_000,
    ) -> None:
        if not _HAVE_TORCH:
            raise ImportError(
                "torch and transformers are required for StudentImpactModel. "
                "Install with: pip install torch transformers"
            )
        self.device = device
        self.max_length = max_length
        self.conf_scale = conf_scale
        self.cache_size = cache_size
        self._cache: Dict[str, Tuple[str, np.ndarray, float]] = {}

        # --- Load checkpoint ---
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        encoder_name: str = (
            ckpt.get("model_name")
            or ckpt.get("encoder_name")
            or "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.label2id: Dict[str, int] = ckpt.get("label2id", _DEFAULT_LABEL2ID)
        self.id2label: Dict[int, str] = ckpt.get(
            "id2label", {v: k for k, v in self.label2id.items()}
        )
        # Ensure int keys in id2label
        self.id2label = {int(k): v for k, v in self.id2label.items()}

        state_dict = ckpt.get("state_dict", ckpt)

        # --- Build model ---
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        encoder = AutoModel.from_pretrained(encoder_name)
        hidden_size: int = encoder.config.hidden_size
        num_labels = len(self.label2id)

        self._model = _StudentClassifier(encoder, hidden_size, num_labels)
        self._model.load_state_dict(state_dict, strict=False)
        self._model.to(self.device)
        self._model.eval()

        print(
            f"[INFO] StudentImpactModel loaded from {checkpoint_path} "
            f"(encoder={encoder_name}, labels={self.label2id}, device={self.device})"
        )

    # ---- ImpactModel Protocol ----

    def predict(self, asset_id: str, text: str, text_emb: np.ndarray, sentiment: float) -> float:
        """Predict impact in [0, 1] from text only.

        ``asset_id``, ``text_emb``, and ``sentiment`` are accepted for
        interface compatibility but unused by the student classifier.
        """
        label, _probs, conf = self._classify(text)
        base = _LABEL_TO_BASE.get(label, 0.50)
        adj = (conf - 1.0 / 3.0) * self.conf_scale
        return float(np.clip(base + adj, 0.0, 1.0))

    def predict_label_probs(self, text: str, **_kw) -> Tuple[str, np.ndarray, float]:
        """Return (label, probs shape (3,) [LOW, MEDIUM, HIGH], conf)."""
        return self._classify(text)

    # ---- Internal helpers ----

    def _classify(self, text: str) -> Tuple[str, np.ndarray, float]:
        """Return (label, probs_np ordered [LOW,MEDIUM,HIGH], confidence)."""
        if not text:
            probs = np.full(3, 1.0 / 3.0, dtype=np.float32)
            return "MEDIUM", probs, 1.0 / 3.0

        cached = self._cache.get(text)
        if cached is not None:
            return cached

        with torch.inference_mode():
            tokens = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_length,
                padding=False,
                return_tensors="pt",
            )
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            logits = self._model(**tokens)            # (1, num_labels)
            probs_t = torch.softmax(logits, dim=-1)   # (1, num_labels)

            # Reorder to guaranteed [LOW, MEDIUM, HIGH]
            order = [self.label2id[lab] for lab in ("LOW", "MEDIUM", "HIGH")]
            probs_ordered = probs_t[0, order]
            probs_np = probs_ordered.cpu().numpy().astype(np.float32)

            conf_val = float(probs_np.max())
            label = ("LOW", "MEDIUM", "HIGH")[int(probs_np.argmax())]

        result = (label, probs_np, conf_val)

        # Simple bounded cache
        if len(self._cache) >= self.cache_size:
            self._cache.clear()
        self._cache[text] = result
        return result



# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def make_impact_model(
    *,
    use_student: bool = False,
    use_supervised: bool = False,
    supervised_checkpoint: Optional[str | Path] = None,
    checkpoint_path: Optional[str | Path] = None,
    device: str = "cpu",
) -> "ImpactModel":
    """Create an ImpactModel based on configuration.

    Priority order:
        1. SupervisedImpactModel  (use_supervised=True + valid checkpoint)
        2. StudentImpactModel     (use_student=True + valid checkpoint)
        3. HeuristicImpactModel   (fallback, always succeeds)
    """
    if use_supervised:
        if supervised_checkpoint is None:
            repo_root = Path(__file__).resolve().parents[2]
            supervised_checkpoint = repo_root / "models" / "impact_supervised" / "impact_mlp.pt"
        cp = Path(supervised_checkpoint)
        if cp.exists():
            try:
                return SupervisedImpactModel.from_checkpoint(cp, device=device)
            except Exception as exc:
                print(f"[WARN] SupervisedImpactModel failed to load ({exc}); trying StudentImpactModel.")
        else:
            print(f"[WARN] Supervised checkpoint not found at {cp}; trying StudentImpactModel.")

    if use_student:
        if checkpoint_path is None:
            repo_root = Path(__file__).resolve().parents[2]
            checkpoint_path = repo_root / "models" / "impact_student_cpu" / "best.pt"
        cp = Path(checkpoint_path)
        if cp.exists():
            try:
                return StudentImpactModel(checkpoint_path=cp, device=device)
            except Exception as exc:
                print(f"[WARN] StudentImpactModel failed to load ({exc}); falling back to HeuristicImpactModel.")
        else:
            print(f"[WARN] Checkpoint not found at {cp}; falling back to HeuristicImpactModel.")

    # Fallback to heuristic
    print("[INFO] Using HeuristicImpactModel as fallback.")
    return HeuristicImpactModel()
