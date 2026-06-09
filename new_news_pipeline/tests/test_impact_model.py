"""Tests for ImpactModel implementations.

- SupervisedImpactModel: always tested (no checkpoint needed for unit tests).
- StudentImpactModel: tested only when checkpoint exists at
  models/impact_student_cpu/best.pt (skipped otherwise).
- SupervisedImpactModel checkpoint tests: tested only when checkpoint exists at
  models/impact_supervised/impact_mlp.pt (skipped otherwise).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from new_news_pipeline.features.impact_model import (
    SupervisedImpactModel,
    HeuristicImpactModel,
    StudentImpactModel,
    make_impact_model,
)

REPO_ROOT       = Path(__file__).resolve().parents[2]
STUDENT_CKPT    = REPO_ROOT / "models" / "impact_student_cpu" / "best.pt"
SUPERVISED_CKPT = REPO_ROOT / "models" / "impact_supervised" / "impact_mlp.pt"


# ------------------------------------------------------------------
# SupervisedImpactModel (no checkpoint needed — tests the untrained model)
# ------------------------------------------------------------------

def test_supervised_impact_range():
    """Untrained model should still produce values in [0, 1]."""
    model = SupervisedImpactModel(emb_dim=32)
    emb = np.random.randn(32).astype(np.float32)
    for text, sentiment in [
        ("Company beats earnings expectations",  0.8),
        ("Massive fraud discovered at firm",    -0.9),
        ("Board appoints new CEO",               0.1),
        ("",                                     0.0),
    ]:
        imp = model.predict("AAPL", text, emb, sentiment=sentiment)
        assert 0.0 <= imp <= 1.0, f"impact out of range: {imp}"


def test_supervised_different_assets_differ():
    """Asset embedding should produce different outputs for different tickers."""
    model = SupervisedImpactModel(emb_dim=32)
    emb = np.random.randn(32).astype(np.float32)
    imp_aapl = model.predict("AAPL", "text", emb, sentiment=0.5)
    imp_tsla = model.predict("TSLA", "text", emb, sentiment=0.5)
    # With random init weights these will almost certainly differ
    assert imp_aapl != imp_tsla


def test_supervised_unknown_asset_fallback():
    """Empty asset_id should not crash — falls back to zero embedding."""
    model = SupervisedImpactModel(emb_dim=32)
    emb = np.random.randn(32).astype(np.float32)
    imp = model.predict("", "some news text", emb, sentiment=0.0)
    assert 0.0 <= imp <= 1.0


def test_supervised_save_load(tmp_path):
    """Save and reload should produce identical predictions."""
    model = SupervisedImpactModel(emb_dim=32)
    emb = np.random.randn(32).astype(np.float32)

    ckpt = tmp_path / "impact_mlp.pt"
    model.save(ckpt)

    loaded = SupervisedImpactModel.from_checkpoint(ckpt, device="cpu")
    imp_original = model.predict("AAPL", "text", emb, sentiment=0.3)
    imp_loaded   = loaded.predict("AAPL", "text", emb, sentiment=0.3)
    assert np.isclose(imp_original, imp_loaded, atol=1e-6), (
        f"original={imp_original}, loaded={imp_loaded}"
    )


def test_supervised_fit_reduces_loss():
    """A few training steps on synthetic data should reduce loss."""
    try:
        import torch

        torch.manual_seed(42)
    except Exception:
        pass
    np.random.seed(42)
    model = SupervisedImpactModel(emb_dim=16, hidden=64, dropout=0.0)
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(128):
        emb = rng.standard_normal(16).astype(np.float32)
        sentiment = float(rng.uniform(-1, 1))
        target = float(np.clip(0.5 + 0.25 * sentiment + 0.10 * np.tanh(emb[0]), 0.0, 1.0))
        samples.append(
            {
                "asset_id": "AAPL",
                "text_emb": emb,
                "sentiment": sentiment,
                "target": target,
            }
        )
    train, val = samples[:100], samples[100:]
    history = model.fit(train, val, epochs=8, batch_size=32, lr=3e-3, patience=10)
    assert history["train_loss"][0] >= history["train_loss"][-1], (
        "Loss should decrease or stay flat over 5 epochs on random data"
    )


# ------------------------------------------------------------------
# SupervisedImpactModel checkpoint (conditional)
# ------------------------------------------------------------------

@pytest.mark.skipif(not SUPERVISED_CKPT.exists(), reason="Supervised checkpoint not found")
def test_supervised_checkpoint_loads():
    model = SupervisedImpactModel.from_checkpoint(SUPERVISED_CKPT, device="cpu")
    emb = np.random.randn(model.emb_dim).astype(np.float32)
    imp = model.predict("AAPL", "Company beats earnings expectations", emb, sentiment=0.7)
    assert 0.0 <= imp <= 1.0


@pytest.mark.skipif(not SUPERVISED_CKPT.exists(), reason="Supervised checkpoint not found")
def test_supervised_via_factory():
    model = make_impact_model(
        use_supervised=True,
        supervised_checkpoint=SUPERVISED_CKPT,
        device="cpu",
    )
    assert isinstance(model, SupervisedImpactModel)


# ------------------------------------------------------------------
# StudentImpactModel (conditional)
# ------------------------------------------------------------------

@pytest.mark.skipif(not STUDENT_CKPT.exists(), reason="Student checkpoint not found")
def test_student_impact_loads():
    model = StudentImpactModel(checkpoint_path=STUDENT_CKPT, device="cpu")
    emb = np.zeros(32, dtype=np.float32)
    imp = model.predict("TSLA", "Tesla recalls vehicles due to safety issues", emb, sentiment=-0.6)
    assert 0.0 <= imp <= 1.0, f"impact out of range: {imp}"


@pytest.mark.skipif(not STUDENT_CKPT.exists(), reason="Student checkpoint not found")
def test_student_predict_label_probs():
    model = StudentImpactModel(checkpoint_path=STUDENT_CKPT, device="cpu")
    label, probs, conf = model.predict_label_probs(
        "Tesla recalls vehicles due to safety issues"
    )
    assert label in {"LOW", "MEDIUM", "HIGH"}
    assert probs.shape == (3,)
    assert np.isclose(probs.sum(), 1.0, atol=1e-3), f"probs sum = {probs.sum()}"
    assert 0.0 <= conf <= 1.0
    assert np.isclose(conf, probs.max(), atol=1e-5)


@pytest.mark.skipif(not STUDENT_CKPT.exists(), reason="Student checkpoint not found")
def test_student_empty_text():
    model = StudentImpactModel(checkpoint_path=STUDENT_CKPT, device="cpu")
    emb = np.zeros(32, dtype=np.float32)
    imp = model.predict("AAPL", "", emb, sentiment=0.0)
    assert 0.0 <= imp <= 1.0


@pytest.mark.skipif(not STUDENT_CKPT.exists(), reason="Student checkpoint not found")
def test_student_via_factory():
    model = make_impact_model(
        use_student=True,
        checkpoint_path=STUDENT_CKPT,
        device="cpu",
    )
    assert isinstance(model, StudentImpactModel)


# ------------------------------------------------------------------
# Factory
# ------------------------------------------------------------------

def test_factory_falls_back_with_no_flags():
    """Calling make_impact_model() with no flags returns the heuristic fallback."""
    model = make_impact_model()
    assert isinstance(model, HeuristicImpactModel)


def test_factory_falls_back_on_missing_supervised_checkpoint():
    model = make_impact_model(
        use_supervised=True,
        supervised_checkpoint="/nonexistent/impact_mlp.pt",
    )
    assert isinstance(model, HeuristicImpactModel)


def test_factory_falls_back_on_missing_student_checkpoint():
    model = make_impact_model(
        use_student=True,
        checkpoint_path="/nonexistent/best.pt",
    )
    assert isinstance(model, HeuristicImpactModel)


def test_factory_student_fallback_when_supervised_missing():
    """If supervised checkpoint is missing but student exists, student is returned."""
    if not STUDENT_CKPT.exists():
        pytest.skip("Student checkpoint not found")
    model = make_impact_model(
        use_supervised=True,
        supervised_checkpoint="/nonexistent/impact_mlp.pt",
        use_student=True,
        checkpoint_path=STUDENT_CKPT,
        device="cpu",
    )
    assert isinstance(model, StudentImpactModel)


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
