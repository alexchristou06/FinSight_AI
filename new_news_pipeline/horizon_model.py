"""Backward-compatible horizon model import path.

Canonical implementation: ``new_news_pipeline.features.horizon_model``.
Keep this wrapper thin so model logic cannot drift across modules.
"""
from .features.horizon_model import *  # noqa: F401,F403
