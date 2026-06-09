"""Backward-compatible trust model import path.

Canonical implementation: ``new_news_pipeline.features.trust_model``.
Keep this wrapper thin so model logic cannot drift across modules.
"""
from .features.trust_model import *  # noqa: F401,F403
