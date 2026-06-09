"""Ticker linker v2: fuzzy entity match + optional embedding similarity.

Uses a KB built from the S&P 500 constituents table.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import re

import numpy as np

from ..backbone import TextBackbone

try:  # optional
    from rapidfuzz import fuzz  # type: ignore
    _HAS_RAPIDFUZZ = True
except Exception:  # pragma: no cover
    _HAS_RAPIDFUZZ = False

try:  # optional
    import spacy  # type: ignore
    _HAS_SPACY = True
except Exception:  # pragma: no cover
    _HAS_SPACY = False

try:  # optional
    from difflib import SequenceMatcher
except Exception:  # pragma: no cover
    SequenceMatcher = None


@dataclass
class TickerLinkerV2Config:
    top_k: int = 5
    sim_threshold: float = 0.3
    fuzzy_threshold: float = 0.75
    use_embeddings: bool = True


class TickerLinkerV2:
    def __init__(
        self,
        backbone: TextBackbone,
        config: TickerLinkerV2Config,
        kb_path: Optional[str | Path] = None,
    ) -> None:
        self.backbone = backbone
        self.config = config
        self.kb_path = (
            Path(kb_path)
            if kb_path
            else Path(__file__).resolve().parents[1] / "assets" / "sp500_ticker_kb.json"
        )
        self.kb: Dict[str, Dict[str, object]] = {}
        self.tickers: List[str] = []
        self.profile_texts: List[str] = []
        self.alias_entries: List[Tuple[str, str]] = []
        self._embeddings: Optional[np.ndarray] = None
        self._nlp = None
        self._load_kb()
        self._maybe_load_spacy()
        if self.config.use_embeddings:
            self._precompute_embeddings()

    def _load_kb(self) -> None:
        with self.kb_path.open("r", encoding="utf-8") as f:
            self.kb = json.load(f)
        if not isinstance(self.kb, dict) or not self.kb:
            raise ValueError("KB JSON is empty or not a dict.")
        self.tickers = list(self.kb.keys())
        self.profile_texts = []
        for t in self.tickers:
            entry = self.kb[t]
            if "profile_text" not in entry:
                raise KeyError(f"KB entry for {t} missing 'profile_text'")
            self.profile_texts.append(entry["profile_text"])
        self.alias_entries = []
        for ticker in self.tickers:
            entry = self.kb[ticker]
            name = str(entry.get("name", ""))
            aliases = entry.get("aliases", []) or []
            all_aliases = {self._normalize_text(name)}
            all_aliases.update(self._normalize_text(a) for a in aliases)
            for alias in sorted(a for a in all_aliases if a):
                self.alias_entries.append((ticker, alias))

    def _maybe_load_spacy(self) -> None:
        if not _HAS_SPACY:
            return
        try:
            self._nlp = spacy.load("en_core_web_sm")
        except Exception:
            self._nlp = None

    def _precompute_embeddings(self) -> None:
        embs = []
        for text in self.profile_texts:
            emb = self.backbone.encode(text)
            emb = self._normalize_vec(emb)
            embs.append(emb)
        if embs:
            self._embeddings = np.vstack(embs)
        else:
            self._embeddings = None

    @staticmethod
    def _normalize_vec(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec) + 1e-8
        return vec / norm

    @staticmethod
    def _normalize_text(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[\(\)\[\]\{\}\"']", " ", text)
        text = re.sub(r"[&]", " and ", text)
        text = re.sub(r"[^a-z0-9\s.-]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _extract_entities(self, text: str) -> List[str]:
        entities: List[str] = []
        if self._nlp is not None:
            doc = self._nlp(text)
            entities = [ent.text.strip() for ent in doc.ents if ent.label_ == "ORG"]
        if not entities:
            pattern = r"\b(?:[A-Z][\w&.-]*(?:\s+[A-Z][\w&.-]*){0,4})\b"
            entities = re.findall(pattern, text)
        # Deduplicate, preserve order
        seen = set()
        ordered = []
        for ent in entities:
            norm = ent.strip()
            if not norm or norm in seen:
                continue
            seen.add(norm)
            ordered.append(norm)
        return self._filter_stopword_entities(ordered)

    @staticmethod
    def _filter_stopword_entities(entities: List[str]) -> List[str]:
        stopwords = {
            "company",
            "inc",
            "corp",
            "corporation",
            "group",
            "holdings",
            "board",
            "shares",
            "stock",
            "market",
            "industries",
            "limited",
            "ltd",
            "plc",
        }
        filtered: List[str] = []
        for ent in entities:
            norm = ent.lower().strip().replace(".", "")
            if norm in stopwords:
                continue
            filtered.append(ent)
        return filtered

    def _fuzzy_score(self, a: str, b: str) -> float:
        if _HAS_RAPIDFUZZ:
            return float(fuzz.WRatio(a, b)) / 100.0
        if SequenceMatcher is None:
            return 0.0
        return SequenceMatcher(None, a, b).ratio()

    def _candidate_scores(self, entities: List[str]) -> Dict[str, Dict[str, object]]:
        scores: Dict[str, Dict[str, object]] = {}
        for ent in entities:
            ent_norm = self._normalize_text(ent)
            if not ent_norm:
                continue
            for ticker, alias in self.alias_entries:
                score = self._fuzzy_score(ent_norm, alias)
                if score < self.config.fuzzy_threshold:
                    continue
                prev = scores.get(ticker)
                if prev is None or score > float(prev["fuzzy_score"]):
                    scores[ticker] = {
                        "fuzzy_score": score,
                        "matched_entity": ent,
                        "matched_alias": alias,
                    }
        return scores

    def _embedding_similarities(self, text: str) -> Dict[str, float]:
        if self._embeddings is not None:
            query = self._normalize_vec(self.backbone.encode(text))
            sims = self._embeddings @ query
            return {t: float(s) for t, s in zip(self.tickers, sims)}
        return {}

    def link(self, text: str) -> List[Tuple[str, float]]:
        candidates = self._candidate_scores(self._extract_entities(text))
        emb_sims = self._embedding_similarities(text) if self.config.use_embeddings else {}

        merged: List[Tuple[str, float]] = []
        for ticker in self.tickers:
            fuzzy_score = float(candidates.get(ticker, {}).get("fuzzy_score", 0.0))
            emb_score = float(emb_sims.get(ticker, 0.0))
            emb_score = max(0.0, emb_score)
            final = max(fuzzy_score, emb_score)
            if fuzzy_score >= self.config.fuzzy_threshold or emb_score >= self.config.sim_threshold:
                merged.append((ticker, final))

        merged.sort(key=lambda x: x[1], reverse=True)
        return merged[: self.config.top_k]

    def link_debug(self, text: str) -> List[Dict[str, object]]:
        candidates = self._candidate_scores(self._extract_entities(text))
        emb_sims = self._embedding_similarities(text) if self.config.use_embeddings else {}

        results: List[Dict[str, object]] = []
        for ticker in self.tickers:
            fuzzy_score = float(candidates.get(ticker, {}).get("fuzzy_score", 0.0))
            emb_score = float(emb_sims.get(ticker, 0.0))
            emb_score = max(0.0, emb_score)
            final = max(fuzzy_score, emb_score)
            if fuzzy_score >= self.config.fuzzy_threshold or emb_score >= self.config.sim_threshold:
                result = {
                    "ticker": ticker,
                    "final_score": final,
                    "fuzzy_score": fuzzy_score,
                    "embedding_sim": emb_score,
                    "matched_entity": candidates.get(ticker, {}).get("matched_entity"),
                    "matched_alias": candidates.get(ticker, {}).get("matched_alias"),
                }
                results.append(result)

        results.sort(key=lambda x: float(x["final_score"]), reverse=True)
        return results[: self.config.top_k]
