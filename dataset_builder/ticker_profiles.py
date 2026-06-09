from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_PROFILE_LIST_FIELDS = [
    "aliases",
    "related_entities",
    "product_terms",
    "sector_terms",
    "ambiguous_terms",
    "exclude_terms",
]


def _default_profiles_dir() -> Path:
    return Path(__file__).resolve().parent / "ticker_profiles"


def _normalize_ticker(ticker: str) -> str:
    return str(ticker or "").strip().upper()


def _clean_term(term: Any) -> str:
    return re.sub(r"\s+", " ", str(term or "").strip())


def _normalize_for_match(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _unique_case_insensitive(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        term = _clean_term(raw)
        if not term:
            continue
        k = term.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(term)
    return out


def _term_matches(text_norm: str, term: str) -> bool:
    t_norm = _normalize_for_match(term)
    if not t_norm:
        return False
    # Match full token boundaries in normalized space.
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(t_norm)}(?![a-z0-9])", text_norm))


def _load_sp500_kb_aliases(ticker: str) -> list[str]:
    kb_path = Path(__file__).resolve().parents[1] / "new_news_pipeline" / "assets" / "sp500_ticker_kb.json"
    if not kb_path.exists():
        return []
    try:
        with kb_path.open("r", encoding="utf-8") as f:
            kb = json.load(f)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return []

    entry = kb.get(ticker, {}) if isinstance(kb, dict) else {}
    if not isinstance(entry, dict):
        return []

    aliases = entry.get("aliases", []) or []
    name = entry.get("name", "")
    all_terms = [str(a) for a in aliases if str(a).strip()]
    if str(name).strip():
        all_terms.append(str(name))
    return _unique_case_insensitive(all_terms)


def load_ticker_profile(ticker: str, profiles_dir: str | Path | None = None) -> dict[str, Any]:
    ticker_up = _normalize_ticker(ticker)
    base_dir = Path(profiles_dir) if profiles_dir else _default_profiles_dir()
    profile_path = base_dir / f"{ticker_up}.json"

    if not profile_path.exists():
        return {
            "ticker": ticker_up,
            "company_name": "",
            "aliases": [ticker_up] if ticker_up else [],
            "related_entities": [],
            "product_terms": [],
            "sector_terms": [],
            "ambiguous_terms": [],
            "exclude_terms": [],
            "profile_found": False,
        }

    with profile_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    out: dict[str, Any] = {
        "ticker": _normalize_ticker(raw.get("ticker", ticker_up)),
        "company_name": _clean_term(raw.get("company_name", "")),
        "profile_found": True,
    }

    for field in _PROFILE_LIST_FIELDS:
        vals = raw.get(field, [])
        if not isinstance(vals, list):
            vals = []
        out[field] = _unique_case_insensitive([_clean_term(v) for v in vals])

    if not out["aliases"] and out["ticker"]:
        out["aliases"] = [out["ticker"]]

    return out


def get_ticker_filter_terms(
    ticker: str,
    company_name: str | None = None,
    cli_aliases: list[str] | None = None,
    profiles_dir: str | Path | None = None,
    include_sp500_kb: bool = True,
) -> dict[str, Any]:
    ticker_up = _normalize_ticker(ticker)
    profile = load_ticker_profile(ticker_up, profiles_dir=profiles_dir)

    cli_aliases = cli_aliases or []
    merged_company_terms = _unique_case_insensitive(
        [
            _clean_term(company_name),
            _clean_term(profile.get("company_name", "")),
        ]
    )
    terms_by_category: dict[str, list[str]] = {
        "ticker": [ticker_up] if ticker_up else [],
        "company_name": merged_company_terms,
        "cli_aliases": [_clean_term(t) for t in cli_aliases if _clean_term(t)],
        "profile_aliases": [_clean_term(t) for t in profile.get("aliases", []) if _clean_term(t)],
        "related_entities": [_clean_term(t) for t in profile.get("related_entities", []) if _clean_term(t)],
        "product_terms": [_clean_term(t) for t in profile.get("product_terms", []) if _clean_term(t)],
        "sector_terms": [_clean_term(t) for t in profile.get("sector_terms", []) if _clean_term(t)],
        "ambiguous_terms": [_clean_term(t) for t in profile.get("ambiguous_terms", []) if _clean_term(t)],
        "exclude_terms": [_clean_term(t) for t in profile.get("exclude_terms", []) if _clean_term(t)],
    }

    if include_sp500_kb:
        terms_by_category["sp500_kb_aliases"] = _load_sp500_kb_aliases(ticker_up)
    else:
        terms_by_category["sp500_kb_aliases"] = []

    strong_terms = _unique_case_insensitive(
        terms_by_category["ticker"]
        + terms_by_category["company_name"]
        + terms_by_category["cli_aliases"]
        + terms_by_category["profile_aliases"]
        + terms_by_category["related_entities"]
        + terms_by_category["product_terms"]
        + terms_by_category["sp500_kb_aliases"]
    )

    # Avoid very short, weak terms as strong terms unless it is the ticker.
    strong_terms = [
        t for t in strong_terms if t.upper() == ticker_up or len(_normalize_for_match(t)) >= 3
    ]

    sector_terms = _unique_case_insensitive(terms_by_category["sector_terms"])
    ambiguous_terms = _unique_case_insensitive(terms_by_category["ambiguous_terms"])
    exclude_terms = _unique_case_insensitive(terms_by_category["exclude_terms"])

    return {
        "ticker": ticker_up,
        "company_name": _clean_term(company_name) or _clean_term(profile.get("company_name", "")),
        "strong_terms": strong_terms,
        "sector_terms": sector_terms,
        "ambiguous_terms": ambiguous_terms,
        "exclude_terms": exclude_terms,
        "terms_by_category": terms_by_category,
        "profile_found": bool(profile.get("profile_found", False)),
    }


def article_matches_ticker_profile(
    text: str,
    profile_or_terms: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    ticker = str(profile_or_terms.get("ticker", "")).upper()
    profile_found = bool(profile_or_terms.get("profile_found", False))
    debug: dict[str, Any] = {
        "matched": False,
        "reason": "",
        "matched_terms": [],
        "matched_categories": {},
        "matched_sector_terms": [],
        "matched_ambiguous_terms": [],
        "matched_exclude_terms": [],
        "profile_ticker": ticker,
        "profile_found": profile_found,
    }

    if not isinstance(text, str) or not text.strip():
        debug["reason"] = "empty_or_invalid_text"
        return False, debug

    text_norm = _normalize_for_match(text)

    exclude_terms = profile_or_terms.get("exclude_terms", []) or []
    matched_exclude = [t for t in exclude_terms if _term_matches(text_norm, str(t))]
    if matched_exclude:
        debug["reason"] = "exclude_term_match"
        debug["matched_exclude_terms"] = matched_exclude
        return False, debug

    terms_by_category = profile_or_terms.get("terms_by_category", {}) or {}
    matched_categories: dict[str, list[str]] = {}

    for category in (
        "ticker",
        "company_name",
        "cli_aliases",
        "profile_aliases",
        "related_entities",
        "product_terms",
        "sp500_kb_aliases",
    ):
        cat_terms = terms_by_category.get(category, []) or []
        matched = [t for t in cat_terms if _term_matches(text_norm, str(t))]
        if matched:
            matched_categories[category] = matched

    matched_terms: list[str] = []
    for vals in matched_categories.values():
        matched_terms.extend(vals)
    matched_terms = _unique_case_insensitive(matched_terms)

    sector_terms = profile_or_terms.get("sector_terms", []) or []
    matched_sector = [t for t in sector_terms if _term_matches(text_norm, str(t))]

    ambiguous_terms = profile_or_terms.get("ambiguous_terms", []) or []
    matched_ambiguous = [t for t in ambiguous_terms if _term_matches(text_norm, str(t))]

    debug.update(
        {
            "matched_terms": matched_terms,
            "matched_categories": matched_categories,
            "matched_sector_terms": _unique_case_insensitive(matched_sector),
            "matched_ambiguous_terms": _unique_case_insensitive(matched_ambiguous),
        }
    )

    if matched_terms:
        debug["matched"] = True
        debug["reason"] = "strong_term_match"
        return True, debug

    if matched_sector:
        debug["reason"] = "sector_terms_only"
        return False, debug

    debug["reason"] = "no_relevant_terms"
    return False, debug
