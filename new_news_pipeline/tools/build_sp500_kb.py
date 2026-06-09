"""Build a ticker knowledge base (KB) for S&P 500 constituents.

Run:
    python -m new_news_pipeline.tools.build_sp500_kb

This script downloads the Wikipedia S&P 500 constituents table, builds
aliases, and writes JSON to assets/sp500_ticker_kb.json.
"""
from __future__ import annotations

from pathlib import Path
import json
import re
from typing import Dict, List
from urllib.request import Request, urlopen

import pandas as pd

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

CORP_SUFFIXES = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "ltd",
    "plc",
    "nv",
    "s.a",
    "sa",
    "ag",
    "holdings",
    "group",
    "co",
    "company",
    "limited",
}


def _normalize_ticker(ticker: str) -> str:
    return ticker.strip().replace(".", "-")


def _clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[\(\)\[\]\{\}\"']", " ", text)
    text = re.sub(r"[&]", " and ", text)
    text = re.sub(r"[^a-z0-9\s.-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _strip_suffixes(name: str) -> str:
    tokens = name.split()
    while tokens and tokens[-1].replace(".", "") in CORP_SUFFIXES:
        tokens = tokens[:-1]
    return " ".join(tokens).strip()


def _punctuation_removed(text: str) -> str:
    text = re.sub(r"[\.,:;/\\-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _generate_aliases(name: str) -> List[str]:
    aliases = set()
    base = _clean_text(name)
    if base:
        aliases.add(base)

    no_punct = _punctuation_removed(base)
    if no_punct:
        aliases.add(no_punct)

    no_suffix = _strip_suffixes(no_punct)
    if no_suffix:
        aliases.add(no_suffix)

    no_spaces = no_suffix.replace(" ", "")
    if no_spaces:
        aliases.add(no_spaces)

    return sorted(a for a in aliases if a)


def _compute_acronym(name: str) -> str | None:
    tokens = [t for t in name.split() if t]
    if len(tokens) < 2:
        return None
    acronym = "".join(t[0] for t in tokens if t[0].isalnum())
    return acronym if len(acronym) >= 2 else None


def _load_sp500_table() -> pd.DataFrame:
    req = Request(
        WIKI_URL,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0 Safari/537.36"
        },
    )
    with urlopen(req) as resp:
        html = resp.read()
    tables = pd.read_html(html)
    for table in tables:
        cols = {c.lower().strip() for c in table.columns}
        if "symbol" in cols and "security" in cols:
            return table
    raise RuntimeError("Could not find S&P 500 constituents table.")


def build_kb() -> Dict[str, Dict[str, object]]:
    df = _load_sp500_table()
    df = df.rename(
        columns={
            "Symbol": "Symbol",
            "Security": "Security",
            "GICS Sector": "GICS Sector",
            "GICS Sub-Industry": "GICS Sub-Industry",
        }
    )

    required_cols = {"Symbol", "Security", "GICS Sector", "GICS Sub-Industry"}
    missing = required_cols - set(df.columns)
    if missing:
        raise RuntimeError(f"Missing required columns: {missing}")

    kb: Dict[str, Dict[str, object]] = {}
    acronym_candidates: Dict[str, List[str]] = {}

    for _, row in df.iterrows():
        ticker = _normalize_ticker(str(row["Symbol"]))
        name = str(row["Security"]).strip()
        sector = str(row["GICS Sector"]).strip()
        sub_industry = str(row["GICS Sub-Industry"]).strip()

        aliases = _generate_aliases(name)
        acronym = _compute_acronym(_strip_suffixes(_punctuation_removed(_clean_text(name))))
        if acronym:
            acronym_candidates.setdefault(acronym, []).append(ticker)

        kb[ticker] = {
            "ticker": ticker,
            "name": name,
            "sector": sector,
            "sub_industry": sub_industry,
            "aliases": aliases,
            "profile_text": "",  # placeholder, filled after acronym pass
        }

    # Add unique acronyms
    for acronym, tickers in acronym_candidates.items():
        if len(tickers) == 1:
            ticker = tickers[0]
            aliases = set(kb[ticker]["aliases"])
            aliases.add(acronym)
            kb[ticker]["aliases"] = sorted(aliases)

    # Build profile text
    for ticker, entry in kb.items():
        aliases = ", ".join(entry["aliases"])
        entry["profile_text"] = (
            f"{entry['name']}. Aliases: {aliases}. "
            f"Sector: {entry['sector']}. SubIndustry: {entry['sub_industry']}."
        )

    return kb


def main() -> int:
    kb = build_kb()
    out_path = Path(__file__).resolve().parents[1] / "assets" / "sp500_ticker_kb.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(kb, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(kb)} tickers to {out_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
