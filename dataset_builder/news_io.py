"""News I/O: stream rows from the Hugging Face financial-news dataset.

Uses ``datasets.load_dataset`` with ``streaming=True`` by default to
keep memory usage constant regardless of corpus size.
"""
from __future__ import annotations

import sys
import re
from datetime import datetime
from typing import Dict, Iterator, Any
import json
from urllib.parse import urlparse

import numpy as np

from .config import BuildConfig


_DATE_PREFIX_RE = re.compile(
    r"^\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})(?:\s*/\s*\d{1,2}:\d{2}\s*[AP]M)?",
    flags=re.IGNORECASE,
)

_MONTH_ANY_RE = re.compile(
    r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},\s+\d{4})\b",
    flags=re.IGNORECASE,
)

_YMD_ANY_RE = re.compile(r"\b((?:19|20)\d{2}-\d{1,2}-\d{1,2})\b")

_URL_YMD_RE = re.compile(r"/((?:19|20)\d{2})/(\d{1,2})/(\d{1,2})/")


def _pick_text(row: Dict[str, Any]) -> str:
    """Pick the best available text field across common dataset schemas."""
    for key in ("text", "content", "body", "article", "headline"):
        val = row.get(key)
        if val:
            return str(val)
    return ""


def _pick_title(row: Dict[str, Any]) -> str:
    """Pick the best available title/headline field."""
    for key in ("title", "headline", "subject"):
        val = row.get(key)
        if val:
            return str(val)
    return ""


def _pick_date(row: Dict[str, Any], text: str, title: str = "", url: str = "") -> str:
    """Pick date from common fields; fallback to text/title/url heuristics."""
    for key in (
        "date",
        "datetime",
        "published",
        "published_at",
        "publish_date",
        "timestamp",
        "time",
    ):
        val = row.get(key)
        if val:
            return str(val)

    # Example often seen in Reuters-formatted text:
    # "January 2, 2018 / 9:31 PM / Updated ..."
    m = _DATE_PREFIX_RE.match(text)
    if m:
        date_part = m.group(1)
        try:
            dt = datetime.strptime(date_part, "%B %d, %Y")
            return dt.date().isoformat()
        except ValueError:
            return date_part

    # Search for month-day-year patterns anywhere in text/title
    m_any = _MONTH_ANY_RE.search(text) or _MONTH_ANY_RE.search(title)
    if m_any:
        raw = m_any.group(1).replace(".", "")
        for fmt in ("%B %d, %Y", "%b %d, %Y"):
            try:
                dt = datetime.strptime(raw, fmt)
                return dt.date().isoformat()
            except ValueError:
                continue

    # Generic YYYY-MM-DD fallback in text/title
    m_ymd = _YMD_ANY_RE.search(text) or _YMD_ANY_RE.search(title)
    if m_ymd:
        try:
            dt = datetime.strptime(m_ymd.group(1), "%Y-%m-%d")
            return dt.date().isoformat()
        except ValueError:
            pass

    # URL fallback, common in CNBC/other publishers.
    m_url = _URL_YMD_RE.search(url)
    if m_url:
        try:
            yyyy, mm, dd = (int(m_url.group(1)), int(m_url.group(2)), int(m_url.group(3)))
            dt = datetime(yyyy, mm, dd)
            return dt.date().isoformat()
        except ValueError:
            pass

    return ""


def _normalize_source(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(value).strip().lower())
    if not cleaned:
        return ""
    if "reuters" in cleaned:
        return "reuters"
    if "bloomberg" in cleaned:
        return "bloomberg"
    if "financial times" in cleaned or cleaned == "ft":
        return "financial times"
    if "wall street journal" in cleaned or cleaned == "wsj":
        return "wall street journal"
    if "cnbc" in cleaned:
        return "cnbc"
    if "marketwatch" in cleaned:
        return "marketwatch"
    if "seeking alpha" in cleaned:
        return "seeking alpha"
    if "benzinga" in cleaned:
        return "benzinga"
    if "twitter" in cleaned:
        return "twitter"
    if "reddit" in cleaned:
        return "reddit"
    return cleaned


def _infer_source(row: Dict[str, Any], url: str = "") -> str:
    for key in (
        "source",
        "publisher",
        "provider",
        "site",
        "domain",
        "media",
        "publication",
        "source_name",
    ):
        val = row.get(key)
        if val:
            normalized = _normalize_source(str(val))
            if normalized:
                return normalized

    if url:
        host = urlparse(url).netloc.lower()
        if host:
            return _normalize_source(host)

    return ""


def _build_extra_payload(row: Dict[str, Any]) -> Dict[str, Any]:
    title = _pick_title(row)
    url = str(row.get("url", ""))
    source = _infer_source(row, url=url)

    payload: Dict[str, Any] = {}
    if title:
        payload["title"] = title
    if url:
        payload["url"] = url
    if source:
        payload["source"] = source

    for key in (
        "source",
        "publisher",
        "provider",
        "site",
        "domain",
        "media",
        "publication",
        "source_name",
    ):
        val = row.get(key)
        if val and key not in payload:
            payload[key] = str(val)

    return payload


def iter_news_rows(cfg: BuildConfig) -> Iterator[Dict[str, Any]]:
    """Yield dicts with keys ``date``, ``text``, ``extra_fields`` (str).

    If ``cfg.max_news_rows > 0`` the iterator is capped for dev-mode.
    ``cfg.hf_subsets`` can restrict to specific dataset config names.

    If ``cfg.local_news_dataset_path`` is set, loads from local Arrow files
    instead of streaming from Hugging Face.

    Yields:
        ``{"date": str, "text": str, "extra_fields": str}``
    """
    try:
        from datasets import load_dataset, load_from_disk  # type: ignore
    except ImportError:
        print(
            "[ERROR] The `datasets` library is required.  "
            "Install with: pip install datasets",
            file=sys.stderr,
        )
        raise

    count = 0
    limit = cfg.max_news_rows if cfg.max_news_rows > 0 else float("inf")

    # === Local Arrow dataset path provided ===
    if cfg.local_news_dataset_path:
        print(f"[INFO] Loading local Arrow dataset from: {cfg.local_news_dataset_path}")
        ds = load_from_disk(str(cfg.local_news_dataset_path))
        total_rows = ds.num_rows
        print(f"[INFO] Local dataset loaded: {total_rows:,} rows total")

        if cfg.max_news_rows > 0 and total_rows > cfg.max_news_rows:
            if getattr(cfg, "local_news_sampling_mode", "random") == "random":
                rng = np.random.default_rng(cfg.seed)
                sample_size = min(int(cfg.max_news_rows), int(total_rows))
                indices = rng.choice(ds.num_rows, size=sample_size, replace=False)
                ds = ds.select(indices.tolist())
                print(
                    f"[INFO] Local dataset randomly sampled: {len(ds):,} rows from {total_rows:,} corpus rows"
                )
            else:
                ds = ds.select(range(cfg.max_news_rows))
                print(f"[INFO] Local dataset head-sampled: {len(ds):,} rows")

        for row in ds:
            if count >= limit:
                return

            text = _pick_text(row)
            title = _pick_title(row)
            url = str(row.get("url", ""))
            date_str = _pick_date(row, text, title=title, url=url)

            extra_payload = _build_extra_payload(row)

            yield {
                "date": date_str,
                "text": text,
                "extra_fields": (
                    str(row.get("extra_fields", "{}"))
                    if row.get("extra_fields")
                    else json.dumps(extra_payload)
                ),
            }
            count += 1

            if count % cfg.batch_log_interval == 0:
                print(f"[INFO] news_io: streamed {count:,} rows ...")

        print(f"[INFO] news_io: finished — {count:,} total rows streamed.")
        return

    # === Remote HF dataset (original logic) ===
    configs_to_load = cfg.hf_subsets or [None]  # None = default config

    for config_name in configs_to_load:
        kwargs: Dict[str, Any] = {
            "path": cfg.hf_dataset_name,
            "streaming": cfg.news_streaming,
            "split": "train",
        }
        if config_name is not None:
            kwargs["name"] = config_name

        try:
            ds = load_dataset(**kwargs)
        except Exception as exc:
            print(
                f"[WARN] Could not load config={config_name!r}: {exc}",
                file=sys.stderr,
            )
            continue

        for row in ds:
            if count >= limit:
                return

            text = _pick_text(row)
            title = _pick_title(row)
            url = str(row.get("url", ""))
            date_str = _pick_date(row, text, title=title, url=url)

            extra_payload = _build_extra_payload(row)

            yield {
                "date": date_str,
                "text": text,
                "extra_fields": (
                    str(row.get("extra_fields", "{}"))
                    if row.get("extra_fields")
                    else json.dumps(extra_payload)
                ),
            }
            count += 1

            if count % cfg.batch_log_interval == 0:
                print(f"[INFO] news_io: streamed {count:,} rows ...")

    print(f"[INFO] news_io: finished — {count:,} total rows streamed.")
