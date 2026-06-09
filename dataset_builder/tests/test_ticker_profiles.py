"""Tests for modular ticker profile matching."""
from __future__ import annotations

from dataset_builder.ticker_profiles import (
    get_ticker_filter_terms,
    article_matches_ticker_profile,
)


def test_tsla_profile_match() -> None:
    terms = get_ticker_filter_terms("TSLA")
    text = "Elon Musk said Tesla will expand Model 3 production at the Gigafactory."
    matched, debug = article_matches_ticker_profile(text, terms)
    assert matched is True
    assert any(t in debug["matched_terms"] for t in ["Tesla", "Elon Musk", "Model 3", "Gigafactory"])


def test_xom_direct_alias_match() -> None:
    terms = get_ticker_filter_terms("XOM")
    text = "ExxonMobil announced a major investment in Guyana oil production."
    matched, debug = article_matches_ticker_profile(text, terms)
    assert matched is True
    assert any(t in debug["matched_terms"] for t in ["ExxonMobil", "Guyana oil"])


def test_xom_sector_only_does_not_match() -> None:
    terms = get_ticker_filter_terms("XOM")
    text = "Crude oil prices rose as natural gas markets remained volatile."
    matched, debug = article_matches_ticker_profile(text, terms)
    assert matched is False
    assert debug["reason"] == "sector_terms_only"


def test_ba_excludes_british_airways() -> None:
    terms = get_ticker_filter_terms("BA")
    text = "British Airways announced new flights while BA customers complained about delays."
    matched, debug = article_matches_ticker_profile(text, terms)
    assert matched is False
    assert debug["reason"] == "exclude_term_match"
    assert "British Airways" in debug["matched_exclude_terms"]


def test_ba_boeing_product_match() -> None:
    terms = get_ticker_filter_terms("BA")
    text = "Boeing said the 737 MAX delivery schedule remains under pressure."
    matched, debug = article_matches_ticker_profile(text, terms)
    assert matched is True
    assert any(t in debug["matched_terms"] for t in ["Boeing", "737 MAX"])


def test_wmt_related_entity_match() -> None:
    terms = get_ticker_filter_terms("WMT")
    text = "Sam's Club sales helped Walmart improve its quarterly outlook."
    matched, debug = article_matches_ticker_profile(text, terms)
    assert matched is True
    assert any(t in debug["matched_terms"] for t in ["Sam's Club", "Walmart"])


def test_cli_aliases_are_merged() -> None:
    terms = get_ticker_filter_terms(
        ticker="XOM",
        company_name="Exxon Mobil",
        cli_aliases=["Standard Oil Legacy Test Alias"],
    )
    text = "Standard Oil Legacy Test Alias was mentioned in an analyst note."
    matched, debug = article_matches_ticker_profile(text, terms)
    assert matched is True
    assert "Standard Oil Legacy Test Alias" in debug["matched_terms"]


def test_missing_profile_degrades_gracefully() -> None:
    terms = get_ticker_filter_terms("FAKE", company_name="Fake Company", cli_aliases=["FakeCo"])
    text = "FakeCo announced earnings."
    matched, debug = article_matches_ticker_profile(text, terms)
    assert matched is True
    assert debug["profile_found"] is False
