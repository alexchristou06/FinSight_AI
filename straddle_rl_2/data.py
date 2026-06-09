from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


BASE_FEATURE_COLUMNS = ["open", "high", "low", "close", "volume"]
CURRENT_OPEN_COLUMN = "current_open"
DECISION_VOL_COLUMN = "decision_vol_proxy"
VOL_PROXY_CANDIDATES = [
    "realized_vol_20",
    "rv_20",
    "rv20",
    "volatility_20",
    "realized_volatility_20",
]


@dataclass(frozen=True)
class SplitData:
    name: str
    market_frame: pd.DataFrame
    feature_frame: pd.DataFrame


@dataclass(frozen=True)
class PreparedDataset:
    csv_path: Path
    feature_columns: list[str]
    vol_column: str
    splits: dict[str, SplitData]


def load_market_data(csv_path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    frame.columns = [column.strip().lower() for column in frame.columns]
    if "date" not in frame.columns:
        raise ValueError("CSV must contain a 'Date' column.")
    missing = [column for column in BASE_FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").drop_duplicates("date").set_index("date")
    numeric_columns = frame.select_dtypes(include=[np.number]).columns
    frame[numeric_columns] = frame[numeric_columns].astype(np.float64)
    return frame


def ensure_volatility_proxy(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    for candidate in VOL_PROXY_CANDIDATES:
        if candidate in frame.columns:
            enriched = frame.copy()
            enriched[candidate] = enriched[candidate].astype(np.float64).replace([np.inf, -np.inf], np.nan)
            return enriched, candidate

    enriched = frame.copy()
    log_returns = np.log(enriched["close"]).diff()
    enriched["log_return"] = log_returns.fillna(0.0)
    realized_vol = log_returns.rolling(window=20, min_periods=5).std() * np.sqrt(252.0)
    realized_vol = realized_vol.replace([np.inf, -np.inf], np.nan)
    enriched["realized_vol_20"] = realized_vol
    return enriched, "realized_vol_20"


def build_feature_columns(frame: pd.DataFrame) -> list[str]:
    numeric_columns = frame.select_dtypes(include=[np.number]).columns.tolist()
    ordered = [column for column in BASE_FEATURE_COLUMNS if column in numeric_columns]
    extras = [column for column in numeric_columns if column not in ordered]
    return ordered + extras


def _normalize_features(
    frame: pd.DataFrame,
    feature_columns: list[str],
    means: pd.Series,
    stds: pd.Series,
) -> pd.DataFrame:
    normalized = (frame[feature_columns] - means) / stds
    return normalized.fillna(0.0).astype(np.float32)


def _build_decision_frame(
    market: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Create decision-time features: yesterday's row plus today's open."""
    decision = market[feature_columns].shift(1)
    decision[CURRENT_OPEN_COLUMN] = market["open"]
    return decision


def prepare_datasets(
    csv_path: str | Path,
    train_start_year: int = 2010,
    train_end_year: int = 2019,
    validation_year: int = 2020,
    test_year: int = 2021,
) -> PreparedDataset:
    csv_path = Path(csv_path)
    market = load_market_data(csv_path)
    market, vol_column = ensure_volatility_proxy(market)
    base_feature_columns = build_feature_columns(market)
    decision_frame = _build_decision_frame(market, base_feature_columns)
    decision_vol = market[vol_column].shift(1).replace([np.inf, -np.inf], np.nan)
    market[DECISION_VOL_COLUMN] = decision_vol

    if train_start_year > train_end_year:
        raise ValueError("train_start_year must be <= train_end_year")

    train_mask = (market.index.year >= train_start_year) & (market.index.year <= train_end_year)
    val_mask = market.index.year == validation_year
    test_mask = market.index.year == test_year

    split_frames = {
        "train": market.loc[train_mask].copy(),
        "validation": market.loc[val_mask].copy(),
        "test": market.loc[test_mask].copy(),
    }
    decision_splits = {
        "train": decision_frame.loc[train_mask].copy(),
        "validation": decision_frame.loc[val_mask].copy(),
        "test": decision_frame.loc[test_mask].copy(),
    }
    for split_name, split_frame in split_frames.items():
        if split_frame.empty:
            raise ValueError(f"Split '{split_name}' is empty for {csv_path}.")

    train_vol = split_frames["train"][DECISION_VOL_COLUMN].replace([np.inf, -np.inf], np.nan)
    fallback_vol = float(train_vol.dropna().median()) if train_vol.notna().any() else 0.2
    cleaned_decision_vol = market[DECISION_VOL_COLUMN].replace([np.inf, -np.inf], np.nan).ffill().fillna(fallback_vol)
    market[DECISION_VOL_COLUMN] = cleaned_decision_vol.astype(np.float64)
    split_frames = {
        "train": market.loc[train_mask].copy(),
        "validation": market.loc[val_mask].copy(),
        "test": market.loc[test_mask].copy(),
    }

    feature_columns = decision_splits["train"].columns.tolist()
    train_features = decision_splits["train"][feature_columns]
    means = train_features.mean()
    stds = train_features.std().replace(0.0, 1.0).fillna(1.0)

    splits = {
        split_name: SplitData(
            name=split_name,
            market_frame=split_frames[split_name],
            feature_frame=_normalize_features(decision_splits[split_name], feature_columns, means, stds),
        )
        for split_name in split_frames.keys()
    }
    return PreparedDataset(
        csv_path=csv_path,
        feature_columns=feature_columns,
        vol_column=DECISION_VOL_COLUMN,
        splits=splits,
    )
