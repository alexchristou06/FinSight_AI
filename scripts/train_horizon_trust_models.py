"""Train supervised horizon/trust classifiers for the news pipeline.

The labels file contains article_id + labels.  Article text/metadata are
joined from the local labeling sample CSV, with batch JSONL files as a
fallback source for article metadata.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


HORIZON_LABELS = ["SHORT", "MEDIUM", "LONG"]
TRUST_LABELS = ["LOW", "MEDIUM", "HIGH"]
HORIZON_VALUES = {"SHORT": 0.0, "MEDIUM": 0.5, "LONG": 1.0}
TRUST_VALUES = {"LOW": 0.0, "MEDIUM": 0.5, "HIGH": 1.0}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train lightweight sklearn horizon/trust classifiers."
    )
    parser.add_argument(
        "--labels",
        default="data/labels/article_horizon_trust_labels.jsonl",
        help="JSONL labels file with article_id and horizon/trust labels.",
    )
    parser.add_argument(
        "--articles-csv",
        default="data/labels/real_news_labeling_sample.csv",
        help="CSV containing article_id plus article text/metadata.",
    )
    parser.add_argument(
        "--batches-dir",
        default="data/labels/llm_batches",
        help="Fallback directory containing original batch_NNN.jsonl files.",
    )
    parser.add_argument(
        "--models-dir",
        default="models/news",
        help="Directory to write trained joblib artifacts and metrics JSON.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser


def _repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else REPO_ROOT / path


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Labels file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} invalid JSON: {exc}") from exc
            rows.append(obj)
    if not rows:
        raise ValueError(f"No label rows found in {path}")
    return rows


def _load_articles(csv_path: Path, batches_dir: Path) -> pd.DataFrame:
    article_frames: list[pd.DataFrame] = []
    if csv_path.exists():
        article_frames.append(pd.read_csv(csv_path, dtype=str).fillna(""))

    if batches_dir.exists():
        batch_rows: list[dict[str, Any]] = []
        for path in sorted(batches_dir.glob("batch_[0-9][0-9][0-9].jsonl")):
            batch_rows.extend(_read_jsonl(path))
        if batch_rows:
            article_frames.append(pd.DataFrame(batch_rows).fillna(""))

    if not article_frames:
        raise FileNotFoundError(
            f"No article source found. Tried CSV {csv_path} and batches dir {batches_dir}"
        )

    articles = pd.concat(article_frames, ignore_index=True)
    if "article_id" not in articles.columns:
        raise ValueError("Article source must contain an article_id column")
    articles = articles.drop_duplicates("article_id", keep="first")
    for col in ("date", "ticker_or_company", "source", "title", "text"):
        if col not in articles.columns:
            articles[col] = ""
    return articles[["article_id", "date", "ticker_or_company", "source", "title", "text"]]


def _join_labels(labels_path: Path, articles_csv: Path, batches_dir: Path) -> pd.DataFrame:
    labels = pd.DataFrame(_read_jsonl(labels_path)).fillna("")
    required = {
        "article_id",
        "horizon_label",
        "horizon_confidence",
        "horizon_reason",
        "trust_label",
        "trust_confidence",
        "trust_reason",
    }
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"Labels missing required columns: {sorted(missing)}")

    labels["horizon_label"] = labels["horizon_label"].astype(str).str.upper()
    labels["trust_label"] = labels["trust_label"].astype(str).str.upper()
    bad_horizon = sorted(set(labels["horizon_label"]) - set(HORIZON_LABELS))
    bad_trust = sorted(set(labels["trust_label"]) - set(TRUST_LABELS))
    if bad_horizon or bad_trust:
        raise ValueError(
            f"Invalid labels. horizon={bad_horizon or 'OK'} trust={bad_trust or 'OK'}"
        )

    articles = _load_articles(articles_csv, batches_dir)
    joined = labels.merge(articles, on="article_id", how="left", indicator=True)
    missing_articles = joined.loc[joined["_merge"] != "both", "article_id"].tolist()
    if missing_articles:
        preview = ", ".join(missing_articles[:10])
        raise ValueError(
            f"{len(missing_articles)} labels could not be joined to article text. "
            f"First missing IDs: {preview}"
        )
    joined.drop(columns=["_merge"], inplace=True)
    joined["horizon_confidence"] = pd.to_numeric(
        joined["horizon_confidence"], errors="coerce"
    ).fillna(1.0).clip(0.0, 1.0)
    joined["trust_confidence"] = pd.to_numeric(
        joined["trust_confidence"], errors="coerce"
    ).fillna(1.0).clip(0.0, 1.0)
    joined["model_text"] = joined.apply(_combine_text_fields, axis=1)
    joined = joined[joined["model_text"].str.strip().astype(bool)].copy()
    if joined.empty:
        raise ValueError("No joined rows have usable article text")
    return joined


def _combine_text_fields(row: pd.Series) -> str:
    parts = [
        f"source: {row.get('source', '')}",
        f"ticker: {row.get('ticker_or_company', '')}",
        f"title: {row.get('title', '')}",
        f"text: {row.get('text', '')}",
    ]
    return "\n".join(str(part) for part in parts if str(part).strip())


def _can_stratify(y: pd.Series, test_size: float) -> bool:
    counts = y.value_counts()
    if counts.empty or counts.min() < 2:
        return False
    n_test = max(1, int(round(len(y) * test_size)))
    return n_test >= len(counts)


def _train_one(
    df: pd.DataFrame,
    target_col: str,
    confidence_col: str,
    label_order: list[str],
    label_to_value: dict[str, float],
    test_size: float,
    random_state: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        import joblib
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import classification_report, confusion_matrix
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
    except ImportError as exc:
        raise ImportError(
            "Training requires scikit-learn and joblib. Install sklearn/joblib in the environment."
        ) from exc

    del joblib  # imported here so missing dependency fails early with a clear message

    stratify = df[target_col] if _can_stratify(df[target_col], test_size) else None
    train_df, val_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=30000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    pipeline.fit(
        train_df["model_text"].tolist(),
        train_df[target_col].tolist(),
        clf__sample_weight=train_df[confidence_col].astype(float).tolist(),
    )

    y_true = val_df[target_col].tolist()
    y_pred = pipeline.predict(val_df["model_text"].tolist()).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=label_order,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=label_order).tolist()

    metrics = {
        "target": target_col,
        "n_total": int(len(df)),
        "n_train": int(len(train_df)),
        "n_validation": int(len(val_df)),
        "label_order": label_order,
        "label_distribution": df[target_col].value_counts().to_dict(),
        "validation_classification_report": report,
        "validation_confusion_matrix": matrix,
        "used_stratified_split": stratify is not None,
    }
    artifact = {
        "pipeline": pipeline,
        "label_order": label_order,
        "label_to_value": label_to_value,
        "target": target_col,
        "text_fields": ["source", "ticker_or_company", "title", "text"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_train": int(len(train_df)),
        "n_validation": int(len(val_df)),
    }
    return artifact, metrics


def main() -> None:
    args = _build_parser().parse_args()
    labels_path = _repo_path(args.labels)
    articles_csv = _repo_path(args.articles_csv)
    batches_dir = _repo_path(args.batches_dir)
    models_dir = _repo_path(args.models_dir)

    df = _join_labels(labels_path, articles_csv, batches_dir)
    print(f"Loaded {len(df):,} labeled articles")
    print("Horizon distribution:")
    print(df["horizon_label"].value_counts().to_string())
    print("Trust distribution:")
    print(df["trust_label"].value_counts().to_string())

    horizon_artifact, horizon_metrics = _train_one(
        df,
        "horizon_label",
        "horizon_confidence",
        HORIZON_LABELS,
        HORIZON_VALUES,
        args.test_size,
        args.random_state,
    )
    trust_artifact, trust_metrics = _train_one(
        df,
        "trust_label",
        "trust_confidence",
        TRUST_LABELS,
        TRUST_VALUES,
        args.test_size,
        args.random_state,
    )

    try:
        import joblib
    except ImportError as exc:
        raise ImportError("Saving models requires joblib") from exc

    models_dir.mkdir(parents=True, exist_ok=True)
    horizon_path = models_dir / "horizon_model.joblib"
    trust_path = models_dir / "trust_model.joblib"
    metrics_path = models_dir / "horizon_trust_metrics.json"

    joblib.dump(horizon_artifact, horizon_path)
    joblib.dump(trust_artifact, trust_path)
    metrics = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "labels_path": _display_path(labels_path),
        "articles_csv": _display_path(articles_csv),
        "batches_dir": _display_path(batches_dir),
        "models_dir": _display_path(models_dir),
        "horizon": horizon_metrics,
        "trust": trust_metrics,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nHorizon validation report:")
    print(json.dumps(horizon_metrics["validation_classification_report"], indent=2))
    print("Horizon confusion matrix:")
    print(horizon_metrics["validation_confusion_matrix"])
    print("\nTrust validation report:")
    print(json.dumps(trust_metrics["validation_classification_report"], indent=2))
    print("Trust confusion matrix:")
    print(trust_metrics["validation_confusion_matrix"])
    print(f"\nSaved {horizon_path}")
    print(f"Saved {trust_path}")
    print(f"Saved {metrics_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
