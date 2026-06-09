"""
merge_llm_labels.py

Merge completed LLM label JSONL files back into the original sample CSV.

After an LLM has labeled batches of articles (each batch as a JSONL file where
each line is the labeling output for one article), this script validates and
merges the labels back to produce a final labeled CSV.

Expected label JSONL format (one object per line):
{
    "article_id": "...",
    "horizon_label": "SHORT|MEDIUM|LONG",
    "horizon_confidence": 0.0-1.0,
    "horizon_reason": "...",
    "trust_label": "LOW|MEDIUM|HIGH",
    "trust_confidence": 0.0-1.0,
    "trust_reason": "..."
}

Usage:
    python scripts/merge_llm_labels.py \\
        --sample-csv data/labels/real_news_labeling_sample.csv \\
        --labels-dir data/labels/llm_batches/ \\
        --out data/labels/real_news_horizon_trust_labeled.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

VALID_HORIZON = {"SHORT", "MEDIUM", "LONG"}
VALID_TRUST = {"LOW", "MEDIUM", "HIGH"}
LABEL_FIELDS = (
    "horizon_label",
    "horizon_confidence",
    "horizon_reason",
    "trust_label",
    "trust_confidence",
    "trust_reason",
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Merge LLM labels back into the sample CSV.")
    p.add_argument(
        "--sample-csv",
        default="data/labels/real_news_labeling_sample.csv",
        help="Original sample CSV produced by sample_real_news_for_llm_labeling.py.",
    )
    p.add_argument(
        "--labels-dir",
        default="data/labels/llm_batches",
        help="Directory containing completed label JSONL files.",
    )
    p.add_argument(
        "--out",
        default="data/labels/real_news_horizon_trust_labeled.csv",
        help="Output path for the merged labeled CSV.",
    )
    p.add_argument(
        "--label-glob",
        default="*_labeled.jsonl",
        help="Glob pattern to find completed label files inside --labels-dir.",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit with error if any label is invalid (default: warn and skip).",
    )
    return p


def _validate_label_row(obj: dict, source_file: str, line_no: int) -> list[str]:
    """Return a list of validation error strings (empty if valid)."""
    errors: list[str] = []

    if "article_id" not in obj or not obj["article_id"]:
        errors.append(f"{source_file}:{line_no} missing article_id")
        return errors

    aid = obj["article_id"]

    horizon = obj.get("horizon_label", "")
    if horizon not in VALID_HORIZON:
        errors.append(
            f"{source_file}:{line_no} article_id={aid!r}: "
            f"invalid horizon_label={horizon!r} (must be {VALID_HORIZON})"
        )

    trust = obj.get("trust_label", "")
    if trust not in VALID_TRUST:
        errors.append(
            f"{source_file}:{line_no} article_id={aid!r}: "
            f"invalid trust_label={trust!r} (must be {VALID_TRUST})"
        )

    for conf_field in ("horizon_confidence", "trust_confidence"):
        val = obj.get(conf_field)
        try:
            v = float(val)
            if not (0.0 <= v <= 1.0):
                errors.append(
                    f"{source_file}:{line_no} article_id={aid!r}: "
                    f"{conf_field}={val!r} out of range [0, 1]"
                )
        except (TypeError, ValueError):
            errors.append(
                f"{source_file}:{line_no} article_id={aid!r}: "
                f"{conf_field}={val!r} is not a valid float"
            )

    return errors


def main() -> None:
    args = build_parser().parse_args()

    # Load original sample
    sample_path = Path(args.sample_csv)
    if not sample_path.exists():
        print(f"ERROR: sample CSV not found: {sample_path}", file=sys.stderr)
        sys.exit(1)

    sample_rows: dict[str, dict] = {}
    with open(sample_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        sample_fieldnames = list(reader.fieldnames or [])
        for row in reader:
            aid = row.get("article_id", "")
            if aid:
                sample_rows[aid] = row

    print(f"Loaded {len(sample_rows):,} rows from sample CSV.")

    # Load label JSONL files
    labels_dir = Path(args.labels_dir)
    label_files = sorted(labels_dir.glob(args.label_glob))

    if not label_files:
        print(
            f"No label files matching {args.label_glob!r} found in {labels_dir}.\n"
            f"Have you run the LLM labeling step yet?",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Found {len(label_files)} label file(s):")

    labels: dict[str, dict] = {}
    all_errors: list[str] = []
    duplicate_ids: list[str] = []
    invalid_json_lines = 0

    for lf in label_files:
        print(f"  {lf.name}")
        with open(lf, "r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    all_errors.append(f"{lf.name}:{line_no} JSON parse error: {e}")
                    invalid_json_lines += 1
                    continue

                errors = _validate_label_row(obj, lf.name, line_no)
                if errors:
                    all_errors.extend(errors)
                    if args.strict:
                        continue

                aid = obj.get("article_id", "")
                if not aid:
                    continue

                if aid in labels:
                    duplicate_ids.append(aid)
                    continue

                labels[aid] = obj

    # Report validation issues
    n_missing = len(set(sample_rows) - set(labels))
    n_extra = len(set(labels) - set(sample_rows))
    n_dups = len(duplicate_ids)
    n_invalid_json = invalid_json_lines
    n_validation_errors = len(all_errors)

    print(f"\n=== Validation report ===")
    print(f"  Label JSONL objects loaded:   {len(labels):,}")
    print(f"  Sample rows:                  {len(sample_rows):,}")
    print(f"  Labels matched to sample:     {len(set(sample_rows) & set(labels)):,}")
    print(f"  Sample rows WITHOUT label:    {n_missing:,}")
    print(f"  Label objects NOT in sample:  {n_extra:,}")
    print(f"  Duplicate article_ids skipped:{n_dups:,}")
    print(f"  Invalid JSON lines:           {n_invalid_json:,}")
    print(f"  Validation errors:            {n_validation_errors:,}")

    if all_errors:
        print("\n=== Validation errors (first 20) ===")
        for e in all_errors[:20]:
            print(f"  {e}")
        if len(all_errors) > 20:
            print(f"  … and {len(all_errors) - 20} more")

    if args.strict and all_errors:
        print("\nAborting: --strict mode, validation errors found.", file=sys.stderr)
        sys.exit(1)

    # Build output
    out_fieldnames = sample_fieldnames + [
        "horizon_label",
        "horizon_confidence",
        "horizon_reason",
        "trust_label",
        "trust_confidence",
        "trust_reason",
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out_fieldnames, extrasaction="ignore")
        writer.writeheader()
        for aid, sample_row in sample_rows.items():
            label_obj = labels.get(aid)
            out_row = dict(sample_row)
            if label_obj:
                out_row["horizon_label"] = label_obj.get("horizon_label", "")
                out_row["horizon_confidence"] = label_obj.get("horizon_confidence", "")
                out_row["horizon_reason"] = label_obj.get("horizon_reason", "")
                out_row["trust_label"] = label_obj.get("trust_label", "")
                out_row["trust_confidence"] = label_obj.get("trust_confidence", "")
                out_row["trust_reason"] = label_obj.get("trust_reason", "")
            else:
                for field in LABEL_FIELDS:
                    out_row[field] = ""
            writer.writerow(out_row)
            n_written += 1

    print(f"\nWrote {n_written:,} rows -> {out_path}")

    if n_missing > 0:
        print(
            f"Note: {n_missing} rows have empty label columns "
            f"(labeling not yet complete for those articles)."
        )


if __name__ == "__main__":
    main()
