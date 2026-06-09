"""
make_llm_labeling_batches.py

Split a sampled CSV of real news articles into JSONL batch files ready for
LLM horizon/trust labeling.

Each batch file contains --batch-size articles as JSONL lines.
Each line is a JSON object with the fields the LLM needs to see.

Usage:
    python scripts/make_llm_labeling_batches.py \\
        --in data/labels/real_news_labeling_sample.csv \\
        --out-dir data/labels/llm_batches/ \\
        --batch-size 50 \\
        --max-text-chars 1500
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


REQUIRED_INPUT_COLS = {"article_id", "date", "source", "ticker_or_company", "title", "text"}

BATCH_FIELDS = ("article_id", "date", "ticker_or_company", "source", "title", "text")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Create JSONL batches for LLM labeling.")
    p.add_argument(
        "--in",
        dest="input_csv",
        default="data/labels/real_news_labeling_sample.csv",
        help="Input CSV (output of sample_real_news_for_llm_labeling.py).",
    )
    p.add_argument(
        "--out-dir",
        default="data/labels/llm_batches",
        help="Output directory for JSONL batch files.",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Number of articles per JSONL batch file.",
    )
    p.add_argument(
        "--max-text-chars",
        type=int,
        default=1500,
        help="Truncate text to this length before writing to batch (0 = no limit).",
    )
    p.add_argument(
        "--prefix",
        default="batch",
        help="Filename prefix for batch files (e.g. 'batch' -> batch_001.jsonl).",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()

    in_path = Path(args.input_csv)
    if not in_path.exists():
        print(f"ERROR: input file not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load CSV
    rows: list[dict] = []
    with open(in_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        missing = REQUIRED_INPUT_COLS - fieldnames
        if missing:
            print(
                f"ERROR: input CSV missing required columns: {sorted(missing)}",
                file=sys.stderr,
            )
            sys.exit(1)
        for row in reader:
            rows.append(row)

    if not rows:
        print("ERROR: input CSV is empty.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(rows):,} rows from {in_path}")

    # Split into batches and write JSONL
    batch_size = args.batch_size
    max_chars = args.max_text_chars
    n_batches = (len(rows) + batch_size - 1) // batch_size
    width = len(str(n_batches))

    batch_paths: list[Path] = []
    for batch_i in range(n_batches):
        chunk = rows[batch_i * batch_size : (batch_i + 1) * batch_size]
        fname = f"{args.prefix}_{str(batch_i + 1).zfill(max(3, width))}.jsonl"
        out_path = out_dir / fname

        with open(out_path, "w", encoding="utf-8") as f:
            for row in chunk:
                text = row.get("text", "")
                if max_chars > 0:
                    text = text[:max_chars]
                obj = {field: row.get(field, "") for field in BATCH_FIELDS}
                obj["text"] = text
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

        batch_paths.append(out_path)

    print(f"Wrote {n_batches} batch file(s) -> {out_dir}/")
    for i, p in enumerate(batch_paths[:5]):
        print(f"  {p.name}")
    if n_batches > 5:
        print(f"  … and {n_batches - 5} more")

    # Write a manifest JSON
    manifest = {
        "input_csv": str(in_path),
        "out_dir": str(out_dir),
        "total_articles": len(rows),
        "batch_size": batch_size,
        "n_batches": n_batches,
        "max_text_chars": max_chars,
        "batch_files": [p.name for p in batch_paths],
    }
    manifest_path = out_dir / "batch_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
