#!/usr/bin/env python3
"""Explore dataset statistics for Malte ride titles."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def explore(path: Path) -> None:
    records = load_jsonl(path)
    titles = [r["target"] for r in records]
    lengths = [len(t) for t in titles]
    words = Counter()
    for title in titles:
        words.update(title.lower().split())

    print(f"Dataset: {path}")
    print(f"Records: {len(records)}")
    if lengths:
        print(f"Avg title length: {sum(lengths)/len(lengths):.1f} chars")
        print(f"Min/Max length: {min(lengths)}/{max(lengths)}")
    print("Top words:")
    for word, count in words.most_common(10):
        print(f"  {word}: {count}")
    print("\nSample titles:")
    for title in titles[:5]:
        print(f"  - {title}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("datasets/sample_malte_rides.jsonl"))
    args = parser.parse_args()

    if not args.dataset.exists():
        from ml.data.prepare_dataset import create_sample_dataset

        args.dataset = create_sample_dataset()

    explore(args.dataset)


if __name__ == "__main__":
    main()
