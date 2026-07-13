"""Evaluation utilities for title generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.infer.generate_title import TitleGenerator


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = set(prediction.lower().split())
    ref_tokens = set(reference.lower().split())
    if not pred_tokens or not ref_tokens:
        return 0.0
    overlap = pred_tokens & ref_tokens
    precision = len(overlap) / len(pred_tokens)
    recall = len(overlap) / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate(dataset_path: Path, model_path: Path) -> dict:
    records = load_jsonl(dataset_path)
    generator = TitleGenerator(model_path=str(model_path))
    generator.load()

    exact_matches = 0
    f1_scores = []
    results = []

    for record in records:
        suggestions = generator.generate(record["input"], num_suggestions=1)
        prediction = suggestions[0] if suggestions else ""
        reference = record["target"]
        if prediction.strip().lower() == reference.strip().lower():
            exact_matches += 1
        f1 = token_f1(prediction, reference)
        f1_scores.append(f1)
        results.append({"reference": reference, "prediction": prediction, "f1": f1})

    n = len(records) or 1
    return {
        "count": len(records),
        "exact_match": exact_matches / n,
        "avg_token_f1": sum(f1_scores) / n,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("datasets/sample_malte_rides_test.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("models/malte-title-v1"))
    args = parser.parse_args()

    metrics = evaluate(args.dataset, args.model)
    print(json.dumps({k: v for k, v in metrics.items() if k != "results"}, indent=2))
    for item in metrics["results"][:5]:
        print(f"- ref: {item['reference']}")
        print(f"  pred: {item['prediction']}")


if __name__ == "__main__":
    main()
