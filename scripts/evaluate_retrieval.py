"""Evaluate account-scoped retrieval against a small labelled question set.

Dataset format:
[
  {"question": "What is the refund period?", "expected_sources": ["policy.pdf"]}
]
Run from the repository root:
python scripts/evaluate_retrieval.py --user-id YOUR_USER_UUID --dataset eval/questions.json --top-k 4
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.retriever import search


def evaluate(dataset: list[dict], user_id: str, top_k: int) -> dict:
    if not dataset:
        raise ValueError("The evaluation dataset must contain at least one question.")

    hits = 0
    reciprocal_ranks = []
    rows = []
    for index, item in enumerate(dataset, start=1):
        question = str(item.get("question", "")).strip()
        expected = {
            str(name).strip().casefold()
            for name in item.get("expected_sources", [])
            if str(name).strip()
        }
        if not question or not expected:
            raise ValueError(
                f"Dataset item {index} needs a question and expected_sources."
            )

        results = search(question, top_k=top_k, user_id=user_id)
        retrieved = [
            str(result["metadata"].get("source", "")).casefold()
            for result in results
        ]
        rank = next(
            (position for position, source in enumerate(retrieved, start=1)
             if source in expected),
            None,
        )
        if rank is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

        rows.append({
            "question": question,
            "expected_sources": sorted(expected),
            "retrieved_sources": [
                result["metadata"].get("source", "unknown") for result in results
            ],
            "hit": rank is not None,
            "reciprocal_rank": reciprocal_ranks[-1],
        })

    total = len(dataset)
    return {
        "questions": total,
        "top_k": top_k,
        "hit_rate_at_k": hits / total,
        "mrr_at_k": sum(reciprocal_ranks) / total,
        "results": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval quality.")
    parser.add_argument("--user-id", required=True, help="Authenticated account UUID.")
    parser.add_argument("--dataset", required=True, type=Path, help="JSON evaluation dataset.")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    if args.top_k < 1 or args.top_k > 100:
        parser.error("--top-k must be between 1 and 100.")
    if not args.dataset.is_file():
        parser.error(f"Dataset not found: {args.dataset}")

    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        if not isinstance(dataset, list):
            raise ValueError("The dataset root must be a JSON array.")
        report = evaluate(dataset, args.user_id, args.top_k)
    except (json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(
        f"\nHit rate@{args.top_k}: {report['hit_rate_at_k']:.1%} | "
        f"MRR@{args.top_k}: {report['mrr_at_k']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
