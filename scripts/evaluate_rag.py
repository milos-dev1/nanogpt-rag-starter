"""Run an end-to-end RAG benchmark and export answers for human review.

Dataset format:
[
  {
    "question": "What is the refund period?",
    "expected_answer": "Customers may request a refund within 30 days.",
    "expected_sources": ["policy.pdf"]
  }
]
This script measures source retrieval and saves generated answers beside the
reference answers. Answer correctness and faithfulness should be reviewed by a
person; it does not pretend that string overlap is a reliable quality metric.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.pipeline import answer_question


async def evaluate(dataset: list[dict], user_id: str, top_k: int) -> dict:
    if not dataset:
        raise ValueError("The evaluation dataset must contain at least one question.")
    if not user_id:
        raise ValueError("A user ID is required to keep evaluation account-scoped.")
    if top_k < 1 or top_k > 20:
        raise ValueError("top_k must be between 1 and 20.")

    hits = 0
    reciprocal_ranks = []
    rows = []
    for index, item in enumerate(dataset, start=1):
        question = str(item.get("question", "")).strip()
        expected_answer = str(item.get("expected_answer", "")).strip()
        expected = {
            str(name).strip().casefold()
            for name in item.get("expected_sources", [])
            if str(name).strip()
        }
        if not question or not expected_answer or not expected:
            raise ValueError(
                f"Dataset item {index} needs question, expected_answer, and expected_sources."
            )

        result = await answer_question(
            question=question,
            user_id=user_id,
            top_k=top_k,
            history=[],
        )
        retrieved = [
            str(source.get("source", "")).casefold()
            for source in result.get("sources", [])
        ]
        rank = next(
            (position for position, source in enumerate(retrieved, start=1)
             if source in expected),
            None,
        )
        reciprocal_rank = 1.0 / rank if rank is not None else 0.0
        if rank is not None:
            hits += 1
        reciprocal_ranks.append(reciprocal_rank)

        rows.append({
            "question": question,
            "expected_answer": expected_answer,
            "generated_answer": result.get("answer", ""),
            "expected_sources": sorted(expected),
            "retrieved_sources": [
                source.get("source", "unknown") for source in result.get("sources", [])
            ],
            "source_hit": rank is not None,
            "source_reciprocal_rank": reciprocal_rank,
            "human_review": {
                "correctness_1_to_5": None,
                "faithfulness_1_to_5": None,
                "relevance_1_to_5": None,
                "notes": "",
            },
        })

    total = len(rows)
    return {
        "questions": total,
        "top_k": top_k,
        "source_hit_rate_at_k": hits / total,
        "source_mrr_at_k": sum(reciprocal_ranks) / total,
        "answer_quality": "Requires human review; no automatic answer score is claimed.",
        "results": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate end-to-end RAG answers.")
    parser.add_argument("--user-id", required=True, help="Authenticated account UUID.")
    parser.add_argument("--dataset", required=True, type=Path, help="JSON benchmark dataset.")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("eval/rag-report.json"))
    args = parser.parse_args()

    if not args.dataset.is_file():
        parser.error(f"Dataset not found: {args.dataset}")
    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        if not isinstance(dataset, list):
            raise ValueError("The dataset root must be a JSON array.")
        report = asyncio.run(evaluate(dataset, args.user_id, args.top_k))
    except (json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))
    print(f"Full answer review report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
