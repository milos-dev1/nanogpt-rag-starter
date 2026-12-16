"""Lightweight lexical retrieval and rank fusion helpers.

This module avoids an extra dependency: BM25 is calculated over the current
user's indexed chunks, then combined with vector ranks using RRF.
"""
import math
import re
from collections import Counter


_TOKEN_RE = re.compile(r"\\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Normalize text into lowercase alphanumeric tokens."""
    return _TOKEN_RE.findall((text or "").lower())


def bm25_rank(query: str, documents: list[dict], limit: int) -> list[dict]:
    """Rank document records with Okapi BM25.

    Each record contains id, text, and metadata. Returned records also contain
    a lexical_score field.
    """
    query_terms = tokenize(query)
    if not query_terms or not documents or limit <= 0:
        return []

    tokenized = [tokenize(item.get("text", "")) for item in documents]
    lengths = [len(tokens) for tokens in tokenized]
    average_length = sum(lengths) / len(lengths) if lengths else 0.0
    if average_length == 0:
        return []

    frequencies = [Counter(tokens) for tokens in tokenized]
    document_frequency = Counter()
    for counts in frequencies:
        document_frequency.update(counts.keys())

    total = len(documents)
    k1 = 1.5
    b = 0.75
    ranked = []
    for record, counts, length in zip(documents, frequencies, lengths):
        score = 0.0
        for term in query_terms:
            frequency = counts.get(term, 0)
            if not frequency:
                continue
            df = document_frequency[term]
            inverse_frequency = math.log(
                1.0 + (total - df + 0.5) / (df + 0.5)
            )
            denominator = frequency + k1 * (
                1.0 - b + b * length / average_length
            )
            score += inverse_frequency * (
                frequency * (k1 + 1.0) / denominator
            )
        if score > 0:
            ranked.append({**record, "lexical_score": float(score)})

    ranked.sort(key=lambda item: (-item["lexical_score"], item["id"]))
    return ranked[:limit]


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]], limit: int, rrf_k: int = 60
) -> list[dict]:
    """Merge ranked lists by record ID using Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    records: dict[str, dict] = {}
    for ranked in ranked_lists:
        for rank, record in enumerate(ranked, start=1):
            record_id = record["id"]
            scores[record_id] = scores.get(record_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )
            previous = records.get(record_id, {})
            merged = {**previous, **record}
            # Preserve vector metadata when lexical search has no value.
            if record.get("distance") is None and previous.get("distance") is not None:
                merged["distance"] = previous["distance"]
            records[record_id] = merged

    ordered_ids = sorted(scores, key=lambda item: (-scores[item], item))
    return [
        {**records[record_id], "fusion_score": scores[record_id]}
        for record_id in ordered_ids[:limit]
    ]
