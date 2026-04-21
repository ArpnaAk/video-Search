"""
Query Understanding & Re-ranking

1. Query Decomposition: splits complex queries into sub-queries,
   runs each through CLIP, then merges/deduplicates results.
2. Re-ranking: uses cross-attention between query tokens and frame
   embeddings (lightweight cosine fusion) to reorder top-K candidates.
"""

import re
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Sub-query patterns ────────────────────────────────────────────────────────

CONJUNCTION_RE = re.compile(r"\b(and|,|also|plus|with|near|next to|beside)\b", re.IGNORECASE)
TEMPORAL_RE = re.compile(
    r"(?:after|before|between|around|at|from)\s+(\d{1,2}(?::\d{2})?(?:\s*[APap][Mm])?)",
    re.IGNORECASE,
)


def parse_temporal_filter(query: str) -> tuple[Optional[float], Optional[float], str]:
    """
    Extract temporal constraints from a query.

    Returns (time_start_sec, time_end_sec, cleaned_query).
    """
    time_start = None
    time_end = None
    cleaned = query

    # "between HH:MM and HH:MM"
    between_match = re.search(
        r"between\s+(\d{1,2}:\d{2})\s+and\s+(\d{1,2}:\d{2})", query, re.IGNORECASE
    )
    if between_match:
        time_start = _hms_to_sec(between_match.group(1))
        time_end = _hms_to_sec(between_match.group(2))
        cleaned = re.sub(between_match.re, "", cleaned).strip()
        return time_start, time_end, cleaned

    # "after HH:MM" / "from HH:MM"
    after_match = re.search(r"(?:after|from)\s+(\d{1,2}:\d{2})", query, re.IGNORECASE)
    if after_match:
        time_start = _hms_to_sec(after_match.group(1))
        cleaned = re.sub(after_match.re, "", cleaned).strip()

    # "before HH:MM"
    before_match = re.search(r"before\s+(\d{1,2}:\d{2})", query, re.IGNORECASE)
    if before_match:
        time_end = _hms_to_sec(before_match.group(1))
        cleaned = re.sub(before_match.re, "", cleaned).strip()

    return time_start, time_end, cleaned


def _hms_to_sec(hms: str) -> float:
    parts = hms.strip().split(":")
    if len(parts) == 2:
        return int(parts[0]) * 3600 + int(parts[1]) * 60
    elif len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    return float(hms) * 60  # treat bare number as minutes


def decompose_query(query: str) -> list[str]:
    """
    Decompose a complex query into sub-queries.

    Example:
      "person near entrance and red vehicle in zone 3"
      → ["person near entrance", "red vehicle in zone 3"]
    """
    # Split on conjunctions
    parts = CONJUNCTION_RE.split(query)
    # Remove the conjunction tokens themselves
    sub_queries = []
    for p in parts:
        p = p.strip()
        if p and p.lower() not in {"and", ",", "also", "plus", "with", "near", "next to", "beside"}:
            sub_queries.append(p)
    if len(sub_queries) <= 1:
        return [query]
    logger.info(f"Decomposed into {len(sub_queries)} sub-queries: {sub_queries}")
    return sub_queries


# ── Merge & Re-rank ─────────────────────────────────────────────────────────


def merge_results(
    results_per_query: list[list[dict]],
    weights: Optional[list[float]] = None,
    top_k: int = 10,
) -> list[dict]:
    """
    Merge results from multiple sub-queries using weighted score fusion.
    Deduplicates by (video_path, frame_idx).
    """
    if weights is None:
        weights = [1.0] * len(results_per_query)

    seen: dict[tuple, dict] = {}
    for results, w in zip(results_per_query, weights):
        for r in results:
            key = (r["video_path"], r["frame_idx"])
            weighted_score = r["score"] * w
            if key not in seen or weighted_score > seen[key]["score"]:
                seen[key] = dict(r)
                seen[key]["score"] = weighted_score

    merged = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
    return merged[:top_k]


def rerank(
    results: list[dict],
    query_emb: np.ndarray,
    frame_embs: np.ndarray,
) -> list[dict]:
    """
    Re-rank top-K results using exact cosine similarity (bypasses ANN approximation).
    frame_embs: shape (N, D) where N = len(results).
    """
    if len(results) == 0 or len(frame_embs) == 0:
        return results

    qv = query_emb.flatten().astype(np.float32)
    qv /= np.linalg.norm(qv) + 1e-8

    scores = frame_embs @ qv  # exact dot product
    for i, r in enumerate(results):
        r["score"] = float(scores[i])

    reranked = sorted(results, key=lambda x: x["score"], reverse=True)
    return reranked
