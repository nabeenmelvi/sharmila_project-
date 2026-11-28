"""Evidence Agent (novelty 1): evidence-hierarchy-aware reranking.

score = a * relevance + b * evidence_level + c * recency
All rules are explicit and reproducible (no LLM involved).
"""
import datetime
import os
from typing import Any, Dict, List, Optional

# Weights (a=relevance, b=evidence level, c=recency). Override with env vars EV_A, EV_B, EV_C
# after tuning on the DEV set (see tune_evidence.py).
DEFAULT_WEIGHTS = (float(os.getenv("EV_A", 0.6)), float(os.getenv("EV_B", 0.3)),
                   float(os.getenv("EV_C", 0.1)))

LEVEL_WEIGHTS = {
    "guideline": 1.0,
    "systematic_review": 0.9,
    "rct": 0.7,
    "observational": 0.4,
    "review": 0.3,
    "other": 0.2,
}


def level_from_pub_types(pub_types: Optional[List[str]], fallback: str = "other") -> str:
    """Map PubMed publication types to an evidence level (highest match wins)."""
    pts = {p.lower() for p in (pub_types or [])}
    if pts & {"guideline", "practice guideline"}:
        return "guideline"
    if pts & {"meta-analysis", "systematic review"}:
        return "systematic_review"
    if "randomized controlled trial" in pts:
        return "rct"
    if pts & {"observational study", "cohort studies", "case-control studies"}:
        return "observational"
    if "review" in pts:
        return "review"
    return fallback if fallback in LEVEL_WEIGHTS else "other"


def recency_score(year: Any, now_year: Optional[int] = None, horizon: int = 15) -> float:
    """1.0 for the current year, falling linearly to 0 at `horizon` years old."""
    now_year = now_year or datetime.date.today().year
    try:
        age = now_year - int(year)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, 1.0 - age / horizon))


def unique_by_pmid(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, out = set(), []
    for r in results:
        if r["pmid"] not in seen:
            seen.add(r["pmid"])
            out.append(r)
    return out


def annotate(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach evidence_level to each result without changing order."""
    for r in results:
        r["evidence_level"] = level_from_pub_types(r.get("pub_types"), r.get("stratum") or "other")
    return results


def rerank(results: List[Dict[str, Any]], top_k: int = 5, a: Optional[float] = None,
           b: Optional[float] = None, c: Optional[float] = None,
           now_year: Optional[int] = None,
           max_rel_drop: Optional[float] = None) -> List[Dict[str, Any]]:
    """Rerank a candidate pool by relevance + evidence level + recency.

    If `max_rel_drop` is set (e.g. 0.06), only candidates within `max_rel_drop` of the
    top cosine similarity are eligible for evidence promotion; remaining slots backfill
    by raw similarity so off-target guidelines cannot displace an exact match.
    """
    if not results:
        return []
    a = DEFAULT_WEIGHTS[0] if a is None else a
    b = DEFAULT_WEIGHTS[1] if b is None else b
    c = DEFAULT_WEIGHTS[2] if c is None else c
    annotate(results)
    best_rel = max(max(0.0, min(1.0, float(r["score"]))) for r in results)
    eligible, fallback = [], []
    for r in results:
        # Raw cosine similarity (already ~[0,1]). Min-max scaling was rejected: it blows tiny
        # similarity gaps up to 0-vs-1 and lets relevance drown out the evidence level.
        rel = max(0.0, min(1.0, float(r["score"])))
        r["final_score"] = (a * rel + b * LEVEL_WEIGHTS[r["evidence_level"]]
                            + c * recency_score(r.get("year"), now_year))
        if max_rel_drop is None or rel >= best_rel - max_rel_drop:
            eligible.append(r)
        else:
            fallback.append(r)
    ranked = sorted(eligible, key=lambda r: r["final_score"], reverse=True)
    if fallback:
        ranked.extend(sorted(fallback, key=lambda r: float(r["score"]), reverse=True))
    ranked = unique_by_pmid(ranked)[:top_k]
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    return ranked
