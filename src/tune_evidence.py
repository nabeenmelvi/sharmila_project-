"""Choose the Evidence Agent weights using the DEV questions only (retrieval only, no LLM, ~1 min).

For each value of b (weight of the evidence level) it reports, over the dev questions:
  gold@5        - how often the source paper of the question is still in the top 5
  high_evidence - share of the top 5 that are guidelines or systematic reviews
  guideline     - share of the top 5 that are guidelines
Pick the largest b that does not lose gold@5 compared with b=0, then run:
    $env:EV_A="..."; $env:EV_B="..."; $env:EV_C="0.1"
    python src/tune_evidence.py --split dev
"""
import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
try:
    from src.evidence import annotate, rerank, unique_by_pmid
except ImportError:
    from evidence import annotate, rerank, unique_by_pmid


def evaluate(retriever, questions, a, b, c, pool=20, k=5, max_rel_drop=None):
    gold = high = guide = n_ctx = 0
    for q in questions:
        cand = retriever.search(q["question"], top_k=pool)
        top = rerank(cand, top_k=k, a=a, b=b, c=c, max_rel_drop=max_rel_drop) if b > 0 or c > 0 else \
            annotate(unique_by_pmid(cand)[:k])
        gold += any(r["pmid"] in q["ground_truth_pmids"] for r in top)
        high += sum(r["evidence_level"] in ("guideline", "systematic_review") for r in top)
        guide += sum(r["evidence_level"] == "guideline" for r in top)
        n_ctx += len(top)
    n = max(len(questions), 1)
    return gold / n, high / max(n_ctx, 1), guide / max(n_ctx, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--questions", default="data/questions.json")
    ap.add_argument("--gate", type=float, default=None, help="Optional relevance drop gate (e.g. 0.06)")
    args = ap.parse_args()
    if args.split != "dev":
        print("WARNING: tuning on anything but dev leaks the test set. Use --split dev for the paper.")
    qs = [q for q in json.load(open(BASE_DIR / args.questions, encoding="utf-8"))
          if args.split == "all" or q["split"] == args.split]
    try:
        from src.retrieve import DenseRetriever
    except ImportError:
        from retrieve import DenseRetriever
    retr = DenseRetriever()

    c = 0.1
    print(f"{len(qs)} questions ({args.split}); recency weight c={c}; gate={args.gate}\n")
    print(f"{'b':>5s} {'a':>5s} {'gold@5':>8s} {'high_evid':>10s} {'guideline':>10s}")
    for b in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
        a = round(1 - b - c, 2) if b > 0 else 1.0
        g, h, gl = evaluate(retr, qs, a, b, 0.0 if b == 0 else c, max_rel_drop=args.gate)
        print(f"{b:5.2f} {a:5.2f} {g:8.3f} {h:10.3f} {gl:10.3f}")


if __name__ == "__main__":
    main()
