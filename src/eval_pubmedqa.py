"""Evaluate VeriMed-RAG systems on the public PubMedQA (ori_pqal.json) benchmark.

Builds a FAISS index over all 1,000 PubMedQA abstracts, samples N questions (default 100),
runs selected systems (M1, M2, M5, M7), and scores retrieved faithfulness, corpus support,
citation accuracy, gold@5, latency, LLM calls, and LLM-judged correctness.

    python src/eval_pubmedqa.py --n 100 --systems M1 M2 M5 M7
"""
import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Apply dev-tuned weights by default
os.environ.setdefault("EV_A", "0.75")
os.environ.setdefault("EV_B", "0.15")
os.environ.setdefault("EV_C", "0.1")

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from src import llm
    from src.chunk_embed import build_faiss_index, chunk_text, prepare_chunks, save_index_and_metadata
    from src.evaluate_gen import POOL_K, THRESH, attach_citations, audit_support_batch, ci95, judge
    from src.pipeline import CITE_RE, SYSTEMS, VeriMedPipeline, split_sentences, strip_citations
    from src.retrieve import DenseRetriever
except ImportError:
    import llm
    from chunk_embed import build_faiss_index, chunk_text, prepare_chunks, save_index_and_metadata
    from evaluate_gen import POOL_K, THRESH, attach_citations, audit_support_batch, ci95, judge
    from pipeline import CITE_RE, SYSTEMS, VeriMedPipeline, split_sentences, strip_citations
    from retrieve import DenseRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index"
RUNS_DIR = BASE_DIR / "results" / "runs"


def ensure_pubmedqa_index(raw_path: Path) -> dict:
    raw = json.load(open(raw_path, encoding="utf-8"))
    idx_path = INDEX_DIR / "pubmedqa.index"
    meta_path = INDEX_DIR / "pubmedqa_metadata.pkl"
    if not (idx_path.exists() and meta_path.exists()):
        records = []
        for pmid, item in raw.items():
            records.append({
                "pmid": str(pmid),
                "title": "",
                "abstract": " ".join(item.get("CONTEXTS", [])),
                "year": str(item.get("YEAR", "")),
                "pub_types": ["Journal Article"],
                "topic": "pubmedqa",
                "stratum": "other",
                "doi": "",
                "journal": "",
                "mesh_terms": item.get("MESHES", []),
            })
        chunks, meta = prepare_chunks(records, chunk_size=150, overlap=30)
        index, _ = build_faiss_index(chunks)
        save_index_and_metadata(index, meta, prefix="pubmedqa")
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/ori_pqal.json")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--systems", nargs="+", default=["M1", "M2", "M5", "M7"], choices=list(SYSTEMS))
    ap.add_argument("--no_judge", action="store_true")
    ap.add_argument("--score_only", action="store_true")
    ap.add_argument("--exclude_gold", action="store_true",
                    help="Exclude each query's source PMID during retrieval (leave-one-out stress test)")
    args = ap.parse_args()

    raw = ensure_pubmedqa_index(BASE_DIR / args.raw)
    keys = sorted(raw.keys())
    rng = random.Random(args.seed)
    rng.shuffle(keys)
    picked_ids = keys[: args.n]
    questions = {
        f"pqa_{pmid}": {
            "id": f"pqa_{pmid}",
            "pmid": str(pmid),
            "question": raw[pmid]["QUESTION"],
            "expected_answer": raw[pmid]["LONG_ANSWER"],
            "contexts": raw[pmid]["CONTEXTS"],
        }
        for pmid in picked_ids
    }

    base_retriever = DenseRetriever(prefix="pubmedqa")
    excluded_pmid = None

    class FilteredRetriever:
        metadata = getattr(base_retriever, "metadata", [])

        def search(self, query: str, top_k: int = 5):
            if not args.exclude_gold or excluded_pmid is None:
                return base_retriever.search(query, top_k=top_k)
            hits = [h for h in base_retriever.search(query, top_k=top_k * 2) if str(h.get("pmid")) != excluded_pmid]
            return hits[:top_k]

    pipe = VeriMedPipeline(retriever=FilteredRetriever())
    orig_nli = pipe.nli_probs
    nli_cache = {}

    def cached_nli(pairs):
        if not pairs:
            return np.zeros((0, 3))
        missing = [p for p in dict.fromkeys(pairs) if p not in nli_cache]
        if missing:
            probs = orig_nli(missing)
            for pair, row in zip(missing, probs):
                nli_cache[pair] = row
        return np.asarray([nli_cache[p] for p in pairs], dtype=float)

    pipe.nli_probs = cached_nli
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    tag = "pubmedqa_loo" if args.exclude_gold else "pubmedqa"

    if not args.score_only:
        for sys_name in args.systems:
            out_path = RUNS_DIR / f"{tag}_{sys_name}.jsonl"
            done = set()
            if out_path.exists():
                done = {json.loads(l)["question_id"] for l in open(out_path, encoding="utf-8") if l.strip()}
            with open(out_path, "a", encoding="utf-8") as f:
                for i, (qid, q) in enumerate(questions.items(), 1):
                    if qid in done:
                        continue
                    excluded_pmid = q["pmid"]
                    try:
                        res = pipe.run(sys_name, q["question"])
                    except Exception as e:
                        logger.error(f"{tag} {sys_name} {qid} failed: {e}")
                        continue
                    res["question_id"] = qid
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    f.flush()
                    if i % 10 == 0 or i == len(questions):
                        logger.info(f"{tag} {sys_name} {i}/{len(questions)} {qid} {res['latency_s']}s")

    # Scoring
    per_q = []
    base_pools = {}
    for sys_name in args.systems:
        out_path = RUNS_DIR / f"{tag}_{sys_name}.jsonl"
        if not out_path.exists():
            continue
        runs = [json.loads(l) for l in open(out_path, encoding="utf-8") if l.strip()]
        logger.info(f"Scoring {tag} {sys_name} ({len(runs)} answers)...")
        for r in runs:
            qid = r["question_id"]
            if qid not in questions:
                continue
            q = questions[qid]
            excluded_pmid = q["pmid"]
            if qid not in base_pools:
                texts = [c["chunk_text"] for c in FilteredRetriever().search(q["question"], top_k=POOL_K)]
                if not args.exclude_gold:
                    texts += chunk_text(" ".join(q["contexts"]))
                base_pools[qid] = list(dict.fromkeys(texts))
            own = [c["chunk_text"] for c in r.get("contexts", [])]
            pool = list(dict.fromkeys(base_pools[qid] + own))
            sents = split_sentences(strip_citations(r["answer"]))
            pool_res = audit_support_batch(pipe, sents, pool)
            ret_res = audit_support_batch(pipe, sents, own) if own else []
            unsup_c = sum(1 for e, _ in pool_res if e < THRESH)
            unsup_r = sum(1 for e, _ in ret_res if e < THRESH) if own else 0
            ctx_by_pmid = {}
            for c in r.get("contexts", []):
                ctx_by_pmid.setdefault(c["pmid"], []).append(c["chunk_text"])
            cited = ok = 0
            for s in split_sentences(attach_citations(r["answer"])):
                for pmid in CITE_RE.findall(s):
                    cited += 1
                    if pmid in ctx_by_pmid:
                        ok += int(audit_support_batch(pipe, [strip_citations(s)], ctx_by_pmid[pmid])[0][0] >= THRESH)
            n = max(len(sents), 1)
            gold5 = int(any(c.get("pmid") == q["pmid"] for c in r.get("contexts", [])[:5])) if (own and not args.exclude_gold) else np.nan
            per_q.append(dict(
                system=sys_name, question_id=qid,
                correctness=None if args.no_judge else judge(q["question"], q["expected_answer"], r["answer"]),
                retrieved_faithfulness=(1.0 - unsup_r / n) if own else np.nan,
                unsupported_retrieved_rate=(unsup_r / n) if own else np.nan,
                unsupported_common_pool_rate=unsup_c / n,
                common_pool_support_rate=1.0 - (unsup_c / n),
                citation_accuracy=(ok / cited) if cited else np.nan,
                gold_at_5=gold5,
                answer_sentences=len(sents),
                latency_s=r["latency_s"],
                llm_calls=r.get("llm_calls", 0),
                loops=r.get("loops", 0),
                dropped=r.get("dropped", 0),
            ))

    df = pd.DataFrame(per_q)
    out = []
    for sys_name, g in df.groupby("system"):
        row = {"system": sys_name, "n": len(g)}
        for col in ("correctness", "retrieved_faithfulness", "unsupported_retrieved_rate",
                    "unsupported_common_pool_rate", "common_pool_support_rate", "citation_accuracy", "gold_at_5",
                    "answer_sentences", "latency_s", "llm_calls", "loops"):
            vals = g[col].dropna()
            if len(vals) == 0:
                continue
            lo, hi = ci95(vals)
            row[col] = round(float(vals.mean()), 3)
            row[col + "_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        out.append(row)
    summary = pd.DataFrame(out)
    df.to_csv(BASE_DIR / "results" / f"{tag}_per_question.csv", index=False)
    summary.to_csv(BASE_DIR / "results" / f"{tag}_summary.csv", index=False)
    print(f"\n=== {tag.upper()} Summary ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
