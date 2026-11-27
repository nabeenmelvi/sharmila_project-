"""Evaluate generated answers for M1-M6: correctness, unsupported-claim rate, citation accuracy, latency.

Audit design (same for every system):
  * evidence pool = gold abstract + the dense top-20 chunks for the question (the pool every system
    could draw from) + the chunks the system itself retrieved;
  * each answer sentence is checked by an NLI model (not the generator) against the 12 sentence
    windows of that pool that share the most words with the sentence;
  * correctness is judged by a different-family LLM against the reference answer.
Check ~50 claims by hand to report how reliable the automatic audit is.

    python src/evaluate_gen.py --split test --reuse_judge M1 M2 M4 --common_only
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
try:
    from src import llm
    from src.chunk_embed import chunk_text
    from src.pipeline import CITE_RE, SYSTEMS, VeriMedPipeline, split_sentences, strip_citations
except ImportError:
    import llm
    from chunk_embed import chunk_text
    from pipeline import CITE_RE, SYSTEMS, VeriMedPipeline, split_sentences, strip_citations

RUNS_DIR = BASE_DIR / "results" / "runs"
THRESH = 0.5
POOL_K = 20      # common evidence pool per question
TOP_WINDOWS = 12  # NLI is run on this many best-matching windows per sentence


def _tokens(text):
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def audit_support(pipe, sentence, texts, top_windows=TOP_WINDOWS):
    """Max entailment / contradiction of `sentence` over the best-matching premise windows."""
    wins = [w for t in texts for w in pipe.premises(t)]
    if not wins:
        return 0.0, 0.0
    st = _tokens(sentence)
    wins.sort(key=lambda w: len(st & _tokens(w)), reverse=True)
    probs = pipe.nli_probs([(w, sentence) for w in wins[:top_windows]])
    return float(probs[:, 1].max()), float(probs[:, 0].max())


def attach_citations(text):
    """Move citation tags that follow a full stop back inside their sentence:
    'X. [PMID 1]' -> 'X [PMID 1].' so a tag is never scored as a sentence of its own."""
    return re.sub(r"([.!?])\s+(\[PMID[^\]]*\](?:\s*\[PMID[^\]]*\])*)", r" \2\1", text)


def judge(question, reference, answer):
    prompt = (
        f"Question: {question}\nReference answer: {reference}\nCandidate answer: {answer}\n\n"
        "Does the candidate answer agree with the reference answer on the key facts? "
        'Reply as JSON: {"verdict": "correct" or "partial" or "incorrect"}'
    )
    data = llm.parse_json(llm.generate(prompt, model=llm.JUDGE_MODEL, max_tokens=60, json_mode=True)) or {}
    return {"correct": 1.0, "partial": 0.5}.get(data.get("verdict"), 0.0)


def ci95(values, n_boot=2000, seed=0):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [rng.choice(v, len(v)).mean() for _ in range(n_boot)]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--questions", default="data/questions.json")
    ap.add_argument("--no_judge", action="store_true", help="Skip LLM-judged correctness")
    ap.add_argument("--reuse_judge", nargs="*", default=[], metavar="SYSTEM",
                    help="Reuse correctness from the previous per_question csv for these systems "
                         "(only if their answers have not changed)")
    ap.add_argument("--common_only", action="store_true",
                    help="Score only questions that every available system has answered")
    args = ap.parse_args()

    questions = {q["id"]: q for q in json.load(open(BASE_DIR / args.questions, encoding="utf-8"))}
    docs = {d["pmid"]: d for d in json.load(open(BASE_DIR / "data/pubmed_abstracts.json", encoding="utf-8"))}
    pipe = VeriMedPipeline()

    old_scores = {}
    old_csv = BASE_DIR / "results" / f"per_question_{args.split}.csv"
    if args.reuse_judge and old_csv.exists():
        old = pd.read_csv(old_csv)
        for _, row in old.iterrows():
            if row["system"] in args.reuse_judge and pd.notna(row.get("correctness")):
                old_scores[(row["system"], row["question_id"])] = float(row["correctness"])

    all_runs = {}
    for system in SYSTEMS:
        path = RUNS_DIR / f"{system}_{args.split}.jsonl"
        if path.exists():
            all_runs[system] = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if args.common_only and all_runs:
        common = set.intersection(*[{r["question_id"] for r in rs} for rs in all_runs.values()])
        all_runs = {s: [r for r in rs if r["question_id"] in common] for s, rs in all_runs.items()}
        print(f"common_only: scoring {len(common)} questions present in all systems: {sorted(all_runs)}")

    base_pools = {}
    def base_pool(qid):
        if qid not in base_pools:
            q = questions[qid]
            texts = [c["chunk_text"] for c in pipe.retriever.search(q["question"], top_k=POOL_K)]
            for pmid in q["ground_truth_pmids"]:
                if pmid in docs:
                    texts += chunk_text(f"{docs[pmid]['title']}. {docs[pmid]['abstract']}")
            base_pools[qid] = list(dict.fromkeys(texts))
        return base_pools[qid]

    per_q = []
    for system, runs in all_runs.items():
        print(f"scoring {system} ({len(runs)} answers)...")
        for r in runs:
            q = questions[r["question_id"]]
            own = [c["chunk_text"] for c in r.get("contexts", [])]
            pool = list(dict.fromkeys(base_pool(r["question_id"]) + own))
            sents = split_sentences(strip_citations(r["answer"]))
            unsup = contra = 0
            for s in sents:
                entail, contra_p = audit_support(pipe, s, pool)
                if entail < THRESH:
                    unsup += 1
                    if contra_p >= THRESH:
                        contra += 1
            ctx_by_pmid = {}
            for c in r.get("contexts", []):
                ctx_by_pmid.setdefault(c["pmid"], []).append(c["chunk_text"])
            cited = ok = 0
            for s in split_sentences(attach_citations(r["answer"])):
                for pmid in CITE_RE.findall(s):
                    cited += 1
                    if pmid in ctx_by_pmid:
                        entail, _ = audit_support(pipe, strip_citations(s), ctx_by_pmid[pmid])
                        ok += int(entail >= THRESH)
            n = max(len(sents), 1)
            key = (system, r["question_id"])
            if args.no_judge:
                corr = None
            elif key in old_scores:
                corr = old_scores[key]
            else:
                corr = judge(q["question"], q["expected_answer"], r["answer"])
            per_q.append(dict(
                system=system, question_id=r["question_id"], correctness=corr,
                unsupported_rate=unsup / n, contradicted_rate_auto=contra / n,
                citation_accuracy=(ok / cited) if cited else np.nan,
                cited_sentences=cited, answer_sentences=len(sents), latency_s=r["latency_s"],
                llm_calls=r.get("llm_calls", 0), loops=r.get("loops", 0), dropped=r.get("dropped", 0)))

    df = pd.DataFrame(per_q)
    out = []
    for system, g in df.groupby("system"):
        row = {"system": system, "n": len(g)}
        for col in ("correctness", "unsupported_rate", "contradicted_rate_auto", "citation_accuracy",
                    "answer_sentences", "latency_s", "llm_calls", "loops"):
            vals = g[col].dropna()
            if len(vals) == 0:
                continue
            lo, hi = ci95(vals)
            row[col] = round(float(vals.mean()), 3)
            row[col + "_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        out.append(row)
    summary = pd.DataFrame(out)
    RUNS_DIR.parent.mkdir(exist_ok=True)
    df.to_csv(old_csv, index=False)
    summary.to_csv(BASE_DIR / "results" / f"generation_summary_{args.split}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
