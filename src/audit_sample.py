"""Generate, label interactively, and score a blinded human reliability audit (50 claims + 20 answers).

Usage:
    python src/audit_sample.py --generate     # create blinded CSV sheets in results/
    python src/audit_sample.py --interactive  # label claims & answers one by one in terminal (resumable)
    python src/audit_sample.py --score        # compute % agreement & Cohen's kappa after labeling
"""
import argparse
import json
import random
import re
import sys
import textwrap
from pathlib import Path
from typing import Dict, List

import pandas as pd
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
try:
    from src.chunk_embed import chunk_text
    from src.evaluate_gen import POOL_K, THRESH, audit_support
    from src.pipeline import CITE_RE, SYSTEMS, VeriMedPipeline, split_sentences, strip_citations
except ImportError:
    from chunk_embed import chunk_text
    from evaluate_gen import POOL_K, THRESH, audit_support
    from pipeline import CITE_RE, SYSTEMS, VeriMedPipeline, split_sentences, strip_citations

RESULTS_DIR = BASE_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"

CLAIMS_CSV = RESULTS_DIR / "human_audit_claims.csv"
CLAIMS_KEY_CSV = RESULTS_DIR / "human_audit_claims_key.csv"
ANSWERS_CSV = RESULTS_DIR / "human_audit_answers.csv"
ANSWERS_KEY_CSV = RESULTS_DIR / "human_audit_answers_key.csv"


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def generate_samples(split: str = "test", n_claims: int = 50, n_answers: int = 20, seed: int = 42,
                     claim_systems=("M2", "M5", "M6")) -> None:
    """Sample claims from M2, M5, M6 using the full common evidence pool and real NLI auditor decision."""
    rng = random.Random(seed)
    pipe = VeriMedPipeline()
    base_cache: Dict[str, List[str]] = {}
    questions = {q["id"]: q for q in json.load(open(BASE_DIR / "data" / "questions.json", encoding="utf-8"))}
    docs = {d["pmid"]: d for d in json.load(open(BASE_DIR / "data" / "pubmed_abstracts.json", encoding="utf-8"))}

    # --- 1. Sample 50 answer sentences stratified across claim_systems ---
    candidates_by_sys: Dict[str, List[Dict]] = {}
    for sys_name in claim_systems:
        path = RUNS_DIR / f"{sys_name}_{split}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        pool_items = []
        for r in rows:
            qid = r["question_id"]
            q = questions[qid]
            if qid not in base_cache:
                texts = [c["chunk_text"] for c in pipe.retriever.search(q["question"], top_k=POOL_K)]
                for pmid in q["ground_truth_pmids"]:
                    if pmid in docs:
                        texts += chunk_text(f"{docs[pmid]['title']}. {docs[pmid]['abstract']}")
                base_cache[qid] = list(dict.fromkeys(texts))
            own = [c["chunk_text"] for c in r.get("contexts", [])]
            evidence_texts = list(dict.fromkeys(base_cache[qid] + own))

            for s in split_sentences(strip_citations(r["answer"])):
                if "not sufficient" in s.lower():
                    continue
                pool_items.append({
                    "system": sys_name,
                    "question_id": qid,
                    "question": q["question"],
                    "claim_sentence": s,
                    "pool": evidence_texts,
                })
        rng.shuffle(pool_items)
        candidates_by_sys[sys_name] = pool_items

    picked_claims: List[Dict] = []
    sys_keys = sorted(candidates_by_sys)
    while len(picked_claims) < n_claims and any(candidates_by_sys.values()):
        for s in sys_keys:
            if candidates_by_sys[s] and len(picked_claims) < n_claims:
                picked_claims.append(candidates_by_sys[s].pop())

    rng.shuffle(picked_claims)
    blind_claims, key_claims = [], []
    for idx, item in enumerate(picked_claims, 1):
        sid = f"C{idx:02d}"
        st = _tokens(item["claim_sentence"])
        wins = [w for t in item["pool"] for w in pipe.premises(t)]
        wins.sort(key=lambda w: len(st & _tokens(w)), reverse=True)
        auto_entail, _ = audit_support(pipe, item["claim_sentence"], item["pool"])
        blind_claims.append({
            "sample_id": sid,
            "question": item["question"],
            "claim_sentence": item["claim_sentence"],
            "top_evidence_passages": " | ".join(wins[:3]),
            "human_supported": "",  # Fill with 1 (supported) or 0 (unsupported)
        })
        key_claims.append({
            "sample_id": sid,
            "system": item["system"],
            "question_id": item["question_id"],
            "auto_entail": round(float(auto_entail), 3),
            "auto_label": int(auto_entail >= THRESH),
        })

    pd.DataFrame(blind_claims).to_csv(CLAIMS_CSV, index=False)
    pd.DataFrame(key_claims).to_csv(CLAIMS_KEY_CSV, index=False)

    # --- 2. Sample 20 judged non-fallback answers across systems ---
    per_q_path = RESULTS_DIR / f"per_question_{split}.csv"
    if per_q_path.exists():
        df_q = pd.read_csv(per_q_path)
        run_ans = {}
        for sys_name in SYSTEMS:
            p = RUNS_DIR / f"{sys_name}_{split}.jsonl"
            if p.exists():
                for l in open(p, encoding="utf-8"):
                    if l.strip():
                        r = json.loads(l)
                        run_ans[(sys_name, r["question_id"])] = r["answer"]

        ans_by_sys = {}
        for sys_name, g in df_q.groupby("system"):
            rows_g = [r_ for r_ in g.to_dict("records")
                      if "not sufficient" not in run_ans.get((sys_name, r_["question_id"]), "").lower()]
            rng.shuffle(rows_g)
            ans_by_sys[sys_name] = rows_g

        picked_ans = []
        a_keys = sorted(ans_by_sys)
        while len(picked_ans) < n_answers and any(ans_by_sys.values()):
            for s in a_keys:
                if ans_by_sys[s] and len(picked_ans) < n_answers:
                    picked_ans.append(ans_by_sys[s].pop())

        rng.shuffle(picked_ans)
        blind_ans, key_ans = [], []
        for idx, item in enumerate(picked_ans, 1):
            sid = f"A{idx:02d}"
            qid = item["question_id"]
            sys_name = item["system"]
            blind_ans.append({
                "sample_id": sid,
                "question": questions[qid]["question"],
                "expected_answer": questions[qid]["expected_answer"],
                "candidate_answer": run_ans.get((sys_name, qid), ""),
                "human_correctness": "",  # Fill with 1.0 (correct), 0.5 (partial), or 0.0 (incorrect)
            })
            key_ans.append({
                "sample_id": sid,
                "system": sys_name,
                "question_id": qid,
                "judge_correctness": item["correctness"],
            })
        pd.DataFrame(blind_ans).to_csv(ANSWERS_CSV, index=False)
        pd.DataFrame(key_ans).to_csv(ANSWERS_KEY_CSV, index=False)

    print(f"Generated {len(blind_claims)} blinded claims -> {CLAIMS_CSV}")
    print(f"Generated {n_answers} blinded answers -> {ANSWERS_CSV}")


def score_samples(split: str = "test") -> None:
    if CLAIMS_CSV.exists() and CLAIMS_KEY_CSV.exists():
        df_h = pd.read_csv(CLAIMS_CSV)
        df_k = pd.read_csv(CLAIMS_KEY_CSV)
        merged = pd.merge(df_h, df_k, on="sample_id").dropna(subset=["human_supported"])
        if len(merged) == 0:
            print("No human_supported labels filled yet in human_audit_claims.csv")
        else:
            if "auto_label" not in merged.columns:
                print("Key file has no auto_label: re-run --generate (labels will be lost).")
                return
            human_labels = merged["human_supported"].astype(int).tolist()
            auto_labels = merged["auto_label"].astype(int).tolist()
            agree = sum(h == a for h, a in zip(human_labels, auto_labels)) / len(human_labels)
            kappa = cohen_kappa_score(human_labels, auto_labels)
            p_sup, r_sup, f1_sup, _ = precision_recall_fscore_support(
                human_labels, auto_labels, pos_label=1, average="binary", zero_division=0
            )
            p_uns, r_uns, f1_uns, _ = precision_recall_fscore_support(
                human_labels, auto_labels, pos_label=0, average="binary", zero_division=0
            )
            neg = sum(1 for h in human_labels if h == 0)
            pos = sum(1 for h in human_labels if h == 1)
            far = sum(1 for h, a in zip(human_labels, auto_labels) if h == 0 and a == 1) / max(neg, 1)
            frr = sum(1 for h, a in zip(human_labels, auto_labels) if h == 1 and a == 0) / max(pos, 1)
            print(f"Claims audited: {len(human_labels)} | Agreement with real auditor: {agree:.3f} | Cohen's kappa: {kappa:.3f}")
            print(f"  Supported   P={p_sup:.3f} R={r_sup:.3f} F1={f1_sup:.3f}")
            print(f"  Unsupported P={p_uns:.3f} R={r_uns:.3f} F1={f1_uns:.3f}")
            print(f"  False Acceptance Rate (FAR): {far:.3f} | False Rejection Rate (FRR): {frr:.3f}")
            print("  Unsupported rate by system (human vs auditor):")
            for sys_name, g in merged.groupby("system"):
                print(f"    {sys_name}: human {(g['human_supported'].astype(int) == 0).mean():.2f}  "
                      f"auditor {(g['auto_label'].astype(int) == 0).mean():.2f}  (n={len(g)})")

    if ANSWERS_CSV.exists() and ANSWERS_KEY_CSV.exists():
        df_ah = pd.read_csv(ANSWERS_CSV)
        df_ak = pd.read_csv(ANSWERS_KEY_CSV)
        merged_a = pd.merge(df_ah, df_ak, on="sample_id").dropna(subset=["human_correctness"])
        if len(merged_a) == 0:
            print("No human_correctness labels filled yet in human_audit_answers.csv")
        else:
            h_vals = merged_a["human_correctness"].astype(float).tolist()
            j_vals = merged_a["judge_correctness"].astype(float).tolist()
            h_str = [str(v) for v in h_vals]
            j_str = [str(v) for v in j_vals]
            agree_a = sum(h == j for h, j in zip(h_str, j_str)) / len(h_str)
            kappa_a = cohen_kappa_score(h_str, j_str)
            bias = sum(j - h for h, j in zip(h_vals, j_vals)) / len(h_vals)
            print(f"Answers audited: {len(h_str)} | Exact agreement: {agree_a:.3f} | Cohen's kappa: {kappa_a:.3f} | Judge bias: {bias:+.3f}")


def _wrap(label: str, text: str) -> str:
    return textwrap.fill(f"{label}: {text}", 100, subsequent_indent="    ")


def interactive_audit(split: str = "test") -> None:
    """Walk through unlabeled claims and answers in the terminal, saving after each entry."""
    if not CLAIMS_CSV.exists() or not ANSWERS_CSV.exists():
        generate_samples(split)

    df_c = pd.read_csv(CLAIMS_CSV)
    todo_c = df_c[df_c["human_supported"].isna()].index.tolist()
    print(f"\n--- Part 1: Claims ({len(todo_c)} remaining of {len(df_c)}) ---")
    for n, idx in enumerate(todo_c, 1):
        row = df_c.loc[idx]
        print("=" * 100)
        print(f"[Claim {n}/{len(todo_c)}] {row['sample_id']}")
        print(_wrap("QUESTION", str(row["question"])))
        print(_wrap("CLAIM", str(row["claim_sentence"])))
        for j, p in enumerate(str(row["top_evidence_passages"]).split(" | "), 1):
            print(_wrap(f"EVIDENCE {j}", p))
        while True:
            cmd = input("\nSupported by evidence? [1]=yes  [0]=no  [s]=save & stop > ").strip().lower()
            if cmd in {"1", "yes", "y"}:
                df_c.at[idx, "human_supported"] = 1
                df_c.to_csv(CLAIMS_CSV, index=False)
                break
            if cmd in {"0", "no", "n"}:
                df_c.at[idx, "human_supported"] = 0
                df_c.to_csv(CLAIMS_CSV, index=False)
                break
            if cmd in {"s", "save", "stop", "q", "quit"}:
                df_c.to_csv(CLAIMS_CSV, index=False)
                print("Saved claims progress. Run again with --interactive to resume.")
                return

    df_a = pd.read_csv(ANSWERS_CSV)
    todo_a = df_a[df_a["human_correctness"].isna()].index.tolist()
    print(f"\n--- Part 2: Answers ({len(todo_a)} remaining of {len(df_a)}) ---")
    for n, idx in enumerate(todo_a, 1):
        row = df_a.loc[idx]
        print("=" * 100)
        print(f"[Answer {n}/{len(todo_a)}] {row['sample_id']}")
        print(_wrap("QUESTION", str(row["question"])))
        print(_wrap("EXPECTED", str(row["expected_answer"])))
        print(_wrap("CANDIDATE", str(row["candidate_answer"])))
        while True:
            cmd = input("\nCorrectness? [1]=correct  [0.5]=partial  [0]=incorrect  [s]=save & stop > ").strip().lower()
            if cmd in {"1", "1.0", "0.5", "0", "0.0"}:
                df_a.at[idx, "human_correctness"] = float(cmd)
                df_a.to_csv(ANSWERS_CSV, index=False)
                break
            if cmd in {"s", "save", "stop", "q", "quit"}:
                df_a.to_csv(ANSWERS_CSV, index=False)
                print("Saved answers progress. Run again with --interactive to resume.")
                return

    print("\nAll labels completed! Scoring agreement...\n")
    score_samples(split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    if args.interactive:
        interactive_audit(args.split)
    elif args.score:
        score_samples(args.split)
    else:
        generate_samples(args.split)


if __name__ == "__main__":
    main()
