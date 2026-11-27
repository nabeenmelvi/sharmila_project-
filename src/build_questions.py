"""Draft an evaluation set from YOUR corpus, so every question has a REAL gold PMID.

Each question is written by the LLM from one abstract (reference answer = what that abstract says).
You MUST review the output file by hand (fix or delete weak questions) - that review is what makes
the set trustworthy. Questions are marked "reviewed": false until you set it to true.

    python src/build_questions.py --n 60 --dev 15
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
try:
    from src import llm
except ImportError:
    import llm

PROMPT = (
    "Abstract:\n{abstract}\n\nWrite ONE open-ended clinical question that this abstract answers, "
    "phrased as a clinician would ask it, without mentioning 'this study' or 'the abstract'. "
    "Then write a 1-2 sentence reference answer using ONLY facts stated in the abstract.\n"
    'Reply as JSON: {{"question": "...", "reference_answer": "..."}}'
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pubmed_abstracts.json")
    ap.add_argument("--out", default="data/questions.json")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--dev", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    docs = json.load(open(BASE_DIR / args.data, encoding="utf-8"))
    docs = [d for d in docs if len(d.get("abstract", "").split()) >= 80]
    groups = defaultdict(list)
    for d in docs:
        groups[(d.get("topic", ""), d.get("stratum", ""))].append(d)
    rng = random.Random(args.seed)
    for g in groups.values():
        rng.shuffle(g)

    picked, keys = [], sorted(groups)
    while len(picked) < args.n and any(groups.values()):  # round-robin over topic x evidence level
        for k in keys:
            if groups[k] and len(picked) < args.n:
                picked.append(groups[k].pop())

    questions = []
    for d in picked:
        data = llm.parse_json(llm.generate(PROMPT.format(abstract=d["abstract"]), max_tokens=250,
                                           json_mode=True)) or {}
        if not data.get("question") or not data.get("reference_answer"):
            continue
        questions.append(dict(
            id=f"q{len(questions) + 1}", question=data["question"].strip(),
            expected_answer=data["reference_answer"].strip(), ground_truth_pmids=[d["pmid"]],
            topic=d.get("topic", ""), stratum=d.get("stratum", ""), reviewed=False))
    rng.shuffle(questions)
    for i, q in enumerate(questions):
        q["split"] = "dev" if i < args.dev else "test"

    json.dump(questions, open(BASE_DIR / args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"Saved {len(questions)} questions to {args.out}. NOW REVIEW THEM BY HAND.")


if __name__ == "__main__":
    main()

