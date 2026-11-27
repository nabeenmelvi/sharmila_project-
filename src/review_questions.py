"""Review the drafted questions one by one in the terminal. Saves after every answer; resumable.

    python src/review_questions.py

Keep a question only if ALL are true:
  1. It is about systemic hypertension or type 2 diabetes (not pulmonary hypertension, COVID, etc.)
  2. A clinician could plausibly ask it without having read the source paper.
  3. The reference answer is correct according to the abstract shown.
Commands: k = keep, d = drop, eq = edit question, ea = edit answer, s = stop (progress is saved)
"""
import json
import shutil
import sys
import textwrap
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
QFILE = BASE_DIR / "data" / "questions.json"
QRAW = BASE_DIR / "data" / "questions_raw.json"
DOCS = BASE_DIR / "data" / "pubmed_abstracts_cleaned.json"


def save(qs):
    json.dump(qs, open(QFILE, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


def wrap(s):
    return textwrap.fill(s, 100, subsequent_indent="    ")


def main():
    if not QRAW.exists():
        shutil.copy(QFILE, QRAW)
    qs = json.load(open(QFILE, encoding="utf-8"))
    docs = {}
    for p in (DOCS, BASE_DIR / "data" / "pubmed_abstracts.json"):
        if p.exists():
            docs.update({d["pmid"]: d for d in json.load(open(p, encoding="utf-8"))})

    todo = [q for q in qs if not q.get("reviewed")]
    print(f"{len(todo)} questions to review, {len(qs) - len(todo)} already reviewed.\n")
    for i, q in enumerate(todo, 1):
        doc = docs.get(q["ground_truth_pmids"][0], {})
        while True:
            print("=" * 100)
            print(f"[{i}/{len(todo)}] {q['id']}  topic={q['topic']}  level={q['stratum']}  split={q['split']}")
            print(wrap("SOURCE: " + doc.get("title", "?")))
            print(wrap("ABSTRACT: " + doc.get("abstract", "?")[:900]))
            print(wrap("\nQUESTION: " + q["question"]))
            print(wrap("REFERENCE: " + q["expected_answer"]))
            cmd = input("\n[k]eep  [d]rop  [eq] edit question  [ea] edit answer  [s]top > ").strip().lower()
            if cmd == "k":
                q["reviewed"] = True
                break
            if cmd == "d":
                qs.remove(q)
                break
            if cmd == "eq":
                q["question"] = input("New question: ").strip() or q["question"]
            elif cmd == "ea":
                q["expected_answer"] = input("New reference answer: ").strip() or q["expected_answer"]
            elif cmd == "s":
                save(qs)
                print("Saved. Run again to continue.")
                return
        save(qs)

    kept = [q for q in qs if q.get("reviewed")]
    print(f"\nDone. Kept {len(kept)} questions: "
          f"{sum(q['split'] == 'dev' for q in kept)} dev, {sum(q['split'] == 'test' for q in kept)} test.")


if __name__ == "__main__":
    main()

