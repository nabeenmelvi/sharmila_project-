"""Keep only abstracts whose MAJOR MeSH topic matches the topic they were downloaded for.

Why: the PubMed query used  "Hypertension"[mh]  which matches ANY paper that merely mentions the
topic (psoriasis drugs, sarcoidosis, wheat flour...). MeSH marks a paper's main subjects with '*'.

    python src/filter_topics.py            # strict: starred (major) MeSH headings only
    python src/filter_topics.py --relaxed  # any MeSH heading (use if strict removes too much)

Always re-filters from a backup (pubmed_abstracts_cleaned.json), so it is safe to re-run.
Run chunk_embed.py again afterwards.
"""
import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA = BASE_DIR / "data" / "pubmed_abstracts.json"
BACKUP = BASE_DIR / "data" / "pubmed_abstracts_cleaned.json"


def heading(term: str) -> str:
    return term.replace("*", "").split("/")[0].strip()


def match_hypertension(h: str) -> bool:
    hl = h.lower()
    if any(x in hl for x in ("pulmonary", "portal", "intracranial", "ocular", "pregnancy")):
        return False
    return "hypertension" in hl or hl in {"antihypertensive agents", "blood pressure"}


def match_t2d(h: str) -> bool:
    hl = h.lower()
    if "type 1" in hl or "gestational" in hl:
        return False
    return (hl.startswith("diabetes mellitus") or hl.startswith("diabetic")
            or hl.startswith("diabetes complications")
            or hl in {"hypoglycemic agents", "metformin", "glycated hemoglobin",
                      "blood glucose", "insulin resistance"})


RULES = {"hypertension": match_hypertension, "type2_diabetes": match_t2d}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relaxed", action="store_true", help="accept non-major MeSH headings too")
    args = ap.parse_args()

    if not BACKUP.exists():
        shutil.copy(DATA, BACKUP)
    docs = json.load(open(BACKUP, encoding="utf-8"))

    if not any("*" in t for d in docs for t in d.get("mesh_terms", [])) and not args.relaxed:
        print("No starred (major) MeSH terms found in the data. Nothing changed. Try --relaxed.")
        return 1

    kept, dropped = [], defaultdict(list)
    for d in docs:
        terms = d.get("mesh_terms", [])
        heads = [heading(t) for t in terms if args.relaxed or "*" in t]
        rule = RULES.get(d.get("topic"))
        if rule and any(rule(h) for h in heads):
            kept.append(d)
        else:
            dropped[d.get("topic")].append(d["title"])

    json.dump(kept, open(DATA, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    df = pd.DataFrame(kept)
    for col in ("pub_types", "mesh_terms"):
        df[col] = df[col].apply(lambda v: "; ".join(v) if isinstance(v, list) else v)
    df.to_csv(DATA.with_suffix(".csv"), index=False, encoding="utf-8")

    before = Counter((d["topic"], d["stratum"]) for d in docs)
    after = Counter((d["topic"], d["stratum"]) for d in kept)
    print(f"Before: {len(docs)}  After: {len(kept)}\n")
    print(f"{'topic':16s} {'stratum':18s} {'before':>6s} {'after':>6s}")
    for k in sorted(before):
        print(f"{k[0]:16s} {k[1]:18s} {before[k]:6d} {after.get(k, 0):6d}")
    print("\nSample of DROPPED titles (check these really are off-topic):")
    for topic, titles in dropped.items():
        for t in titles[:6]:
            print(f"  [{topic}] {t[:100]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

