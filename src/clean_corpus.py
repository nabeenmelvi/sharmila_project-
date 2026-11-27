"""Remove non-research items from the downloaded corpus before indexing.

Drops comments, editorials, letters, news, case reports and very short abstracts.
Keeps a backup of the original file as pubmed_abstracts_raw.json.

    python src/clean_corpus.py
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA = BASE_DIR / "data" / "pubmed_abstracts.json"
RAW = BASE_DIR / "data" / "pubmed_abstracts_raw.json"

DROP_TYPES = {"comment", "editorial", "letter", "news", "case reports",
              "published erratum", "retraction of publication", "interview"}
MIN_WORDS = 50


def main():
    if not RAW.exists():
        shutil.copy(DATA, RAW)          # back up once; always clean from the raw copy
    docs = json.load(open(RAW, encoding="utf-8"))

    kept, dropped = [], Counter()
    for d in docs:
        types = {t.lower() for t in d.get("pub_types", [])}
        if types & DROP_TYPES:
            dropped["non-research type"] += 1
        elif len(d.get("abstract", "").split()) < MIN_WORDS:
            dropped["abstract too short"] += 1
        else:
            kept.append(d)

    json.dump(kept, open(DATA, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    df = pd.DataFrame(kept)
    for col in ("pub_types", "mesh_terms"):
        df[col] = df[col].apply(lambda v: "; ".join(v) if isinstance(v, list) else v)
    df.to_csv(DATA.with_suffix(".csv"), index=False, encoding="utf-8")

    print(f"Before: {len(docs)}  After: {len(kept)}  Dropped: {dict(dropped)}")
    print("\nKept by topic / stratum:")
    for (t, s), n in sorted(Counter((d["topic"], d["stratum"]) for d in kept).items()):
        print(f"  {t:16s} {s:18s} {n}")


if __name__ == "__main__":
    sys.exit(main())

