"""Calibrate the NLI support threshold on DEV claims that a human has labelled (never on test).

  1. Run M5 and/or M6 on ALL dev questions first (the smoke-test dev files hold only 3):
       python src/run_experiments.py --systems M5 M6 --split dev --ev_weights 0.75 0.15 0.1
  2. python src/calibrate_threshold.py make --n 60
        -> results/dev_claims_to_label.csv   (blinded: no scores, no system names)
           results/dev_claims_key.csv        (entail / contra / system for each sample_id)
  3. Open the first file and type 1 (supported by the evidence shown) or 0 (not supported) in human_supported.
  4. python src/calibrate_threshold.py score
        -> table of thresholds, chosen threshold saved to results/nli_calibration.json

Claims are sampled evenly across entailment-score bins, so the sweep has labelled examples near every
threshold (a plain random sample is mostly scores near 0 or 1 and cannot locate the threshold).
Do NOT reuse these dev claims in the test-split human audit (audit_sample.py): calibration data and
validation data must be different claims.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RUNS = BASE_DIR / "results" / "runs"
SHEET = BASE_DIR / "results" / "dev_claims_to_label.csv"
KEY = BASE_DIR / "results" / "dev_claims_key.csv"
OUT = BASE_DIR / "results" / "nli_calibration.json"


def _tokens(t):
    return set(re.findall(r"[a-z0-9]{3,}", t.lower()))


def _windows(text, size=3, stride=2):
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(s.strip()) > 3]
    if len(sents) <= size:
        return [text]
    wins, i = [], 0
    while True:
        wins.append(" ".join(sents[i:i + size]))
        if i + size >= len(sents):
            break
        i += stride
    return wins


def make(n, seed, systems, split):
    rng = random.Random(seed)
    cands = []
    for s in systems:
        p = RUNS / f"{s}_{split}.jsonl"
        if not p.exists():
            print(f"skip {s}: {p.name} not found")
            continue
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                wins = [w for c in r.get("contexts", []) for w in _windows(c["chunk_text"])]
                for c in r.get("claims", []):
                    if c.get("entail") is None:
                        continue
                    st = _tokens(c["claim"])
                    top = sorted(wins, key=lambda w: len(st & _tokens(w)), reverse=True)[:3]
                    cands.append(dict(system=s, question_id=r["question_id"], question=r["question"],
                                      claim=c["claim"], entail=float(c["entail"]),
                                      contra=float(c.get("contra", 0.0)), evidence=" | ".join(top)))
    if not cands:
        print("No claims found. Run M5/M6 on the dev split first.")
        return
    bins = [[] for _ in range(10)]
    for c in cands:
        bins[min(int(c["entail"] * 10), 9)].append(c)
    for b in bins:
        rng.shuffle(b)
    picked, per = [], max(n // 10, 1)
    for b in bins:
        picked += b[:per]
    rest = [c for b in bins for c in b[per:]]
    rng.shuffle(rest)
    picked += rest[:max(n - len(picked), 0)]
    rng.shuffle(picked)
    sheet, key = [], []
    for i, c in enumerate(picked, 1):
        sid = f"D{i:03d}"
        sheet.append(dict(sample_id=sid, question=c["question"], claim=c["claim"],
                          evidence_passages=c["evidence"], human_supported=""))
        key.append(dict(sample_id=sid, system=c["system"], question_id=c["question_id"],
                        entail=round(c["entail"], 4), contra=round(c["contra"], 4)))
    pd.DataFrame(sheet).to_csv(SHEET, index=False, encoding="utf-8-sig")
    pd.DataFrame(key).to_csv(KEY, index=False)
    print(f"{len(cands)} dev claims available; wrote {len(sheet)} to {SHEET.name}. Label them (1/0), then run: score")


def _metrics(h, pred):
    tp, fp = int((h & pred).sum()), int((~h & pred).sum())
    fn, tn = int((h & ~pred).sum()), int((~h & ~pred).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan")
    tpr = tp / (tp + fn) if tp + fn else float("nan")
    tnr = tn / (tn + fp) if tn + fp else float("nan")
    return dict(precision=prec, recall=rec, f1=f1, accuracy=(tp + tn) / len(h), balanced_acc=(tpr + tnr) / 2)


def score():
    d = pd.read_csv(SHEET).merge(pd.read_csv(KEY), on="sample_id")
    d = d[d.human_supported.isin([0, 1, 0.0, 1.0])].copy()
    if len(d) < 20:
        print(f"Only {len(d)} labelled claims. Label at least 40 for a usable calibration.")
        return
    h = d.human_supported.astype(int).to_numpy().astype(bool)
    e = d.entail.to_numpy()
    print(f"\n{len(d)} labelled dev claims ({int(h.sum())} supported, {int((~h).sum())} not supported)\n")
    print(f"{'threshold':>9} {'precision':>9} {'recall':>7} {'F1':>6} {'accuracy':>8} {'bal.acc':>8}")
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        m = _metrics(h, e >= t)
        rows.append((t, m))
        print(f"{t:9.2f} {m['precision']:9.3f} {m['recall']:7.3f} {m['f1']:6.3f} {m['accuracy']:8.3f} {m['balanced_acc']:8.3f}")
    best_t, best = max(rows, key=lambda r: (round(r[1]["balanced_acc"], 6), r[0]))
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, len(h), len(h))
        boots.append(_metrics(h[idx], e[idx] >= best_t)["balanced_acc"])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    at05 = dict(rows)[0.5]
    print(f"\nChosen threshold (max balanced accuracy, ties -> higher): {best_t:.2f}  "
          f"balanced acc {best['balanced_acc']:.3f} (95% CI {lo:.3f}-{hi:.3f}), F1 {best['f1']:.3f}")
    print(f"Current threshold 0.50: balanced acc {at05['balanced_acc']:.3f}, F1 {at05['f1']:.3f}")
    if hi - lo > 0.2:
        print("NOTE: the interval is wide; label more claims before trusting a change from 0.50.")
    OUT.write_text(json.dumps(dict(entail_threshold=float(best_t), n_labelled=int(len(d)),
                                   balanced_accuracy=round(best["balanced_acc"], 4),
                                   ci95=[round(float(lo), 4), round(float(hi), 4)], f1=round(best["f1"], 4),
                                   current_0_50_balanced_accuracy=round(at05["balanced_acc"], 4),
                                   method="max balanced accuracy on human-labelled DEV claims"), indent=2))
    print(f"Saved {OUT.name}. Freeze this value BEFORE running anything on the test split.")


def interactive():
    """Walk through unlabeled dev_claims_to_label.csv claims in terminal, saving each answer."""
    import textwrap
    if not SHEET.exists():
        print(f"Missing {SHEET.name}. Run: python src/calibrate_threshold.py make --n 60")
        return
    df = pd.read_csv(SHEET)
    todo = df[df["human_supported"].isna()].index.tolist()
    print(f"\n--- Dev Calibration Claims ({len(todo)} remaining of {len(df)}) ---")
    for n, idx in enumerate(todo, 1):
        row = df.loc[idx]
        print("=" * 100)
        print(f"[Dev Claim {n}/{len(todo)}] {row['sample_id']}")
        print(textwrap.fill(f"QUESTION: {row['question']}", 100, subsequent_indent="    "))
        print(textwrap.fill(f"CLAIM: {row['claim']}", 100, subsequent_indent="    "))
        for j, p in enumerate(str(row["evidence_passages"]).split(" | "), 1):
            print(textwrap.fill(f"EVIDENCE {j}: {p}", 100, subsequent_indent="    "))
        while True:
            cmd = input("\nSupported by evidence? [1]=yes  [0]=no  [s]=save & stop > ").strip().lower()
            if cmd in {"1", "yes", "y"}:
                df.at[idx, "human_supported"] = 1
                df.to_csv(SHEET, index=False, encoding="utf-8-sig")
                break
            if cmd in {"0", "no", "n"}:
                df.at[idx, "human_supported"] = 0
                df.to_csv(SHEET, index=False, encoding="utf-8-sig")
                break
            if cmd in {"s", "save", "stop", "q", "quit"}:
                df.to_csv(SHEET, index=False, encoding="utf-8-sig")
                print("Saved dev calibration progress. Run `python src/calibrate_threshold.py interactive` to resume.")
                return
    print("\nAll dev calibration claims labeled! Scoring...\n")
    score()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "interactive", "score"])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--systems", nargs="+", default=["M5", "M6"])
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()
    if a.mode == "make":
        make(a.n, a.seed, a.systems, a.split)
    elif a.mode == "interactive":
        interactive()
    else:
        score()
