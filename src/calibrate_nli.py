"""Calibrate NLI entailment thresholds and M7 evidence-tier settings on dev or human-labeled claims.

Usage:
    python src/calibrate_nli.py
    python src/calibrate_nli.py --dev_m7
    python src/calibrate_nli.py --nli_model cross-encoder/nli-deberta-v3-base
    python src/calibrate_nli.py --nli_model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from src.evaluate_gen import audit_support_batch
    from src.evidence import rerank
    from src.pipeline import NLI_MODEL, TIER_THRESHOLDS, VeriMedPipeline
except ImportError:
    from evaluate_gen import audit_support_batch
    from evidence import rerank
    from pipeline import NLI_MODEL, TIER_THRESHOLDS, VeriMedPipeline

CLAIMS_CSV = BASE_DIR / "results" / "human_audit_claims.csv"


def run_dev_m7_calibration():
    """Calibrate M7 relevance gate & evidence-tier thresholds strictly on the dev split (n=15)."""
    from src.retrieve import DenseRetriever
    questions = [q for q in json.load(open(BASE_DIR / "data" / "questions.json", encoding="utf-8"))
                 if q.get("split") == "dev"]
    ret = DenseRetriever()
    pools = [(q, ret.search(q["question"], top_k=20)) for q in questions]

    rows = []
    for gate in (None, 0.20, 0.15, 0.12, 0.08):
        g_hits, high_cnt, guid_cnt, tot_ctx = 0, 0, 0, 0
        for q, pool in pools:
            top5 = rerank([dict(r) for r in pool], top_k=5, a=0.75, b=0.15, c=0.10, max_rel_drop=gate)
            g_hits += int(any(c["pmid"] in q["ground_truth_pmids"] for c in top5))
            tot_ctx += len(top5)
            high_cnt += sum(c.get("evidence_level") in {"guideline", "systematic_review"} for c in top5)
            guid_cnt += sum(c.get("evidence_level") == "guideline" for c in top5)
        rows.append({
            "kind": "relevance_gate",
            "setting": "none" if gate is None else f"gate_{gate:.2f}",
            "dev_n": len(questions),
            "gold_at_5": round(g_hits / max(len(questions), 1), 3),
            "high_evid_share": round(high_cnt / max(tot_ctx, 1), 3),
            "guideline_share": round(guid_cnt / max(tot_ctx, 1), 3),
            "tier_thresholds": str(TIER_THRESHOLDS),
        })

    # If M7_dev.jsonl exists, sweep M7 threshold presets on existing dev runs cleanly (no test leakage).
    dev_m7 = BASE_DIR / "results" / "runs" / "M7_dev.jsonl"
    if dev_m7.exists():
        dev_runs = [json.loads(l) for l in open(dev_m7, encoding="utf-8") if l.strip()]
        presets = {
            "flat_0.50": {k: 0.50 for k in TIER_THRESHOLDS},
            "calibrated_0.45_0.55": dict(TIER_THRESHOLDS),
            "strict_0.45_0.65": {"guideline": 0.45, "systematic_review": 0.48, "rct": 0.50,
                                 "observational": 0.58, "review": 0.62, "other": 0.65},
        }
        for name, tmap in presets.items():
            accepted = dropped = total = 0
            for r in dev_runs:
                for c in r.get("claims", []):
                    total += 1
                    tau = tmap.get(c.get("tier", "other"), 0.55)
                    if float(c.get("entail", 0.0)) >= tau and float(c.get("contra", 0.0)) < 0.45:
                        accepted += 1
                    else:
                        dropped += 1
            rows.append({
                "kind": "tier_preset_dev_claims",
                "setting": name,
                "dev_n": len(dev_runs),
                "claim_accept_rate": round(accepted / max(total, 1), 3),
                "claim_reject_rate": round(dropped / max(total, 1), 3),
                "tier_thresholds": str(tmap),
            })

    out_csv = BASE_DIR / "results" / "m7_dev_calibration.csv"
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False)
    print(f"Saved dev-split M7 calibration to {out_csv}\n{df_out.to_string(index=False)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli_model", default=NLI_MODEL)
    ap.add_argument("--claims_csv", default=str(CLAIMS_CSV))
    ap.add_argument("--dev_m7", action="store_true", help="Calibrate M7 gates/tiers on dev split")
    args = ap.parse_args()

    if args.dev_m7:
        run_dev_m7_calibration()
        return

    path = Path(args.claims_csv)
    if not path.exists():
        raise SystemExit(f"Audit sheet not found: {path}. Run: python src/audit_sample.py --generate")

    df = pd.read_csv(path).dropna(subset=["human_supported"])
    if df.empty:
        print("No human_supported labels filled yet in human_audit_claims.csv. "
              "Label via `python src/audit_sample.py --interactive` first.")
        return

    from sentence_transformers import CrossEncoder
    model = CrossEncoder(args.nli_model, device="cpu")
    pipe = VeriMedPipeline(nli=lambda p: model.predict(p, batch_size=32, show_progress_bar=False))

    entails = []
    for _, row in df.iterrows():
        texts = str(row["top_evidence_passages"]).split(" | ")
        entail, _ = audit_support_batch(pipe, [str(row["claim_sentence"])], texts)[0]
        entails.append(entail)

    y_true = df["human_supported"].astype(int).to_numpy()
    entails_arr = np.asarray(entails, dtype=float)

    print(f"Calibrating {args.nli_model} on {len(y_true)} human-labeled claims:\n")
    print(f"{'thresh':>6s} {'acc':>7s} {'kappa':>7s} {'prec':>7s} {'rec':>7s} {'f1':>7s} {'FAR':>7s} {'FRR':>7s}")
    rows = []
    for t in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        y_pred = (entails_arr >= t).astype(int)
        acc = float(np.mean(y_true == y_pred))
        kappa = float(cohen_kappa_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        far = float(np.sum((y_true == 0) & (y_pred == 1)) / max(np.sum(y_true == 0), 1))
        frr = float(np.sum((y_true == 1) & (y_pred == 0)) / max(np.sum(y_true == 1), 1))
        print(f"{t:6.2f} {acc:7.3f} {kappa:7.3f} {prec:7.3f} {rec:7.3f} {f1:7.3f} {far:7.3f} {frr:7.3f}")
        rows.append(dict(threshold=t, accuracy=round(acc, 3), kappa=round(kappa, 3),
                         precision=round(prec, 3), recall=round(rec, 3), f1=round(f1, 3),
                         far=round(far, 3), frr=round(frr, 3)))
    out_csv = BASE_DIR / "results" / "nli_calibration.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved calibration table to {out_csv}")


if __name__ == "__main__":
    main()
