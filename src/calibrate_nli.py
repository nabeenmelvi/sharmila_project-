"""Calibrate NLI entailment thresholds and compare NLI verifiers on human-labeled claims.

Usage:
    python src/calibrate_nli.py
    python src/calibrate_nli.py --nli_model cross-encoder/nli-deberta-v3-base
    python src/calibrate_nli.py --nli_model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
"""
import argparse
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
    from src.pipeline import NLI_MODEL, VeriMedPipeline
except ImportError:
    from evaluate_gen import audit_support_batch
    from pipeline import NLI_MODEL, VeriMedPipeline

CLAIMS_CSV = BASE_DIR / "results" / "human_audit_claims.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli_model", default=NLI_MODEL)
    ap.add_argument("--claims_csv", default=str(CLAIMS_CSV))
    args = ap.parse_args()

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
