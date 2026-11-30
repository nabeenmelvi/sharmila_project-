"""Statistical significance, evidence-profile, reproducibility, and ablation analysis for IEEE reporting.

Usage:
    python src/analyze_results.py                   # fast analysis of existing CSVs and JSONL runs
    python src/analyze_results.py --score_ablations # also run NLI audit on archived _v1/_b030 runs
"""
import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

RESULTS_DIR = BASE_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"

COMPARISONS: List[Tuple[str, str, str]] = [
    ("M5", "M2", "Claim verification vs Standard RAG"),
    ("M6", "M2", "Full VeriMed vs Standard RAG"),
    ("M7", "M2", "Adaptive Evidence-Calibrated vs Standard RAG"),
    ("M7", "M5", "Adaptive Evidence-Calibrated vs Flat Claim Verification"),
    ("M7", "M6", "Adaptive Gated vs Unconditional M6"),
    ("M6", "M3", "Claim verification on top of Evidence Agent"),
    ("M5", "M4", "Claim-level vs Answer-level verification"),
    ("M4", "M2", "Answer-level critique vs Standard RAG"),
    ("M3", "M2", "Tuned Evidence Agent vs Standard RAG"),
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def paired_wilcoxon(df: pd.DataFrame, sys_a: str, sys_b: str, metric: str) -> Dict[str, Any]:
    """Paired Wilcoxon signed-rank test + matched-pairs rank-biserial effect size."""
    a = df[df["system"] == sys_a][["question_id", metric]].rename(columns={metric: "a"})
    b = df[df["system"] == sys_b][["question_id", metric]].rename(columns={metric: "b"})
    merged = pd.merge(a, b, on="question_id").dropna()
    diffs = merged["a"].to_numpy(dtype=float) - merged["b"].to_numpy(dtype=float)
    n_pairs = len(diffs)
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        stat, p_val, r_eff = 0.0, 1.0, 0.0
    else:
        res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        stat, p_val = float(res.statistic), float(res.pvalue)
        ranks = rankdata(np.abs(nz))
        w_pos = float(np.sum(ranks[nz > 0]))
        w_neg = float(np.sum(ranks[nz < 0]))
        r_eff = (w_pos - w_neg) / max(w_pos + w_neg, 1.0)
    return {
        "comparison": f"{sys_a} vs {sys_b}",
        "metric": metric,
        "n_pairs": n_pairs,
        "mean_a": round(float(merged["a"].mean()), 4) if n_pairs else np.nan,
        "mean_b": round(float(merged["b"].mean()), 4) if n_pairs else np.nan,
        "mean_diff": round(float(diffs.mean()), 4) if n_pairs else np.nan,
        "rank_biserial_r": round(r_eff, 3),
        "wilcoxon_stat": round(stat, 3),
        "p_value": round(p_val, 6),
        "significant_0_05": bool(p_val < 0.05),
    }


def _holm_array(pvals: np.ndarray) -> np.ndarray:
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for k, pos in enumerate(order):
        val = min(1.0, max(prev, (m - k) * pvals[pos]))
        adj[pos] = val
        prev = val
    return np.round(adj, 6)


def apply_holm_correction(sig_df: pd.DataFrame) -> pd.DataFrame:
    """Apply Holm-Bonferroni correction within each metric family and across all tests."""
    if sig_df.empty:
        return sig_df
    sig_df = sig_df.copy()
    sig_df["p_holm"] = np.nan
    for _, idx in sig_df.groupby("metric").groups.items():
        idxs = list(idx)
        sig_df.loc[idxs, "p_holm"] = _holm_array(sig_df.loc[idxs, "p_value"].to_numpy(dtype=float))
    sig_df["significant_holm_0_05"] = sig_df["p_holm"] < 0.05
    sig_df["p_holm_all"] = _holm_array(sig_df["p_value"].to_numpy(dtype=float))
    sig_df["significant_holm_all_0_05"] = sig_df["p_holm_all"] < 0.05
    return sig_df


def summarize_run_profile(rows: List[Dict[str, Any]], questions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute fallback rate, gold@5, claim survival, and top-5 evidence-level shares."""
    n = len(rows)
    if n == 0:
        return {}
    fallbacks = sum("not sufficient" in r.get("answer", "").lower() for r in rows)
    has_ctx = any(r.get("contexts") for r in rows)
    gold5 = np.nan
    lvl_shares: Dict[str, float] = {}
    if has_ctx:
        gold_hits = sum(
            any(c.get("pmid") in questions[r["question_id"]]["ground_truth_pmids"]
                for c in r.get("contexts", [])[:5])
            for r in rows if r["question_id"] in questions
        )
        gold5 = round(gold_hits / n, 3)
        lvls = collections.Counter(
            c.get("evidence_level") or c.get("stratum") or "other"
            for r in rows for c in r.get("contexts", [])[:5]
        )
        tot = sum(lvls.values()) or 1
        for k in ("guideline", "systematic_review", "rct", "observational", "review", "other"):
            lvl_shares[k] = round(lvls.get(k, 0) / tot, 3)
        lvl_shares["high_evidence"] = round(lvl_shares["guideline"] + lvl_shares["systematic_review"], 3)

    claim_rows = [r for r in rows if r.get("claims")]
    kept_ratio = np.nan
    mean_kept = np.nan
    mean_total_claims = np.nan
    if claim_rows:
        tot_claims = [len(r["claims"]) for r in claim_rows]
        kept_claims = [len(r["claims"]) - r.get("dropped", 0) for r in claim_rows]
        mean_total_claims = round(float(np.mean(tot_claims)), 2)
        mean_kept = round(float(np.mean(kept_claims)), 2)
        kept_ratio = round(float(sum(kept_claims) / max(sum(tot_claims), 1)), 3)

    return {
        "n": n,
        "fallbacks": fallbacks,
        "fallback_rate": round(fallbacks / n, 3),
        "gold@5": gold5,
        "mean_latency_s": round(float(np.mean([r.get("latency_s", 0.0) for r in rows])), 2),
        "mean_llm_calls": round(float(np.mean([r.get("llm_calls", 0) for r in rows])), 2),
        "mean_total_claims": mean_total_claims,
        "mean_kept_claims": mean_kept,
        "claim_survival_rate": kept_ratio,
        **lvl_shares,
    }


def score_run_nli(pipe, rows: List[Dict[str, Any]], questions: Dict[str, Dict[str, Any]],
                  docs: Dict[str, Dict[str, Any]], base_pools: Dict[str, List[str]]) -> Dict[str, Any]:
    """Run the exact same 3-sentence-window NLI audit as evaluate_gen.py (without LLM judge)."""
    try:
        from src.chunk_embed import chunk_text
        from src.evaluate_gen import POOL_K, THRESH, TOP_WINDOWS, _tokens, attach_citations, audit_support_batch
        from src.pipeline import CITE_RE, split_sentences, strip_citations
    except ImportError:
        from chunk_embed import chunk_text
        from evaluate_gen import POOL_K, THRESH, TOP_WINDOWS, _tokens, attach_citations, audit_support_batch
        from pipeline import CITE_RE, split_sentences, strip_citations

    unsup_rates, cite_accs, sent_counts = [], [], []
    for r in rows:
        qid = r["question_id"]
        if qid not in base_pools:
            q = questions[qid]
            texts = [c["chunk_text"] for c in pipe.retriever.search(q["question"], top_k=POOL_K)]
            for pmid in q["ground_truth_pmids"]:
                if pmid in docs:
                    texts += chunk_text(f"{docs[pmid]['title']}. {docs[pmid]['abstract']}")
            base_pools[qid] = list(dict.fromkeys(texts))
        own = [c["chunk_text"] for c in r.get("contexts", [])]
        pool = list(dict.fromkeys(base_pools[qid] + own))
        sents = split_sentences(strip_citations(r["answer"]))
        res = audit_support_batch(pipe, sents, pool)
        unsup = sum(1 for e, _ in res if e < THRESH)
        unsup_rates.append(unsup / max(len(sents), 1))
        sent_counts.append(len(sents))

        ctx_by_pmid: Dict[str, List[str]] = {}
        for c in r.get("contexts", []):
            ctx_by_pmid.setdefault(c["pmid"], []).append(c["chunk_text"])
        win_cache, cite_pairs, cite_spans = {}, [], []
        cited = 0
        for s in split_sentences(attach_citations(r["answer"])):
            plain = strip_citations(s)
            st = _tokens(plain)
            for pmid in CITE_RE.findall(s):
                cited += 1
                if pmid in ctx_by_pmid:
                    if pmid not in win_cache:
                        win_cache[pmid] = [(w, _tokens(w)) for t in ctx_by_pmid[pmid] for w in pipe.premises(t)]
                    wins = win_cache[pmid]
                    if wins:
                        ranked = sorted(wins, key=lambda wt: len(st & wt[1]), reverse=True)[:TOP_WINDOWS]
                        a = len(cite_pairs)
                        cite_pairs.extend((w, plain) for w, _ in ranked)
                        cite_spans.append((a, len(cite_pairs)))
        ok = 0
        if cite_pairs:
            cprobs = pipe.nli_probs(cite_pairs)
            ok = sum(int(float(cprobs[a:b, 1].max()) >= THRESH) for a, b in cite_spans)
        if cited:
            cite_accs.append(ok / cited)

    return {
        "unsupported_rate": round(float(np.mean(unsup_rates)), 3) if unsup_rates else np.nan,
        "citation_accuracy": round(float(np.mean(cite_accs)), 3) if cite_accs else np.nan,
        "answer_sentences": round(float(np.mean(sent_counts)), 3) if sent_counts else np.nan,
    }


def check_reproducibility(run_a: Path, run_b: Path) -> Dict[str, Any]:
    """Measure agreement between two repeated runs on the same settings."""
    if not (run_a.exists() and run_b.exists()):
        return {}
    a = {r["question_id"]: r for r in load_jsonl(run_a)}
    b = {r["question_id"]: r for r in load_jsonl(run_b)}
    common = sorted(set(a) & set(b))
    if not common:
        return {}
    exact_ans = sum(a[q]["answer"] == b[q]["answer"] for q in common)
    exact_top5 = sum(
        [c["pmid"] for c in a[q].get("contexts", [])[:5]] ==
        [c["pmid"] for c in b[q].get("contexts", [])[:5]]
        for q in common
    )
    return {
        "n_common": len(common),
        "exact_top5_pmid_match": round(exact_top5 / len(common), 3),
        "exact_answer_match": round(exact_ans / len(common), 3),
    }


def df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
            for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep, *rows])


def render_ieee_markdown(sig_df: pd.DataFrame, prof_df: pd.DataFrame, abl_df: pd.DataFrame,
                         repro: Dict[str, Any]) -> str:
    lines = ["# VeriMed-RAG IEEE Tables & Statistical Summary", ""]
    gen_path = RESULTS_DIR / "generation_summary_test.csv"
    if gen_path.exists():
        gen_df = pd.read_csv(gen_path)
        n_gen = int(gen_df["n"].max()) if not gen_df.empty and "n" in gen_df.columns else 0
        lines.extend([f"## Table I: Main Generation Results (`n={n_gen}`, Test Split)", ""])
        lines.append(df_to_markdown(gen_df))
        lines.append("")

    ir_path = RESULTS_DIR / "evaluation_summary.csv"
    if ir_path.exists():
        lines.extend(["## Table II: Retrieval Benchmark (`n=79`, Deduplicated PMIDs)", ""])
        ir_df = pd.read_csv(ir_path, index_col=0).rename_axis("retriever").reset_index()
        ir_df["retriever"] = ir_df["retriever"].replace({
            "m1": "R1 (BM25)", "m2": "R2 (Dense FAISS)", "m3": "R3 (Hybrid RRF)"
        })
        lines.append(df_to_markdown(ir_df))
        lines.append("")

    if not prof_df.empty:
        lines.extend(["## Table III: Evidence Hierarchy & Claim Survival Profile", ""])
        lines.append(df_to_markdown(prof_df))
        lines.append("")

    if not sig_df.empty:
        lines.extend(["## Table IV: Paired Wilcoxon Signed-Rank Significance Tests", ""])
        lines.append(df_to_markdown(sig_df))
        lines.append("")

    if not abl_df.empty:
        lines.extend(["## Table V: Ablation Runs (`_v1` Whole-Passage NLI & `_b030` Untuned Weights)", ""])
        lines.append(df_to_markdown(abl_df))
        lines.append("")

    hyb_path = RESULTS_DIR / "generation_summary_test_hybrid.csv"
    if hyb_path.exists():
        lines.extend(["## Table VI: Hybrid RRF Generation Results (`test_hybrid`)", ""])
        lines.append(df_to_markdown(pd.read_csv(hyb_path)))
        lines.append("")

    hyb_cmp_path = RESULTS_DIR / "hybrid_vs_dense_test.csv"
    if hyb_cmp_path.exists():
        lines.extend(["## Table VIb: Paired Wilcoxon Tests (Hybrid RRF vs. Dense)", ""])
        lines.append(df_to_markdown(pd.read_csv(hyb_cmp_path)))
        lines.append("")

    for label_pqa, pqa_name in (("Normal Retrieval", "pubmedqa_summary.csv"),
                                 ("Leave-One-Out (`--exclude_gold`)", "pubmedqa_loo_summary.csv")):
        pqa_path = RESULTS_DIR / pqa_name
        if pqa_path.exists():
            lines.extend([f"## PubMedQA Benchmark: {label_pqa}", ""])
            lines.append(df_to_markdown(pd.read_csv(pqa_path)))
            lines.append("")

    nli_cal_csv = RESULTS_DIR / "nli_calibration.csv"
    if nli_cal_csv.exists():
        lines.extend(["## NLI Auditor Calibration Sweep (`human_audit_claims.csv`)", ""])
        lines.append(df_to_markdown(pd.read_csv(nli_cal_csv)))
        lines.append("")

    dev_cal_json = RESULTS_DIR / "nli_calibration.json"
    if dev_cal_json.exists():
        cal = json.loads(dev_cal_json.read_text(encoding="utf-8"))
        lines.extend(["## DEV Threshold Sensitivity Check (`dev_claims_to_label.csv`)", ""])
        lines.append(f"- Labelled DEV claims: `{cal.get('n_labelled')}`")
        lines.append(f"- Candidate max-balanced-accuracy threshold: `{cal.get('entail_threshold')}` "
                     f"(balanced acc `{cal.get('balanced_accuracy')}`, 95% CI `{cal.get('ci95')}`, F1 `{cal.get('f1')}`)")
        lines.append(f"- Fixed baseline `0.50` balanced acc: `{cal.get('current_0_50_balanced_accuracy')}` "
                     "(wide CI > 0.20, so `0.50` is retained as frozen default)")
        lines.append("")

    if repro:
        lines.extend(["## Reproducibility Check (`M6_test_b030` vs `M6_test_b030_run2`)", ""])
        lines.append(f"- Common questions: `{repro['n_common']}`")
        lines.append(f"- Exact top-5 context PMID sequence match: `{repro['exact_top5_pmid_match']}`")
        lines.append(f"- Exact final answer string match: `{repro['exact_answer_match']}`")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--score_ablations", action="store_true",
                    help="Also compute windowed NLI unsupported_rate & citation_accuracy on archived runs")
    args = ap.parse_args()

    questions = {q["id"]: q for q in json.load(open(BASE_DIR / "data" / "questions.json", encoding="utf-8"))}
    docs = {d["pmid"]: d for d in json.load(open(BASE_DIR / "data" / "pubmed_abstracts.json", encoding="utf-8"))}

    # 1. Paired Wilcoxon significance tests on per_question_<split>.csv
    per_q_path = RESULTS_DIR / f"per_question_{args.split}.csv"
    sig_rows = []
    if per_q_path.exists():
        df_q = pd.read_csv(per_q_path)
        for sys_a, sys_b, label in COMPARISONS:
            for metric in ("retrieved_faithfulness", "unsupported_common_pool_rate", "unsupported_corpus_rate",
                           "unsupported_rate", "citation_accuracy", "correctness", "answer_sentences"):
                if metric not in df_q.columns:
                    continue
                row = paired_wilcoxon(df_q, sys_a, sys_b, metric)
                if row["n_pairs"] == 0:
                    continue
                row["hypothesis"] = label
                sig_rows.append(row)
    sig_df = apply_holm_correction(pd.DataFrame(sig_rows))
    sig_df.to_csv(RESULTS_DIR / f"significance_tests_{args.split}.csv", index=False)

    # 2. Evidence & claim survival profile for primary runs
    prof_rows = []
    for sys_name in ("M1", "M2", "M3", "M4", "M5", "M6", "M7"):
        p = RUNS_DIR / f"{sys_name}_{args.split}.jsonl"
        if p.exists():
            prof = summarize_run_profile(load_jsonl(p), questions)
            prof["system"] = sys_name
            prof_rows.append(prof)
    prof_df = pd.DataFrame(prof_rows)
    if not prof_df.empty:
        cols = ["system"] + [c for c in prof_df.columns if c != "system"]
        prof_df = prof_df[cols]
    prof_df.to_csv(RESULTS_DIR / f"evidence_profile_{args.split}.csv", index=False)

    # 3. Archived ablation runs summary
    ablation_files = [
        ("M3_b030_v1", RUNS_DIR / f"M3_{args.split}_v1_b030.jsonl"),
        ("M3_b030_run2", RUNS_DIR / f"M3_{args.split}_b030_run2.jsonl"),
        ("M3_tuned_b015", RUNS_DIR / f"M3_{args.split}.jsonl"),
        ("M5_v1_whole", RUNS_DIR / f"M5_{args.split}_v1.jsonl"),
        ("M5_v2_window", RUNS_DIR / f"M5_{args.split}.jsonl"),
        ("M6_v1_whole_b030", RUNS_DIR / f"M6_{args.split}_v1.jsonl"),
        ("M6_v2_b030", RUNS_DIR / f"M6_{args.split}_b030.jsonl"),
        ("M6_v2_b030_run2", RUNS_DIR / f"M6_{args.split}_b030_run2.jsonl"),
        ("M6_v2_tuned_b015", RUNS_DIR / f"M6_{args.split}.jsonl"),
        ("M7_strict_drop_v1", RUNS_DIR / f"M7_{args.split}_v1_strict_drop.jsonl"),
    ]
    pipe = None
    base_pools: Dict[str, List[str]] = {}
    if args.score_ablations:
        try:
            from src.pipeline import VeriMedPipeline
        except ImportError:
            from pipeline import VeriMedPipeline
        pipe = VeriMedPipeline()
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

    abl_rows = []
    for label, path in ablation_files:
        if not path.exists():
            continue
        rows = load_jsonl(path)
        summary = summarize_run_profile(rows, questions)
        summary["variant"] = label
        if pipe is not None:
            summary.update(score_run_nli(pipe, rows, questions, docs, base_pools))
        abl_rows.append(summary)
    abl_df = pd.DataFrame(abl_rows)
    abl_out = RESULTS_DIR / f"ablation_summary_{args.split}.csv"
    if not abl_df.empty:
        if pipe is None and abl_out.exists():
            prev = pd.read_csv(abl_out)
            keep_cols = [c for c in ("variant", "unsupported_rate", "citation_accuracy", "answer_sentences") if c in prev.columns]
            if len(keep_cols) > 1:
                abl_df = pd.merge(abl_df, prev[keep_cols], on="variant", how="left")
        cols = ["variant"] + [c for c in abl_df.columns if c != "variant"]
        abl_df = abl_df[cols]
    abl_df.to_csv(abl_out, index=False)

    # 4. Hybrid vs Dense paired comparison (if per_question_<split>_hybrid.csv exists)
    hyb_q_path = RESULTS_DIR / f"per_question_{args.split}_hybrid.csv"
    hyb_cmp_df = pd.DataFrame()
    if per_q_path.exists() and hyb_q_path.exists():
        df_d = pd.read_csv(per_q_path)
        df_h = pd.read_csv(hyb_q_path)
        df_d["system"] = df_d["system"].astype(str) + "_dense"
        df_h["system"] = df_h["system"].astype(str) + "_hybrid"
        df_both = pd.concat([df_d, df_h], ignore_index=True)
        hyb_rows = []
        for s in ("M2", "M5", "M6", "M7"):
            for metric in ("retrieved_faithfulness", "unsupported_common_pool_rate",
                           "citation_accuracy", "correctness", "latency_s"):
                if metric not in df_both.columns:
                    continue
                row = paired_wilcoxon(df_both, f"{s}_hybrid", f"{s}_dense", metric)
                if row["n_pairs"] == 0:
                    continue
                row["hypothesis"] = f"{s} Hybrid RRF vs Dense"
                hyb_rows.append(row)
        hyb_cmp_df = apply_holm_correction(pd.DataFrame(hyb_rows))
        hyb_cmp_df.to_csv(RESULTS_DIR / f"hybrid_vs_dense_{args.split}.csv", index=False)

    # 5. Reproducibility check between repeated b=0.30 M6 runs
    repro = check_reproducibility(
        RUNS_DIR / f"M6_{args.split}_b030.jsonl",
        RUNS_DIR / f"M6_{args.split}_b030_run2.jsonl",
    )

    md = render_ieee_markdown(sig_df, prof_df, abl_df, repro)
    (RESULTS_DIR / "ieee_tables.md").write_text(md, encoding="utf-8")
    print(f"Saved analysis files to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
