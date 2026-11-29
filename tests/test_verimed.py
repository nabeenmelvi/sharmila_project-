"""Unit tests for VeriMed-RAG core modules (offline, deterministic)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import analyze_results, evaluate, evaluate_gen, evidence, filter_topics, llm, pipeline


class DummyRetriever:
    def search(self, query: str, top_k: int = 5):
        return [
            {
                "chunk_id": "100_c0",
                "pmid": "100",
                "rank": 1,
                "score": 0.85,
                "pub_types": ["Practice Guideline"],
                "year": "2024",
                "stratum": "guideline",
                "chunk_text": "Metformin is first-line therapy for type 2 diabetes. It reduces hepatic glucose output.",
            },
            {
                "chunk_id": "200_c0",
                "pmid": "200",
                "rank": 2,
                "score": 0.90,
                "pub_types": ["Journal Article"],
                "year": "2012",
                "stratum": "other",
                "chunk_text": "Unrelated observational report.",
            },
        ][:top_k]


class TestEvidence(unittest.TestCase):
    def test_level_priority(self):
        self.assertEqual(evidence.level_from_pub_types(["Journal Article", "Practice Guideline"]), "guideline")
        self.assertEqual(evidence.level_from_pub_types(["Meta-Analysis"]), "systematic_review")
        self.assertEqual(evidence.level_from_pub_types(["Randomized Controlled Trial"]), "rct")

    def test_rerank_prefers_higher_evidence(self):
        items = DummyRetriever().search("metformin")
        ranked = evidence.rerank(items, top_k=2, a=0.75, b=0.15, c=0.1, now_year=2026)
        self.assertEqual(ranked[0]["pmid"], "100")
        self.assertEqual(ranked[0]["rank"], 1)

    def test_relevance_gate_protects_top_match(self):
        items = [
            {"pmid": "1", "score": 0.90, "pub_types": ["Journal Article"], "year": "2020"},
            {"pmid": "2", "score": 0.60, "pub_types": ["Practice Guideline"], "year": "2025"},
        ]
        ranked = evidence.rerank(items, top_k=2, a=0.75, b=0.15, c=0.1, now_year=2026, max_rel_drop=0.20)
        self.assertEqual(ranked[0]["pmid"], "1")


class TestEvaluationFixes(unittest.TestCase):
    def test_deduped_ir_metrics_never_exceed_one(self):
        runs = [{"ground_truth_pmids": ["10"], "m1_predictions": ["10", "10", "20"], "m2_predictions": ["10", "10", "10"]}]
        summary = evaluate.evaluate_predictions(runs, k_values=[1, 3])
        self.assertLessEqual(summary["m2"]["R@3"], 1.0)
        self.assertLessEqual(summary["m2"]["NDCG@3"], 1.0)

    def test_attach_citations_reattaches_trailing_tags(self):
        fixed = evaluate_gen.attach_citations("Metformin lowers glucose. [PMID 100] Another claim. [PMID 200]")
        sents = pipeline.split_sentences(fixed)
        self.assertEqual(len(sents), 2)
        self.assertIn("[PMID 100]", sents[0])
        self.assertIn("[PMID 200]", sents[1])


class TestPipeline(unittest.TestCase):
    def test_premises_windowing_and_dedupe(self):
        long_text = "One sentence here. Two sentence here. Three sentence here. Four sentence here."
        wins = pipeline.VeriMedPipeline.premises(long_text, size=3, stride=2)
        self.assertEqual(len(wins), 2)
        deduped = pipeline.dedupe_claims([
            {"claim": "Metformin lowers blood glucose in adults.", "pmid": "100"},
            {"claim": "Metformin lowers blood glucose in adults", "pmid": "100"},
        ])
        self.assertEqual(len(deduped), 1)

    def test_systems_m1_to_m6_mocked(self):
        orig_gen = llm.generate
        try:
            def fake_gen(prompt, system=None, model=None, max_tokens=400, json_mode=False, retries=3):
                if json_mode and "Split the text" in prompt:
                    return '{"claims": ["Metformin is first-line therapy for type 2 diabetes."]}'
                if json_mode and "EVERY statement" in prompt:
                    return '{"supported": true, "issues": ""}'
                return "Metformin is first-line therapy for type 2 diabetes [PMID 100]."

            llm.generate = fake_gen
            pipe = pipeline.VeriMedPipeline(
                retriever=DummyRetriever(),
                nli=lambda pairs: np.array([[0.05, 0.90, 0.05]] * len(pairs)),
            )
            for sys_name in pipeline.SYSTEMS:
                res = pipe.run(sys_name, "What is first-line therapy for T2DM?")
                self.assertTrue(res["answer"], sys_name)
                if sys_name in ("M5", "M6", "M7"):
                    self.assertIn("[PMID 100", res["answer"])
        finally:
            llm.generate = orig_gen

    def test_adaptive_m7_selective_triage(self):
        pipe = pipeline.VeriMedPipeline(
            retriever=DummyRetriever(),
            nli=lambda pairs: np.array([[0.05, 0.90, 0.05] if "first-line" in c else [0.80, 0.05, 0.15] for _, c in pairs]),
        )
        ctxs = DummyRetriever().search("metformin")
        evidence.annotate(ctxs)
        out = pipe.verify_claims_adaptive(["Metformin is first-line therapy.", "Unrelated hallucination."], ctxs)
        self.assertEqual(out[0]["action"], "accepted")
        self.assertEqual(out[1]["label"], "contradicted")
        self.assertEqual(out[1]["action"], "dropped_contradicted")

    def test_conflict_resolution_by_evidence_tier(self):
        # Guideline (0) entails, observational/other (1) contradicts -> higher tier wins
        pipe = pipeline.VeriMedPipeline(
            retriever=DummyRetriever(),
            nli=lambda pairs: np.array([[0.05, 0.90, 0.05] if "Metformin" in p else [0.80, 0.05, 0.15] for p, _ in pairs]),
        )
        ctxs = DummyRetriever().search("metformin")
        evidence.annotate(ctxs)
        out = pipe.verify_claims_adaptive(["Metformin reduces hepatic glucose output."], ctxs)
        self.assertEqual(out[0]["label"], "supported")
        self.assertEqual(out[0]["action"], "conflict_resolved_higher_tier")

    def test_conflict_resolution_more_recent_tiebreak(self):
        ctxs = [
            {"pmid": "10", "year": "2025", "pub_types": ["Randomized Controlled Trial"],
             "chunk_text": "Newer trial shows benefit."},
            {"pmid": "20", "year": "2012", "pub_types": ["Randomized Controlled Trial"],
             "chunk_text": "Older trial shows no benefit."},
        ]
        evidence.annotate(ctxs)
        pipe = pipeline.VeriMedPipeline(
            retriever=DummyRetriever(),
            nli=lambda pairs: np.array([[0.05, 0.90, 0.05] if "Newer" in p else [0.80, 0.05, 0.15] for p, _ in pairs]),
        )
        out = pipe.verify_claims_adaptive(["Treatment shows benefit."], ctxs)
        self.assertEqual(out[0]["label"], "supported")
        self.assertEqual(out[0]["action"], "conflict_resolved_more_recent")

    def test_pipeline_hybrid_retriever_mode(self):
        class DummyBM25:
            def search(self, query: str, top_k: int = 5):
                return [{"chunk_id": "100_c0", "pmid": "100", "rank": 1, "score": 5.0,
                         "pub_types": ["Practice Guideline"], "year": "2024", "chunk_text": "Metformin text."}][:top_k]

        pipe = pipeline.VeriMedPipeline(
            retriever=DummyRetriever(),
            retriever_mode="hybrid",
            bm25_retriever=DummyBM25(),
        )
        res = pipe.retrieve("metformin", evidence=False)
        self.assertEqual(res[0]["pmid"], "100")
        self.assertEqual(res[0]["retriever"], "hybrid_rrf")

    def test_holm_all_correction_columns(self):
        import pandas as pd
        df = pd.DataFrame([
            {"comparison": "A vs B", "metric": "m1", "p_value": 0.001},
            {"comparison": "C vs B", "metric": "m2", "p_value": 0.044},
        ])
        out = analyze_results.apply_holm_correction(df)
        self.assertIn("p_holm", out.columns)
        self.assertIn("p_holm_all", out.columns)
        self.assertGreater(out.loc[0, "p_holm_all"], out.loc[0, "p_value"])
        self.assertEqual(out.loc[1, "p_holm"], 0.044)

    def test_audit_sample_scores_against_stored_auto_label(self):
        import pandas as pd
        import tempfile
        from src import audit_sample
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            orig = (audit_sample.CLAIMS_CSV, audit_sample.CLAIMS_KEY_CSV,
                    audit_sample.ANSWERS_CSV, audit_sample.ANSWERS_KEY_CSV)
            try:
                audit_sample.CLAIMS_CSV = p / "claims.csv"
                audit_sample.CLAIMS_KEY_CSV = p / "claims_key.csv"
                audit_sample.ANSWERS_CSV = p / "missing_a.csv"
                audit_sample.ANSWERS_KEY_CSV = p / "missing_ak.csv"
                pd.DataFrame([
                    {"sample_id": "C01", "human_supported": 1},
                    {"sample_id": "C02", "human_supported": 0},
                ]).to_csv(audit_sample.CLAIMS_CSV, index=False)
                pd.DataFrame([
                    {"sample_id": "C01", "system": "M5", "question_id": "q1", "auto_entail": 0.9, "auto_label": 1},
                    {"sample_id": "C02", "system": "M2", "question_id": "q2", "auto_entail": 0.1, "auto_label": 0},
                ]).to_csv(audit_sample.CLAIMS_KEY_CSV, index=False)
                audit_sample.score_samples()
            finally:
                (audit_sample.CLAIMS_CSV, audit_sample.CLAIMS_KEY_CSV,
                 audit_sample.ANSWERS_CSV, audit_sample.ANSWERS_KEY_CSV) = orig

    def test_nli_threshold_env_override_and_calibrate_threshold(self):
        import json, os, tempfile
        import pandas as pd
        from src import calibrate_threshold
        orig_env = os.environ.get("NLI_THRESHOLD")
        try:
            os.environ["NLI_THRESHOLD"] = "0.62"
            p_env = pipeline.VeriMedPipeline(retriever=DummyRetriever())
            self.assertAlmostEqual(p_env.threshold, 0.62)
        finally:
            if orig_env is None:
                os.environ.pop("NLI_THRESHOLD", None)
            else:
                os.environ["NLI_THRESHOLD"] = orig_env

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            orig_paths = (calibrate_threshold.RUNS, calibrate_threshold.SHEET,
                          calibrate_threshold.KEY, calibrate_threshold.OUT)
            try:
                calibrate_threshold.RUNS = tdir
                calibrate_threshold.SHEET = tdir / "dev_claims_to_label.csv"
                calibrate_threshold.KEY = tdir / "dev_claims_key.csv"
                calibrate_threshold.OUT = tdir / "nli_calibration.json"
                rows = [{"question_id": "q1", "question": "Q?",
                         "contexts": [{"chunk_text": "Metformin lowers blood glucose in adults."}],
                         "claims": [{"claim": f"Claim {i}", "entail": i / 45.0, "contra": 0.05}
                                    for i in range(45)]}]
                (tdir / "M5_dev.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
                calibrate_threshold.make(n=45, seed=1, systems=["M5"], split="dev")
                df_s = pd.read_csv(calibrate_threshold.SHEET)
                df_k = pd.read_csv(calibrate_threshold.KEY)
                df_s["human_supported"] = (df_k["entail"] >= 0.60).astype(int)
                df_s.to_csv(calibrate_threshold.SHEET, index=False)
                calibrate_threshold.score()
                saved = json.loads(calibrate_threshold.OUT.read_text(encoding="utf-8"))
                self.assertEqual(saved["n_labelled"], 45)
                self.assertGreaterEqual(saved["entail_threshold"], 0.55)
            finally:
                (calibrate_threshold.RUNS, calibrate_threshold.SHEET,
                 calibrate_threshold.KEY, calibrate_threshold.OUT) = orig_paths


class TestTopicFilter(unittest.TestCase):
    def test_mesh_rules(self):
        self.assertTrue(filter_topics.match_hypertension("Hypertension"))
        self.assertFalse(filter_topics.match_hypertension("Hypertension, Pulmonary"))
        self.assertTrue(filter_topics.match_t2d("Diabetes Mellitus, Type 2"))
        self.assertFalse(filter_topics.match_t2d("Diabetes Mellitus, Type 1"))


if __name__ == "__main__":
    unittest.main()
