"""Unit tests for VeriMed-RAG core modules (offline, deterministic)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import evaluate, evaluate_gen, evidence, filter_topics, llm, pipeline


class DummyRetriever:
    def search(self, query: str, top_k: int = 5):
        return [
            {
                "chunk_id": "100_c0",
                "pmid": "100",
                "score": 0.85,
                "pub_types": ["Practice Guideline"],
                "year": "2024",
                "stratum": "guideline",
                "chunk_text": "Metformin is first-line therapy for type 2 diabetes. It reduces hepatic glucose output.",
            },
            {
                "chunk_id": "200_c0",
                "pmid": "200",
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


class TestTopicFilter(unittest.TestCase):
    def test_mesh_rules(self):
        self.assertTrue(filter_topics.match_hypertension("Hypertension"))
        self.assertFalse(filter_topics.match_hypertension("Hypertension, Pulmonary"))
        self.assertTrue(filter_topics.match_t2d("Diabetes Mellitus, Type 2"))
        self.assertFalse(filter_topics.match_t2d("Diabetes Mellitus, Type 1"))


if __name__ == "__main__":
    unittest.main()
