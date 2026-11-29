"""VeriMed-RAG systems M1-M6.

M1 LLM only | M2 standard RAG | M3 RAG + Evidence Agent
M4 RAG + answer-level verification | M5 RAG + claim-level verification + targeted repair
M6 full (Evidence Agent + claim-level verification + repair)
"""
import os
import re
import sys
import time
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
try:
    from src import llm
    from src.evidence import DEFAULT_WEIGHTS, LEVEL_WEIGHTS, annotate, recency_score, rerank, unique_by_pmid
except ImportError:  # running from inside src/
    import llm
    from evidence import DEFAULT_WEIGHTS, LEVEL_WEIGHTS, annotate, recency_score, rerank, unique_by_pmid

logger = logging.getLogger(__name__)

SYSTEMS = {
    "M1": dict(rag=False),
    "M2": dict(rag=True, evidence=False, verify=None),
    "M3": dict(rag=True, evidence=True, verify=None),
    "M4": dict(rag=True, evidence=False, verify="answer"),
    "M5": dict(rag=True, evidence=False, verify="claim"),
    "M6": dict(rag=True, evidence=True, verify="claim"),
    "M7": dict(rag=True, evidence="gated", verify="adaptive"),
}

TIER_THRESHOLDS = {
    "guideline": 0.45,
    "systematic_review": 0.48,
    "rct": 0.50,
    "observational": 0.52,
    "review": 0.55,
    "other": 0.55,
}
UNCERTAIN_LOW = 0.10
CONTRA_REJECT = 0.45
CONTRA_FAST_DROP = 0.70
REL_GATE_DROP = 0.15

CITE_RE = re.compile(r"\[PMID\s*(\d+)[^\]]*\]")
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"  # label order: contradiction, entailment, neutral

SYS_M1 = "You are a careful medical assistant. Answer in at most 5 sentences."
SYS_RAG = (
    "You are a careful biomedical assistant. Answer ONLY using the evidence passages given. "
    "End every sentence with a citation like [PMID 12345] using the passage's PMID. "
    "If the evidence is insufficient, say so. If passages conflict, say so and prefer the higher "
    "evidence level (guideline > systematic review > RCT > observational). Use at most 5 sentences."
)


def strip_citations(text: str) -> str:
    return re.sub(r"\s+", " ", CITE_RE.sub("", text)).strip()


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 3]


def _words(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def dedupe_claims(claims: List[Dict], threshold: float = 0.75) -> List[Dict]:
    """Drop claims that are near-copies of an earlier claim (word-set Jaccard >= threshold)."""
    out: List[Dict] = []
    for c in claims:
        w = _words(c["claim"])
        if any(len(w & _words(o["claim"])) / max(len(w | _words(o["claim"])), 1) >= threshold
               for o in out):
            continue
        out.append(c)
    return out


def merge_ctxs(old: List[Dict], new: List[Dict], cap: int = 10) -> List[Dict]:
    seen = {c["chunk_id"] for c in old}
    return (old + [c for c in new if c["chunk_id"] not in seen])[:cap]


class VeriMedPipeline:
    def __init__(self, retriever=None, nli: Optional[Callable] = None, top_k: int = 5,
                 pool: int = 20, max_loops: int = 2,
                 threshold: Optional[float] = None,
                 retriever_mode: str = "dense", bm25_retriever=None):
        if threshold is None:
            threshold = float(os.getenv("NLI_THRESHOLD", 0.5))
        if retriever is None:
            try:
                from src.retrieve import DenseRetriever
            except ImportError:
                from retrieve import DenseRetriever
            retriever = DenseRetriever()
        self.retriever = retriever
        self.retriever_mode = retriever_mode
        self._bm25_retriever = bm25_retriever
        self._nli_fn = nli
        self.top_k, self.pool, self.max_loops, self.threshold = top_k, pool, max_loops, threshold
        self.calls = 0

    def _get_bm25(self):
        if self._bm25_retriever is None:
            meta = getattr(self.retriever, "metadata", None)
            if not meta:
                raise ValueError("BM25/hybrid mode requires metadata on retriever or explicit bm25_retriever.")
            try:
                from src.retrieve import BM25Retriever
            except ImportError:
                from retrieve import BM25Retriever
            self._bm25_retriever = BM25Retriever([m.get("chunk_text", "") for m in meta], meta)
        return self._bm25_retriever

    # ---------- NLI (verifier, a different model from the generator) ----------
    def nli_probs(self, pairs: List[Tuple[str, str]]) -> np.ndarray:
        """Return (n,3) probabilities: contradiction, entailment, neutral."""
        if not pairs:
            return np.zeros((0, 3))
        if self._nli_fn is None:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(NLI_MODEL, device="cpu")
            self._nli_fn = lambda p: model.predict(p, batch_size=32, show_progress_bar=False)
        out = np.asarray(self._nli_fn(pairs), dtype=float)
        if not (np.all(out >= 0) and np.allclose(out.sum(axis=1), 1.0, atol=1e-3)):
            e = np.exp(out - out.max(axis=1, keepdims=True))
            out = e / e.sum(axis=1, keepdims=True)
        return out

    # ---------- helpers ----------
    def _gen(self, prompt: str, system: Optional[str] = None, max_tokens: int = 400,
             json_mode: bool = False) -> str:
        self.calls += 1
        return llm.generate(prompt, system=system, max_tokens=max_tokens, json_mode=json_mode)

    def retrieve(self, query: str, evidence: Any) -> List[Dict[str, Any]]:
        if self.retriever_mode == "bm25":
            pool = self._get_bm25().search(query, top_k=self.pool)
            max_bm25 = max((float(r.get("score", 0.0)) for r in pool), default=1.0) or 1.0
            for r in pool:
                r["score"] = float(r.get("score", 0.0)) / max_bm25
        elif self.retriever_mode == "hybrid":
            dense_pool = self.retriever.search(query, top_k=self.pool)
            bm25_pool = self._get_bm25().search(query, top_k=self.pool)
            try:
                from src.retrieve import hybrid_search
            except ImportError:
                from retrieve import hybrid_search
            pool = hybrid_search(dense_pool, bm25_pool, top_k=self.pool)
            dense_scores = {c.get("chunk_id"): float(c.get("score", 0.0)) for c in dense_pool}
            max_rrf = max((float(c.get("rrf_score", 0.0)) for c in pool), default=1.0) or 1.0
            for c in pool:
                c["score"] = dense_scores.get(c.get("chunk_id"), float(c.get("rrf_score", 0.0)) / max_rrf)
        else:
            pool = self.retriever.search(query, top_k=self.pool)
        if evidence == "gated":
            return rerank(pool, top_k=self.top_k, max_rel_drop=REL_GATE_DROP)
        if evidence:
            return rerank(pool, top_k=self.top_k)
        return annotate(unique_by_pmid(pool)[: self.top_k])

    @staticmethod
    def format_ctx(ctxs: List[Dict], show_level: bool) -> str:
        lines = []
        for c in ctxs:
            tag = f"PMID {c['pmid']}"
            if show_level:
                tag += f" | {c.get('evidence_level', 'other')} | {c.get('year', '')}"
            lines.append(f"[{tag}] {c['chunk_text']}")
        return "\n\n".join(lines)

    def answer(self, question: str, ctxs: List[Dict], show_level: bool,
               feedback: Optional[str] = None) -> str:
        prompt = f"Evidence passages:\n{self.format_ctx(ctxs, show_level)}\n\nQuestion: {question}\n"
        if feedback:
            prompt += f"\nA reviewer found these problems with a previous answer: {feedback}\nFix them.\n"
        prompt += "\nAnswer:"
        return self._gen(prompt, system=SYS_RAG)

    # ---------- answer-level verification (M4) ----------
    def critique(self, question: str, answer: str, ctxs: List[Dict]) -> Tuple[bool, str]:
        prompt = (
            f"Evidence passages:\n{self.format_ctx(ctxs, False)}\n\nQuestion: {question}\n"
            f"Answer: {answer}\n\nIs EVERY statement in the answer supported by the evidence passages? "
            'Reply as JSON: {"supported": true or false, "issues": "short description"}'
        )
        data = llm.parse_json(self._gen(prompt, max_tokens=150, json_mode=True)) or {}
        sup = data.get("supported", True)
        if isinstance(sup, str):
            sup = sup.strip().lower() in {"true", "yes"}
        return bool(sup), str(data.get("issues", ""))

    # ---------- claim-level verification (M5/M6) ----------
    def split_claims(self, answer: str) -> List[str]:
        prompt = (
            "Split the text into atomic factual claims. Rules: one fact per claim; EVERY claim must repeat "
            "its full subject (never use pronouns or drop the subject); keep numbers and qualifiers exactly; "
            "do not add facts; remove citation tags like [PMID 123].\n"
            "Example text: Patients with hemophilia live longer, so they may develop obesity and hypertension.\n"
            'Example output: {"claims": ["Patients with hemophilia live longer.", '
            '"Patients with hemophilia may develop obesity.", "Patients with hemophilia may develop hypertension."]}\n\n'
            f"Text: {strip_citations(answer)}\n\nReply as JSON: " + '{"claims": ["..."]}'
        )
        data = llm.parse_json(self._gen(prompt, max_tokens=300, json_mode=True))
        claims = data.get("claims") if isinstance(data, dict) else None
        if not claims or not all(isinstance(c, str) for c in claims):
            claims = split_sentences(strip_citations(answer))  # fallback
        return [c.strip() for c in claims if c.strip()]

    @staticmethod
    def premises(text: str, size: int = 3, stride: int = 2) -> List[str]:
        """Split a chunk into short overlapping sentence windows. NLI models judge a claim much
        better against 2-3 sentences than against a whole long passage."""
        sents = split_sentences(text)
        if len(sents) <= size:
            return [text]
        wins, i = [], 0
        while True:
            wins.append(" ".join(sents[i:i + size]))
            if i + size >= len(sents):
                break
            i += stride
        return wins

    def best_support_detail(self, claim: str, texts: List[str]) -> Tuple[float, int, float, int]:
        """Return (max_entail, entail_idx, max_contra, contra_idx) over premise windows."""
        prem, owner = [], []
        for i, t in enumerate(texts):
            for p in self.premises(t):
                prem.append(p)
                owner.append(i)
        if not prem:
            return 0.0, -1, 0.0, -1
        probs = self.nli_probs([(p, claim) for p in prem])
        ke = int(np.argmax(probs[:, 1]))
        kc = int(np.argmax(probs[:, 0]))
        return float(probs[ke, 1]), owner[ke], float(probs[kc, 0]), owner[kc]

    def best_support(self, claim: str, texts: List[str]) -> Tuple[float, float, int]:
        """Return (max entailment, max contradiction, index of the best-supporting text)."""
        entail, idx, contra, _ = self.best_support_detail(claim, texts)
        return entail, contra, idx

    def verify_claims(self, claims: List[str], ctxs: List[Dict]) -> List[Dict[str, Any]]:
        out = []
        texts = [c["chunk_text"] for c in ctxs]
        for claim in claims:
            entail, contra, idx = self.best_support(claim, texts)
            if idx < 0:
                out.append(dict(claim=claim, label="unsupported", pmid=None, entail=0.0, contra=0.0))
                continue
            if entail >= self.threshold:
                label = "supported"
            elif contra >= self.threshold:
                label = "contradicted"
            else:
                label = "unsupported"
            out.append(dict(claim=claim, label=label, pmid=ctxs[idx]["pmid"],
                            entail=round(entail, 3), contra=round(contra, 3)))
        return out

    def repair_claim(self, claim: str, new_ctxs: List[Dict]) -> Optional[str]:
        prompt = (
            f"Evidence passages:\n{self.format_ctx(new_ctxs, False)}\n\nClaim: {claim}\n\n"
            "If the evidence supports a corrected version of this claim, rewrite it using ONLY facts "
            'in the evidence. Otherwise remove it. Reply as JSON: {"status": "ok" or "remove", "claim": "..."}'
        )
        data = llm.parse_json(self._gen(prompt, max_tokens=200, json_mode=True))
        if isinstance(data, dict) and data.get("status") == "ok" and data.get("claim"):
            return str(data["claim"]).strip()
        return None

    def claim_loop(self, answer: str, ctxs: List[Dict], evidence: bool):
        labeled = self.verify_claims(self.split_claims(answer), ctxs)
        for c in labeled:
            c["original"] = c["claim"]
        loops = 0
        for _ in range(self.max_loops):
            bad = [c for c in labeled if c["label"] != "supported" and not c.get("removed")]
            if not bad:
                break
            loops += 1
            for c in bad:
                new = self.retrieve(c["claim"], evidence)[:3]
                fixed = self.repair_claim(c["claim"], new)
                if fixed is None:
                    c["removed"] = True
                    continue
                c.update(self.verify_claims([fixed], merge_ctxs(new, ctxs))[0])
                c["repaired"] = True
                ctxs = merge_ctxs(ctxs, new)
        kept = dedupe_claims([c for c in labeled if c["label"] == "supported"])
        return kept, labeled, loops, ctxs

    def verify_claims_adaptive(self, claims: List[str], ctxs: List[Dict]) -> List[Dict[str, Any]]:
        """4-way conflict-aware, evidence-tier-calibrated NLI triage:
        supported / contradicted / insufficient / conflicting.
        """
        out = []
        texts = [c["chunk_text"] for c in ctxs]
        for claim in claims:
            entail, idx_e, contra, idx_c = self.best_support_detail(claim, texts)
            if idx_e < 0:
                out.append(dict(claim=claim, label="insufficient", pmid=None, contra_pmid=None,
                                entail=0.0, contra=0.0, margin=0.0, tau=0.55,
                                tier="other", contra_tier="other", action="drop_no_ctx"))
                continue
            tier_e = ctxs[idx_e].get("evidence_level") or "other"
            tier_c = ctxs[idx_c].get("evidence_level") or "other"
            tau = TIER_THRESHOLDS.get(tier_e, 0.55)
            margin = round(entail - contra, 3)

            if entail >= tau and contra < CONTRA_REJECT:
                label, action = "supported", "accepted"
            elif entail >= tau and contra >= CONTRA_REJECT:
                # Conflicting passages: prefer higher evidence tier, then strictly newer publication year.
                w_e = LEVEL_WEIGHTS.get(tier_e, 0.2)
                w_c = LEVEL_WEIGHTS.get(tier_c, 0.2)
                rec_e = recency_score(ctxs[idx_e].get("year"))
                rec_c = recency_score(ctxs[idx_c].get("year"))
                if w_e > w_c:
                    label, action = "supported", "conflict_resolved_higher_tier"
                elif w_e == w_c and rec_e > rec_c:
                    label, action = "supported", "conflict_resolved_more_recent"
                else:
                    label, action = "conflicting", "uncertain"
            elif contra >= CONTRA_FAST_DROP and entail < UNCERTAIN_LOW:
                label, action = "contradicted", "dropped_contradicted"
            elif contra >= CONTRA_REJECT:
                label, action = "contradicted", "uncertain"
            else:
                label, action = "insufficient", "uncertain"

            out.append(dict(
                claim=claim, label=label, pmid=ctxs[idx_e]["pmid"],
                contra_pmid=ctxs[idx_c]["pmid"],
                entail=round(entail, 3), contra=round(contra, 3),
                margin=margin, tau=tau, tier=tier_e, contra_tier=tier_c, action=action,
            ))
        return out

    def adaptive_claim_loop(self, answer: str, ctxs: List[Dict], evidence: Any):
        """Selective uncertainty-gated repair: only claims in the uncertain band trigger retrieval/repair."""
        labeled = self.verify_claims_adaptive(self.split_claims(answer), ctxs)
        for c in labeled:
            c["original"] = c["claim"]
        loops = 0
        for _ in range(self.max_loops):
            uncertain = [c for c in labeled if c.get("action") == "uncertain" and not c.get("removed")]
            if not uncertain:
                break
            loops += 1
            for c in uncertain:
                new = self.retrieve(c["claim"], evidence)[:3]
                fixed = self.repair_claim(c["claim"], new)
                if fixed is None:
                    c["removed"] = True
                    c["action"] = "dropped_unrepairable"
                    continue
                updated = self.verify_claims_adaptive([fixed], merge_ctxs(new, ctxs))[0]
                c.update(updated)
                c["repaired"] = True
                if c["label"] == "supported":
                    c["action"] = "repaired_accepted"
                else:
                    c["action"] = "uncertain"
                ctxs = merge_ctxs(ctxs, new)
        for c in labeled:
            if c["label"] != "supported" and not c.get("removed") and c.get("repaired"):
                c["action"] = "dropped_post_repair"
        kept = dedupe_claims([c for c in labeled if c["label"] == "supported"])
        return kept, labeled, loops, ctxs

    def render(self, kept: List[Dict], ctxs: List[Dict], show_level: bool) -> str:
        if not kept:
            return "The retrieved evidence is not sufficient to answer this question."
        info = {c["pmid"]: c for c in ctxs}
        parts = []
        for c in kept:
            tag = f"PMID {c['pmid']}"
            if show_level and c["pmid"] in info:
                tag += f", {info[c['pmid']].get('evidence_level', 'other')}, {info[c['pmid']].get('year', '')}"
            parts.append(f"{c['claim'].rstrip('.')} [{tag}].")
        return " ".join(parts)

    # ---------- main entry ----------
    def run(self, system: str, question: str) -> Dict[str, Any]:
        cfg = SYSTEMS[system]
        self.calls = 0
        t0 = time.time()
        result: Dict[str, Any] = dict(system=system, question=question, contexts=[], claims=[],
                                      loops=0, dropped=0)
        if not cfg["rag"]:
            result["answer"] = self._gen(f"Question: {question}\nAnswer:", system=SYS_M1)
        else:
            ev = cfg["evidence"]
            if ev:
                result["ev_weights"] = list(DEFAULT_WEIGHTS)
            ctxs = self.retrieve(question, ev)
            ans = self.answer(question, ctxs, bool(ev))
            if cfg["verify"] == "answer":
                for _ in range(self.max_loops):
                    ok, issues = self.critique(question, ans, ctxs)
                    if ok:
                        break
                    result["loops"] += 1
                    ans = self.answer(question, ctxs, bool(ev), feedback=issues)
            elif cfg["verify"] == "claim":
                kept, labeled, loops, ctxs = self.claim_loop(ans, ctxs, ev)
                result.update(loops=loops, claims=labeled, dropped=len(labeled) - len(kept))
                ans = self.render(kept, ctxs, bool(ev))
            elif cfg["verify"] == "adaptive":
                kept, labeled, loops, ctxs = self.adaptive_claim_loop(ans, ctxs, ev)
                result.update(loops=loops, claims=labeled, dropped=len(labeled) - len(kept))
                ans = self.render(kept, ctxs, bool(ev))
            result["answer"] = ans
            result["contexts"] = [{k: c.get(k) for k in ("chunk_id", "pmid", "year", "evidence_level",
                                                         "stratum", "chunk_text")} for c in ctxs]
        result["llm_calls"] = self.calls
        result["latency_s"] = round(time.time() - t0, 2)
        return result
