# VeriMed-RAG

Evidence-aware biomedical Retrieval-Augmented Generation (RAG) with conflict-aware, evidence-calibrated claim verification and selective repair (`M1`–`M7`), built for PubMed literature (`type2_diabetes` and `hypertension`) and evaluated on both VeriMed (`79` reviewed questions: `15` dev, `64` test) and public `PubMedQA`.

## Architecture (`M1`–`M7`)

| System | Retrieval (`pool=20 -> top_k=5`) | Evidence Reranking | Verification & Repair |
| --- | --- | --- | --- |
| `M1` | None (LLM only) | No | None |
| `M2` | Dense FAISS (unique PMIDs) | No | None |
| `M3` | Dense FAISS | Yes (`0.75 * rel + 0.15 * level + 0.10 * recency`) | None |
| `M4` | Dense FAISS | No | Answer-level LLM self-critique (`<= 2` loops) |
| `M5` | Dense FAISS | No | Claim-level NLI verification (3-sentence windows) + unconditional repair |
| `M6` | Dense FAISS | Yes (`0.75 * rel + 0.15 * level + 0.10 * recency`) | Claim-level NLI verification + unconditional repair |
| `M7` | Dense / Hybrid RRF | **Relevance-gated** (`max_rel_drop=0.15`) | **4-way conflict-aware & evidence-tier/recency-calibrated** (`tau=0.45..0.55`) + contradiction-gated selective repair |

## Project Structure

```text
verimed-rag/
├── data/
│   ├── pubmed_abstracts_raw.json      # Raw stratified PubMed corpus (3,182 docs)
│   ├── pubmed_abstracts_cleaned.json  # Post-clean_corpus.py backup (2,731 docs)
│   ├── pubmed_abstracts.json / .csv   # Topic-filtered research corpus (2,215 docs)
│   ├── questions.json                 # 79 human-reviewed clinical questions (15 dev, 64 test)
│   └── ori_pqal.json                  # Public PubMedQA benchmark (1,000 labeled abstracts)
├── index/                             # Rebuilt locally via chunk_embed.py (ignored by git)
│   ├── verimed.index / _metadata.pkl  # 4,114 FAISS vectors (all-MiniLM-L6-v2, dim=384)
│   └── pubmedqa.index / _metadata.pkl # 1,925 FAISS vectors for PubMedQA
├── results/
│   ├── runs/                          # Per-question JSONL outputs (M1–M7 + ablations)
│   ├── baseline_runs.json             # BM25 vs Dense vs Hybrid RRF outputs
│   ├── evaluation_summary.csv/.json   # Deduplicated IR metrics (P@K, R@K, MRR, NDCG)
│   ├── generation_summary_test.csv    # System-level metrics (retrieved faithfulness + corpus support)
│   ├── per_question_test.csv          # Row-level generation scores
│   ├── significance_tests_test.csv    # Paired Wilcoxon p-values, Holm-Bonferroni p_holm, rank-biserial r
│   ├── evidence_profile_test.csv      # Evidence-level shares, gold@5, claim survival
│   ├── ablation_summary_test.csv      # Ablation comparison (_v1, _b030)
│   ├── ieee_tables.md                 # Publication-ready Markdown tables
│   └── human_audit_*.csv              # Blinded 50-claim & 20-answer human audit sheets
├── src/
│   ├── llm.py                         # Ollama client (llama3.1:8b gen, qwen2.5:7b judge)
│   ├── ingest.py                      # Stratified PubMed download
│   ├── clean_corpus.py                # Non-research & short-abstract removal
│   ├── filter_topics.py               # Major (*) MeSH topic filtering
│   ├── chunk_embed.py                 # 150-word chunking (30 overlap) + FAISS IndexFlatIP
│   ├── retrieve.py                    # Dense, BM25, and Hybrid RRF retrievers
│   ├── evidence.py                    # Relevance-gated evidence-hierarchy reranker
│   ├── build_questions.py             # LLM question drafting
│   ├── review_questions.py            # Interactive human review CLI
│   ├── baseline.py                    # BM25 vs Dense vs Hybrid RRF retrieval runner
│   ├── evaluate.py                    # Deduplicated IR metrics
│   ├── tune_evidence.py               # Dev-split evidence weight & relevance-gate sweep
│   ├── pipeline.py                    # VeriMedPipeline (M1–M7)
│   ├── run_experiments.py             # Resumable M1–M7 runner (--ev_weights)
│   ├── evaluate_gen.py                # Batched windowed NLI audit (retrieved faithfulness + corpus support)
│   ├── eval_pubmedqa.py               # Public PubMedQA benchmark evaluator
│   ├── analyze_results.py             # Wilcoxon + Holm-Bonferroni + rank-biserial r + ablations
│   ├── audit_sample.py                # Blinded 50-claim & 20-answer audit + P/R/F1/FAR/FRR/kappa
│   ├── calibrate_threshold.py         # DEV-split human-labeled NLI support threshold sweep (make / score)
│   ├── calibrate_nli.py               # Test-split audit threshold sweep & --dev_m7 check
│   └── ask.py                         # Interactive / single-question Q&A CLI
└── tests/
    └── test_verimed.py                # Offline unit tests
```

## Quick Start

### 1. Activate Environment & Rebuild FAISS Index
- **PowerShell**:
  ```powershell
  cd d:\sharmila\verimed-rag
  .\sharmila\Scripts\Activate.ps1
  ```
- **Command Prompt (`cmd.exe`)**:
  ```cmd
  cd /d d:\sharmila\verimed-rag
  sharmila\Scripts\activate.bat
  ```

After cloning, install packages and rebuild `index/verimed.index` + `index/verimed_metadata.pkl` from `data/pubmed_abstracts.json` (`150`-word chunks, `30`-word overlap, `sentence-transformers/all-MiniLM-L6-v2`):

```powershell
pip install -r requirements.txt
python src/chunk_embed.py
```

Ensure Ollama is running at `http://localhost:11434` with `llama3.1:8b` and `qwen2.5:7b` pulled for generation and LLM judging.

### 2. Run Full Workflow
```powershell
# 1. Corpus ingestion, cleaning, topic filtering, and indexing (already pre-built in data/)
python src/ingest.py --per_stratum 500
python src/clean_corpus.py
python src/filter_topics.py
python src/chunk_embed.py

# 2. Question generation and human review (resulting in 79 reviewed questions: 15 dev, 64 test)
python src/build_questions.py --n 90 --dev 15
python src/review_questions.py

# 3. Retrieval baselines (BM25, Dense, Hybrid RRF) & dev-split Evidence Agent tuning
python src/baseline.py
python src/evaluate.py
python src/tune_evidence.py --split dev --gate 0.15

# 4. Run M1-M7 experiments with dev-tuned weights (0.75, 0.15, 0.1); optional --retriever hybrid|bm25|dense
python src/run_experiments.py --systems M1 M2 M3 M4 M5 M6 M7 --split test --limit 40 --ev_weights 0.75 0.15 0.1

# 5. Evaluate dual faithfulness (retrieved + common-pool), Holm-Bonferroni statistics, and ablations
python src/evaluate_gen.py --split test --reuse_eval M1 M2 M3 M4 M5 M6 --common_only
python src/analyze_results.py --score_ablations

# 6. Public PubMedQA benchmark evaluation (add --exclude_gold for leave-one-out stress test)
python src/eval_pubmedqa.py --n 100 --systems M1 M2 M5 M7

# 7. Human-labeled DEV threshold calibration (separate from test audit claims; override via $env:NLI_THRESHOLD)
python src/run_experiments.py --systems M5 M6 --split dev --ev_weights 0.75 0.15 0.1
python src/calibrate_threshold.py make --n 60
python src/calibrate_threshold.py score

# 8. Test-split human reliability audit (50 claims + 20 answers, strictly separate from dev calibration)
python src/audit_sample.py --interactive
python src/audit_sample.py --score

# Or run all pending long-running Ollama benchmarks sequentially (add -Full64 for all 64 test questions):
# .\scripts\run_remaining_experiments.ps1
```

### 3. Ask Custom Questions & Run Unit Tests
```powershell
python src/ask.py "What is first-line pharmacologic therapy for type 2 diabetes?"
python -m unittest discover -s tests -v
```
