# VeriMed-RAG

Evidence-aware biomedical Retrieval-Augmented Generation (RAG) with claim-level NLI verification and targeted repair (`M1`–`M6`), built for PubMed literature (`type2_diabetes` and `hypertension`).

## Architecture (`M1`–`M6`)

| System | Retrieval (`pool=20 -> top_k=5`) | Evidence Reranking | Verification & Repair |
| --- | --- | --- | --- |
| `M1` | None (LLM only) | No | None |
| `M2` | Dense FAISS (unique PMIDs) | No | None |
| `M3` | Dense FAISS | Yes (`0.75 * rel + 0.15 * level + 0.10 * recency`) | None |
| `M4` | Dense FAISS | No | Answer-level LLM self-critique (`<= 2` loops) |
| `M5` | Dense FAISS | No | Claim-level NLI verification (3-sentence windows) + targeted repair |
| `M6` | Dense FAISS | Yes (`0.75 * rel + 0.15 * level + 0.10 * recency`) | Claim-level NLI verification + targeted repair |

## Project Structure

```text
verimed-rag/
├── data/
│   ├── pubmed_abstracts_raw.json      # Raw stratified PubMed corpus
│   ├── pubmed_abstracts_cleaned.json  # Post-clean_corpus.py backup
│   ├── pubmed_abstracts.json / .csv   # Topic-filtered research corpus
│   └── questions.json                 # Reviewed dev/test clinical questions
├── index/
│   ├── verimed.index                  # FAISS IndexFlatIP (all-MiniLM-L6-v2)
│   └── verimed_metadata.pkl           # Chunk text + evidence metadata
├── results/
│   ├── runs/                          # Per-question JSONL outputs (M1–M6 + ablations)
│   ├── baseline_runs.json             # BM25 vs Dense retrieval outputs
│   ├── evaluation_summary.csv/.json   # Deduplicated IR metrics (P@K, R@K, MRR, NDCG)
│   ├── generation_summary_test.csv    # System-level generation metrics + 95% CIs
│   ├── per_question_test.csv          # Row-level generation scores
│   ├── significance_tests_test.csv    # Paired Wilcoxon signed-rank p-values
│   ├── evidence_profile_test.csv      # Evidence-level shares, gold@5, claim survival
│   ├── ablation_summary_test.csv      # Ablation comparison (_v1, _b030)
│   ├── ieee_tables.md                 # Publication-ready Markdown tables
│   └── human_audit_*.csv              # Blinded 50-claim & 20-answer human audit sheets
├── src/
│   ├── llm.py                         # Ollama client (llama3.1:8b gen, qwen2.5:7b judge)
│   ├── ingest.py                      # Stratified PubMed download
│   ├── clean_corpus.py                # Non-research & short-abstract removal
│   ├── filter_topics.py               # Major (*) MeSH topic filtering
│   ├── chunk_embed.py                 # 150-word chunking + FAISS indexing
│   ├── retrieve.py                    # Dense, BM25, and Hybrid RRF retrievers
│   ├── evidence.py                    # Evidence-hierarchy reranker
│   ├── build_questions.py             # LLM question drafting
│   ├── review_questions.py            # Interactive human review CLI
│   ├── baseline.py                    # BM25 vs Dense retrieval runner
│   ├── evaluate.py                    # Deduplicated IR metrics
│   ├── tune_evidence.py               # Dev-split evidence weight sweep
│   ├── pipeline.py                    # VeriMedPipeline (M1–M6)
│   ├── run_experiments.py             # Resumable M1–M6 runner (--ev_weights)
│   ├── evaluate_gen.py                # Windowed NLI audit + citation + LLM judge
│   ├── analyze_results.py             # Wilcoxon tests, ablations, IEEE tables
│   └── audit_sample.py                # Blinded 50-claim & 20-answer human audit tool
└── tests/
    └── test_verimed.py                # Offline unit tests
```

## Quick Start

### 1. Activate Environment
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

Ensure Ollama is running at `http://localhost:11434` with `llama3.1:8b` and `qwen2.5:7b` pulled.

### 2. Run Full Workflow
```powershell
# 1. Corpus ingestion, cleaning, topic filtering, and indexing
python src/ingest.py --per_stratum 500
python src/clean_corpus.py
python src/filter_topics.py
python src/chunk_embed.py

# 2. Question generation and human review
python src/build_questions.py --n 60 --dev 15
python src/review_questions.py

# 3. Retrieval baselines & dev-split Evidence Agent tuning
python src/baseline.py
python src/evaluate.py
python src/tune_evidence.py --split dev

# 4. Run M1-M6 experiments with dev-tuned weights (0.75, 0.15, 0.1)
python src/run_experiments.py --systems M1 M2 M3 M4 M5 M6 --split test --limit 40 --ev_weights 0.75 0.15 0.1

# 5. Evaluate generation metrics, statistical significance, and ablations
python src/evaluate_gen.py --split test
python src/analyze_results.py --score_ablations

# 6. Human reliability audit (50 claims + 20 answers)
python src/audit_sample.py --generate
# Fill human_supported (1/0) and human_correctness (1.0/0.5/0.0) in results/human_audit_*.csv, then:
python src/audit_sample.py --score
```

### 3. Run Unit Tests
```powershell
python -m unittest discover -s tests -v
```
