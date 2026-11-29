# Run all remaining long-running Ollama experiments cleanly (resumable per question).
# Usage from d:\sharmila\verimed-rag:
#   .\sharmila\Scripts\Activate.ps1
#   .\scripts\run_remaining_experiments.ps1

$ErrorActionPreference = "Stop"
$env:HF_HUB_OFFLINE = "1"

Write-Host "1/6 Running calibrated M7 on test split (n=40 matched, resumable)..."
python src/run_experiments.py --systems M7 --split test --limit 40 --ev_weights 0.75 0.15 0.1

Write-Host "2/6 Scoring M7 (with LLM judge) and reusing M1-M6 cached scores..."
python src/evaluate_gen.py --split test --reuse_eval M1 M2 M3 M4 M5 M6 --common_only

Write-Host "3/6 Running M7 on dev split (n=15) and updating dev calibration..."
python src/run_experiments.py --systems M7 --split dev --ev_weights 0.75 0.15 0.1
python src/calibrate_nli.py --dev_m7

Write-Host "4/6 Running Hybrid RRF generation comparison (M2, M5, M6, M7)..."
python src/run_experiments.py --systems M2 M5 M6 M7 --split test --limit 40 --retriever hybrid --ev_weights 0.75 0.15 0.1
python src/evaluate_gen.py --split test --suffix _hybrid --common_only

Write-Host "5/6 Running PubMedQA benchmark (normal & leave-one-out --exclude_gold)..."
python src/eval_pubmedqa.py --n 100 --systems M1 M2 M5 M7
python src/eval_pubmedqa.py --n 100 --systems M1 M2 M5 M7 --exclude_gold

Write-Host "6/6 Updating Holm-Bonferroni statistics and IEEE Markdown tables..."
python src/analyze_results.py --score_ablations

Write-Host "Done! Next complete human annotation (non-automated):"
Write-Host "  python src/audit_sample.py --interactive"
Write-Host "  python src/audit_sample.py --score"
Write-Host "  python src/calibrate_nli.py"
