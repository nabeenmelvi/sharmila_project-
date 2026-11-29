# Run all remaining long-running Ollama experiments cleanly (resumable per question).
# Usage from d:\sharmila\verimed-rag:
#   .\sharmila\Scripts\Activate.ps1
#   .\scripts\run_remaining_experiments.ps1          # matched n=40 comparison
#   .\scripts\run_remaining_experiments.ps1 -Full64  # extend M1-M7 to all 64 test questions
param(
    [switch]$Full64
)

$ErrorActionPreference = "Stop"
$env:HF_HUB_OFFLINE = "1"
$LimitArg = if ($Full64) { "0" } else { "40" }
$TestSystems = if ($Full64) { @("M1","M2","M3","M4","M5","M6","M7") } else { @("M7") }

Write-Host "1/6 Running dense test split (systems: $($TestSystems -join ', '), limit=$LimitArg, frozen weights 0.75/0.15/0.1)..."
python src/run_experiments.py --systems $TestSystems --split test --limit $LimitArg --ev_weights 0.75 0.15 0.1

Write-Host "2/6 Scoring test split (judging new answers; reusing unchanged M1-M6 cached scores if n=40)..."
if ($Full64) {
    python src/evaluate_gen.py --split test --reuse_judge M1 M2 M3 M4 M5 M6 --common_only
} else {
    python src/evaluate_gen.py --split test --reuse_eval M1 M2 M3 M4 M5 M6 --common_only
}

Write-Host "3/6 Running M5, M6, M7 on ALL 15 dev questions (frozen weights 0.75/0.15/0.1) for threshold calibration..."
python src/run_experiments.py --systems M5 M6 M7 --split dev --ev_weights 0.75 0.15 0.1
python src/calibrate_threshold.py make --n 60

Write-Host "4/6 Running Hybrid RRF vs Dense generation comparison (M2, M5, M6, M7, limit=$LimitArg)..."
python src/run_experiments.py --systems M2 M5 M6 M7 --split test --limit $LimitArg --retriever hybrid --ev_weights 0.75 0.15 0.1
python src/evaluate_gen.py --split test --suffix _hybrid --common_only

Write-Host "5/6 Running PubMedQA benchmark (kept separate from VeriMed 40/64 benchmark; normal & --exclude_gold)..."
python src/eval_pubmedqa.py --n 100 --systems M1 M2 M5 M7
python src/eval_pubmedqa.py --n 100 --systems M1 M2 M5 M7 --exclude_gold

Write-Host "6/6 Updating Holm-Bonferroni statistics and IEEE Markdown tables..."
python src/analyze_results.py --score_ablations

Write-Host "Next manual steps (cannot be automated):"
Write-Host "  1. Label dev calibration claims in results\dev_claims_to_label.csv, then: python src/calibrate_threshold.py score"
Write-Host "  2. Label test audit sheets separately: python src/audit_sample.py --interactive"
Write-Host "  3. Score test human audit: python src/audit_sample.py --score"
