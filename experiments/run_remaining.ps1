# Remaining PrivacyGuard / RAG evaluation steps that were not finished in the agent session.
# Run from the repository root in PowerShell. Offline only.
# Uses: models/bge-small and models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf
#
#   .\experiments\run_remaining.ps1            # all remaining steps
#   .\experiments\run_remaining.ps1 -Step grounding
#   .\experiments\run_remaining.ps1 -Step annotation
#   .\experiments\run_remaining.ps1 -Step tables

param(
    [ValidateSet("all", "grounding", "annotation", "context-install", "tables")]
    [string]$Step = "all"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:GENERATOR_MODEL_PATH = "models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf"
$py = ".\.venv\Scripts\python.exe"

function Invoke-Grounding {
    # Full answer-level run. Needs ~8 GB free RAM; close other apps first.
    # Writes experiments/rag_eval/results/grounding_{summary,rows}.json and expert sheets.
    & $py -m experiments.rag_eval.run_grounding_eval --n-qa 80 --n-lecture-groups 4
    if ($LASTEXITCODE -ne 0) { throw "grounding failed with exit $LASTEXITCODE" }
}

function Invoke-Annotation {
    # After two humans fill data/privacy_benchmark_v2/annotation/sheet_{A,B}.csv:
    & $py -m experiments.privacy_eval.annotation agree
    # Then fill adjudicated_label in annotation/adjudication.csv and:
    & $py -m experiments.privacy_eval.annotation apply
    # Re-score detectors on the human labels:
    & $py -m experiments.privacy_eval.run_eval --tag human
}

function Invoke-ContextInstall {
    # Optional: install the context-guard head so PRIVACY_GUARD_MODE=context works without an env path.
    & $py -m experiments.privacy_eval.train_context_guard --install
}

function Invoke-Tables {
    & $py -m experiments.make_tables
    Copy-Item paper\tables\table6_privacy_guard_v2.md, paper\tables\table7_retrieval.md,
        paper\tables\table8_grounding.md, paper\tables\table9_rag_security.md paper\elsevier\tables\ -Force
    Copy-Item paper\tables\table6_privacy_guard_v2.md, paper\tables\table7_retrieval.md,
        paper\tables\table8_grounding.md, paper\tables\table9_rag_security.md paper\ieee_openjournal\tables\ -Force
}

switch ($Step) {
    "grounding" { Invoke-Grounding; Invoke-Tables }
    "annotation" { Invoke-Annotation; Invoke-Tables }
    "context-install" { Invoke-ContextInstall }
    "tables" { Invoke-Tables }
    "all" {
        Invoke-ContextInstall
        Invoke-Grounding
        Write-Host @"

Annotation (manual):
  1. Two annotators fill data/privacy_benchmark_v2/annotation/sheet_A.csv and sheet_B.csv
     using GUIDELINES.md
  2. Then: .\experiments\run_remaining.ps1 -Step annotation

"@
        Invoke-Tables
    }
}

Write-Host "Done: $Step"
