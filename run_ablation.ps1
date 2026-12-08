# Feature-set ablation on jun0604/medical_ai_lecture (LDA + LightGBM, no PCA)
#   full24       : Junyoung original 24 (EMG + heel Z)
#   emg12        : Z removed (TA3 + GAS3 + Coord1 + NST5)  <- NKPR/PPTS also use heel Z, so they are removed too
#   z12          : Z-dependent only (Z4 + NKPR3 + PPTS5)
#   full24_kimin : full24 + Kimin's 14 EMG features (SubRMSRatio, AR4, Hjorth x TA/GAS)
#   emg12_kimin  : emg12 + Kimin's 14 EMG features
# Usage (VS Code terminal):  cd medical_ai_lecture ; .\run_ablation.ps1
# Reuses the preprocessing from run_test.ps1. Results: C:\raw_data\fes_outputs\ablation_summary.csv

$Py      = 'C:\Users\user\anaconda3\envs\fes\python.exe'
$Out     = 'C:\raw_data\fes_outputs'
$Sets    = @('full24', 'emg12', 'z12', 'full24_kimin', 'emg12_kimin')
$Models  = @('LDA', 'LightGBM')
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $PSScriptRoot

function Step([string]$title, [string[]]$pyArgs) {
    Write-Host "`n===== $title =====" -ForegroundColor Cyan
    $t0 = Get-Date
    & $Py @pyArgs
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED at: $title" -ForegroundColor Red; exit 1 }
    Write-Host ("done in {0:N1} min" -f ((Get-Date) - $t0).TotalMinutes) -ForegroundColor Green
}

$hp = "$Out\healthy_preprocessed_pooled100_cfo300_z50"
$sp = "$Out\stroke_preprocessed_patientwise100_cfo300_z50"
$hf = "$Out\healthy_features_full38_z50"
if (!(Test-Path $hp) -or !(Test-Path $sp)) { Write-Host 'Run run_test.ps1 first (preprocessing missing)' -ForegroundColor Red; exit 1 }

if (!(Test-Path "$hf\completion.json")) {
    if (Test-Path $hf) { Remove-Item -Recurse -Force $hf }
    Step 'healthy features (24 + Kimin 14)' @('feature_extraction_healthy.py', '--root', $hp, '--out', $hf, '--mode', 'both', '--expected-subjects', '60', '--crossfit-folds', '60', '--seed', '42')
}

foreach ($S in $Sets) {
    $d = "$Out\ablation_$S"
    if (Test-Path "$d\stroke_eval\completion.json") { Write-Host "`n[$S] already done, skipping" -ForegroundColor Yellow; continue }
    if (Test-Path $d) { Remove-Item -Recurse -Force $d }
    $env:FES_FEATURE_SET = $S
    Step "[$S] healthy LOSO + training" (@('training_healthy.py', '--root', $hf, '--out', "$d\healthy_models", '--pca-components', '0', '--expected-subjects', '60', '--device', 'cuda', '--models') + $Models)
    Step "[$S] stroke features"        @('feature_extraction_stroke.py', '--root', $sp, '--healthy-root', "$d\healthy_models", '--out', "$d\stroke_features", '--expected-healthy-subjects', '60')
    Step "[$S] stroke evaluation"      (@('evaluation_stroke.py', '--root', "$d\stroke_features", '--healthy-root', "$d\healthy_models", '--out', "$d\stroke_eval", '--device', 'cpu', '--min-windows', '6', '--expected-healthy-subjects', '60', '--models') + $Models)
}
Remove-Item Env:FES_FEATURE_SET -ErrorAction SilentlyContinue

Step 'collect results' @('collect_results.py', $Out)
Write-Host "`nALL DONE. $Out\ablation_summary.csv" -ForegroundColor Green
