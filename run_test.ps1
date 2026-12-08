# FES timing code (jun0604/medical_ai_lecture) - test run with LDA + LightGBM
# Usage (VS Code terminal):  cd medical_ai_lecture ; .\run_test.ps1
# Data stays in C:\raw_data. Outputs go to C:\raw_data\fes_outputs (outside OneDrive).

$EnvName = 'fes'
$Healthy = 'C:\raw_data\138_Healthy'
$Stroke  = 'C:\raw_data\50_Stroke'
$Out     = 'C:\raw_data\fes_outputs'
$Models  = @('LDA', 'LightGBM')
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $PSScriptRoot

function Step([string]$title, [string[]]$pyArgs) {
    Write-Host "`n===== $title =====" -ForegroundColor Cyan
    $t0 = Get-Date
    conda run -n $EnvName --no-capture-output python @pyArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED at: $title" -ForegroundColor Red
        exit 1
    }
    Write-Host ("done in {0:N1} min" -f ((Get-Date) - $t0).TotalMinutes) -ForegroundColor Green
}

# ---- 1. Python environment (only the first time) ----
$envList = conda env list | Out-String
if ($envList -notmatch "(?m)^$EnvName\s") {
    Write-Host "Creating conda env '$EnvName' (Python 3.11)..." -ForegroundColor Cyan
    conda create -n $EnvName python=3.11 -y
    if ($LASTEXITCODE -ne 0) { Write-Host 'conda create failed' -ForegroundColor Red; exit 1 }

    # tabpackage needs torch>=2.7.1; pick the CUDA build the GPU driver supports
    $cu = 'cu126'
    $smi = nvidia-smi | Out-String
    if ($smi -match 'CUDA Version:\s*([\d.]+)') {
        $v = [version]$Matches[1]
        if ($v -ge [version]'12.8') { $cu = 'cu128' } elseif ($v -ge [version]'12.6') { $cu = 'cu126' } else { $cu = 'cu118' }
    }
    Write-Host "Installing torch 2.7.1 ($cu)..." -ForegroundColor Cyan
    conda run -n $EnvName --no-capture-output python -m pip install torch==2.7.1 --index-url "https://download.pytorch.org/whl/$cu"
    if ($LASTEXITCODE -ne 0) { Write-Host 'torch install failed' -ForegroundColor Red; exit 1 }

    conda run -n $EnvName --no-capture-output python -m pip install numpy==1.26.4 scipy==1.13.1 pandas==2.2.3 ezc3d==1.6.3 tabm==0.0.3 matplotlib==3.9.2 lightgbm==4.5.0 scikit-learn==1.5.2 "tabpackage[sklearn]==0.0.1" pytabkit==1.8.0 threadpoolctl==3.6.0 joblib
    if ($LASTEXITCODE -ne 0) { Write-Host 'package install failed' -ForegroundColor Red; exit 1 }
}

conda run -n $EnvName --no-capture-output python -c "import torch; ok=torch.cuda.is_available(); print('torch', torch.__version__, '| CUDA:', ok, '|', torch.cuda.get_device_name(0) if ok else 'NO GPU')"
New-Item -ItemType Directory -Force -Path $Out | Out-Null

# ---- 2. Pipeline (README steps 1-5, LDA + LightGBM only) ----
$hp = "$Out\healthy_preprocessed_pooled100_cfo300_z50"
$hf = "$Out\healthy_features_full24_z50"
$hm = "$Out\healthy_models_test_lda_lgbm"
$sp = "$Out\stroke_preprocessed_patientwise100_cfo300_z50"
$sf = "$Out\stroke_features_patientwise24_z50"
$se = "$Out\stroke_eval_test_lda_lgbm"

Step '1/5 healthy preprocessing'   @('preprocessing_healthy.py', '--root', $Healthy, '--out', $hp, '--expected-subjects', '60', '--z-smoothing-ms', '50')
Step '2/5 healthy features (24)'   @('feature_extraction_healthy.py', '--root', $hp, '--out', $hf, '--mode', 'both', '--expected-subjects', '60', '--crossfit-folds', '60', '--seed', '42')
Step '3/5 healthy LOSO + training' (@('training_healthy.py', '--root', $hf, '--out', $hm, '--pca-components', '16', '--expected-subjects', '60', '--device', 'cuda', '--models') + $Models)
Step '4a/5 stroke preprocessing'   @('preprocessing_stroke.py', '--root', $Stroke, '--healthy-root', $hm, '--out', $sp, '--expected-healthy-subjects', '60')
Step '4b/5 stroke features'        @('feature_extraction_stroke.py', '--root', $sp, '--healthy-root', $hm, '--out', $sf, '--expected-healthy-subjects', '60')
Step '5/5 stroke evaluation'       (@('evaluation_stroke.py', '--root', $sf, '--healthy-root', $hm, '--out', $se, '--device', 'cpu', '--min-windows', '6', '--expected-healthy-subjects', '60', '--models') + $Models)

Write-Host "`nALL DONE. Results: $se\test_summary.csv" -ForegroundColor Green
