"""Python version of run_ablation.ps1 (launched from VS Code Run). Same steps, same outputs."""
import os, subprocess, sys, shutil, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Always use the 'fes' conda env, whichever interpreter launched this driver (stdlib only here)
PY = r'C:\Users\user\anaconda3\envs\fes\python.exe'
if not Path(PY).is_file():
    PY = sys.executable
OUT = Path(r'C:\raw_data\fes_outputs')
SETS = ['full24', 'emg12', 'z12', 'full24_kimin', 'emg12_kimin']
MODELS = ['LDA', 'LightGBM']
os.environ['PYTHONIOENCODING'] = 'utf-8'


def step(title, args, env=None):
    print(f'\n===== {title} =====', flush=True)
    t0 = time.time()
    r = subprocess.run([PY, *args], cwd=HERE, env=env)
    if r.returncode != 0:
        print(f'FAILED at: {title}', flush=True)
        sys.exit(1)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


hp = OUT / 'healthy_preprocessed_pooled100_cfo300_z50'
# stroke preprocessing must be regenerated once against the 38-column feature config
sp = OUT / 'stroke_preprocessed_patientwise100_cfo300_z50_full38'
STROKE_RAW = r'C:\raw_data\50_Stroke'
hf = OUT / 'healthy_features_full38_z50'
if not hp.is_dir():
    sys.exit('Run run_test.ps1 first (preprocessing missing)')
if not (hf / 'completion.json').is_file():
    shutil.rmtree(hf, ignore_errors=True)
    step('healthy features (24 + Kimin 14)', ['feature_extraction_healthy.py', '--root', str(hp), '--out', str(hf),
         '--mode', 'both', '--expected-subjects', '60', '--crossfit-folds', '60', '--seed', '42'])

for s in SETS:
    d = OUT / f'ablation_{s}'
    if (d / 'stroke_eval' / 'completion.json').is_file():
        print(f'\n[{s}] already done, skipping'); continue
    shutil.rmtree(d, ignore_errors=True)
    env = dict(os.environ, FES_FEATURE_SET=s)
    hm, sf, se = d / 'healthy_models', d / 'stroke_features', d / 'stroke_eval'
    step(f'[{s}] healthy LOSO + training', ['training_healthy.py', '--root', str(hf), '--out', str(hm), '--pca-components', '0',
         '--expected-subjects', '60', '--device', 'cuda', '--models', *MODELS], env)
    if not (sp / 'healthy_source_manifest.json').is_file():
        shutil.rmtree(sp, ignore_errors=True)
        step('stroke preprocessing (once, for 38-feature config)', ['preprocessing_stroke.py', '--root', STROKE_RAW,
             '--healthy-root', str(hm), '--out', str(sp), '--expected-healthy-subjects', '60'], env)
    step(f'[{s}] stroke features', ['feature_extraction_stroke.py', '--root', str(sp), '--healthy-root', str(hm), '--out', str(sf),
         '--expected-healthy-subjects', '60'], env)
    step(f'[{s}] stroke evaluation', ['evaluation_stroke.py', '--root', str(sf), '--healthy-root', str(hm), '--out', str(se),
         '--device', 'cpu', '--min-windows', '6', '--expected-healthy-subjects', '60', '--models', *MODELS], env)

step('collect results', ['collect_results.py', str(OUT)])
print(f'\nALL DONE. {OUT / "ablation_summary.csv"}')
