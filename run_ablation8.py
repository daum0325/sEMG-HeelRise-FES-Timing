"""Junyoung's 8 feature combinations x 7 models (no PCA) + SHAP, run in priority stages.

Stage order (Junyoung 2026-12-04): LDA, LightGBM -> TabPack -> TabM, EDL-MLP -> LogisticRegression, RBF-SVM
Each stage: healthy LOSO + full training -> stroke features -> stroke evaluation -> SHAP, for all 8 combos.
Re-running skips finished parts. Results: C:\\raw_data\\fes_outputs\\ablation8\\ (summary_*.csv, run_log.txt)
"""
import os, subprocess, sys, shutil, time, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = r'C:\Users\user\anaconda3\envs\fes\python.exe'
if not Path(PY).is_file():
    PY = sys.executable
OUT = Path(os.environ.get('FES_OUT', r'C:\raw_data\fes_outputs'))
NSUBJ = os.environ.get('FES_N_SUBJECTS', '60')
ROOT = OUT / 'ablation8'
HF = OUT / 'healthy_features_full38_z50'
SP = OUT / 'stroke_preprocessed_patientwise100_cfo300_z50_full38'
sys.path.insert(0, str(HERE))
from feature_sets import COMBOS8

STAGES = [('s1_lda_lgbm', ['LDA', 'LightGBM']),
          ('s2_tabpack', ['TabPack']),
          ('s3_tabm_edl', ['TabM', 'EDL-MLP']),
          ('s4_lr_svm', ['LogisticRegression', 'RBF-SVM'])]
TORCH = {'TabPack', 'TabM', 'EDL-MLP'}
ROOT.mkdir(parents=True, exist_ok=True)
LOG = ROOT / 'run_log.txt'


def log(msg):
    line = f'[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}'
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as fh:
        fh.write(line + '\n')


def step(title, args, env, logfile):
    log(f'START {title}')
    t0 = time.time()
    with open(logfile, 'a', encoding='utf-8', errors='replace') as fh:
        p = subprocess.Popen([PY, *args], cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace')
        for line in p.stdout:
            if 'UserWarning' in line or line.strip() == '_log_warning(':
                fh.write(line); continue
            print(line, end='', flush=True); fh.write(line)
        p.wait()
    ok = p.returncode == 0
    log(f'{"DONE " if ok else "FAILED"} {title} ({(time.time() - t0) / 60:.1f} min){"" if ok else "  -> see " + str(logfile)}')
    return ok


def ensure_shap():
    if subprocess.run([PY, '-c', 'import shap'], capture_output=True).returncode != 0:
        log('installing shap==0.46.0')
        subprocess.run([PY, '-m', 'pip', 'install', 'shap==0.46.0'], check=True)


def main():
    if not (HF / 'completion.json').is_file() or not (SP / 'healthy_source_manifest.json').is_file():
        sys.exit('Run run_ablation.py first (needs healthy_features_full38_z50 and stroke_preprocessed_..._full38)')
    ensure_shap()
    log(f'=== ablation8 start: {len(COMBOS8)} combos x {len(STAGES)} stages ===')
    only = os.environ.get('FES_STAGES')
    for stage, models in STAGES:
        if only and stage not in only.split(','):
            continue
        for combo in COMBOS8:
            d = ROOT / combo / stage
            hm, sf, se, sh = d / 'healthy_models', d / 'stroke_features', d / 'stroke_eval', d / 'shap'
            env = dict(os.environ, FES_FEATURE_SET=combo, PYTHONIOENCODING='utf-8')
            dev = 'cuda'
            lf = d / 'log.txt'
            tag = f'[{stage} | {combo}]'
            if (sh / 'done.txt').is_file():
                log(f'{tag} already done, skipping'); continue
            d.mkdir(parents=True, exist_ok=True)
            if not (se / 'completion.json').is_file():
                for p in (hm, sf, se):
                    shutil.rmtree(p, ignore_errors=True)
                if not step(f'{tag} healthy LOSO + training', ['training_healthy.py', '--root', str(HF), '--out', str(hm),
                            '--pca-components', '0', '--expected-subjects', NSUBJ, '--device', dev,
                            '--epochs', '100', '--epoch-candidates', '100', '--models', *models], env, lf):
                    continue
                if not step(f'{tag} stroke features', ['feature_extraction_stroke.py', '--root', str(SP), '--healthy-root', str(hm),
                            '--out', str(sf), '--expected-healthy-subjects', NSUBJ], env, lf):
                    continue
                if not step(f'{tag} stroke evaluation', ['evaluation_stroke.py', '--root', str(sf), '--healthy-root', str(hm),
                            '--out', str(se), '--device', dev if set(models) & TORCH else 'cpu', '--min-windows', '6',
                            '--expected-healthy-subjects', NSUBJ, '--models', *models], env, lf):
                    continue
            shutil.rmtree(sh, ignore_errors=True)
            if step(f'{tag} SHAP', ['shap_analysis.py', '--bundle', str(hm), '--features', str(HF / 'full' / 'train_features.csv'),
                    '--out', str(sh), '--device', dev, '--models', *models], env, lf):
                (sh / 'done.txt').write_text('ok')
            step('collect results', ['collect_results8.py', str(ROOT)], dict(os.environ), ROOT / 'collect_log.txt')
    log('=== ablation8 ALL DONE ===')


if __name__ == '__main__':
    main()
