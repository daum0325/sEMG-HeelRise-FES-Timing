"""SHAP feature attribution for frozen full-healthy models (one feature combination).

Usage: set FES_FEATURE_SET, then
  python shap_analysis.py --bundle <healthy_models dir> --features <healthy_features/full/train_features.csv>
                          --out <dir> --models LDA LightGBM ...
Explainers
  LDA, LogisticRegression : exact LinearExplainer (log-odds), all sampled windows
  LightGBM                : exact TreeExplainer (log-odds)
  TabPack, TabM, EDL-MLP, RBF-SVM : PermutationExplainer on P(class 1) with an
                            independent background sample (model-agnostic, sampled)
Inputs are the frozen median-imputed + standardized features (no PCA), so every
SHAP column corresponds to one original feature.
Outputs: <model>_shap_values.npz, <model>_importance.csv, <model>_beeswarm.png,
         shap_feature_importance.csv / shap_group_importance.csv (all models)
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd

from training_healthy import FEATURES, load_classifier, transform_saved_features
from feature_sets import GROUP_OF

MODEL_FILES = {'LDA': 'LDA.joblib', 'LogisticRegression': 'LogisticRegression.joblib', 'RBF-SVM': 'RBF-SVM.joblib',
               'LightGBM': 'LightGBM.joblib', 'TabM': 'TabM.pt', 'TabPack': 'TabPack.pt', 'EDL-MLP': 'EDL-MLP.pt'}
LINEAR, TREE = {'LDA', 'LogisticRegression'}, {'LightGBM'}


def sample_rows(d, n, seed):
    """Balanced 0/1 sample spread over subjects (deterministic)."""
    rng = np.random.default_rng(seed)
    out = []
    for lab in (0, 1):
        idx = d.index[d.label == lab].to_numpy()
        out.append(rng.choice(idx, size=min(n // 2, len(idx)), replace=False))
    return d.loc[np.sort(np.concatenate(out))]


def explain(name, model, X, bg, max_evals):
    import shap
    if name in LINEAR:
        coef = np.asarray(model.coef_, float).reshape(1, -1)
        icpt = np.asarray(model.intercept_, float).reshape(-1)[:1]
        sv = shap.LinearExplainer((coef, icpt), bg).shap_values(X)
        return np.asarray(sv).reshape(len(X), -1), 'log-odds'
    if name in TREE:
        sv = shap.TreeExplainer(model).shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[..., 1]
        return sv, 'log-odds'
    f = lambda x: np.asarray(model.predict_proba(np.asarray(x, dtype=np.float32 if name in ('TabPack', 'TabM', 'EDL-MLP') else float))[:, 1], float)
    masker = shap.maskers.Independent(bg, max_samples=len(bg))
    ex = shap.PermutationExplainer(f, masker)
    return np.asarray(ex(X, max_evals=max_evals, silent=True).values), 'probability'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--features', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--n-explain', type=int, default=2000, help='windows explained by exact (linear/tree) explainers')
    ap.add_argument('--n-explain-slow', type=int, default=500, help='windows explained by permutation explainer')
    ap.add_argument('--n-background', type=int, default=100)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    import shap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    params = json.loads((a.bundle / 'transform_parameters.json').read_text())
    if params['features'] != FEATURES or params['pca_components'] is not None:
        raise ValueError('Bundle features differ from FES_FEATURE_SET or PCA was used (SHAP needs no-PCA bundles)')
    d = pd.read_csv(a.features, dtype={'subject': str, 'stance_id': str})
    d = d[d.label.isin([0, 1])].reset_index(drop=True)
    exp_fast = sample_rows(d, a.n_explain, a.seed)
    rest = d.drop(exp_fast.index)
    if min((rest.label == 0).sum(), (rest.label == 1).sum()) < a.n_background // 2:
        rest = d  # small data: allow overlap between background and explained windows
    bg_rows = sample_rows(rest, a.n_background, a.seed + 1)
    if len(bg_rows) < 2:
        raise ValueError('Background sample is empty')
    Xbg = transform_saved_features(bg_rows, a.bundle)
    a.out.mkdir(parents=True, exist_ok=True)
    feat_rows, group_rows = [], []
    for name in a.models:
        path = a.bundle / 'models' / MODEL_FILES[name]
        if not path.is_file():
            print(f'skip {name}: no model file'); continue
        t0 = time.time()
        model = load_classifier(path, device=a.device if name in ('TabPack', 'TabM', 'EDL-MLP') else 'cpu')
        rows = exp_fast if (name in LINEAR or name in TREE) else exp_fast.iloc[np.linspace(0, len(exp_fast) - 1, min(a.n_explain_slow, len(exp_fast))).astype(int)]
        X = transform_saved_features(rows, a.bundle)
        sv, scale = explain(name, model, X, Xbg, max_evals=4 * len(FEATURES) + 2)
        if sv.shape != X.shape:
            raise ValueError(f'{name}: SHAP shape {sv.shape} != {X.shape}')
        np.savez_compressed(a.out / f'{name}_shap_values.npz', shap=sv, x=X, features=np.array(FEATURES),
                            subject=rows.subject.to_numpy(), label=rows.label.to_numpy())
        imp = pd.DataFrame(dict(feature=FEATURES, group=[GROUP_OF.get(f, '?') for f in FEATURES],
                                mean_abs_shap=np.abs(sv).mean(0)))
        imp['share_pct'] = 100 * imp.mean_abs_shap / imp.mean_abs_shap.sum()
        imp = imp.sort_values('mean_abs_shap', ascending=False)
        imp.to_csv(a.out / f'{name}_importance.csv', index=False)
        g = imp.groupby('group', as_index=False)[['mean_abs_shap', 'share_pct']].sum()
        for _, r in imp.iterrows():
            feat_rows.append(dict(model=name, scale=scale, n_windows=len(X), **r.to_dict()))
        for _, r in g.iterrows():
            group_rows.append(dict(model=name, scale=scale, n_windows=len(X), **r.to_dict()))
        plt.figure()
        shap.summary_plot(sv, X, feature_names=FEATURES, show=False, max_display=len(FEATURES))
        plt.title(f'{os.environ.get("FES_FEATURE_SET", "full24")} - {name} ({scale})')
        plt.tight_layout(); plt.savefig(a.out / f'{name}_beeswarm.png', dpi=150); plt.close('all')
        print(f'SHAP {name}: {len(X)} windows, {time.time() - t0:.0f}s; top = '
              + ', '.join(f'{f} {p:.1f}%' for f, p in imp[['feature', 'share_pct']].head(3).to_numpy()), flush=True)
        del model
    if feat_rows:
        f_out, g_out = a.out / 'shap_feature_importance.csv', a.out / 'shap_group_importance.csv'
        new_f, new_g = pd.DataFrame(feat_rows), pd.DataFrame(group_rows)
        if f_out.is_file():  # append models explained in earlier stages
            old = pd.read_csv(f_out); new_f = pd.concat([old[~old.model.isin(new_f.model)], new_f])
            old = pd.read_csv(g_out); new_g = pd.concat([old[~old.model.isin(new_g.model)], new_g])
        new_f.to_csv(f_out, index=False); new_g.to_csv(g_out, index=False)


if __name__ == '__main__':
    main()
