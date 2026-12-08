"""Collect ablation8 results: summary_performance.csv, summary_shap_groups.csv, summary_shap_features.csv."""
import sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1])
perf, groups, feats = [], [], []
for d in sorted(root.glob('c*/s*')):
    combo, stage = d.parent.name, d.name
    hv, se = d / 'healthy_models' / 'validation_summary.csv', d / 'stroke_eval' / 'test_summary.csv'
    if hv.is_file() and se.is_file():
        h = pd.read_csv(hv).set_index('model')
        for _, r in pd.read_csv(se).iterrows():
            m = r['model']
            perf.append(dict(combo=combo, model=m, condition=r['condition'],
                             healthy_bacc=h.loc[m, 'bacc_mean'], healthy_f1=h.loc[m, 'f1_mean'], healthy_auc=h.loc[m, 'roc_auc_mean'],
                             stroke_bacc=r['bacc_mean'], stroke_f1=r['f1_mean'], stroke_auc=r['roc_auc_mean'],
                             on_time=r['on_time_trigger_rate_mean'], early=r['early_trigger_rate_mean'],
                             late=r['late_trigger_rate_mean'], missed=r['missed_trigger_rate_mean']))
    for name, acc in (('shap_group_importance.csv', groups), ('shap_feature_importance.csv', feats)):
        f = d / 'shap' / name
        if f.is_file():
            acc.append(pd.read_csv(f).assign(combo=combo))
if perf:
    p = pd.DataFrame(perf)
    cols = [c for c in p.columns if c not in ('combo', 'model', 'condition')]
    p[cols] = (p[cols] * 100).round(1)
    p.sort_values(['combo', 'model', 'condition']).to_csv(root / 'summary_performance.csv', index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 220)
    print(p[p.condition == 'calibrated'].sort_values(['combo', 'model']).to_string(index=False))
if groups:
    g = pd.concat(groups)
    g['share_pct'] = g.share_pct.round(1)
    g.pivot_table(index=['combo', 'model'], columns='group', values='share_pct').round(1).to_csv(root / 'summary_shap_groups.csv', encoding='utf-8-sig')
if feats:
    pd.concat(feats).to_csv(root / 'summary_shap_features.csv', index=False, encoding='utf-8-sig')
