"""Collect feature-set ablation results into one table (ablation_summary.csv)."""
import sys, json
from pathlib import Path
import pandas as pd

out = Path(sys.argv[1])
rows = []
for d in sorted(out.glob('ablation_*')):
    s = d.name.replace('ablation_', '')
    hv, se = d / 'healthy_models' / 'validation_summary.csv', d / 'stroke_eval' / 'test_summary.csv'
    if not hv.is_file() or not se.is_file():
        print(f'skip {s} (incomplete)'); continue
    nfeat = len(json.loads((d / 'healthy_models' / 'transform_parameters.json').read_text())['features'])
    h = pd.read_csv(hv).set_index('model')
    st = pd.read_csv(se)
    for _, r in st.iterrows():
        m = r['model']
        rows.append(dict(feature_set=s, n_features=nfeat, model=m, condition=r['condition'],
                         healthy_bacc=h.loc[m, 'bacc_mean'], healthy_f1=h.loc[m, 'f1_mean'], healthy_auc=h.loc[m, 'roc_auc_mean'],
                         stroke_bacc=r['bacc_mean'], stroke_f1=r['f1_mean'], stroke_auc=r['roc_auc_mean'],
                         on_time=r['on_time_trigger_rate_mean'], early=r['early_trigger_rate_mean'],
                         late=r['late_trigger_rate_mean'], missed=r['missed_trigger_rate_mean']))
df = pd.DataFrame(rows)
pct = [c for c in df.columns if c not in ('feature_set', 'n_features', 'model', 'condition')]
df[pct] = (df[pct] * 100).round(1)
df.to_csv(out / 'ablation_summary.csv', index=False, encoding='utf-8-sig')
pd.set_option('display.width', 200)
print(df.to_string(index=False))
