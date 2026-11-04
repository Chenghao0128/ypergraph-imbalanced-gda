"""Audit completed E08 training and fixed-prior predictions; save manifest."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
core=ROOT/'run_experiment.py';sha=hashlib.sha256(core.read_bytes()).hexdigest()
counts={}
for folder,expected in [('gain_audit_results',21),('gain_reverse_results',3)]:
    paths=list((ROOT/folder).glob('*_if*_seed*.json'))
    assert len(paths)==expected,(folder,len(paths));counts[folder]=len(paths)
    for p in paths:
        d=json.loads(p.read_text(encoding='utf8'))
        assert d['training_code_sha256']==sha
        assert d['config']['epochs']==200 and not d['config']['legacy_mean_penalty']
        assert p.with_suffix('.png').exists()
        assert p.with_name(p.stem+'_checkpoint.pt').exists()
        saved=np.load(p.with_name(p.stem+'_predictions.npz'))
        assert np.isfinite(saved['target_probabilities']).all()
        assert np.allclose(saved['target_probabilities'].sum(1),1,atol=1e-6)
        assert np.array_equal(saved['target_predictions'],saved['target_probabilities'].argmax(1))
        assert hashlib.sha256(saved['source_original_indices'].tobytes()).hexdigest()==d['source_index_sha256']
checked=0
for folder,source,target,imb,meta in [('gain_audit_results','acm','dblp',10,'source_prior_probe.json'),
                                     ('gain_reverse_results','dblp','acm',20,'prior_results.json')]:
    y=np.load(ROOT/'cache'/f'{target}_y.npy')
    report=json.loads((ROOT/folder/meta).read_text(encoding='utf8'))
    assert report['target_prior_used'] is False
    for r in report['runs']:
        if folder=='gain_reverse_results' and r['mode']!='source_prior':continue
        setting=r['setting'] if 'setting' in r else r['variant'];seed=r.get('seed',200)
        stem=f'{source}_to_{target}_if{imb}_seed{seed}_{setting}'
        d=json.loads((ROOT/folder/(stem+'.json')).read_text(encoding='utf8'))
        raw=np.load(ROOT/folder/(stem+'_predictions.npz'))['target_probabilities']
        n=np.array(d['source_counts']);expected=(np.log(np.clip(raw,1e-30,1))-np.log(n/n.sum())).argmax(1)
        pred=np.load(ROOT/folder/(stem+'_prior_predictions.npz'))['target_predictions']
        assert np.array_equal(expected,pred)
        cm=np.bincount(y*6+pred,minlength=36).reshape(6,6)
        metric=(2*np.diag(cm)/(cm.sum(0)+cm.sum(1))).mean()*100
        field='corrected_macro_f1' if 'corrected_macro_f1' in r else 'macro_f1'
        assert abs(metric-r[field])<1e-10
        checked+=1
assert checked==24
files=['run_experiment.py','visualize_run.py','run_gain_audit.py','run_gain_controls.py',
       'analyze_gain_embeddings.py','summarize_gain_audit.py','probe_source_prior.py',
       'run_gain_reverse.py','summarize_gain_reverse.py','verify_gain_artifacts.py','test_core.py']
manifest=dict(date='2026-11-04',parent_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
    full_training_runs=counts,training_epochs=200,forward_seeds=[200,201,202],reverse_seeds=[200],
    posthoc_source_prior_alpha=1,target_true_prior_used=False,posthoc_runs_verified=checked,
    checkpoints='local only; ignored by Git; main metrics/plots can be verified without checkpoints',
    incomplete_attempts_not_counted=['initial parallel null200/null201','extra tail050200 runtime attempt'],
    smoke_test_not_counted='2-epoch eta0 runtime check',
    code_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files})
(ROOT/'gain_audit_results/batch_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
print('Verified 24 complete training runs, probability files, charts, local checkpoints and 24 fixed-prior evaluations.')
