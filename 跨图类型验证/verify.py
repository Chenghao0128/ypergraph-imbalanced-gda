"""Read-only evidence audit; writes a compact verification manifest."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score,balanced_accuracy_score
from run_batch import ROOT,PAIRS

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
core=ROOT.parent/'UDAGCN_超图实验'/'run_experiment.py'
base=subprocess.check_output(['git','show','886e6eb:UDAGCN_超图实验/run_experiment.py'],cwd=ROOT.parent)
assert core.read_bytes().replace(b'\r\n',b'\n')==base.replace(b'\r\n',b'\n')
report=json.loads((ROOT/'summary/metrics.json').read_text(encoding='utf8'))
assert len(report['rows'])==112 and len(report['linear_probe'])==14
files=[]
for s,t in PAIRS:
    web=s.startswith('webkb_');folder=ROOT/('results_webkb_aligned' if web else 'results')
    y=np.load(ROOT/('prepared_aligned' if web else 'prepared')/(t+'_y.npy'))
    ids=[];parameters=[]
    for v in ['baseline','null','generator','shuffled']:
        stem=f'{s}_to_{t}_if{0 if web else 10}_seed200_{v}'
        p=folder/(stem+'.json');d=json.loads(p.read_text(encoding='utf8'))
        assert d['training_code_sha256']==sha(core)
        z=np.load(folder/(stem+'_predictions.npz'));ids.append(z['source_original_indices'])
        parameters.append(d['parameter_count'])
        for mode in ['raw','prior']:
            pred=z['target_predictions'] if mode=='raw' else np.load(folder/(stem+'_prior_predictions.npz'))['target_predictions']
            row=next(r for r in report['rows'] if (r['source'],r['target'],r['setting'],r['mode'])==(s,t,v,mode))
            assert abs(100*f1_score(y,pred,average='macro')-row['macro_f1'])<1e-10
            assert abs(100*balanced_accuracy_score(y,pred)-row['balanced_accuracy'])<1e-10
            assert (folder/(stem+('_prior' if mode=='prior' else '')+'.png')).exists()
        if web: assert d['label_alignment_sha256']==sha(ROOT/'webkb_label_alignment.json')
        else: assert d['data_audit_sha256']==sha(ROOT/'data_audit.json')
        files.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)))
    assert len(set(parameters))==1 and all(np.array_equal(ids[0],i) for i in ids)
    linear=np.load(ROOT/'summary'/f'{s}_to_{t}_linear_predictions.npz')
    assert np.array_equal(ids[0],linear['source_original_indices'])
    assert abs(100*f1_score(y,linear['target_predictions'],average='macro')-report['linear_probe'][s+'->'+t]['macro_f1'])<1e-10
    assert (ROOT/'summary'/f'{s}_to_{t}_linear.png').exists()
excluded=json.loads((ROOT/'excluded_webkb_trials.json').read_text(encoding='utf8'))
assert len(excluded)==18
for item in excluded: assert sha(ROOT/'results'/item['path'])==item['sha256']
audit=json.loads((ROOT/'label_semantics_audit.json').read_text(encoding='utf8'))
assert sum(v['exact_matches'] for v in audit['domains'].values())==617
assert all(v['unmatched']==v['ambiguous']==0 for v in audit['domains'].values())
manifest=dict(valid_training_runs=len(files),verified_evaluations=112,linear_probes=14,
    excluded_trials_preserved=18,webkb_exact_semantic_matches=617,
    training_core_unchanged_from='886e6eb',training_core_sha256=sha(core),files=files)
(ROOT/'summary/verification.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
print('PASS: 56 trainings, 112 evaluations, 14 probes; 18 excluded files preserved; 617 semantic matches; core unchanged.')
