"""One-seed reverse-direction check of fixed E08 rules, not tuning."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import run_experiment as e

ROOT=Path(__file__).resolve().parent
original=e.build_hypergraph
def build(x,a,y,variant,k=5):
    if variant=='shuffled':
        permutation=np.random.default_rng(200+77123).permutation(len(y))
        h,stats=original(x[permutation],a,y,'generator',k)
        stats['control']='shuffled';stats['feature_permutation_sha256']=hashlib.sha256(permutation.tobytes()).hexdigest()
        return h,stats
    return original(x,a,y,variant,k)
e.build_hypergraph=build
sys.argv=[__file__,'--source','dblp','--target','acm','--ifs','20','--seeds','200',
          '--variants','baseline','generator','shuffled','--epochs','200','--threads','2',
          '--save-analysis','--output','gain_reverse_results']
e.main()
for variant in ['baseline','generator','shuffled']:
    p=ROOT/'gain_reverse_results'/f'dblp_to_acm_if20_seed200_{variant}.json'
    d=json.loads(p.read_text(encoding='utf8'));d['reverse_check']='Single seed200, rules fixed from forward E08 exploration; not an independent dataset or stability proof'
    d['control_code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
