"""Fixed E08 recipe on E09 families; never combine unrelated feature spaces."""
from pathlib import Path
import sys,numpy as np,scipy.sparse as sp
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'UDAGCN_超图实验'))
import run_experiment as e

def load(name):
    p=ROOT/'prepared'
    return sp.load_npz(p/f'{name}_x.npz'),sp.load_npz(p/f'{name}_a.npz'),np.load(p/f'{name}_y.npy')
if __name__=='__main__':
    import argparse,hashlib,json
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--target',required=True)
    args=ap.parse_args()
    if args.source.startswith('webkb_') or args.target.startswith('webkb_'):
        raise ValueError('Raw WebKB numeric labels differ by domain; use run_aligned_webkb.py.')
    imbalance=0 if args.source.startswith('webkb_') else 10
    assert args.source.split('_')[0]==args.target.split('_')[0]
    source,target=load(args.source),load(args.target)
    assert source[0].shape[1]==target[0].shape[1] and np.array_equal(np.unique(source[2]),np.unique(target[2]))
    original=e.build_hypergraph
    def build(x,a,y,variant,k=5):
        if variant=='shuffled':
            permutation=np.random.default_rng(200+77123).permutation(len(y))
            h,stats=original(x[permutation],a,y,'generator',k)
            stats['feature_permutation_sha256']=hashlib.sha256(permutation.tobytes()).hexdigest();return h,stats
        return original(x,a,y,variant,k)
    e.ROOT=ROOT;e.load_domain=load;e.build_hypergraph=build
    (ROOT/'cache').mkdir(exist_ok=True)
    sys.argv=[__file__,'--source',args.source,'--target',args.target,'--ifs',str(imbalance),'--seeds','200',
        '--variants','baseline','generator','shuffled','--epochs','200','--threads','2','--save-analysis','--output','results']
    e.main()
    for variant in ['baseline','generator','shuffled']:
        path=ROOT/'results'/f'{args.source}_to_{args.target}_if{imbalance}_seed200_{variant}.json'
        d=json.loads(path.read_text(encoding='utf8'));d['adapter_code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        d['data_audit_sha256']=hashlib.sha256((ROOT/'data_audit.json').read_bytes()).hexdigest()
        path.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
