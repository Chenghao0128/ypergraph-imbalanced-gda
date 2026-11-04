"""Four matched conditions on a semantically aligned WebKB label space."""
import argparse,sys,json,hashlib
import numpy as np
from run_transfer import ROOT,load as raw_load,e

def load_aligned(name):
    x,a,_=raw_load(name)
    return x,a,np.load(ROOT/'prepared_aligned'/f'{name}_y.npy')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--target',required=True)
    ap.add_argument('--variant',choices=['baseline','generator','shuffled','null']);args=ap.parse_args()
    assert args.source.startswith('webkb_') and args.target.startswith('webkb_')
    original=e.build_hypergraph
    def build(x,a,y,variant,k=5):
        if variant=='shuffled':
            permutation=np.random.default_rng(200+77123).permutation(len(y))
            h,stats=original(x[permutation],a,y,'generator',k)
            stats['feature_permutation_sha256']=hashlib.sha256(permutation.tobytes()).hexdigest();return h,stats
        return original(x,a,y,'generator' if variant=='null' else variant,k)
    e.ROOT=ROOT;e.load_domain=load_aligned;e.build_hypergraph=build
    variants=[args.variant] if args.variant else ['baseline','generator','shuffled','null']
    groups=[([v for v in variants if v!='null'],'.25'),([v for v in variants if v=='null'],'0')]
    for group,eta in groups:
        if not group:continue
        sys.argv=[__file__,'--source',args.source,'--target',args.target,'--ifs','0','--seeds','200','--variants',*group,
            '--eta',eta,'--epochs','200','--threads','2','--save-analysis','--output','results_webkb_aligned']
        e.main()
    for variant in variants:
        path=ROOT/'results_webkb_aligned'/f'{args.source}_to_{args.target}_if0_seed200_{variant}.json'
        d=json.loads(path.read_text(encoding='utf8'));d['adapter_code_sha256']=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest()
        d['label_alignment_sha256']=hashlib.sha256((ROOT/'webkb_label_alignment.json').read_bytes()).hexdigest()
        d['label_names']=['course','faculty','project','staff','student']
        path.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
