"""Exploratory mechanism controls. Rules use source labels/features only.

All settings predeclared for seeds 200/201/202, fixed final epoch, no target
selection. Controls are not a confirmed new method or an independent test set.
"""
import argparse,concurrent.futures,hashlib,json,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SETTINGS=['null','adjacency','shuffled','tail025','tail050']

def execute(setting,seed):
    import numpy as np
    import torch
    import run_experiment as exp
    original_build=exp.build_hypergraph
    original_model=exp.Model
    x,a,y=exp.load_domain('acm')
    _,_,y,_=exp.subsample_source(x,a,y,10,seed)
    counts=np.bincount(y)
    mask=counts[y]<counts.mean()
    def build(x,a,y,variant,k=5):
        if setting=='adjacency':
            h,stats=original_build(x,a,y,'baseline',k)
        elif setting=='shuffled':
            permutation=np.random.default_rng(seed+77123).permutation(len(y))
            h,stats=original_build(x[permutation],a,y,'generator',k)
            stats['feature_permutation_sha256']=hashlib.sha256(permutation.tobytes()).hexdigest()
        else:
            h,stats=original_build(x,a,y,'generator',k)
        stats['control']=setting
        return h,stats
    class GatedModel(original_model):
        def encode(self,x,local,global_p,h=None,eta=.25):
            if h is not None and setting in ['tail025','tail050']:
                assert x.shape[0]==len(mask)
                eta=torch.as_tensor(mask[:,None],dtype=torch.float32,device=x.device)*eta
            return super().encode(x,local,global_p,h,eta)
    exp.build_hypergraph=build
    exp.Model=GatedModel
    eta=0. if setting=='null' else (.5 if setting=='tail050' else .25)
    sys.argv=[str(ROOT/'run_experiment.py'),'--source','acm','--target','dblp',
              '--ifs','10','--seeds',str(seed),'--variants',setting,'--eta',str(eta),
              '--epochs','200','--threads','2','--save-analysis','--output','gain_audit_results']
    exp.main()
    path=ROOT/'gain_audit_results'/f'acm_to_dblp_if10_seed{seed}_{setting}.json'
    result=json.loads(path.read_text(encoding='utf8'))
    result['control_code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result['control_rule']={
        'null':'generator branch evaluated with eta=0; preserves its extra dropout random draws',
        'adjacency':'binary original-edge hypergraph only plus singleton coverage; no KNN groups',
        'shuffled':'KNN based on locally permuted source feature rows; original adjacency unchanged',
        'tail025':'eta=.25 only for source nodes with class count below mean; eta=0 for other source nodes',
        'tail050':'eta=.5 only for source nodes with class count below mean; eta=0 for other source nodes'}[setting]
    result['exploratory']=True
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')

def launch(job):
    setting,seed=job
    out=ROOT/'gain_audit_results'
    with (out/f'control_{setting}_seed{seed}.log').open('w',encoding='utf8') as log:
        result=subprocess.run([sys.executable,'-X','utf8',__file__,'--setting',setting,'--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'{job} failed')
    return job

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--setting',choices=SETTINGS);ap.add_argument('--seed',type=int,default=200)
    args=ap.parse_args()
    if args.setting:execute(args.setting,args.seed)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            jobs=[(setting,seed) for setting in SETTINGS for seed in [200,201,202]]
            for f in concurrent.futures.as_completed([pool.submit(launch,job) for job in jobs]):print('COMPLETE',f.result(),flush=True)
