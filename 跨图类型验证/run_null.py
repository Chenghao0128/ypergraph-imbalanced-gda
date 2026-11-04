"""E08-motivated zero-fusion control, same extra dropout draws as hypergraph."""
import sys,argparse,json,hashlib
from pathlib import Path
from run_transfer import ROOT,load,e

ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--target',required=True);args=ap.parse_args()
assert not args.source.startswith('webkb_') and not args.target.startswith('webkb_'),'Use run_aligned_webkb.py for canonical label semantics'
imb=0 if args.source.startswith('webkb_') else 10
assert args.source.split('_')[0]==args.target.split('_')[0]
original=e.build_hypergraph
e.build_hypergraph=lambda x,a,y,variant,k=5:original(x,a,y,'generator',k)
e.ROOT=ROOT;e.load_domain=load
sys.argv=[__file__,'--source',args.source,'--target',args.target,'--ifs',str(imb),'--seeds','200',
    '--variants','null','--eta','0','--epochs','200','--threads','2','--save-analysis','--output','results']
e.main()
path=ROOT/'results'/f'{args.source}_to_{args.target}_if{imb}_seed200_null.json'
d=json.loads(path.read_text(encoding='utf8'));d['adapter_code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
d['data_audit_sha256']=hashlib.sha256((ROOT/'data_audit.json').read_bytes()).hexdigest();d['control']='generator structure, eta=0, extra branch random draws retained'
path.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
