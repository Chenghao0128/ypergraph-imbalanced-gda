from pathlib import Path
import sys,json,hashlib
import numpy as np
import scipy.sparse as sp
ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'跨图类型验证'
sys.path.insert(0,str(ROOT.parent/'UDAGCN_超图实验'))
import run_experiment as e
e.ROOT=DATA
PAIRS=[('airport_usa','airport_brazil'),('webkb_texas','webkb_wisconsin'),('twitch_es','twitch_pt')]
LOSSES=['source','adversarial','entropy','full']
VARIANTS=['null','generator']
SEED=200
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name):
    p=DATA/'prepared'
    q=DATA/('prepared_aligned' if name.startswith('webkb_') else 'prepared')
    return sp.load_npz(p/f'{name}_x.npz'),sp.load_npz(p/f'{name}_a.npz'),np.load(q/f'{name}_y.npy')
def sample(name):
    x,a,y=load(name)
    return e.subsample_source(x,a,y,0 if name.startswith('webkb_') else 10,SEED)
def old_file(s,t,v,suffix='.json'):
    folder=DATA/('results_webkb_aligned' if s.startswith('webkb_') else 'results')
    return folder/f'{s}_to_{t}_if{0 if s.startswith("webkb_") else 10}_seed200_{v}{suffix}'
def dump(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
