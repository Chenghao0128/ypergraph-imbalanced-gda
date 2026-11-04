"""All directions get a zero-fusion control, not selected by target scores."""
import json,subprocess,sys
from run_batch import ROOT,PAIRS

out=ROOT/'logs';out.mkdir(exist_ok=True)
(ROOT/'supplement_protocol.json').write_text(json.dumps(dict(date='2026-11-05',pairs=PAIRS,variant='null',
    seed=200,epochs=200,eta=0,reason='E08 established extra branch random draws as a confound; all E09 directions controlled'),indent=2),encoding='utf8')
for s,t in PAIRS:
    if s.startswith('webkb_'):continue  # these controls run with canonical labels in run_aligned_batch.py
    imb=0 if s.startswith('webkb_') else 10
    if (ROOT/'results'/f'{s}_to_{t}_if{imb}_seed200_null.json').exists():continue
    with (out/f'{s}_to_{t}_null.log').open('w',encoding='utf8') as log:
        r=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'run_null.py'),'--source',s,'--target',t],stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError(f'{s}->{t} null failed')
    print('COMPLETE null',s,t,flush=True)
