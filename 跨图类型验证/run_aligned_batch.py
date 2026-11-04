import itertools,sys,subprocess,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
pairs=list(itertools.permutations(['webkb_cornell','webkb_texas','webkb_wisconsin'],2))
(ROOT/'aligned_protocol.json').write_text(json.dumps(dict(date='2026-11-05',pairs=pairs,variants=['baseline','generator','shuffled','null'],
    source_distribution='natural full graph',seed=200,epochs=200,reason='released numeric labels differ semantically by university; canonicalization from original named data',
    excluded='18 unaligned WebKB trials under results/ are not valid closed-set GDA comparisons'),indent=2),encoding='utf8')
logs=ROOT/'logs';logs.mkdir(exist_ok=True)
for s,t in pairs:
    if all((ROOT/'results_webkb_aligned'/f'{s}_to_{t}_if0_seed200_{v}.json').exists() for v in ['baseline','generator','shuffled','null']):continue
    with (logs/f'{s}_to_{t}_aligned.log').open('w',encoding='utf8') as log:
        r=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'run_aligned_webkb.py'),'--source',s,'--target',t],stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError(f'{s}->{t} failed')
    print('COMPLETE aligned',s,t,flush=True)
