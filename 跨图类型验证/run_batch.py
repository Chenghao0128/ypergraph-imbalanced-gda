"""Sequential jobs to fit laptop RAM; all predeclared directions, one seed."""
import itertools,subprocess,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PAIRS=list(itertools.permutations(['airport_brazil','airport_europe','airport_usa'],2))+list(itertools.permutations(['webkb_cornell','webkb_texas','webkb_wisconsin'],2))+[('twitch_pt','twitch_es'),('twitch_es','twitch_pt')]
if __name__=='__main__':
    logs=ROOT/'logs';logs.mkdir(exist_ok=True)
    (ROOT/'planned_protocol.json').write_text(json.dumps(dict(date='2026-11-05',pairs=PAIRS,seed=200,epochs=200,requested_if={'Airport':10,'Twitch':10,'WebKB':0},
        variants=['baseline','generator','shuffled'],source_prior_alpha=1,selection='fixed final epoch, no target-label tuning'),indent=2),encoding='utf8')
    for s,t in PAIRS:
        if s.startswith('webkb_'):continue  # canonical-label runs belong in run_aligned_batch.py
        imb=0 if s.startswith('webkb_') else 10
        if all((ROOT/'results'/f'{s}_to_{t}_if{imb}_seed200_{v}.json').exists() for v in ['baseline','generator','shuffled']):continue
        with (logs/f'{s}_to_{t}.log').open('w',encoding='utf8') as log:
            result=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'run_transfer.py'),'--source',s,'--target',t],stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'{s}->{t} failed; inspect log')
        print('COMPLETE',s,t,flush=True)
