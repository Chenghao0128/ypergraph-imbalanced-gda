"""Predeclared corrected-recipe replication: 3 seeds x baseline/generator."""
from pathlib import Path
import subprocess,sys,concurrent.futures
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'gain_audit_results';OUT.mkdir(exist_ok=True)
def run(seed):
    with (OUT/f'seed{seed}.log').open('w',encoding='utf8') as log:
        r=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'run_experiment.py'),
            '--source','acm','--target','dblp','--ifs','10','--seeds',str(seed),
            '--variants','baseline','generator','--epochs','200','--threads','2',
            '--save-analysis','--output','gain_audit_results'],stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError(f'seed{seed} failed; see log')
    return seed
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run,s) for s in [200,201,202]]):
            print('COMPLETE',f.result(),flush=True)
