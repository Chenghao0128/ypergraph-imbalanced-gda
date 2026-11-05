import subprocess,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    subprocess.run([sys.executable,'-X','utf8',str(ROOT/'protocol.py')],check=True)
    PAIRS=json.loads((ROOT/'protocol.json').read_text(encoding='utf8'))['pairs']
    log=ROOT/'logs';log.mkdir(exist_ok=True)
    for s,t in PAIRS:
        with (log/f'{s}_to_{t}.log').open('a',encoding='utf8') as f:
            f.write('\n--- coordinator resume; completed JSON results are skipped ---\n');f.flush()
            r=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'train_diagnostic.py'),'--source',s,'--target',t],stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError(f'{s}->{t} failed; inspect log')
        print('PAIR COMPLETE',s,t,flush=True)
