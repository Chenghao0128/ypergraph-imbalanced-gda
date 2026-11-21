from pathlib import Path
import sys,subprocess,json,time
R=Path(__file__).resolve().parent
expected=[R/'results'/(s+'_'+r)/'result.json' for s in ['baseline','top5','semantic'] for r in ['source','full']]
while not all(p.exists() for p in expected):
 failures=[]
 for p in expected:
  folder=p.parent
  if not p.exists() and folder.exists() and list(folder.glob('failure_attempt*.json')) and not (folder/'run.lock').exists():failures.append(str(folder))
 if failures:raise RuntimeError('Worker failure: '+str(failures))
 time.sleep(10)
for script in ['gradient_audit.py','summarize.py']:
 with (R/(script.removesuffix('.py')+'.log')).open('w',encoding='utf8') as stream:
  status=subprocess.run([sys.executable,'-X','utf8','-u',str(R/script)],stdout=stream,stderr=subprocess.STDOUT)
 if status.returncode:raise RuntimeError(script+' failed; see log, do not rerun training')
print('All six runs and automatic postprocessing finished; visual review and final record still required.',flush=True)
