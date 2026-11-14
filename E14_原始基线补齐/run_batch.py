import subprocess,sys,os,json
from pathlib import Path
R=Path(__file__).resolve().parent
old=R.parent/'超边与迁移诊断'
env=os.environ.copy();env['PYTHONPATH']=str(old)
for seed in [200,201,202]:
 env['E11_SEED']=str(seed)
 for s,t in json.loads((R/'protocol.json').read_text(encoding='utf8'))['pairs']:
  with (R/f'log_seed{seed}_{s}.txt').open('a',encoding='utf8') as f:
   subprocess.run([sys.executable,'-X','utf8',str(R/'train.py'),'--source',s,'--target',t],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)

subprocess.run([sys.executable,"-X","utf8",str(R/"summarize.py")],check=True)
