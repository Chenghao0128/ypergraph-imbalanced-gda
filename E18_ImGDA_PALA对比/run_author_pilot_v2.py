from pathlib import Path
import subprocess,sys,os,json
R=Path(__file__).resolve().parent;O=R/'smoke_v2';O.mkdir(exist_ok=True)
for method in ['ImGDA','PALA']:
 env=os.environ.copy();env['E18_OUTPUT']=str(O/method);env['E18_NUM_CLASSES']='5'
 with (O/(method+'.log')).open('w',encoding='utf8') as f:
  p=subprocess.run([sys.executable,str(R/'runtime'/method/'cpu_entry.py'),'--device','cpu','--source','ACMv9','--target','Citationv1','--imbalance_factor','20','--epochs','2','--times','1'],cwd=R/'runtime'/method,env=env,stdout=f,stderr=subprocess.STDOUT)
 (O/(method+'_status.json')).write_text(json.dumps(dict(returncode=p.returncode,epochs=2,scope='smoke only; not comparison result')),encoding='utf8')
 print(method,'smoke returncode',p.returncode,flush=True)

statuses=[json.loads((O/(m+'_status.json')).read_text()) for m in ['ImGDA','PALA']]
if all(x['returncode']==0 for x in statuses):subprocess.run([sys.executable,str(R/'run_initial_author_comparison.py')],check=True)
