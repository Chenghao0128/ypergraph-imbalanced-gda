from pathlib import Path
import subprocess,sys,os,json
R=Path(__file__).resolve().parent;O=R/'smoke_v3';O.mkdir(exist_ok=True)
subprocess.run([sys.executable,str(R/'test_log_reduction.py')],check=True)
env=os.environ.copy();env['E18_OUTPUT']=str(O/'PALA');env['E18_NUM_CLASSES']='5'
with (O/'PALA.log').open('w',encoding='utf8') as f:
 p=subprocess.run([sys.executable,'-X','utf8','-u',str(R/'runtime_v3/PALA/cpu_entry.py'),'--device','cpu','--source','ACMv9','--target','Citationv1','--imbalance_factor','20','--epochs','2','--times','1'],cwd=R/'runtime_v3/PALA',env=env,stdout=f,stderr=subprocess.STDOUT)
(O/'PALA_status.json').write_text(json.dumps(dict(returncode=p.returncode,epochs=2,scope='smoke only, algebraically equivalent log-domain prototype reduction')))
if p.returncode:raise RuntimeError('PALA stable smoke failed; keep evidence')
subprocess.run([sys.executable,str(R/'run_initial_author_comparison_v3.py')],check=True)
