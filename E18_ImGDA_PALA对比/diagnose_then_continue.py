from pathlib import Path
import os,sys,subprocess,json
R=Path(__file__).resolve().parent;O=R/'smoke_diagnostic';O.mkdir(exist_ok=True)
env=os.environ.copy();env['E18_OUTPUT']=str(O/'PALA');env['E18_NUM_CLASSES']='5'
with (O/'PALA.log').open('w',encoding='utf8') as f:
 p=subprocess.run([sys.executable,'-X','utf8','-u',str(R/'runtime_diagnostic/PALA/cpu_entry.py'),'--device','cpu','--source','ACMv9','--target','Citationv1','--imbalance_factor','20','--epochs','1','--times','1'],cwd=R/'runtime_diagnostic/PALA',env=env,stdout=f,stderr=subprocess.STDOUT)
(O/'status.json').write_text(json.dumps(dict(returncode=p.returncode,scope='diagnostic only')))
subprocess.run([sys.executable,'-X','utf8','-u',str(R/'run_imgda_then_hypergraph.py')],check=True)
