from pathlib import Path
import os,sys,subprocess,json,time
R=Path(__file__).resolve().parent;O=R/'short_singlethread10';O.mkdir(exist_ok=True)
for m in ['PALA','ImGDA']:
 env=os.environ.copy();env['E18_OUTPUT']=str(O/m);env['E18_NUM_CLASSES']='5';start=time.time()
 with (O/(m+'.log')).open('w',encoding='utf8') as f:
  p=subprocess.run([sys.executable,'-X','utf8','-u',str(R/'runtime_singlethread'/m/'cpu_entry.py'),'--device','cpu','--source','ACMv9','--target','Citationv1','--imbalance_factor','20','--epochs','10','--times','1'],cwd=R/'runtime_singlethread'/m,env=env,stdout=f,stderr=subprocess.STDOUT)
 d=dict(method=m,returncode=p.returncode,epochs=10,seconds=time.time()-start,scope='fixed10 single-seed bounded feasibility; no paper ranking',pala_original_loss_restored=True)
 (O/(m+'_status.json')).write_text(json.dumps(d,indent=2));print(d,flush=True)
