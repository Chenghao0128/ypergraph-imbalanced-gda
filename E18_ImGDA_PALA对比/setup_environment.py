from pathlib import Path
import requests,zipfile,io,subprocess,sys,json
R=Path(__file__).resolve().parent;E=R/'python311';E.mkdir(exist_ok=True)
def run(args):
 print('STEP',args,flush=True);subprocess.run(args,check=True,cwd=R)
if not (E/'python.exe').exists():
 q=requests.get('https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip',timeout=120);q.raise_for_status();zipfile.ZipFile(io.BytesIO(q.content)).extractall(E)
(E/'python311._pth').write_text('python311.zip\n.\nLib/site-packages\nimport site\n',encoding='utf8')
PY=str(E/'python.exe')
if not (E/'Lib/site-packages/pip').exists():
 q=requests.get('https://bootstrap.pypa.io/get-pip.py',timeout=60);q.raise_for_status();(R/'get-pip.py').write_bytes(q.content);run([PY,str(R/'get-pip.py'),'--no-warn-script-location'])
run([PY,'-m','pip','install','--no-warn-script-location','torch==2.4.0','--index-url','https://download.pytorch.org/whl/cpu'])
run([PY,'-m','pip','install','--no-warn-script-location','numpy==1.26.4','scipy==1.14.1','scikit-learn==1.5.2','matplotlib==3.9.2','torch-geometric==2.6.1','tqdm==4.66.4'])
run([PY,'-m','pip','install','--no-warn-script-location','torch_scatter==2.1.2','--only-binary=:all:','-f','https://data.pyg.org/whl/torch-2.4.0+cpu.html'])
run([PY,'-c',"import torch,torch_geometric,torch_scatter,numpy;print(torch.__version__,torch_geometric.__version__,torch_scatter.__version__,numpy.__version__)"])
(R/'environment_ready.json').write_text(json.dumps(dict(python=PY,status='imports_passed')),encoding='utf8')
run([PY,str(R/'prepare_runtime.py')])
run([PY,str(R/'run_author_pilot.py')])
