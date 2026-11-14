import torch,io,runpy,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
torch.set_num_threads(2)
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
runpy.run_path(str(Path(__file__).with_name('main.py')),run_name='__main__')
