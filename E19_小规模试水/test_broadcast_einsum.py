import torch,json
from pathlib import Path
torch.set_num_threads(2);torch.manual_seed(0)
x=torch.nn.functional.normalize(torch.randn(100,512),dim=1);p=torch.randn(512)
a=torch.einsum('nd,md->nm',x,p.unsqueeze(1));b=x.sum(1,keepdim=True)*p.unsqueeze(0)
d=dict(torch=torch.__version__,einsum_finite=bool(torch.isfinite(a).all()),reference_finite=bool(torch.isfinite(b).all()),reference_max=float(b.abs().max()),einsum_max=float(a.abs().max()),max_error=float((a-b).abs().max()))
print(d);Path(__file__).with_name('broadcast_einsum_check.json').write_text(json.dumps(d,indent=2))
