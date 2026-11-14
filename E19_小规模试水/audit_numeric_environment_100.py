import torch,math,json
from pathlib import Path
torch.set_num_threads(2);torch.manual_seed(0)
d={'torch':torch.__version__,'tests':[]}
for size in [8,512]:
 x=torch.randn(100,size);v=x[0].tolist();xn=torch.nn.functional.normalize(x,dim=1);vv=xn[0].tolist();p=torch.randn(size)
 a=torch.einsum('nd,md->nm',xn,p.unsqueeze(1));b=xn.sum(1,keepdim=True)*p.unsqueeze(0)
 expected=sum(vv)*p[0].item()
 d['tests'].append(dict(size=size,input_max=float(x.abs().max()),prototype_max=float(p.abs().max()),python_input_norm=math.sqrt(sum(q*q for q in v)),torch_input_norm=float(x[0].norm()),python_normalized_norm=math.sqrt(sum(q*q for q in vv)),torch_normalized_norm=float(xn[0].norm()),python_normalized_sum=sum(vv),torch_normalized_sum=float(xn[0].sum()),broadcast_expected=expected,einsum_value=float(a[0,0]),expanded_value=float(b[0,0]),all_ones_sum=float(torch.ones(size).sum())))
print(json.dumps(d,indent=2));Path(__file__).with_name('numeric_environment_100rows_check.json').write_text(json.dumps(d,indent=2))
