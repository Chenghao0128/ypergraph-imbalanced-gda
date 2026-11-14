import torch,json,math
from pathlib import Path
torch.set_num_threads(1);cases=[]
for n,d in [(4,8),(100,512),(200,512)]:
 x=torch.ones(n,d);p=torch.ones(d);a=torch.einsum('nd,md->nm',x,p[:,None]);b=x.sum(1,keepdim=True)*p[None,:]
 cases.append(dict(shape=[n,d],expected=d,einsum_float=float(a[0,0]),broadcast_float=float(b[0,0]),einsum_list=a.tolist()[0][:3],broadcast_list=b.tolist()[0][:3],p_head=p.tolist()[:3],sum_head=x.sum(1).tolist()[:3],einsum_shape=list(a.shape),broadcast_shape=list(b.shape)))
print(json.dumps(cases,indent=2));Path(__file__).with_name('exact_broadcast_singlethread_check.json').write_text(json.dumps(cases,indent=2))
