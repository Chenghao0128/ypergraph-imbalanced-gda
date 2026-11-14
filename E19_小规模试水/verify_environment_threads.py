import torch,argparse,json,sys
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--threads',type=int,required=True);args=ap.parse_args();torch.set_num_threads(args.threads);records=[]
for n,d in [(4,8),(100,512),(200,512)]:
 for repeat in range(3):
  x=torch.ones(n,d);p=torch.ones(d);summed=x.sum(1);a=torch.einsum('nd,md->nm',x,p[:,None]);b=x.sum(1,keepdim=True)*p[None,:]
  records.append(dict(n=n,d=d,repeat=repeat,sum_correct=bool((summed==d).all()),einsum_correct=bool((a==d).all()),broadcast_correct=bool((b==d).all()),observed_sum_head=summed.tolist()[:3]))
w=torch.ones(512,2,requires_grad=True);out=torch.ones(100,512)@w;out.sum().backward()
d=dict(torch=torch.__version__,python=sys.version,threads_requested=args.threads,threads_reported=torch.get_num_threads(),matrix_multiply_correct=bool((out==512).all()),gradient_correct=bool((w.grad==100).all()),records=records)
p=Path(__file__).with_name('thread_check_'+torch.__version__.replace('+','_')+'_'+str(args.threads)+'.json');p.write_text(json.dumps(d,indent=2));print('SAVED',p.name,'all_pass',all(q['sum_correct'] and q['einsum_correct'] and q['broadcast_correct'] for q in records),'mm',d['matrix_multiply_correct'],'grad',d['gradient_correct'])
