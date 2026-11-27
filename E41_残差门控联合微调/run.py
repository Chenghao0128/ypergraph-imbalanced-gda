"""Paired 50-epoch continuation: original ImGDA loss vs joint residual-hypergraph loss."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,random
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent;E40=next(ROOT.parent.glob('E40_*'))
spec=importlib.util.spec_from_file_location('e40run',E40/'run.py');e40=importlib.util.module_from_spec(spec);spec.loader.exec_module(e40);m=e40.rp.base.m
torch.set_num_threads(4)
TASKS=['twitch_es_to_twitch_de','airport_usa_to_airport_europe'];VARIANTS=['continue_baseline','joint_residual']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run(task,seed,variant):
    out=ROOT/task/f'{variant}_seed{seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'outputs.npz').exists():print('ALREADY_COMPLETE',task,seed,variant,flush=True);return
    random.seed(4100+seed);np.random.seed(4100+seed);torch.manual_seed(4100+seed)
    p,s,t,g,enc,clf,initial=e40.load(task,seed)
    for module in (enc,clf):
        for v in module.parameters():v.requires_grad_(True)
    spool=e40.pool(s['x'],out/'source_pool_top10.npz');tpool=e40.pool(t['x'],out/'target_pool_top10.npz');sb=e40.operator(s['edges'],len(s['y']),spool,False,out/'source_binary_B.npz');sh=e40.operator(s['edges'],len(s['y']),spool,True,out/'source_top5_B.npz');tb=e40.operator(t['edges'],len(t['y']),tpool,False,out/'target_binary_B.npz');th=e40.operator(t['edges'],len(t['y']),tpool,True,out/'target_top5_B.npz')
    enc.eval();clf.eval()
    with torch.no_grad():sb0=e40.representation(enc,sb,'source');sh0=e40.representation(enc,sh,'source');tb0=e40.representation(enc,tb,'target');th0=e40.representation(enc,th,'target');sf,_,_=e40.node_features(sb0,sh0,clf,s['edges']);tf,_,_=e40.node_features(tb0,th0,clf,t['edges'])
    train,cal=e40.split(s['y'].numpy(),seed);mean=sf[train].mean(0);std=sf[train].std(0).clamp_min(1e-6);sf=((sf-mean)/std).detach();tf=((tf-mean)/std).detach();gate=e40.NodeGate(sf.shape[1])
    params=list(enc.parameters())+list(clf.parameters())+(list(gate.parameters()) if variant=='joint_residual' else []);opt=torch.optim.Adam(params,lr=.01,weight_decay=.001);source=m.source_data(g,dict(edges=s['global_edges'],norm=s['global_norm']));anchors=[m.sampling_anchor_nodes(source,200,v) for v in (False,True)];history=[]
    for epoch in range(1,51):
        enc.train();clf.train();gate.train();opt.zero_grad()
        if variant=='continue_baseline':
            ls,lt,gs,gt=m.encode_views(enc,clf,g,200+epoch,'baseline');ce=F.cross_entropy(clf(gs),s['y']);cb=m.cross_branch_prototype_contrastive_loss(*anchors,ls,gs,s['y'],s['full_counts'],.5);cd=m.cross_domain_contrastive_loss(*anchors,ls,gs,lt+gt,s['y']);loss=ce+cb+cd;gm=torch.tensor(0.)
        else:
            ls=enc(g['source_x'],g['source_edges'],'source',False,'cpu',use_ppmi=False);lt=enc(g['target_x'],g['target_edges'],'target',False,'cpu',use_ppmi=False);sbz=e40.representation(enc,sb,'source');shz=e40.representation(enc,sh,'source');tbz=e40.representation(enc,tb,'target');thz=e40.representation(enc,th,'target');sg=gate(sf);tg=gate(tf);sr=sbz+sg[:,None]*(shz-sbz);tr=tbz+tg[:,None]*(thz-tbz);ce=F.cross_entropy(clf(sr),s['y']);cb=m.cross_branch_prototype_contrastive_loss(*anchors,ls,sr,s['y'],s['full_counts'],.5);cd=m.cross_domain_contrastive_loss(*anchors,ls,sr,lt+tr,s['y']);loss=ce+cb+cd;gm=tg.mean()
        assert torch.isfinite(loss);loss.backward();opt.step();history.append(dict(epoch=epoch,loss=float(loss.detach()),ce=float(ce.detach()),cb=float(cb.detach()),cd=float(cd.detach()),target_gate_mean=float(gm.detach())))
        if epoch%10==0:print('TRAIN',task,seed,variant,epoch,round(float(loss),4),flush=True)
        if epoch in (25,50):torch.save(dict(encoder=enc.state_dict(),classifier=clf.state_dict(),gate=gate.state_dict(),optimizer=opt.state_dict(),epoch=epoch,history=history,initial_hash=initial),out/f'checkpoint_{epoch:04d}.pt')
    enc.eval();clf.eval();gate.eval()
    with torch.no_grad():glob=clf(enc(g['target_x'],g['target_edges'],'target',False,'cpu'));bz=e40.representation(enc,tb,'target');hz=e40.representation(enc,th,'target');binary=clf(bz);top5=clf(hz);tg=gate(tf);residual=clf(bz+tg[:,None]*(hz-bz))
    np.savez_compressed(out/'outputs.npz',target_y=t['y'].numpy(),source_counts=torch.bincount(s['y']).numpy(),global_logits=glob.numpy(),binary=binary.numpy(),top5=top5.numpy(),residual=residual.numpy(),target_gate=tg.numpy())
    identity=dict(task=task,seed=seed,variant=variant,epochs=50,initial_hash=initial,source_indices_sha256=m.tensor_hash(s['indices']),loss='CE+CB+CD original continuation' if variant=='continue_baseline' else 'CE+CB+CD on binary+node-gated Top5 residual source/target representations',target_labels_usage='final evaluation only',run_sha256=sha(__file__))
    (out/'protocol.json').write_text(json.dumps(identity,indent=2),encoding='utf-8');(out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8');print('COMPLETE',task,seed,variant,flush=True)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--task',choices=TASKS,required=True);a.add_argument('--seed',type=int,choices=[0,1,2],required=True);a.add_argument('--variant',choices=VARIANTS,required=True);x=a.parse_args();run(x.task,x.seed,x.variant)
