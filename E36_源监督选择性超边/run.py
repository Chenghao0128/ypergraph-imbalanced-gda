"""Source-supervised selective hyperedges on fixed E35 checkpoints."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

ROOT=Path(__file__).resolve().parent
E34=next(ROOT.parent.glob('E34_*'))
E35=next(ROOT.parent.glob('E35_*'))
sys.path.insert(0,str(E35))
import replicate as rp

torch.set_num_threads(2)
TASK='twitch_es_to_twitch_de'
FEATURE_NAMES=['raw_cosine','global_cosine','local_cosine','global_mean_abs_difference','probability_dot','center_entropy','candidate_entropy','log_degree_difference','original_adjacency','mutual_top10']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def csr(x):
    x=x.coalesce()
    return sp.csr_matrix((x.values().numpy(),x.indices().numpy()),shape=x.shape)

def source_pool(x,path):
    if path.exists():
        return np.load(path)['pool']
    x=normalize(x)
    pool=[]
    for lo in range(0,x.shape[0],128):
        score=(x[lo:lo+128]@x.T).toarray()
        score[np.arange(len(score)),lo+np.arange(len(score))]=-np.inf
        pool.extend(np.argsort(-score,axis=1,kind='stable')[:,:10])
    pool=np.asarray(pool,dtype='int64')
    np.savez_compressed(path,pool=pool)
    return pool

def pair_features(x,global_z,local_z,logits,edges,pool):
    x=normalize(x)
    n,k=pool.shape
    rows=np.repeat(np.arange(n),k)
    cols=pool.ravel()
    raw=np.asarray(x[rows].multiply(x[cols]).sum(1)).ravel().astype('float32')
    gn=F.normalize(torch.from_numpy(global_z),dim=1).numpy()
    ln=F.normalize(torch.from_numpy(local_z),dim=1).numpy()
    probability=torch.softmax(torch.from_numpy(logits),dim=1).numpy()
    entropy=-(probability*np.log(np.clip(probability,1e-12,1))).sum(1)
    degree=np.bincount(edges[0].numpy(),minlength=n)
    adjacency=sp.csr_matrix((np.ones(edges.shape[1],dtype='int8'),(edges[0].numpy(),edges[1].numpy())),shape=(n,n))
    result=np.empty((n*k,len(FEATURE_NAMES)),dtype='float32')
    result[:,0]=raw
    batch=10000
    for lo in range(0,len(rows),batch):
        hi=min(lo+batch,len(rows));a=rows[lo:hi];b=cols[lo:hi]
        result[lo:hi,1]=(gn[a]*gn[b]).sum(1)
        result[lo:hi,2]=(ln[a]*ln[b]).sum(1)
        result[lo:hi,3]=np.abs(global_z[a]-global_z[b]).mean(1)
        result[lo:hi,4]=(probability[a]*probability[b]).sum(1)
    result[:,5]=entropy[rows]
    result[:,6]=entropy[cols]
    result[:,7]=np.abs(np.log1p(degree[rows])-np.log1p(degree[cols]))
    result[:,8]=np.asarray(adjacency[rows,cols]).ravel()
    pool_sets=[set(map(int,row)) for row in pool]
    result[:,9]=np.asarray([int(int(i) in pool_sets[int(j)]) for i,j in zip(rows,cols)],dtype='float32')
    assert np.isfinite(result).all()
    return result.reshape(n,k,-1)

def split_centers(y,seed):
    rng=np.random.default_rng(3600+seed)
    train=[];calibration=[]
    for c in np.unique(y):
        index=np.flatnonzero(y==c);rng.shuffle(index)
        cut=max(1,int(round(.2*len(index))))
        calibration.extend(index[:cut]);train.extend(index[cut:])
    return np.asarray(sorted(train)),np.asarray(sorted(calibration))

def threshold_from_source(y_true,probability):
    candidates=[]
    for threshold in np.round(np.arange(.5,1.,.05),2):
        pred=probability>=threshold
        tp=int((pred&(y_true==1)).sum());selected=int(pred.sum());positive=int((y_true==1).sum())
        precision=tp/selected if selected else 0.
        recall=tp/positive if positive else 0.
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        candidates.append(dict(threshold=float(threshold),precision=precision,recall=recall,f1=f1,selected=selected))
    eligible=[v for v in candidates if v['precision']>=.9 and v['selected']>0]
    chosen=max(eligible,key=lambda v:(v['recall'],v['precision'],-v['threshold'])) if eligible else max(candidates,key=lambda v:(v['f1'],v['precision'],-v['threshold']))
    return chosen,candidates,bool(eligible)

def select_members(probability,pool,threshold):
    order=np.argsort(-probability,axis=1,kind='stable')
    members=[]
    counts=[]
    for i in range(len(pool)):
        accepted=[int(pool[i,j]) for j in order[i] if probability[i,j]>=threshold][:5]
        if len(accepted)<2:
            accepted=[]
        members.append(accepted);counts.append(len(accepted))
    return members,np.asarray(counts,dtype='int64')

def matched_random(pool,counts,seed):
    rng=np.random.default_rng(819+seed)
    return [list(map(int,rng.choice(pool[i],size=int(count),replace=False))) if count else [] for i,count in enumerate(counts)]

def operator(edges,n,members,path):
    original={tuple(sorted((int(a),int(b)))) for a,b in edges.T if a!=b}
    groups=set(original)
    for i,row in enumerate(members):
        if row:
            groups.add(tuple(sorted((i,*row))))
    covered={v for group in groups for v in group}
    groups.update((i,) for i in range(n) if i not in covered)
    groups=sorted(groups)
    rr=[v for group in groups for v in group]
    cc=np.repeat(np.arange(len(groups)),list(map(len,groups)))
    h=sp.csr_matrix((np.ones(len(rr),dtype='float32'),(rr,cc)),shape=(n,len(groups)))
    b=sp.diags(np.asarray(h.sum(1)).ravel()**-.5)@h@sp.diags(np.asarray(h.sum(0)).ravel()**-.5)
    sp.save_npz(path,b.tocsr())
    return rp.base.m.core.sparse_tensor(b.tocsr()),len(groups),len(original)

def load(seed,g,rebuilt):
    enc,clf,initial=rp.new_model(g,rebuilt,.1,seed)
    if seed==0:
        ck=torch.load(E34/TASK/'reduced/checkpoint_0200.pt',weights_only=False)
        old=np.load(E34/TASK/'reduced/outputs.npz')
    else:
        ck=torch.load(E35/TASK/f'reduced_seed{seed}/checkpoint_0200.pt',weights_only=False)
        old=np.load(E35/TASK/f'reduced_seed{seed}/outputs.npz')
    enc.load_state_dict(ck['encoder']);clf.load_state_dict(ck['classifier']);enc.eval();clf.eval()
    return enc,clf,initial,old

def run(seed):
    out=ROOT/f'seed{seed}';out.mkdir(exist_ok=True)
    if (out/'selector_predictions.npz').exists():
        print('ALREADY_COMPLETE',seed,flush=True);return
    p,s,t,g,rebuilt=rp.base.data(TASK)
    enc,clf,initial,old=load(seed,g,rebuilt)
    with torch.no_grad():
        sg=enc(g['source_x'],g['source_edges'],'source',False,'cpu').numpy()
        sl=enc(g['source_x'],g['source_edges'],'source',False,'cpu',use_ppmi=False).numpy()
        tg=enc(g['target_x'],g['target_edges'],'target',False,'cpu').numpy()
        tl=enc(g['target_x'],g['target_edges'],'target',False,'cpu',use_ppmi=False).numpy()
        source_logits=clf(torch.from_numpy(sg)).numpy()
        target_logits=clf(torch.from_numpy(tg)).numpy()
    assert np.array_equal(target_logits,old['global_logits'])
    source_x=csr(s['x']);target_x=csr(t['x'])
    spath=ROOT/'source_pool_top10.npz'
    source_candidates=source_pool(source_x,spath)
    target_candidates=np.load(rp.base.OLD/'prepared'/(p['target']+'_pool.npz'))['pool']
    sf=pair_features(source_x,sg,sl,source_logits,s['edges'],source_candidates)
    tf=pair_features(target_x,tg,tl,target_logits,t['edges'],target_candidates)
    sy=s['y'].numpy();pair_y=(sy[source_candidates]==sy[:,None]).astype('int64')
    train_centers,calibration_centers=split_centers(sy,seed)
    selector=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=1000,random_state=seed))
    selector.fit(sf[train_centers].reshape(-1,sf.shape[-1]),pair_y[train_centers].ravel())
    train_probability=selector.predict_proba(sf[train_centers].reshape(-1,sf.shape[-1]))[:,1]
    calibration_probability=selector.predict_proba(sf[calibration_centers].reshape(-1,sf.shape[-1]))[:,1]
    calibration_y=pair_y[calibration_centers].ravel()
    chosen,grid,precision_rule=threshold_from_source(calibration_y,calibration_probability)
    target_probability=selector.predict_proba(tf.reshape(-1,tf.shape[-1]))[:,1].reshape(len(t['y']),10)
    learned,counts=select_members(target_probability,target_candidates,chosen['threshold'])
    random_members=matched_random(target_candidates,counts,seed)
    learned_b,learned_groups,binary_groups=operator(t['edges'],len(t['y']),learned,out/'learned_B.npz')
    random_b,random_groups,_=operator(t['edges'],len(t['y']),random_members,out/'matched_random_B.npz')
    with torch.no_grad():
        learned_logits=rp.base.hyper_logits(enc,clf,learned_b)
        matched_logits=rp.base.hyper_logits(enc,clf,random_b)
    np.savez_compressed(out/'selector_predictions.npz',target_y=t['y'].numpy(),source_counts=torch.bincount(s['y']).numpy(),global_logits=old['global_logits'],binary=old['binary'],top5=old['top5'],random10=old['random10'],learned=learned_logits,matched_random=matched_logits,member_counts=counts,target_scores=target_probability)
    np.savez_compressed(out/'members.npz',counts=counts,learned=np.asarray([np.asarray(v,dtype='int64') for v in learned],dtype=object),matched_random=np.asarray([np.asarray(v,dtype='int64') for v in random_members],dtype=object))
    ty=t['y'].numpy()
    accepted=np.flatnonzero(counts>0)
    same=[]
    random_same=[]
    for i in accepted:
        same.extend((ty[np.asarray(learned[i])]==ty[i]).tolist())
        random_same.extend((ty[np.asarray(random_members[i])]==ty[i]).tolist())
    audit=dict(seed=seed,feature_names=FEATURE_NAMES,source_nodes=len(sy),target_nodes=len(ty),train_centers=len(train_centers),calibration_centers=len(calibration_centers),source_train_positive_rate=float(pair_y[train_centers].mean()),source_calibration_positive_rate=float(calibration_y.mean()),source_train_auc=float(roc_auc_score(pair_y[train_centers].ravel(),train_probability)),source_train_ap=float(average_precision_score(pair_y[train_centers].ravel(),train_probability)),source_calibration_auc=float(roc_auc_score(calibration_y,calibration_probability)),source_calibration_ap=float(average_precision_score(calibration_y,calibration_probability)),threshold_choice=chosen,threshold_grid=grid,precision_rule_satisfied=precision_rule,target_score_quantiles=np.quantile(target_probability,[0,.1,.25,.5,.75,.9,1]).tolist(),accepted_centers=int((counts>0).sum()),accepted_center_fraction=float((counts>0).mean()),member_count_distribution={str(k):int((counts==k).sum()) for k in range(6)},selected_members=int(counts.sum()),posthoc_learned_same_label_fraction=float(np.mean(same)) if same else None,posthoc_matched_random_same_label_fraction=float(np.mean(random_same)) if random_same else None,binary_groups=binary_groups,learned_total_groups=learned_groups,matched_random_total_groups=random_groups,initial_hash=initial,source_indices_sha256=rp.base.m.tensor_hash(s['indices']),run_sha256=sha(__file__),target_labels_usage='final reporting audit only')
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    print('COMPLETE',seed,chosen['threshold'],audit['accepted_center_fraction'],audit['posthoc_learned_same_label_fraction'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=[0,1,2],required=True)
    run(parser.parse_args().seed)
