"""Source counterfactual classification utility for target hyperedge construction."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parent
E36=next(ROOT.parent.glob('E36_*'));E37=next(ROOT.parent.glob('E37_*'))
spec=importlib.util.spec_from_file_location('e37run',E37/'run.py');e37=importlib.util.module_from_spec(spec);spec.loader.exec_module(e37)
e36=e37.e36;rp=e37.rp;TASK=e37.TASK
torch.set_num_threads(2)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def margin(logits,y):
    result=np.empty(len(y),dtype='float32')
    for i,c in enumerate(y):
        other=np.max(np.delete(logits[i],int(c)))
        result[i]=logits[i,int(c)]-other
    return result


def pair_utility(embedding,clf,pool,y,beta=.25):
    n,k=pool.shape;rows=np.repeat(np.arange(n),k);cols=pool.ravel()
    original=clf(torch.from_numpy(embedding)).detach().numpy();base=margin(original,y)
    output=np.empty(n*k,dtype='float32')
    batch=4096
    with torch.no_grad():
        for lo in range(0,len(rows),batch):
            hi=min(lo+batch,len(rows));a=rows[lo:hi];b=cols[lo:hi]
            z=(1-beta)*embedding[a]+beta*embedding[b]
            logits=clf(torch.from_numpy(z)).numpy()
            output[lo:hi]=margin(logits,y[a])-base[a]
    return output.reshape(n,k),base


def class_weights(center_y,label=None):
    count=np.bincount(center_y,minlength=int(center_y.max())+1)
    w=1/np.maximum(1,count[center_y])
    if label is not None:
        lc=np.bincount(label.astype('int64'),minlength=2)
        w=w/np.maximum(1,lc[label.astype('int64')])
    return w/w.mean()


def members_from_scores(scores,pool,threshold):
    order=np.argsort(-scores,axis=1,kind='stable');members=[];counts=[]
    for i,row in enumerate(order):
        selected=[int(pool[i,j]) for j in row if scores[i,j]>=threshold][:5]
        if len(selected)<2:selected=[]
        members.append(selected);counts.append(len(selected))
    return members,np.asarray(counts,dtype='int64')


def threshold_by_source(prob,pool,utility,cal,source_y):
    grid=[]
    for threshold in np.round(np.arange(.5,1.,.05),2):
        members,counts=members_from_scores(prob[cal],pool[cal],threshold)
        by_class={};selected=0
        for c in np.unique(source_y):
            flags=[]
            for local,center in enumerate(cal):
                if source_y[center]!=c or not members[local]:continue
                positions=[int(np.flatnonzero(pool[center]==j)[0]) for j in members[local]]
                flags.append(float(utility[center,positions].mean())>0);selected+=len(positions)
            by_class[str(int(c))]=float(np.mean(flags)) if flags else 0.
        grid.append(dict(threshold=float(threshold),per_class_positive_group_utility=by_class,minimum_class_positive_group_utility=float(min(by_class.values())),selected_members=int(selected),accepted_centers=int((counts>0).sum()),accepted_fraction=float((counts>0).mean())))
    eligible=[x for x in grid if x['minimum_class_positive_group_utility']>=.70 and x['accepted_centers']>0]
    chosen=max(eligible,key=lambda x:(x['selected_members'],x['minimum_class_positive_group_utility'])) if eligible else max(grid,key=lambda x:(x['minimum_class_positive_group_utility'],x['selected_members']))
    return chosen,grid,bool(eligible)


def center_features(scores,pair_features):
    order=np.argsort(-scores,axis=1,kind='stable');ss=np.take_along_axis(scores,order,axis=1);raw=np.take_along_axis(pair_features[:,:,0],order,axis=1);gaps=ss[:,:-1]-ss[:,1:]
    return np.concatenate([ss,raw[:,:5],gaps[:,:5]],axis=1),order


def group_optimal_count(embedding,clf,pool,order,y,base_margin):
    result=np.zeros(len(y),dtype='int64');gain=np.zeros(len(y),dtype='float32')
    with torch.no_grad():
        for i in range(len(y)):
            candidates=pool[i,order[i,:5]];z=[]
            for k in range(1,6):z.append((embedding[i]+embedding[candidates[:k]].sum(0))/(k+1))
            logits=clf(torch.from_numpy(np.asarray(z,dtype='float32'))).numpy();m=margin(logits,np.full(5,y[i],dtype='int64'))-base_margin[i]
            allowed=np.asarray([-np.inf,m[1],m[2],m[3],m[4]])
            best=int(np.argmax(allowed))+1
            if allowed[best-1]>0:result[i]=best;gain[i]=allowed[best-1]
    return result,gain


def members_from_counts(scores,pool,counts):
    order=np.argsort(-scores,axis=1,kind='stable');clean=np.asarray([int(k) if int(k)>=2 else 0 for k in counts],dtype='int64')
    return [[int(pool[i,j]) for j in order[i,:k]] for i,k in enumerate(clean)],clean


def target_audit(members,counts,y,random_members):
    same=[];random_same=[];groups=[];random_groups=[]
    for i in np.flatnonzero(counts>0):
        a=y[np.asarray(members[i])]==y[i];b=y[np.asarray(random_members[i])]==y[i]
        same.extend(a.tolist());random_same.extend(b.tolist());groups.append(bool(a.all()));random_groups.append(bool(b.all()))
    return dict(posthoc_member_same=float(np.mean(same)) if same else None,posthoc_random_member_same=float(np.mean(random_same)) if random_same else None,posthoc_group_all_same=float(np.mean(groups)) if groups else None,posthoc_random_group_all_same=float(np.mean(random_groups)) if random_groups else None)


def run(seed):
    out=ROOT/f'seed{seed}';out.mkdir(exist_ok=True);final=out/'predictions.npz'
    if final.exists():print('ALREADY_COMPLETE',seed,flush=True);return
    p,s,t,g,rebuilt=rp.base.data(TASK);enc,clf,initial,old=e36.load(seed,g,rebuilt)
    with torch.no_grad():
        sg=enc(g['source_x'],g['source_edges'],'source',False,'cpu').numpy();sl=enc(g['source_x'],g['source_edges'],'source',False,'cpu',use_ppmi=False).numpy();tg=enc(g['target_x'],g['target_edges'],'target',False,'cpu').numpy();tl=enc(g['target_x'],g['target_edges'],'target',False,'cpu',use_ppmi=False).numpy();source_logits=clf(torch.from_numpy(sg)).numpy();target_logits=clf(torch.from_numpy(tg)).numpy()
    assert np.array_equal(target_logits,old['global_logits'])
    sx=e36.csr(s['x']);tx=e36.csr(t['x']);spool=e36.source_pool(sx,ROOT/'source_pool_top10.npz');tpool=np.load(rp.base.OLD/'prepared'/(p['target']+'_pool.npz'))['pool']
    sf=e36.pair_features(sx,sg,sl,source_logits,s['edges'],spool);tf=e36.pair_features(tx,tg,tl,target_logits,t['edges'],tpool)
    sy=s['y'].numpy();ty=t['y'].numpy();utility,base_margin=pair_utility(sg,clf,spool,sy)
    train,cal=e36.split_centers(sy,seed);balanced=e37.balanced_centers(sy,train,seed)

    train_x=sf[balanced].reshape(-1,sf.shape[-1]);train_y=(utility[balanced].ravel()>0).astype('int64');center_y=np.repeat(sy[balanced],spool.shape[1]);w=class_weights(center_y,train_y)
    binary=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=seed))
    binary.fit(train_x,train_y,logisticregression__sample_weight=w)
    source_prob=binary.predict_proba(sf.reshape(-1,sf.shape[-1]))[:,1].reshape(sf.shape[:2]);target_prob=binary.predict_proba(tf.reshape(-1,tf.shape[-1]))[:,1].reshape(tf.shape[:2]);choice,grid,rule=threshold_by_source(source_prob,spool,utility,cal,sy)

    reg=RandomForestRegressor(n_estimators=300,min_samples_leaf=5,max_features='sqrt',random_state=seed,n_jobs=2)
    reg.fit(train_x,utility[balanced].ravel(),sample_weight=class_weights(center_y))
    source_score=reg.predict(sf.reshape(-1,sf.shape[-1])).reshape(sf.shape[:2]);target_score=reg.predict(tf.reshape(-1,tf.shape[-1])).reshape(tf.shape[:2])
    binary_members,binary_counts=members_from_scores(target_prob,tpool,choice['threshold']);reg_members,reg_counts=members_from_scores(target_score,tpool,0.)

    cx,order=center_features(source_score,sf);optimal_count,optimal_gain=group_optimal_count(sg,clf,spool,order,sy,base_margin)
    target_cx,_=center_features(target_score,tf);count_model=RandomForestClassifier(n_estimators=300,min_samples_leaf=5,max_features='sqrt',random_state=seed,n_jobs=2,class_weight='balanced_subsample')
    cw=class_weights(sy[balanced]);count_model.fit(cx[balanced],optimal_count[balanced],sample_weight=cw);predicted=count_model.predict(target_cx).astype('int64');group_members,group_counts=members_from_counts(target_score,tpool,predicted)

    variants={'utility_binary':(binary_members,binary_counts),'utility_regression':(reg_members,reg_counts),'group_utility_count':(group_members,group_counts)}
    e37_data=np.load(E37/f'seed{seed}/predictions.npz');e36_data=np.load(E36/f'seed{seed}/selector_predictions.npz')
    logits={'global_logits':old['global_logits'],'binary':old['binary'],'top5':old['top5'],'e36_learned':e36_data['learned'],'e37_rank':e37_data['within_center_rank']};audits={};payload={}
    for offset,(name,(members,counts)) in enumerate(variants.items()):
        random_members=e36.matched_random(tpool,counts,38000+seed*10+offset);b,groups,binary_groups=e36.operator(t['edges'],len(ty),members,out/f'{name}_B.npz');rb,random_groups,_=e36.operator(t['edges'],len(ty),random_members,out/f'{name}_matched_B.npz')
        with torch.no_grad():logits[name]=rp.base.hyper_logits(enc,clf,b);logits[name+'_matched']=rp.base.hyper_logits(enc,clf,rb)
        audits[name]=dict(accepted_centers=int((counts>0).sum()),accepted_fraction=float((counts>0).mean()),selected_members=int(counts.sum()),member_count_distribution={str(k):int((counts==k).sum()) for k in range(6)},groups=groups,matched_groups=random_groups,binary_groups=binary_groups,**target_audit(members,counts,ty,random_members));payload[name+'_counts']=counts;payload[name]=np.asarray([np.asarray(x,dtype='int64') for x in members],dtype=object);payload[name+'_matched']=np.asarray([np.asarray(x,dtype='int64') for x in random_members],dtype=object)
    np.savez_compressed(final,target_y=ty,**logits);np.savez_compressed(out/'members.npz',**payload)
    audit=dict(seed=seed,initial_hash=initial,source_indices_sha256=rp.base.m.tensor_hash(s['indices']),source_positive_utility_rate=float((utility>0).mean()),source_utility_quantiles=np.quantile(utility,[0,.1,.25,.5,.75,.9,1]).tolist(),binary_threshold=choice,binary_threshold_grid=grid,binary_rule_satisfied=rule,source_optimal_count_distribution={str(k):int((optimal_count==k).sum()) for k in range(6)},source_positive_optimal_gain=float((optimal_gain>0).mean()),target_predicted_count_distribution={str(k):int((group_counts==k).sum()) for k in range(6)},variants=audits,target_labels_usage='final reporting audit only',run_sha256=sha(__file__))
    (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print('COMPLETE',seed,{k:round(v['accepted_fraction'],4) for k,v in audits.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=[0,1,2],required=True);run(parser.parse_args().seed)
