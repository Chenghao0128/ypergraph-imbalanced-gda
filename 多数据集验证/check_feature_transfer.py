"""Fixed, source-only logistic probe; no target tuning, no graph propagation."""
from pathlib import Path
import sys,json,warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));from run_multidataset import load_prepared,exp
records={}
with threadpool_limits(limits=1):
    for source in ['acm','citation','dblp']:
        x,a,y=load_prepared(source)
        x,a,y,ids=exp.subsample_source(x,a,y,20,200)
        model=LogisticRegression(C=1.0,solver='lbfgs',max_iter=500,random_state=200)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');model.fit(x,y)
        for target in ['acm','citation','dblp']:
            if target==source:continue
            tx,_,ty=load_prepared(target);pred=model.predict(tx)
            rec={'accuracy':accuracy_score(ty,pred),'macro_f1':f1_score(ty,pred,average='macro'),
                 'balanced_accuracy':balanced_accuracy_score(ty,pred),'iterations':model.n_iter_.tolist(),
                 'warnings':[str(w.message) for w in caught], 'source_counts':np.bincount(y).tolist(),
                 'predicted_counts':np.bincount(pred,minlength=5).tolist()}
            records[source+'->'+target]=rec
            print(source,target,rec,flush=True)
(ROOT/'feature_transfer_probe.json').write_text(json.dumps(records,indent=2),encoding='utf8')
