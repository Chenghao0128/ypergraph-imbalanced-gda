"""Fixed source-only logistic probe after two local propagation steps.

Tests whether graph-smoothed attributes still carry transferable class signal.
Diagnostic only: not a parameter-matched ablation of the neural network.
"""
import json
import warnings
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from run_multidataset import ROOT, exp, load_prepared

records = {}
target_features = {}
for target in ['acm', 'citation', 'dblp']:
    x, a, y = load_prepared(target)
    op = exp.normalize(a + sp.eye(len(y)))
    target_features[target] = (op @ (op @ x), y)
with threadpool_limits(limits=1):
    for source in ['acm', 'citation', 'dblp']:
        x, a, y = load_prepared(source)
        x, a, y, ids = exp.subsample_source(x, a, y, 20, 200)
        op = exp.normalize(a + sp.eye(len(y)))
        model = LogisticRegression(C=1., solver='lbfgs', max_iter=500, random_state=200)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.fit(op @ (op @ x), y)
        counts = np.bincount(y)
        for target, (tx, ty) in target_features.items():
            if source == target:
                continue
            pred = model.predict(tx)
            record = dict(metrics=exp.metrics(pred, ty, 5, np.flatnonzero(counts < counts.mean())),
                          source_counts=counts.tolist(), iterations=model.n_iter_.tolist(),
                          warnings=[str(w.message) for w in caught])
            records[source+'->'+target] = record
            print(source, target, record, flush=True)
out = ROOT/'baseline_diagnosis'
out.mkdir(exist_ok=True)
(out/'local_graph_feature_probe.json').write_text(json.dumps(records, indent=2), encoding='utf8')
