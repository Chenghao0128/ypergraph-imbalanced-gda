"""Input/graph/operator audit. Ground-truth homophily is diagnostic only."""
import json
import numpy as np
import scipy.sparse as sp
from run_multidataset import ROOT, exp, load_prepared


def quantiles(values):
    return dict(zip(['min', 'median', 'p95', 'max'], np.quantile(values, [0, .5, .95, 1]).tolist()))


def inspect(x, a, y, p):
    r, c = a.nonzero()
    local = exp.normalize(a + sp.eye(len(y)))
    result = dict(nodes=len(y), features=x.shape[1], counts=np.bincount(y).tolist(),
                  finite_features=bool(np.isfinite(x.data).all()),
                  feature_value_range=[float(x.data.min()), float(x.data.max())],
                  zero_features=int(np.count_nonzero(np.diff(x.indptr) == 0)),
                  feature_l2=quantiles(np.sqrt(x.multiply(x).sum(1).A1)),
                  degree=quantiles(np.diff(a.indptr)),
                  isolated_fraction=float(np.mean(np.diff(a.indptr) == 0)),
                  adjacency_symmetric=bool((a != a.T).nnz == 0),
                  edge_homophily_reporting_only=float(np.mean(y[r] == y[c])),
                  operators={})
    for name, op in [('local', local), ('ppmi', p)]:
        twice = op @ (op @ x)
        rr, cc = op.nonzero()
        result['operators'][name] = dict(nnz=op.nnz,
            row_sum=quantiles(np.asarray(op.sum(1)).ravel()),
            column_sum=quantiles(np.asarray(op.sum(0)).ravel()),
            twice_propagated_feature_l2=quantiles(np.sqrt(twice.multiply(twice).sum(1).A1)),
            negative_values=int(np.count_nonzero(op.data < 0)),
            nonfinite_values=int(np.count_nonzero(~np.isfinite(op.data))),
            offdiagonal_weighted_homophily_reporting_only=float(
                op.data[(y[rr] == y[cc]) & (rr != cc)].sum() / max(op.data[rr != cc].sum(), 1e-12)))
    return result


records = {}
old_root = exp.ROOT
for dataset, names in [('asn5', ['acm', 'citation', 'dblp']), ('udagcn6', ['acm', 'dblp'])]:
    exp.ROOT = ROOT if dataset == 'asn5' else old_root
    for name in names:
        x, a, y = load_prepared(name) if dataset == 'asn5' else exp.load_domain(name)
        for role in ['full_target', 'sampled_source']:
            xx, aa, yy = x, a, y
            if role == 'sampled_source':
                xx, aa, yy, _ = exp.subsample_source(x, a, y, 20, 200)
            p = exp.ppmi(aa, 200 if role == 'sampled_source' else 10200)
            key = f'{dataset}_{name}_{role}'
            records[key] = inspect(xx, aa, yy, p)
            print(key, 'isolation', records[key]['isolated_fraction'], 'ppmi row sums',
                  records[key]['operators']['ppmi']['row_sum'], flush=True)
out = ROOT / 'baseline_diagnosis'
out.mkdir(exist_ok=True)
(out/'input_operator_audit.json').write_text(json.dumps(records, indent=2), encoding='utf8')
