"""Controlled baseline diagnosis. Target class values enter only final reporting.

All 200 epochs are fixed. Intermediate predictions are evaluated retrospectively,
never used for stopping, updates, or checkpoint selection. Original files untouched.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.preprocessing import normalize as feature_normalize

from run_multidataset import ROOT, exp, load_prepared


SETTINGS = {
    'full': {},
    'no_entropy': {'entropy': False},
    'no_adversary': {'adversary': False},
    'source_only': {'adversary': False, 'entropy': False},
    'local_source_only': {'adversary': False, 'entropy': False, 'encoder': 'local'},
    'identity_source_only': {'adversary': False, 'entropy': False, 'encoder': 'identity'},
    'l2_full': {'features': 'l2'},
    'l2_source_only': {'features': 'l2', 'adversary': False, 'entropy': False},
    'slow_full': {'lr': .001},
    'soft_adversary': {'max_rate': .005},
    'decay_source_only': {'adversary': False, 'entropy': False, 'weight_decay': .0005},
    'decay_full': {'weight_decay': .0005},
    'no_mean_source_only': {'adversary': False, 'entropy': False, 'mean_penalty': False},
    'no_mean_full': {'mean_penalty': False},
    'no_mean_no_entropy': {'mean_penalty': False, 'entropy': False},
    'no_mean_no_adversary': {'mean_penalty': False, 'adversary': False},
}


def forward(model, x, local, global_p, encoder):
    if encoder == 'dual':
        return model.encode(x, local, global_p)
    if encoder == 'local':
        first = torch.sparse.mm(x, model.w1)
        z = F.dropout(F.relu(torch.sparse.mm(local, first) + model.b1),
                      p=.1, training=model.training)
        return torch.sparse.mm(local, z @ model.w2) + model.b2
    # Retain both original branches and random draws, replace propagation by I.
    return model.encode(x, local, global_p)


def run(args):
    torch.set_num_threads(args.threads)
    exp.ROOT = ROOT
    settings = dict(adversary=True, entropy=True, features='raw', encoder='dual', lr=.003,
                    max_rate=.05, weight_decay=0., mean_penalty=True)
    settings.update(SETTINGS[args.setting])
    out = ROOT / 'baseline_diagnosis'
    out.mkdir(exist_ok=True)
    stem = f'{args.source}_to_{args.target}_if20_seed{args.seed}_{args.setting}'
    result_file = out / (stem + '.json')
    if result_file.exists():
        print('EXISTS', stem, flush=True)
        return
    xs, a, ys = load_prepared(args.source)
    tx, at, target_eval_labels = load_prepared(args.target)
    x, a, y, ids = exp.subsample_source(xs, a, ys, 20, args.seed)
    if settings['features'] == 'l2':
        x, tx = [feature_normalize(v, norm='l2', axis=1).tocsr() for v in (x, tx)]
    if settings['encoder'] == 'identity':
        ls, lt = sp.eye(len(y), format='csr'), sp.eye(tx.shape[0], format='csr')
        ps, pt = ls, lt
    else:
        ls, lt = exp.normalize(a + sp.eye(len(y))), exp.normalize(at + sp.eye(tx.shape[0]))
        if settings['encoder'] == 'dual':
            ps, pt = exp.ppmi(a, args.seed), exp.ppmi(at, args.seed + 10000)
        else:
            ps, pt = ls, lt
    sx, tx, sl, tl, sg, tg = [exp.sparse_tensor(v) for v in (x, tx, ls, lt, ps, pt)]
    sy = torch.tensor(y)
    counts = np.bincount(y)
    classes = len(counts)
    tail = np.flatnonzero(counts < counts.mean())
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = exp.Model(x.shape[1], classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    history, predictions = [], {}
    start = time.time()
    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad()
        zs = forward(model, sx, sl, sg, settings['encoder'])
        zt = forward(model, tx, tl, tg, settings['encoder'])
        lc = F.cross_entropy(model.cls(zs), sy)
        reg = sum(p.mean() * .003 for n, p in model.named_parameters()
                  if n in ['w1', 'w2'] or 'weight' in n)
        if not settings['mean_penalty']:
            reg = reg * 0.
        rate = min((epoch + 1) / 200, settings['max_rate']) if settings['adversary'] else 0.
        ds = model.domain(exp.Reverse.apply(zs, rate))
        dt = model.domain(exp.Reverse.apply(zt, rate))
        ld = (F.cross_entropy(ds, torch.zeros(len(y), dtype=torch.long)) +
              F.cross_entropy(dt, torch.ones(tx.shape[0], dtype=torch.long)))
        lp = F.log_softmax(model.cls(zt), dim=-1)
        le = -(lp.exp() * lp).sum(-1).mean()
        loss = lc + reg + ld + le * (epoch / 200 * .01 if settings['entropy'] else 0.)
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite loss')
        loss.backward()
        grad_norm = float(torch.linalg.vector_norm(model.w1.grad))
        optimizer.step()
        if epoch == 1 or epoch % 25 == 0:
            # eval consumes no RNG: preserves full-mode training trajectory.
            model.eval()
            with torch.no_grad():
                es = forward(model, sx, sl, sg, settings['encoder'])
                et = forward(model, tx, tl, tg, settings['encoder'])
                logits = model.cls(et)
                prob = logits.softmax(-1)
                pred = logits.argmax(-1).numpy()
                predictions[str(epoch)] = pred.copy()
                source_pred = model.cls(es).argmax(-1).numpy()
                da_s = (model.domain(es).argmax(-1) == 0).float().mean()
                da_t = (model.domain(et).argmax(-1) == 1).float().mean()
                record = dict(epoch=epoch, source_ce=float(lc.detach()),
                              domain_ce=float(ld.detach()), target_entropy=float(le.detach()),
                              source_metrics=exp.metrics(source_pred, y, classes, tail),
                              target_predicted_counts=np.bincount(pred, minlength=classes).tolist(),
                              source_embedding_norm=float(es.norm(dim=1).mean()),
                              target_embedding_norm=float(et.norm(dim=1).mean()),
                              target_logit_abs_mean=float(logits.abs().mean()),
                              target_confidence=float(prob.max(-1).values.mean()),
                              domain_balanced_accuracy=float((da_s + da_t) / 2),
                              w1_grad_norm=grad_norm)
            history.append(record)
            print(stem, epoch, 'source_ce', round(record['source_ce'], 4),
                  'target_counts', record['target_predicted_counts'],
                  'seconds', round(time.time() - start, 1), flush=True)
    # Only now use target ground truth. No chosen checkpoint, all epochs reported.
    for record in history:
        record['target_metrics_retrospective_only'] = exp.metrics(
            predictions[str(record['epoch'])], target_eval_labels, classes, tail)
    result = dict(source=args.source, target=args.target, seed=args.seed, setting=args.setting,
                  settings=settings, epochs=200, source_counts=counts.tolist(),
                  source_index_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                  protocol='fixed epoch200; checkpoint target evaluation retrospective only; diagnostic comparisons, not validation',
                  metrics=history[-1]['target_metrics_retrospective_only'], history=history,
                  seconds=time.time()-start, torch_version=torch.__version__)
    if args.setting == 'full':
        original = json.loads((ROOT/'pilot20_results'/f'{args.source}_to_{args.target}_if20_seed{args.seed}_baseline.json').read_text(encoding='utf8'))
        old_pred = np.load(ROOT/'pilot20_results'/f'{args.source}_to_{args.target}_if20_seed{args.seed}_baseline_predictions.npz')['target_predictions']
        result['reproduction'] = dict(prediction_agreement=float(np.mean(old_pred == predictions['200'])),
                                      original_macro_f1=original['metrics']['macro_f1'],
                                      source_index_match=original['source_index_sha256'] == result['source_index_sha256'])
    np.savez_compressed(out/(stem+'_predictions.npz'), source_original_indices=ids,
                        **{f'epoch_{k}': v for k, v in predictions.items()})
    result_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print('RESULT', stem, result['metrics'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--setting', choices=SETTINGS, required=True)
    parser.add_argument('--seed', type=int, default=200)
    parser.add_argument('--threads', type=int, default=2)
    run(parser.parse_args())
