import sys, importlib.util
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
E33 = next(PARENT.glob('E33_*'))
E34 = next(PARENT.glob('E34_*'))
E35 = next(PARENT.glob('E35_*'))
E40 = next(PARENT.glob('E40_*'))
E44 = next(PARENT.glob('E44_*'))
E45 = next(PARENT.glob('E45_*'))

spec40 = importlib.util.spec_from_file_location('e40run', E40/'run.py')
e40 = importlib.util.module_from_spec(spec40); spec40.loader.exec_module(e40)
spec45 = importlib.util.spec_from_file_location('e45run', E45/'run.py')
e45 = importlib.util.module_from_spec(spec45); spec45.loader.exec_module(e45)

print('=== forward load airport_usa_to_airport_europe seed0 ===')
p, s, t, g, enc, clf, initial = e40.load('airport_usa_to_airport_europe', 0)
print('p', p)
for name, d in [('s', s), ('t', t)]:
    print(name, 'keys', list(d.keys()))
    for k in d.keys():
        v = d[k]
        if torch.is_tensor(v):
            print('  ', k, v.shape, v.dtype)
        else:
            print('  ', k, type(v), (len(v) if hasattr(v, '__len__') else v))
print('g keys', list(g.keys()))
print('g source_x', g['source_x'].shape, 'target_x', g['target_x'].shape)
print('g source_y', g['source_y'].shape, 'target_y', g['target_y'].shape, 'source_y unique', torch.unique(g['source_y']).tolist())
print('enc.features source/target shape', enc.features['source'].shape, enc.features['target'].shape)
print('n conv_layers', len(enc.conv_layers), 'n compensation_layers', len(enc.compensation_layers))

# pool and members
pool_s = np.load(E44/'airport_usa_to_airport_europe'/'joint_random5_seed0'/'source_pool_top10.npz')['pool']
pool_t = np.load(E44/'airport_usa_to_airport_europe'/'joint_random5_seed0'/'target_pool_top10.npz')['pool']
mem_s = np.load(E44/'airport_usa_to_airport_europe'/'joint_random5_seed0'/'source_random5_members.npz')
mem_t = np.load(E44/'airport_usa_to_airport_europe'/'joint_random5_seed0'/'target_random5_members.npz')
print('pool_s', pool_s.shape, pool_s.dtype, 'pool_t', pool_t.shape, pool_t.dtype)
print('mem_s keys', list(mem_s.keys()), 'members', mem_s['members'].shape, mem_s['members'].dtype, 'rng_seed', mem_s['rng_seed'])
print('mem_t members', mem_t['members'].shape)

# shared repr shape
with torch.no_grad():
    zs = enc(g['source_x'], g['source_edges'], 'source', False, 'cpu', use_ppmi=False)
    zt = enc(g['target_x'], g['target_edges'], 'target', False, 'cpu', use_ppmi=False)
    gs = enc(g['source_x'], g['source_edges'], 'source', True, 'cpu')
    gt = enc(g['target_x'], g['target_edges'], 'target', False, 'cpu')
    ls = clf(gs); lt = clf(gt)
print('shared zs', zs.shape, 'zt', zt.shape, 'global gs', gs.shape, 'gt', gt.shape)
print('logits', ls.shape, lt.shape, 'n_classes', ls.shape[1])

print()
print('=== reverse airport_europe_to_airport_usa seed0 ===')
source, target, graph, rebuilt = e45.data()
enc2, clf2, init2 = e45.new_model(graph, rebuilt, 0)
ck = torch.load(E45/'airport_europe_to_airport_usa'/'base_seed0'/'checkpoint_0200.pt', weights_only=False)
enc2.load_state_dict(ck['encoder']); clf2.load_state_dict(ck['classifier'])
print('source keys', list(source.keys()))
for k in source.keys():
    v = source[k]
    print('  ', k, v.shape if torch.is_tensor(v) else type(v))
print('source_y unique', torch.unique(source['y']).tolist())
print('target_y shape', target['y'].shape, 'target_y unique', torch.unique(target['y']).tolist())
print('graph keys', list(graph.keys()))
pool_s2 = np.load(E45/'airport_europe_to_airport_usa'/'joint_random5_seed0'/'source_pool_top10.npz')['pool']
pool_t2 = np.load(E45/'airport_europe_to_airport_usa'/'joint_random5_seed0'/'target_pool_top10.npz')['pool']
print('pool_s2', pool_s2.shape, 'pool_t2', pool_t2.shape)

print()
print('=== twitch forward seed0 (data shapes) ===')
p3, s3, t3, g3, enc3, clf3, init3 = e40.load('twitch_es_to_twitch_de', 0)
print('s3 x', s3['x'].shape, 'y', s3['y'].shape, 'edges', s3['edges'].shape)
print('t3 x', t3['x'].shape, 'y', t3['y'].shape, 'edges', t3['edges'].shape)
print('source_y unique', torch.unique(s3['y']).tolist(), 'target_y unique', torch.unique(t3['y']).tolist())
print('DONE')
