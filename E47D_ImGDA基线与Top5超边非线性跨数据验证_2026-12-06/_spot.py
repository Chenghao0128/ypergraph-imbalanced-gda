import importlib.util, torch, numpy as np
from pathlib import Path
ROOT = Path(r'E:\知识图谱图的域迁移问题\实验\E47D_ImGDA基线与Top5超边非线性跨数据验证_2026-12-06')
spec = importlib.util.spec_from_file_location('e47d_run', ROOT / 'run.py')
r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
e40, rp, mm = r.modules(); mod = r.e47b()
cases = [('airport_europe_to_airport_usa', 0, 'top5_edge'), ('airport_europe_to_airport_usa', 1, 'baseline'),
         ('webkb_cornell_to_webkb_texas', 0, 'baseline'), ('acm_to_citation_if20', 0, 'top5_edge')]
for task, seed, variant in cases:
    s, t, g, enc, clf, extra, B, anchors, mode = r.setup(task, seed, variant, e40, rp, mod)
    d = ROOT / task / f'{variant}_seed{seed}'
    ck = torch.load(d / 'checkpoint_0050.pt', weights_only=False)
    enc.load_state_dict(ck['encoder']); clf.load_state_dict(ck['classifier']); extra.load_state_dict(ck['extra'])
    enc.eval(); clf.eval(); extra.eval()
    with torch.no_grad():
        zt = enc(g['target_x'], g['target_edges'], 'target', False, 'cpu') if variant == 'baseline' else mod.representation(enc, B['target'], 'target', extra, mode)
        replay = clf(zt).numpy()
    o = np.load(d / 'predictions_no_target.npz')
    err = float(np.abs(replay - o['target_logits']).max())
    print(task, seed, variant, 'replay_max_err', err, flush=True)
    assert err < 1e-6
print('SPOT_OK')
