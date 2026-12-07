"""E47D Stage 0 verification: checkpoint/epoch/source-indices/compensation + manifest."""
from pathlib import Path
import importlib.util, json, hashlib

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('e47d_run', ROOT / 'run.py')
r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))

units = {}
for task in r.TASKS:
    unit = r.load_unit(task); s = unit['source']
    meta = read(ROOT / 'prepared_data' / task / 'meta.json')
    assert meta['source_indices_sha256'] == r.th(s['indices'])
    for seed in r.SEEDS:
        cp = r.cp_path(task, seed)
        ck = __import__('torch').load(cp, weights_only=False)
        assert ck['epoch'] == 200
        pr_path = cp.parent / 'protocol.json'
        pr = read(pr_path) if pr_path.exists() else {}
        if 'source_indices_sha256' in pr:
            assert pr['source_indices_sha256'] == r.th(s['indices']), (task, seed)
        if 'compensation_scale' in pr:
            assert float(pr['compensation_scale']) == 0.1
        units[f'{task}_seed{seed}'] = dict(checkpoint_path=str(cp), checkpoint_sha256=sha(cp), epoch=ck['epoch'],
                                           status='reused' if task in ('airport_europe_to_airport_usa', 'twitch_es_to_twitch_de') else 'trained',
                                           source_indices_sha256=r.th(s['indices']),
                                           weights_sha256=sha(ROOT / 'inputs' / f'{task}_seed{seed}_weights.pt'))
r.write(ROOT / 'stage0_manifest.json', dict(completed_at=r.now(), target_labels_read=False, epochs_per_base=200,
                                             compensation_scale=0.1, code_sha256=sha(ROOT / 'run.py'),
                                             units=units))
print('STAGE0_VERIFIED', len(units), 'units')
