from pathlib import Path
import hashlib,json,datetime
R=Path(__file__).resolve().parent;P=R.parent;S=R/'summary';SAFE=P/'E47A_封账复核_2026-11-30'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (S/'closeout_manifest.json').exists()
v=read(S/'verification.json');assert v['trained_units']==60 and len(v['checks'])==60
assert all(x['manual_sklearn_match'] and x['checkpoint_replay_max_error']<1e-6 for x in v['checks'])
train=read(R/'training_manifest.json')
for fn,h in train['files'].items():assert sha(R/fn)==h,fn
for fn,h in read(R/'dependency_manifest.json')['files'].items():assert sha(Path(fn))==h,fn
export=read(SAFE/'export_manifest.json');tasks=['airport_usa_to_airport_europe','twitch_es_to_twitch_de']
for task in tasks:
    entry=export['inputs'][str(Path('inputs')/f'{task}.pt')]
    assert sha(SAFE/'inputs'/f'{task}.pt')==entry['sha256']
    for seed in range(3):
        u=export['units'][f'{task}_seed{seed}']
        assert sha(SAFE/u['exported_weights'])==u['exported_weights_sha256']
        assert sha(Path(u['checkpoint_path']))==u['checkpoint_sha256']
completed=list(R.glob('*/*/complete.json'));assert len(completed)==60
steps=0
for fn in completed:
    d=fn.parent;c=read(fn);history=read(d/'history.json')
    assert len(history)==50 and [x['epoch'] for x in history]==list(range(1,51));steps+=len(history)
    assert sha(d/'checkpoint_0050.pt')==c['checkpoint_sha256']
    assert sha(d/'predictions_no_target.npz')==c['prediction_sha256']
    assert sha(d/'protocol.json')==c['protocol_sha256']
assert steps==3000
# Preserve E47A's internal artifacts; its external README pointer is intentionally updated by E47B.
for fn,entry in read(SAFE/'summary'/'delivery_manifest.json')['files'].items():assert sha(SAFE/fn)==entry['sha256'],fn
for fn,entry in read(SAFE/'legacy_snapshot.json')['files'].items():assert sha(P/'E47A_结构收益条件审计'/fn)==entry['sha256'],fn
files={str(p.relative_to(R)):dict(sha256=sha(p),size=p.stat().st_size) for p in R.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
external={str(p.relative_to(P)):sha(p) for p in [P/'README.md',P/'实验记录'/'47B_类条件构群与超边表示.md']}
out=dict(status='complete',completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    trained_units=60,optimizer_steps=steps,all_final_checkpoints_replayed=True,all_training_artifacts_unchanged=True,
    frozen_inputs_and_dependencies_unchanged=True,E47A_internal_and_legacy_evidence_unchanged=True,
    figures_visually_reviewed=True,figure_count=len(list(S.glob('*.png'))),files=files,external_files=external,
    git_committed=False,git_pushed=False,further_experiments_started=False)
(S/'closeout_manifest.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print('FINAL_CLOSEOUT_OK',len(files),'files;',steps,'optimizer steps;',out['figure_count'],'figures')
