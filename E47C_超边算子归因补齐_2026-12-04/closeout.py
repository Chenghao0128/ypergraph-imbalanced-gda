from pathlib import Path
import datetime,hashlib,json

ROOT=Path(__file__).resolve().parent; S=ROOT/'summary'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))

train=read(ROOT/'training_manifest.json'); verify=read(S/'verification.json')
assert train['units']==24 and train['target_labels_read'] is False and not train['blocked_reads']
assert verify['status']=='complete' and verify['new_checkpoint_replays']==24 and verify['max_replay_error']==0
required=['metrics_seedwise.csv','metrics_three_seed.csv','classes_seedwise.csv','prediction_distribution.csv','paired_effects.csv',
          'training_history.csv','checkpoint_replay.csv','identity_checks.csv','main_structure_operator.png','class_recall.png',
          'prediction_distribution.png','paired_interactions.png','training_curves.png','实验结果.md','实验分析.md','审核结论.md','verification.json']
for name in required: assert (S/name).is_file(),name
units=[]
for task in ['airport_usa_to_airport_europe','twitch_es_to_twitch_de']:
    for seed in range(3):
        for variant in ['binary_node','binary_edge','random5_node','random5_edge']:
            d=ROOT/task/f'{variant}_seed{seed}'
            for name in ['protocol.json','history.json','checkpoint_0025.pt','checkpoint_0050.pt','predictions_no_target.npz','message_statistics.json','complete.json']:
                assert (d/name).is_file(),str(d/name)
            units.append(dict(task=task,seed=seed,variant=variant,complete_sha256=sha(d/'complete.json'),prediction_sha256=sha(d/'predictions_no_target.npz')))
out=dict(status='complete',completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    trained_units=24,evaluated_combinations=54,target_labels_read_during_training=False,target_truth_used_for_selection=False,
    all_required_outputs_present=True,checkpoint_replays=24,max_replay_error=0,figures_visually_checked=['main_structure_operator.png','class_recall.png','paired_interactions.png'],
    units=units,files={str(p.relative_to(ROOT)):sha(p) for p in ROOT.rglob('*') if p.is_file() and p.suffix not in ['.pt']})
path=ROOT/'closeout_manifest.json'; assert not path.exists(); path.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print('E47C_CLOSEOUT_PASS')
