from common import *
if __name__=='__main__':
    p=ROOT/'protocol.json'
    plan=dict(date='2026-11-05',purpose='diagnosis, not independent confirmation',pairs=PAIRS,
        selection='one prior positive, one negative, one collapse case; selected using E09 outcomes, not an unbiased sample',
        seed=SEED,epochs=200,variants=VARIANTS,losses=LOSSES,k=5,eta=.25,
        source_sampling='exact E09 indices; WebKB natural, other sources requested IF10',
        graph_audit='all eight E09 graphs; full graph and sampled source where different; labels used only after constructing groups',
        metrics=['center-neighbor agreement','tail support','off-diagonal propagation same-class share','source training fit (not generalization)','target macro-F1','tail recall','prediction distribution'],
        target_hypergraph='predeclared frozen-model diagnostic for all 24 models; build using target features/edges only, dummy labels; no refit or selection',
        losses_detail='always compute all forward passes to match dropout RNG; only loss multipliers change; no mean penalty/weight decay; same model/Adam/learning rate as E09',
        model_selection='fixed final epoch; no target truth for training/tuning/selection',
        full_replay='both full-loss variants must reproduce E09 target predictions; all new outputs stored separately',
        limitation='single seed; source metrics are training fit; no controlled proof of single-graph versus cross-domain generalization',
        core_sha256=sha(ROOT.parent/'UDAGCN_超图实验/run_experiment.py'))
    if p.exists():assert json.loads(p.read_text(encoding='utf8'))==json.loads(json.dumps(plan))
    else:dump(p,plan)
    print('Protocol fixed: 24 trainings, 3 diagnostic directions, full factorial loss ablation.')
