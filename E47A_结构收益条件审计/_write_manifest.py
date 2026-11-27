import sys, importlib.util, json, time

HERE = r'E:\知识图谱图的域迁移问题\实验\E47A_结构收益条件审计'
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location('audit', HERE + r'\audit.py')
a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)

SUMMARY = a.SUMMARY

files_to_hash = ['no_target_metrics_seedwise.csv', 'source_classwise.csv', 'prior_shift.csv',
                 'effect_context.csv', 'spearman_descriptive.csv']
files_to_hash += [f'center_audit_{task}_seed{seed}.npz' for task in a.TASKS for seed in a.SEEDS]
files_to_hash += ['geometry_top5_vs_random5.png', 'source_purity_classwise.png',
                  'target_proxy_consistency.png', 'prior_shift_and_collapse.png',
                  'effect_context_descriptive.png']

manifest = dict(
    target_labels_read=False,
    completed_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    code_sha256=a.sha(HERE + r'\audit.py'),
    files={fn: a.sha(SUMMARY / fn) for fn in files_to_hash if (SUMMARY / fn).exists()},
    units={},
)

for task in a.TASKS:
    cfg = a.TASKS[task]
    if cfg['kind'] == 'forward':
        _, s, _, _, _ = a.e40.rp.base.data(task)
        src_hash = a.m.tensor_hash(s['indices'])
    else:
        source, _, _, _ = a.e45.data()
        src_hash = a.m.tensor_hash(source['indices'])
    for seed in a.SEEDS:
        sd = a.structure_dir(task, seed)
        cp = a.checkpoint_path(task, seed)
        manifest['units'][f'{task}_seed{seed}'] = dict(
            checkpoint_sha256=a.sha(cp),
            source_pool_sha256=a.sha(sd / 'source_pool_top10.npz'),
            target_pool_sha256=a.sha(sd / 'target_pool_top10.npz'),
            source_random5_members_sha256=a.sha(sd / 'source_random5_members.npz'),
            target_random5_members_sha256=a.sha(sd / 'target_random5_members.npz'),
            source_indices_sha256=src_hash,
        )

(SUMMARY / 'stage1_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print('MANIFEST_WRITTEN')
print('files hashed:', len(manifest['files']))
print('units recorded:', len(manifest['units']))
print('target_labels_read:', manifest['target_labels_read'])
