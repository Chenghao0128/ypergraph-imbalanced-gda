import sys, importlib.util
import numpy as np

HERE = r'E:\知识图谱图的域迁移问题\实验\E47A_结构收益条件审计'
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location('audit', HERE + r'\audit.py')
a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)

u = a.compute_unit('airport_usa_to_airport_europe', 0)
print('task', u['task'], 'seed', u['seed'], 'n_classes', u['n_classes'])
ok = True
for st in a.STRUCTURES:
    for dm in a.DOMAINS:
        f = u['fields'][(st, dm)]
        n = f['member_ids'].shape[0]
        assert f['member_ids'].shape == (n, 5), f'shape {f["member_ids"].shape}'
        assert int(f['self_member_count'].sum()) == 0, 'self member detected'
        assert int(f['oob_member_count'].sum()) == 0, 'out-of-range member detected'
        assert np.isfinite(f['emb_cos_cm_mean']).all(), 'non-finite emb cosine'
        assert np.isfinite(f['input_cos_cm_mean']).all(), 'non-finite input cosine'
        print(f'{st:8s} {dm:6s} members={f["member_ids"].shape} '
              f'emb_cm_mean={float(f["emb_cos_cm_mean"].mean()):.4f} '
              f'input_cm_mean={float(f["input_cos_cm_mean"].mean()):.4f} '
              f'pred_agree={float(f["member_pred_agree_ratio"].mean()):.4f} '
              f'proto_agree={float(f["member_proto_agree_ratio"].mean()):.4f} '
              f'dup/self/oob={int(f["dup_member_count"].sum())}/{int(f["self_member_count"].sum())}/{int(f["oob_member_count"].sum())}')
print('source true-same top5   =', round(float(u['fields'][('top5', 'source')]['member_true_same_ratio'].mean()), 4))
print('source true-same random5=', round(float(u['fields'][('random5', 'source')]['member_true_same_ratio'].mean()), 4))
print('prior_true  =', np.round(u['prior_true_source'], 3).tolist())
print('prior_base_t=', np.round(u['prior_base_t'], 3).tolist())
print('js_true =', round(u['js_true_vs_target'], 4), ' js_pred =', round(u['js_pred_vs_target'], 4),
      ' maxfrac_t =', round(u['max_pred_frac_t'], 4), ' lowconf_t =', round(u['low_conf_frac_t'], 4))
print('FIRST_CHECK_OK' if ok else 'FIRST_CHECK_FAILED')
