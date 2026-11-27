import sys, importlib.util, csv

HERE = r'E:\知识图谱图的域迁移问题\实验\E47A_结构收益条件审计'
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location('audit', HERE + r'\audit.py')
a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)

agg_rows = list(csv.DictReader(open(a.SUMMARY / 'no_target_metrics_seedwise.csv', encoding='utf-8')))
ec_rows = list(csv.DictReader(open(a.SUMMARY / 'effect_context.csv', encoding='utf-8')))
print('agg_rows', len(agg_rows), 'ec_rows', len(ec_rows))

a.make_stage1_figures(None, agg_rows, ec_rows)
print('FIGURES_TEST_OK')
