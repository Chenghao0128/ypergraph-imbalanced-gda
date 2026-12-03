from pathlib import Path
import json,csv,hashlib,datetime
R=Path(r'E:\知识图谱图的域迁移问题\实验');N=R/'E47A_封账复核_2026-11-30';S=N/'summary';O=R/'E47A_结构收益条件审计'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def new(p,text):
    assert not p.exists(),str(p);p.write_text(text,encoding='utf-8')
m=read(S/'stage1_manifest.json');v=read(S/'verification.json');supp=read(S/'supplementary_no_target_probability_manifest.json')
assert sha(S/'stage1_manifest.json')==v['stage1_manifest_sha256']
assert m['target_labels_read'] is False and supp['target_labels_read'] is False
for fn,h in m['files'].items():assert sha(S/fn)==h,fn
for fn,h in supp['files'].items():assert sha(S/fn)==h,fn
for fn,x in read(N/'legacy_snapshot.json')['files'].items():assert sha(O/fn)==x['sha256'],fn
assert len(supp['results'])==9 and all(x['matches_sealed_stage1_predictions_and_confidence'] for x in supp['results'])
new(N/'README.md','''# E47A 封账复核（2026-11-30）

状态：完成，披露历史协议偏差。原 E47A 输出原样保留。没有训练、调参、重跑旧实验或启动 E47B；没有提交或推送 Git。

正式阅读入口：

- [实验方案](实验方案.md)
- [实验结果](summary/实验结果.md)
- [中文失败分析](summary/实验分析.md)
- [Stage1封存manifest](summary/stage1_manifest.json)
- [实测核验](summary/verification.json)
- [最终交付核验](summary/closeout_verification.json)
- [全部文件交付SHA](summary/delivery_manifest.json)
- [实验记录](../实验记录/47A_结构收益条件审计.md)

历史隔离证据不足，不能回填成通过。新 Stage1 的 target_labels_read=false 仅指使用剥离副本的独立进程；export 前处理明确会反序列化带标签容器。原型按冻结定义修正，非proto逐中心数组与旧版完全相同。

安全执行入口为 e47a_closeout.py 的 export / stage1 / stage2 三个独立进程，且只可在全新输出目录按方案执行；断点或重复运行会拒绝覆盖。audit.py 是复用的计算辅助模块，封账流程通过 wrapper 注入无标签加载器；不得直接运行 audit.py 的原有命令行入口，它仍保留历史默认加载器。e47a_report.py 负责中文报告和补充图，不得重复运行覆盖已有结果。

逐节点完整概率另在 Stage2 后由 e47a_probability_evidence.py 仅从去标签输入重放并补存，匹配此前封存的预测和置信度；其时间真实记录，不冒充Stage2前证据。supplementary_no_target_node_probabilities_*.npz含source/target全局概率、source共享路径概率和显式center_id；标识可结合文件名task/seed和字段前缀还原。读取日志和哈希见 supplementary_no_target_probability_manifest.json。原Stage1 manifest和其封存文件未改变。

主指标和逐类P/R/F1、预测分布的CSV均来自已有固定末轮预测复算；没有重训练。反向无结构比较是base200，非等预算普通续训。所有均值±标准差使用三种子样本标准差。n=9相关仅描述，3个配对反向点独立列出，不作相关结论。

inputs中的权重/数据副本以及summary中的NPZ大文件按现有.gitignore保留本机；代码、小型CSV、图和文档尚未提交。
''')
verification=dict(status='completed_with_disclosed_protocol_deviations',completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    base_verification_sha256=sha(S/'verification.json'),stage1_manifest_sha256=sha(S/'stage1_manifest.json'),
    stage1_seal_still_matches=True,legacy_evidence_unchanged=True,supplemental_full_probability_units=9,
    supplemental_probabilities_equal_sealed_stage1_predictions_and_confidence=True,supplement_generated_after_stage2=True,
    target_labels_read_in_supplement=False,new_training_steps=0,stage1_coverage_units=36,posthoc_fixed_endpoint_evaluations=27,
    all_plots_visually_reviewed=True,plot_count=len(list(S.glob('*.png'))),
    caveats=['Legacy Stage1 missing contemporaneous manifest and target labels deserialized by data loader',
             'Export preprocessing deserialized target-label containers; only the separate replay Stage1 is label-free',
             'E34/E35 lack historical base-checkpoint file SHA; exact specified path/epoch and current SHA verified',
             'Forward/Twitch training RNG unpaired; reverse no_structure comparator is base200',
             'Legacy prototype formula corrected only in new directory',
             'Binary max-softmax<0.5 statistic degenerates to zero; no threshold selected'],
    source_and_target_full_probabilities_manifest_sha256=sha(S/'supplementary_no_target_probability_manifest.json'),
    git_committed=False,git_pushed=False,E47B_started=False)
new(S/'closeout_verification.json',json.dumps(verification,ensure_ascii=False,indent=2))
files={str(p.relative_to(N)):dict(sha256=sha(p),size=p.stat().st_size) for p in sorted(N.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
external={str(p.relative_to(R)):sha(p) for p in [R/'README.md',R/'实验记录'/'47A_结构收益条件审计.md']}
new(S/'delivery_manifest.json',json.dumps(dict(completed_at=verification['completed_at'],stage1_seal_preserved=True,files=files,external_files=external),ensure_ascii=False,indent=2))
print('FINAL_VERIFICATION_OK',len(files),'files;',verification['plot_count'],'plots; legacy unchanged; stage1 seal unchanged')
