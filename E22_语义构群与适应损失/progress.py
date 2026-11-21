from pathlib import Path
import json
R=Path(__file__).resolve().parent;lines=['# E22 运行状态','', '计划：三种构群×两种损失，seed0，固定200轮；不提交Git。',''];done=0
for structure in ['baseline','top5','semantic']:
 for recipe in ['source','full']:
  p=R/'results'/(structure+'_'+recipe);result=p/'result.json'
  if result.exists():state='已完成200轮';done+=1
  else:
   traces=sorted(p.glob('history_attempt*.jsonl')) if p.exists() else []
   if traces:
    rows=[s for s in traces[-1].read_text().splitlines() if s.strip()];d=json.loads(rows[-1]) if rows else {};state=f"训练至{d.get('epoch',0)}/200轮；loss={d.get('loss','NA')}"
   else:state='待开始'
   if p.exists() and list(p.glob('failure_attempt*.json')):state+='（有失败记录，需核对是否已恢复）'
  lines.append('- '+structure+' / '+recipe+'：'+state)
lines+=['',f'完整结果：{done}/6。目标指标只在固定训练结束后评价。'];(R/'运行状态.md').write_text('\n'.join(lines)+'\n',encoding='utf8');print('\n'.join(lines))
