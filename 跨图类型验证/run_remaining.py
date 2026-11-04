"""Archive invalid semantic trials, then run canonical WebKB and null controls."""
from pathlib import Path
import json,hashlib,subprocess,sys
ROOT=Path(__file__).resolve().parent
excluded=[]
for path in (ROOT/'results').glob('webkb_*_if0_seed200_*.json'):
    excluded.append(dict(path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        reason='released numeric labels represent different named classes across universities; not valid closed-set GDA'))
assert len(excluded)==18
(ROOT/'excluded_webkb_trials.json').write_text(json.dumps(excluded,ensure_ascii=False,indent=2),encoding='utf8')
(ROOT/'results'/'README.md').write_text('# 结果目录说明\n\nAirport/Twitch为正式试跑。此目录所有webkb_前缀文件均为标签语义未对齐的18次试跑，保留审计但不得纳入GDA性能结论。正式WebKB结果在../results_webkb_aligned/。具名类别对齐证据见../label_semantics_audit.json。\n',encoding='utf8')
for script in ['run_aligned_batch.py','run_null_batch.py']:
    subprocess.run([sys.executable,'-X','utf8',str(ROOT/script)],check=True)
