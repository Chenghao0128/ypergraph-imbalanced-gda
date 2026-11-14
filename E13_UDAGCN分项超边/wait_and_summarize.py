from pathlib import Path
import subprocess,sys,time
R=Path(__file__).resolve().parent
while len(list(R.glob('results_seed*/*.json')))<60:time.sleep(30)
# JSON is written before plots; wait for every visualization to finish.
while len(list(R.glob('results_seed*/*_target_h.png')))<60:time.sleep(10)
subprocess.run([sys.executable,'-X','utf8',str(R/'summarize.py')],check=True)
