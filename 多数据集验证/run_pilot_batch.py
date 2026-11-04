"""Historical pilot reproduction; explicitly retain its legacy loss recipe."""
import argparse,subprocess,sys
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--pairs',nargs='+',required=True);args=ap.parse_args()
root=Path(__file__).resolve().parent
for pair in args.pairs:
    s,t=pair.split(':')
    subprocess.run([sys.executable,'-X','utf8',str(root/'run_multidataset.py'),
                    '--source',s,'--target',t,'--ifs','20','--seeds','200',
                    '--variants','baseline','generator','--legacy-mean-penalty','--epochs','200','--threads','2',
                    '--output','pilot20_results'],check=True)
