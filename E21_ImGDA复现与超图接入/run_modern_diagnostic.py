from pathlib import Path
import sys,runpy,os
r=Path(__file__).resolve().parent
sys.path[:0]=[str(r/'vendor'),str(r/'author_modern')]
os.environ['E21_DIAGNOSTIC']='1';os.environ['E18_OUTPUT']=str(r/'modern_diagnostic')
sys.argv=[str(r/'author_modern/diagnose.py'),'--epochs','10']
runpy.run_path(sys.argv[0],run_name='__main__')
