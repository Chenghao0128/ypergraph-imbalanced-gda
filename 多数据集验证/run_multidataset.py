"""Reuse unchanged pilot training core with separately prepared ASN data/cache.
Names acm/citation/dblp here denote ASN single-label subsets, NOT old UDAGCN data.
"""
from pathlib import Path
import sys
import numpy as np
import scipy.sparse as sp
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'UDAGCN_超图实验'))
import run_experiment as exp

def load_prepared(name):
    if name not in ['acm','citation','dblp']:raise ValueError('unknown ASN domain')
    p=ROOT/'prepared'
    return sp.load_npz(p/f'{name}_x.npz'),sp.load_npz(p/f'{name}_a.npz'),np.load(p/f'{name}_y.npy')

if __name__=='__main__':
    (ROOT/'cache').mkdir(exist_ok=True)
    exp.ROOT=ROOT
    exp.load_domain=load_prepared
    exp.main()
