from common import *

torch.set_num_threads(2);g,idx,rebuilt,fc=load_data();y=g['source_y'].numpy();report={}
for structure in ['top5','semantic']:
 b=sp.load_npz(R/'prepared'/(structure+'.npz'));p=(b@b.T).tocoo();off=p.row!=p.col;same=y[p.row]==y[p.col];mass=p.data.astype('float64');records=[]
 for k in range(5):
  mask=off&(y[p.row]==k);den=mass[mask].sum();records.append(dict(class_id=k,off_diagonal_same_class_mass_fraction=float(mass[mask&same].sum()/den)))
 report[structure]=dict(weighted_projection_nnz=p.nnz,off_diagonal_same_class_mass_fraction=float(mass[off&same].sum()/mass[off].sum()),diagonal_mass_fraction=float(mass[~off].sum()/mass.sum()),per_source_class=records,note='Source labels used only for posthoc operator audit; P=B BT. Original binary groups retained, so even label-constrained H is not a perfectly class-block-diagonal operator.')
(R/'propagation_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
