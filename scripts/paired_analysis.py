"""Recompute paired, patient-level test Dice differences from metric CSV files."""
import argparse,csv,json
from pathlib import Path
import numpy as np
CLASSES=['femoral_cartilage','medial_tibial_cartilage','lateral_tibial_cartilage']
def read(path):
    rows=list(csv.DictReader(path.open()));out={}
    for r in rows:
        key=(r['case_id'],r['class'])
        if key in out:raise ValueError(f'Duplicate {key}')
        if r['status']!='ok':raise ValueError('Inspect empty-mask policies before this paired analysis')
        out[key]=float(r['dice'])
    ids=sorted({k[0] for k in out})
    return ids,np.array([[out[(i,c)] for c in CLASSES] for i in ids])
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--two-d',type=Path,default=Path('reports/test_paired/2d/per_case_metrics.csv'))
    p.add_argument('--three-d',type=Path,default=Path('reports/test_paired/3d/per_case_metrics.csv'))
    p.add_argument('--output',type=Path,default=Path('reports/paired_recomputed.json'))
    p.add_argument('--resamples',type=int,default=50000);p.add_argument('--seed',type=int,default=20260928)
    a=p.parse_args();ids,x=read(a.two_d);ids3,y=read(a.three_d)
    if ids!=ids3:raise ValueError('Patient sets differ')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Undefined Dice')
    rng=np.random.default_rng(a.seed);stats=[]
    # Resample patients, preserving pairing and all three tissues within a patient.
    for k,label in enumerate(['macro']+CLASSES):
        rng=np.random.default_rng(a.seed)
        u=x.mean(1) if k==0 else x[:,k-1];v=y.mean(1) if k==0 else y[:,k-1];d=v-u
        boot=np.empty(a.resamples)
        for start in range(0,a.resamples,1000):
            n=min(1000,a.resamples-start);idx=rng.integers(0,len(ids),size=(n,len(ids)))
            boot[start:start+n]=d[idx].mean(1)
        stats.append(dict(label=label,mean_2d=float(u.mean()),mean_3d=float(v.mean()),delta=float(d.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),improved=int((d>0).sum()),worse=int((d<0).sum())))
    result=dict(n_cases=len(ids),bootstrap_samples=a.resamples,seed=a.seed,statistics=stats)
    a.output.parent.mkdir(exist_ok=True,parents=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
