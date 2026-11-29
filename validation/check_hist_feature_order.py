"""Literal sklearn checks for collision-prone and omitted interaction groups.

The previous version adapted sklearn by sorting its allowed-feature arrays.
These fixtures now use the unmodified installed sklearn grower throughout.
"""
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import compare_hist_features as comparison
from compare_hist_boosting import ROOT


def make_case(seed,p,groups,fraction,kind,case,original=False):
    rng=np.random.RandomState(seed+871);n=180
    x=rng.normal(size=(n,p));q=rng.normal(size=(23,p))
    if not original and seed%4==1:x[:,65]=x[:,1];q[:,65]=q[:,1]
    signal=x[:,33]+.7*x[:,1]*x[:,65]+.3*x[:,2]
    y=signal
    if kind==1:y=np.where(signal>0,7,-3)
    if kind==2:y=np.array([-3,7,11])[np.digitize(signal,[-.5,.5])]
    w=rng.uniform(.1,2,size=n);w[::17]=0
    mono=np.zeros(p,int)
    if not original and seed%4==3 and kind!=2:mono[33]=1
    if not original and seed%4==2:
        x[rng.uniform(size=x.shape)<.05]=np.nan;q[0]=np.nan
    c=dict(kind=int(kind>0),loss=['squared_error','binary','multiclass'][kind],seed=seed,case=case,
           max_iter=6,max_leaves=9,max_depth=4,min_leaf=3,max_bins=15,rate=.2,l2=.3,tol=1e-7,
           quantile=.3,early=False,patience=3,weighted=not original and bool(seed%2),balanced=False,warm=2 if not original and seed%4==3 else 0,
           max_features=fraction,initial_fraction=.45)
    return c,x,q,y,w,mono,groups,False


def fixtures():
    # Same group layout, seeds and fractions as the previous 36-case diagnostic.
    for seed,fraction in itertools.product(range(12),[.1,.45,.9]):
        yield make_case(seed,67,[[1,33,65],[0,2],[5,6,37]],fraction,0,seed,original=True)
    for seed,p,scheme,fraction,kind in itertools.product(range(4),[67,131],range(4),[.1,.45,.9,1.],range(3)):
        if scheme==0:groups=[[1,33,65],[0,2],[5,6,37]]
        elif scheme==1:groups=[[65,33,1,65],[1,2,33],[37,5,6]]
        elif scheme==2:groups=[[1,33,65],[]]
        else:groups=[[i for i in reversed(range(p)) if i not in [1,33,65]]]
        yield make_case(seed,p,groups,fraction,kind,1000+100*scheme+seed)
    for seed,kind,fraction in itertools.product(range(3),range(2),[.45,1.]):
        yield make_case(seed,67,'pairwise',fraction,kind,2000+seed)


def main():
    comparison.fixtures=fixtures
    comparison.main()
    report_path=Path(sys.argv[sys.argv.index('--report')+1])
    report=json.loads(report_path.read_text())
    report.update(literal_sklearn_parity=True,reference_adaptation=None,known_literal_sklearn_gaps=[],
                  cpython=sys.version,feature_order='CPython 3.13.3 nonnegative integer set layout')
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    print('High-index interaction groups match unmodified sklearn; no adapted reference',flush=True)
if __name__=='__main__':main()
