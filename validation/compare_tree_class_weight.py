"""Standalone CART/ExtraTree class maps, balanced labels and expanded IEEE weights."""
from pathlib import Path
import argparse,hashlib,itertools,json,sys
import numpy as np
import compare_tree_missing as adapter


def mapping(labels,scheme,column):
    if scheme==2:return {int(v):.25+i+column/3 for i,v in enumerate(labels)}
    if scheme==3:return {int(labels[0]):0.}
    if scheme==4:return {int(v):(-.1 if i==0 else 1.+i) for i,v in enumerate(labels)}
    return {**{int(v):1.+i for i,v in enumerate(labels)},999:np.inf}


def fixtures(quick=False):
    for seed,(n,p,q),kind,criterion,scheme,setting in itertools.product(
        [7] if quick else [0,7,42],[(19,3,1),(23,4,2)] if quick else [(19,3,1),(23,4,2),(17,2,3)],
        [0,2,4],['gini'] if quick else ['gini','entropy','log_loss'],range(6),range(2 if quick else 4)):
        rng=np.random.RandomState(seed+q);x=rng.normal(size=(n,p))
        y=np.column_stack([np.resize(np.arange(2+k)*7-3,n) for k in range(q)]);rng.shuffle(y)
        query=np.vstack([x[:4],rng.normal(size=(3,p))]);w=rng.uniform(.1,2,n);w[0]=0
        if setting==1:
            x[rng.uniform(size=x.shape)<.2]=np.nan;query[0,:]=np.nan
        if setting==3:x[:,0]=1;w[::5]*=-.1
        cw=None if scheme==0 else 'balanced' if scheme==1 else [mapping(np.unique(y[:,k]),scheme,k) for k in range(q)]
        if q==1 and isinstance(cw,list):cw=cw[0]
        c=dict(seed=seed,n=n,p=p,q=q,kind=kind,criterion=criterion,budget=6 if setting==1 else 0,
            leaf=2 if setting==2 else 1,nf=1 if setting==3 else 0,weighted=setting!=0,alpha=.01 if setting==2 else 0.,
            fraction=.05 if setting==2 else 0.,class_weight=cw,scheme=scheme,setting=setting)
        yield c,x,y,query,w
    if quick:return
    for seed,q,kind,criterion,value in itertools.product([7,42],[1,2],[0,2,4],['gini','entropy','log_loss'],
                                                        [np.nan,np.inf,-np.inf,0.,-1.,1.e308]):
        n,p=19,3;rng=np.random.RandomState(seed);x=rng.normal(size=(n,p))
        y=np.column_stack([np.resize([-3,9],n) for _ in range(q)])
        cw=[{-3:value,9:1.} for _ in range(q)]
        if q==1:cw=cw[0]
        w=np.resize([0.,1.,.5,2.],n)
        c=dict(seed=seed,n=n,p=p,q=q,kind=kind,criterion=criterion,budget=0,leaf=1,nf=0,
               weighted=True,alpha=0.,fraction=0.,class_weight=cw,scheme='ieee')
        yield c,x,y,x[:6],w
    for seed,kind,criterion,scheme in itertools.product([7,42],[0,2,4],['gini','entropy','log_loss'],range(3)):
        n,p=23,3;rng=np.random.RandomState(seed);x=rng.normal(size=(n,p));y=np.resize([-3,9],n)[:,None]
        cw='balanced' if scheme==0 else {-3:.2,9:2.} if scheme==1 else []
        c=dict(seed=seed,n=n,p=p,q=1,kind=kind,criterion=criterion,budget=5,leaf=1,nf=0,
               weighted=True,alpha=.01,fraction=.05,class_weight=cw,monotonic=[1,-1,0],scheme='monotonic')
        yield c,x,y,x[:7],rng.uniform(.2,2,n)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--quick',action='store_true');a=ap.parse_args()
    adapter.fixtures=lambda:fixtures(a.quick)
    sys.argv=[str(Path(__file__)),'--executable',str(a.executable),'--report',str(a.report)]
    try:adapter.main()
    except SystemExit as error:
        if error.code not in (0,None):raise
    d=json.loads(a.report.read_text());d['class_weights']=True;d['quick']=a.quick
    d['class_weight_validator_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    import sklearn
    path=Path(sklearn.__file__).parent/'utils/class_weight.py'
    d['missing_source_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    a.report.write_text(json.dumps(d,indent=2)+'\n')


if __name__=='__main__':main()
