"""RandomTreesEmbedding missing-feature leaf encoding, sparse paths and warm encoder rebuilds."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,sys
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import compare_tree_embedding as adapter

def fixtures(seeds,extended=False):
    for seed,pattern,setting,weighted in itertools.product(seeds,range(7),range(3),[False,True]):
        rng=np.random.RandomState(seed+pattern);n,p=19,3
        x=rng.normal(size=(n,p));w=np.resize([1.,0.,.5,2.,3.],n) if weighted else None
        if pattern==0:x[rng.uniform(size=x.shape)<.2]=np.nan
        if pattern==1:x[0,:]=np.nan
        if pattern==2:x[:,0]=np.nan
        if pattern==3:x[:,:]=np.nan
        if pattern==4:x[::2,0]=np.nan
        if pattern==5:x[:2,:]=np.nan
        if pattern==6:x[:,0]=np.where(np.arange(n)%3==0,np.nan,1.)
        q=x[:7].copy()
        base=dict(x=x,q=q,nt=4,depth=4,leaf=1,split=2,decrease=0.,seed=seed,w=w,warm=False,
                  method=setting,budget=5 if setting==2 else 0,weight_fraction=.05 if setting==1 else 0.,
                  leaf_fraction=.1 if setting==2 else None,split_fraction=.2 if setting==2 else None)
        stages=[base]
        if setting==2:
            stages[0]=dict(base,nt=2,warm=True)
            stages.append(dict(base,nt=4,warm=True,method=2))
            # Equal tree counts regenerate leaf categories using current NaN rows.
            current=x[:11].copy();stages.append(dict(base,x=current,q=current[:7],nt=4,warm=True,
                w=None if w is None else w[:11],method=1))
            stages.append(dict(base,nt=3,warm=False,method=3))
        case=(pattern*3+setting)*2+int(weighted)
        yield seed,case,stages

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--seeds',type=int,nargs='+',default=[7,42]);a=ap.parse_args()
    adapter.fixtures=fixtures
    sys.argv=[str(Path(__file__)),'--executable',str(a.executable),'--report',str(a.report),
              '--seeds',*map(str,a.seeds),'--extended']
    adapter.main()
    data=json.loads(a.report.read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    import sklearn,sklearn.tree._utils as tree_utils
    root=Path(sklearn.__file__).parent
    paths=[Path(__file__),Path(adapter.__file__),Path(tree_utils.__file__),root/'tree/_utils.pyx',root/'tree/_partitioner.pyx']
    data['missing_source_sha256']={str(p):sha(p) for p in paths};data['missing_features']=True
    a.report.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
