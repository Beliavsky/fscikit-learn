"""NaN-feature forests: complete components, bootstrap/OOB state and staged warm fits."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,sys
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np

def criteria(kind):
    return ['gini','entropy','log_loss'] if kind=='classification' else ['squared_error','friedman_mse','poisson']

def cold_fixtures(kind):
    for mode,criterion,seed,q,pattern,setting,weighted in itertools.product(
            [0,1],criteria(kind),[7,42],[1,2],range(4),range(3),[False,True]):
        n=19;p=3;rng=np.random.RandomState(seed+q)
        x=rng.normal(size=(n,p));y=rng.randint(0,2 if q>1 else 3,size=(n,q))
        if kind=='regression':y=y.astype(float)+1
        if pattern==0:x[rng.uniform(size=x.shape)<.2]=np.nan
        if pattern==1:x[0,:]=np.nan
        if pattern==2:x[:,0]=np.nan
        if pattern==3:x[y[:,0]>np.median(y[:,0]),0]=np.nan;x[0,:]=np.nan
        w=np.resize([1.,0.,.5,2.,3.],n) if weighted else None
        c=dict(mode=mode,criterion=criterion,seed=seed,q=q,n=n,p=p,nt=3,
               boot=int(setting>0),ns=7 if setting==2 else 0,oob=int(setting>0),
               weighted=weighted,depth=4,budget=6 if setting==2 else 0,nf=0,
               leaf=2 if pattern==3 else 1,alpha=.01 if pattern==2 else 0.,decrease=0.,pattern=pattern)
        if kind=='classification':c['cw']=pattern
        yield c,x,y,w

def warm_fixtures(kind):
    for sequence,(mode,criterion,seed,q,path) in enumerate(itertools.product(
            [0,1],criteria(kind),[7,42],[1,2],range(2))):
        for step in range(4):
            n=19;p=3;rng=np.random.RandomState(seed+q+step)
            x=rng.normal(size=(n,p));y=rng.randint(0,2,size=(n,q))
            if kind=='regression':y=y.astype(float)+1
            x[rng.uniform(size=x.shape)<(.15 if step%2 else .3)]=np.nan
            if step==1:x[0,:]=np.nan
            if step==3:x[:,0]=np.nan
            w=np.resize([1.,0.,.5,2.,3.],n)
            boot=int(path==0 or step!=1)
            c=dict(sequence=sequence,step=step,reset=int(step==0),warm=int(path==0 or step!=2),
                   mode=mode,criterion=criterion,seed=seed,q=q,n=n,p=p,
                   nt=([2,2,5,7] if path==0 else [2,4,3,6])[step],boot=boot,
                   ns=7 if boot and step>1 else 0,oob=boot,weighted=seed==7,depth=4,
                   budget=6 if step%2 else 0,nf=0,leaf=1,alpha=.01 if step==3 else 0.,decrease=0.,
                   cw=step%4 if kind=='classification' else 0,path=path)
            yield c,x,y,w

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['classification','regression'],required=True)
    ap.add_argument('--warm',action='store_true');ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    if a.warm:
        import compare_forest_warm_start as adapter
        adapter.fixtures=warm_fixtures
    elif a.kind=='classification':
        import compare_joint_class_forests as adapter
        adapter.fixtures=lambda:cold_fixtures(a.kind)
    else:
        import compare_joint_forests as adapter
        adapter.fixtures=lambda:cold_fixtures(a.kind)
    sys.argv=[str(Path(__file__)),'--executable',str(a.executable),'--report',str(a.report)]
    if a.warm:sys.argv+=['--kind',a.kind]
    adapter.main()
    data=json.loads(a.report.read_text());data['missing_fixtures']=True
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    import sklearn,sklearn.tree._utils as tree_utils
    root=Path(sklearn.__file__).parent
    paths=[Path(__file__),Path(adapter.__file__),Path(tree_utils.__file__),
           root/'ensemble/_forest.py',root/'tree/_classes.py',root/'tree/_utils.pyx']
    data['missing_source_sha256']={str(p):sha(p) for p in paths}
    a.report.write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':main()
