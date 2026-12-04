"""SpectralEmbedding and functional ARPACK/LOBPCG against installed Source."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.manifold import SpectralEmbedding,spectral_embedding
source=importlib.import_module('sklearn.manifold._spectral_embedding')
arpack_source=importlib.import_module('scipy.sparse.linalg._eigen.arpack.arpack')


def fixtures():
    base=dict(n=32,k=3,solver=0,seed=7,tol=-1.,normalized=1,drop=1,sparse=0,mode=0,affinity='precomputed',kind='weighted',neighbors=7)
    for n,solver,seed,normalized,drop,sparse in itertools.product([32,64],range(2),[0,7],range(2),range(2),range(2)):
        yield {**base,**dict(n=n,solver=solver,seed=seed,normalized=normalized,drop=drop,sparse=sparse,tol=1e-10)}
    for solver,affinity,sparse in itertools.product(range(2),['rbf','nearest_neighbors','precomputed','precomputed_nearest_neighbors'],range(2)):
        yield {**base,**dict(n=40,solver=solver,affinity=affinity,sparse=sparse,mode=1,kind='features',tol=1e-10)}
    for n,solver,sparse in itertools.product([5,77],range(2),range(2)):
        yield {**base,**dict(n=n,k=1,solver=solver,sparse=sparse,kind='singular',tol=1e-10)}
    for n,solver,sparse in itertools.product([5,32,64],range(2),range(2)):
        yield {**base,**dict(n=n,k=1,solver=solver,sparse=sparse,tol=-1.)}
    for k,solver,sparse,drop in itertools.product([4,8],range(2),range(2),range(2)):
        yield {**base,**dict(n=5,k=k,solver=solver,sparse=sparse,drop=drop,tol=1e-10)}
    for solver,sparse in itertools.product(range(2),range(2)):
        yield {**base,**dict(n=1,k=1,solver=solver,sparse=sparse,tol=1e-10)}
    for change in [dict(tol=-2.),dict(tol=float('nan')),dict(tol=float('inf')),dict(seed=-1),
                   dict(k=0),dict(k=-1),dict(solver=-1),dict(kind='nan'),dict(kind='inf'),
                   dict(kind='rect'),dict(kind='negative_degree'),dict(mode=1,affinity='bad'),
                   dict(mode=1,affinity='rbf',gamma=-2.),dict(mode=1,affinity='rbf',gamma=float('nan')),
                   dict(mode=1,affinity='rbf',neighbors=-1),dict(mode=1,affinity='rbf',n=1)]:
        yield {**base,**change}
    for mode,solver,sparse,kind in itertools.product(range(2),range(2),range(2),['nan','inf']):
        yield {**base,**dict(mode=mode,solver=solver,sparse=sparse,kind=kind)}
    for affinity,sparse in itertools.product(['rbf','nearest_neighbors','precomputed','precomputed_nearest_neighbors'],range(2)):
        yield {**base,**dict(n=40,mode=1,kind='features',affinity=affinity,sparse=sparse,gamma=-1.,neighbors=0)}
    for solver in range(2):
        yield {**base,**dict(solver=solver,tol=0.)}


def run(executable,report,start=0,limit=None):
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(source.__file__),Path(arpack_source.__file__)]}
    records=[];cases=list(fixtures())
    with tempfile.TemporaryDirectory(prefix='fsklearn-spectral-arpack-inputs-') as temporary:
        file=Path(temporary)/'input.txt'
        for number,c in enumerate(cases):
            if number<start or limit is not None and number>=start+limit:continue
            n=c['n'];rng=np.random.RandomState(671+c['seed']);rows=np.arange(n)[:,None]
            x=np.column_stack([rows[:,0]/n,np.sin(.17*rows[:,0]),np.cos(.07*rows[:,0])])
            t=np.arange(n)/n
            a=np.exp(-3*(t[:,None]-t[None,:])**2)+.2*(rng.uniform(size=(n,n)))
            a=.5*(a+a.T);np.fill_diagonal(a,1.)
            if c['kind']=='singular':
                a=rng.uniform(.3,1.3,size=(n,n));a=.5*(a+a.T)
                a[1,:]=a[:,1]=1;a[2,:]=a[:,2]=1
                a[1,2]=a[2,1]=-2*(n-2)/3;np.fill_diagonal(a,0)
            data=a if c['mode']==0 or c['affinity']=='precomputed' else x
            if c['affinity']=='precomputed_nearest_neighbors' and c['mode']:
                data=np.linalg.norm(x[:,None,:]-x[None,:,:],axis=2)
            if c['kind']=='nan':data[0,0]=np.nan
            if c['kind']=='inf':data[0,0]=np.inf
            if c['kind']=='rect':data=data[:,:-1]
            if c['kind']=='negative_degree':data[0,1]=data[1,0]=-n
            operand=csr_matrix(data) if c['sparse'] else data
            error=None;messages=[];caught=[];trace=[]
            def recorded(function,label):
                def call(*args,**kwargs):
                    trace.append(label)
                    return function(*args,**kwargs)
                return call
            try:
                with ExitStack() as stack, warnings.catch_warnings(record=True) as caught:
                    for name,label in [('eigsh','arpack'),('lobpcg','lobpcg'),('eigh','dense')]:
                        stack.enter_context(patch.object(source,name,recorded(getattr(source,name),label)))
                    stack.enter_context(patch.object(arpack_source,'eigh',recorded(arpack_source.eigh,'dense')))
                    warnings.simplefilter('always')
                    options=dict(n_components=c['k'],eigen_solver='bad' if c['solver']<0 else 'arpack' if c['solver']==0 else 'lobpcg',random_state=c['seed'],eigen_tol='auto' if c['tol']==-1 else c['tol'])
                    if c['mode']==0:
                        expected=spectral_embedding(operand,norm_laplacian=bool(c['normalized']),drop_first=bool(c['drop']),**options);expected_affinity=data
                    else:
                        model=SpectralEmbedding(affinity=c['affinity'],gamma=None if c.get('gamma',.3)==-1 else c.get('gamma',.3),n_neighbors=None if c['neighbors']==0 else c['neighbors'],**options)
                        expected=model.fit_transform(operand);expected_affinity=model.affinity_matrix_
                        if hasattr(expected_affinity,'toarray'):expected_affinity=expected_affinity.toarray()
                    messages=[str(w.message) for w in caught]
            except Exception as exc:error=type(exc).__name__+': '+str(exc)
            messages=[str(w.message) for w in caught]
            header=[n,data.shape[1],c['k'],c['solver'],c['seed'],c['tol'],c['normalized'],c['drop'],c['sparse'],c['mode'],c.get('gamma',.3),c['neighbors']]
            file.write_text(' '.join(map(str,header))+'\n'+c['affinity']+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in data)+'\n')
            p=subprocess.run([str(executable),str(file)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];metrics={}
            if error is not None:
                if p.returncode==0 or 'fscikit-learn:' not in p.stdout+p.stderr:differences.append('controlled rejection')
            elif p.returncode:differences.append('native execution')
            else:
                lines=p.stdout.splitlines();meta=lines[0].split();actual=np.fromstring(lines[1],sep=' ').reshape(n,int(meta[1]),order='F')
                actual_affinity=np.fromstring(lines[2],sep=' ').reshape(n,n,order='F')
                if trace and meta[4]!=trace[-1]:differences.append('actual solver route')
                for name,value,wanted in [('embedding',actual,expected),('affinity',actual_affinity,expected_affinity)]:
                    passed=value.shape==wanted.shape and np.allclose(value,wanted,rtol=3e-7,atol=3e-9,equal_nan=name=='affinity')
                    if not passed:differences.append(name)
                    finite=np.isfinite(value)&np.isfinite(wanted) if value.shape==wanted.shape else np.zeros(0,dtype=bool)
                    metrics[name]=float(np.max(np.abs(value[finite]-wanted[finite]))) if finite.any() else 0.
            records.append(dict(case=number,config=c,source_error=error,source_solver_trace=trace,warnings=messages,differences=differences,metrics=metrics,stdout=p.stdout,stderr=p.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[r['case'] for r in records if r['differences']]
    report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(dict(configurations=len(records),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Spectral ARPACK/LOBPCG:',len(records),'cases; differences:',failures,flush=True)
    return not failures

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--executable',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--limit',type=int);a=p.parse_args()
    raise SystemExit(not run(a.executable.resolve(),a.report,a.start,a.limit))
