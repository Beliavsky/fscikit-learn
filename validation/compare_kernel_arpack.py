"""KernelPCA ARPACK/auto against sklearn 1.6.1, including algebraic spectra."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from sklearn.decomposition import KernelPCA
from sklearn.metrics.pairwise import rbf_kernel
import sklearn
from compare_kernel_sparse import raw
import sklearn.decomposition._kernel_pca as source
import scipy.sparse.linalg._eigen.arpack as arpack_source
from scipy.sparse.linalg._eigen.arpack import _arpack


def fixtures():
    base=dict(n=33,p=5,k=3,kernel=1,solver=0,train=0,query=0,seed=7,tol=0.,max_iter=0,inverse=0,remove=1,data='normal')
    for n,kernel,seed,storage,solver in itertools.product([33,221],range(5),[0,7],range(4),range(2)):
        yield {**base,**dict(n=n,kernel=kernel,seed=seed,train=storage//2,query=storage%2,solver=solver,tol=.001 if (seed+storage)%2 else 0.)}
    for n,k in itertools.product([199,200,201],[9,10]):
        yield {**base,**dict(n=n,k=k,solver=1)}
    for n,k,solver in itertools.product([1,8],[0,30],range(2)):
        yield {**base,**dict(n=n,k=k,solver=solver)}
    for tol in [0.,.001]:
        yield {**base,**dict(n=80,p=80,kernel=4,data='algebraic',tol=tol)}
    for kernel,tol in itertools.product([0,1,2], [0.,.001]):
        yield {**base,**dict(kernel=kernel,tol=tol,inverse=1)}
    for storage,tol in itertools.product(range(4),[0.,.001]):
        yield {**base,**dict(kernel=6,train=storage//2,query=storage%2,tol=tol)}
    for storage,tol in itertools.product([0,3],[0.,.001]):
        yield {**base,**dict(kernel=5,train=storage//2,query=storage%2,tol=tol)}
    for n,solver in [(100,0),(200,1),(201,1)]:
        yield {**base,**dict(n=n,p=n,kernel=4,data='slow',solver=solver,max_iter=1)}
    for kernel,storage,tol in itertools.product([1,2],[(2,0),(0,2),(2,1),(2,2)],[0.,.001]):
        yield {**base,**dict(kernel=kernel,train=storage[0],query=storage[1],tol=tol)}
    for change in [dict(tol=-1.),dict(tol=float('nan')),dict(tol=float('inf')),dict(max_iter=-1),
                   dict(data='nan'),dict(data='inf'),dict(data='query_nan'),dict(data='query_inf'),
                   dict(train=1,inverse=1),dict(kernel=4,inverse=1),dict(data='zero'),
                   dict(n=221,max_iter=1,tol=0.)]:
        yield {**base,**change}


def run(executable,report,start=0):
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(__file__).with_name('compare_kernel_sparse.py'),Path(source.__file__),Path(arpack_source.__file__),Path(_arpack.__file__)]}
    def callable_rbf(a,b):
        a=a.toarray().ravel() if hasattr(a,'toarray') else a
        b=b.toarray().ravel() if hasattr(b,'toarray') else b
        return np.exp(-.4*np.sum((a-b)**2))
    records=[];names=['linear','rbf','poly','cosine','precomputed','sigmoid']
    with tempfile.TemporaryDirectory(prefix='fsklearn-kernel-arpack-inputs-') as temporary:
        file=Path(temporary)/'input.txt'
        for index,c in enumerate(fixtures()):
            if index<start:continue
            n,p=c['n'],c['p'];rng=np.random.RandomState(731+c['seed']);x=rng.normal(size=(n,p))*.45
            x[abs(x)<.12]=0;q=rng.normal(size=(4,p))*.45
            if c['kernel']==4:q=rbf_kernel(q,x,gamma=.4);x=rbf_kernel(x,gamma=.4);p=n
            if c['data']=='algebraic':
                rows=np.arange(1,n+1.)[:,None];cols=np.arange(1,6.)[None,:]
                basis=np.sqrt(2/n)*np.cos(np.pi*cols*(rows-.5)/n)
                x=(basis*np.array([-500.,13.,7.,3.,1.]))@basis.T;q=x[:4];p=n
            if c['data']=='slow':x=np.diag(np.arange(1,n+1.));q=x[:4];p=n
            if c['data']=='zero':x[:]=0
            if c['data']=='nan':x[0,0]=np.nan
            if c['data']=='inf':x[0,0]=np.inf
            if c['data']=='query_nan':q[0,0]=np.nan
            if c['data']=='query_inf':q[0,0]=np.inf
            train=raw(x) if c['train']==2 else csr_matrix(x) if c['train'] else x
            query=raw(q) if c['query']==2 else csr_matrix(q) if c['query'] else q
            model=KernelPCA(n_components=None if c['k']==0 else c['k'],kernel=callable_rbf if c['kernel']==6 else names[c['kernel']],gamma=.4,degree=2,coef0=1.,
                eigen_solver='auto' if c['solver'] else 'arpack',tol=c['tol'],max_iter=None if c['max_iter']==0 else c['max_iter'],
                random_state=c['seed'],fit_inverse_transform=bool(c['inverse']),remove_zero_eig=bool(c['remove']))
            error=None;outputs={}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore');z=model.fit_transform(train);t=model.transform(query)
                    outputs=dict(values=model.eigenvalues_,vectors=model.eigenvectors_,fit=z,query=t)
                    if c['inverse']:outputs['inverse']=model.inverse_transform(t)
            except Exception as exc:error=type(exc).__name__+': '+str(exc)
            header=[n,p,len(q),c['k'],c['kernel'],c['solver'],c['train'],c['query'],c['inverse'],c['remove'],c['tol'],c['max_iter'],c['seed'],.4,1.]
            file.write_text(' '.join(map(str,header))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in np.vstack([x,q]))+'\n')
            native=subprocess.run([str(executable),str(file)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];comparisons={}
            if error is not None:
                diagnostic=native.stdout+native.stderr
                if native.returncode==0 or 'fscikit-learn:' not in diagnostic:differences.append('controlled paired rejection')
                if error.startswith('ArpackNoConvergence') and 'info=1' not in diagnostic:differences.append('ARPACK nonconvergence info')
                if error.startswith('ArpackError') and 'error -9' in error and 'info=-9' not in diagnostic:differences.append('ARPACK zero-start info')
            elif native.returncode:differences.append('native execution')
            else:
                lines=native.stdout.splitlines()
                if len(lines)!=6:raise AssertionError(('unexpected native output',index,lines))
                if not c['inverse'] and lines[-1].strip():differences.append('unexpected inverse output')
                if int(lines[0])!=len(model.eigenvalues_):differences.append('component count')
                for j,(name,expected) in enumerate(outputs.items(),1):
                    actual=np.fromstring(lines[j],sep=' ');expected=np.asarray(expected).ravel(order='F')
                    passed=actual.shape==expected.shape and np.allclose(actual,expected,rtol=3e-7,atol=3e-9)
                    comparisons[name]=dict(passed=bool(passed),max_absolute_difference=float(np.max(np.abs(actual-expected))) if actual.shape==expected.shape and len(actual) else 0.)
                    if not passed:differences.append(name)
            records.append(dict(case=index,config=c,source_error=error,paired_rejection=error is not None and not differences,
                differences=differences,comparisons=comparisons,returncode=native.returncode,stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[r['case'] for r in records if r['differences']]
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records),successful=sum(r['source_error'] is None for r in records),
        paired_rejections=sum(r['paired_rejection'] for r in records),failures=failures,records=records,
        sklearn=sklearn.__version__,scipy=scipy.__version__,inputs_sha256=frozen),indent=2)+'\n')
    print('KernelPCA ARPACK/auto:',len(records),'cases; failures:',failures,flush=True)
    return not failures


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--start',type=int,default=0);a=ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(),a.report,a.start))
