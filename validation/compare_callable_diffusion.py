"""Callable label diffusion: dense/CSR input/output, asymmetric and IEEE affinities."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.sparse as sp
import sklearn
from sklearn.semi_supervised import LabelPropagation,LabelSpreading


def affinity(x,y,kind,storage):
    if sp.issparse(x):x=x.toarray()
    if sp.issparse(y):y=y.toarray()
    distance=np.sum((x[:,None,:]-y[None,:,:])**2,axis=2)
    v=np.exp(-.7*distance)
    if kind==2:v*=1+.2*np.tanh(x[:,0,None])+.1*y[None,:,0]
    if kind==3:v[:]=0
    if kind==4:v=(x[:,0,None]==y[None,:,0]).astype(float)
    if kind==5:v=np.sin(.7*x[:,0,None]-1.1*y[None,:,0])
    if kind==6:v[0,-1]=np.nan
    if kind==7:v[:]=1.e308
    if kind==8:v=(x[:,0,None]*y[None,:,0]>0).astype(float)
    if not storage:return v
    if storage==3:return sp.csr_matrix(v)
    n,m=v.shape;columns=np.tile(np.arange(m-1,-1,-1),n);data=v[:,::-1].ravel()
    if storage in [2,4]:
        columns=np.repeat(columns,2);data=np.repeat(data*.5,2)
        if storage==4:
            for row in range(n):
                if row<m:
                    position=2*(row*m+(m-1-row));data[position]=1e16;data[position+1]=1
    return sp.csr_matrix((data,columns,np.arange(n+1)*(m*(2 if storage in [2,4] else 1))),shape=(n,m))


def configurations():
    for family,train,query,output,kind,limit in itertools.product(range(2),range(2),range(2),range(5),range(1,9),[1,40]):
        for alpha in [.2,.8] if family else [.2]:
            yield dict(family=family,train=train,query=query,output=output,kind=kind,limit=limit,alpha=alpha)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    import sklearn.semi_supervised._label_propagation,scipy.sparse.csgraph._laplacian
    files=[Path(__file__),a.executable,root/'src/sklearn_semi_supervised.f90',root/'app/reference_callable_diffusion_driver.f90',Path(sklearn.semi_supervised._label_propagation.__file__),Path(scipy.sparse.csgraph._laplacian.__file__)]
    frozen={str(p.resolve()):sha(p) for p in files};requests=[];records=[]
    rng=np.random.RandomState(47);x=rng.normal(scale=.5,size=(8,2));q=rng.normal(scale=.5,size=(3,2));x[abs(x)<.2]=0;q[abs(q)<.2]=0
    y=np.array([-7,-1,11,-1,4,-1,-1,11]);target=np.array([-7,11,-7]);weights=np.arange(1,4,dtype=float)
    def encode(matrix):
        return '\n'.join(' '.join(str(int(v)) if i<2 else format(float(v),'.17g') for v in values) for i,values in enumerate([matrix.indptr+1,matrix.indices+1,matrix.data]))+'\n'
    for c in configurations():
        calls=[]
        def kernel(left,right):
            calls.append(list((left.shape[0],right.shape[0])))
            return affinity(left,right,c['kind'],c['output'])
        train=sp.csr_matrix(x) if c['train'] else x.copy();query=sp.csr_matrix(q) if c['query'] else q.copy()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model=LabelPropagation(kernel=kernel,max_iter=c['limit'],tol=1e-6) if c['family']==0 else LabelSpreading(kernel=kernel,max_iter=c['limit'],tol=1e-6,alpha=c['alpha'])
            model.fit(train,y);prob=model.predict_proba(query);prediction=model.predict(query);score=model.score(query,target,sample_weight=weights)
        expected=dict(metadata=[2,len(model.classes_),model.n_iter_,int(model.n_iter_<c['limit'])],classes=model.classes_.tolist(),transduction=model.transduction_.tolist(),distributions=model.label_distributions_.ravel().tolist(),probabilities=prob.ravel().tolist(),predictions=prediction.tolist(),score=[float(score)],trace=[len(calls),*np.asarray(calls).ravel().tolist()])
        tx,tq=sp.csr_matrix(x),sp.csr_matrix(q)
        header=[8,2,3,tx.nnz,tq.nnz,c['family'],c['train'],c['query'],1,c['limit'],20,c['alpha'],1e-6,'callable',c['kind'],c['output']]
        requests.append(' '.join(map(str,header))+'\n'+encode(tx)+' '.join(map(str,y))+'\n'+encode(tq))
        records.append(dict(config=c,source=expected))
    a.report.parent.mkdir(exist_ok=True,parents=True)
    a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(records,indent=2)+'\n')
    p=subprocess.run([str(a.executable.resolve())],input=''.join(requests),capture_output=True,text=True)
    a.report.with_suffix('.stderr.log').write_text(p.stderr)
    if p.returncode:a.report.with_name(a.report.stem+'_failure.json').write_text(json.dumps(dict(stdout=p.stdout,stderr=p.stderr),indent=2)+'\n')
    assert p.returncode==0,(p.stdout[-1000:],p.stderr[-2000:])
    lines=iter(p.stdout.splitlines());failures=[]
    for index,r in enumerate(records):
        r['native']={};r['differences']=[]
        for field,wanted in r['source'].items():
            actual=np.fromstring(next(lines),sep=' ');wanted=np.asarray(wanted);r['native'][field]=actual.tolist()
            exact=field in ['metadata','classes','transduction','predictions','trace']
            if actual.shape!=wanted.shape or not(np.array_equal(actual,wanted) if exact else np.allclose(actual,wanted,rtol=3e-8,atol=3e-8,equal_nan=True)):
                r['differences'].append(field)
        if r['differences']:failures.append(index)
    assert next(lines,None) is None
    assert frozen=={p:sha(p) for p in frozen}
    a.report.write_text(json.dumps(dict(configurations=len(records),failures=failures,records=records,inputs_sha256=frozen,rtol=3e-8,atol=3e-8,versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)),indent=2)+'\n')
    print('Callable label diffusion:',len(records),'configurations; failures',failures[:30],flush=True)
    raise SystemExit(bool(failures))


if __name__=='__main__':main()
