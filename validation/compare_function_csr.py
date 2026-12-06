"""CSR FunctionTransformer callbacks, inverse diagnostics, structure and feature metadata."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.sparse as sp
import sklearn
from sklearn.preprocessing import FunctionTransformer


def sparse(values,layout):
    n,p=values.shape
    if layout==0:return sp.csr_matrix(values)
    columns=np.tile(np.arange(p-1,-1,-1),n);data=values[:,::-1].ravel()
    if layout==2:columns=np.repeat(columns,2);data=np.repeat(data*.5,2)
    return sp.csr_matrix((data,columns,np.arange(n+1)*p*(2 if layout==2 else 1)),shape=(n,p))


def configurations():
    for (n,p),mode,layout,(validate,accept),bits,check,operation,naming in itertools.product(
            [(1,1),(7,3),(251,2),(0,3)],range(8),range(3),[(0,0),(0,1),(1,1)],range(4),range(2),range(3),range(2)):
        if n==0 and validate:continue
        yield dict(n=n,p=p,mode=mode,layout=layout,validate=validate,accept=accept,bits=bits,check=check,operation=operation,naming=naming)


def fixture(c):
    rng=np.random.RandomState(43);x=rng.uniform(.2,4,size=(c['n'],c['p']));q=rng.uniform(.2,4,size=(3,c['p']))
    x[::4,::2]=0;q[::2,::2]=0
    return sparse(x,c['layout']),sparse(q,c['layout'])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    import sklearn.preprocessing._function_transformer,sklearn.utils.validation
    files=[Path(__file__),a.executable,root/'src/sklearn_function_transformer.f90',root/'app/reference_function_csr_driver.f90',Path(sklearn.preprocessing._function_transformer.__file__),Path(sklearn.utils.validation.__file__)]
    frozen={str(p.resolve()):sha(p) for p in files};records=[];requests=[]
    def encode(x):
        return ''.join(' '.join(map(str,v))+'\n' for v in [x.indptr+1,x.indices+1])+ ' '.join(format(v,'.17g') for v in x.data)+'\n'
    def arrays(z):return dict(shape=[*z.shape,z.nnz],indptr=(z.indptr+1).tolist(),indices=(z.indices+1).tolist(),data=z.data.tolist())
    for c in configurations():
        x,q=fixture(c);calls=[0,0];rows=[0,0]
        def forward(value):
            calls[0]+=1;rows[0]+=value.shape[0];z=value.copy();mode=c['mode']
            if mode in [1,3]:z.data*=2
            if mode==2:z.data**=2
            if mode==4:z.eliminate_zeros()
            if mode==5:
                data=z.data.copy();col=z.indices.copy()
                for row in range(z.shape[0]):
                    first,last=z.indptr[row:row+2];data[first:last]=z.data[first:last][::-1];col[first:last]=z.indices[first:last][::-1]
                z=sp.csr_matrix((data,col,z.indptr.copy()),shape=z.shape)
            if mode==7:z=sp.csr_matrix(z.shape,dtype=float)
            return z
        def inverse(value):
            calls[1]+=1;rows[1]+=value.shape[0];z=value.copy();mode=c['mode']
            if mode==1:z.data/=2
            if mode==2:z.data=np.sqrt(z.data)
            if mode==3:z.data/=3
            if mode==6:z=sp.csr_matrix((z.data.copy(),z.indices.copy(),z.indptr.copy()),shape=(z.shape[0],z.shape[1]+2))
            return z
        model=FunctionTransformer(func=forward if c['bits']&1 else None,inverse_func=inverse if c['bits']&2 else None,
            validate=bool(c['validate']),accept_sparse=bool(c['accept']),check_inverse=bool(c['check']),feature_names_out='one-to-one' if c['naming'] else None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if c['operation']==0:z=model.fit_transform(x.copy())
            else:
                model.fit(x.copy());z=model.transform(q.copy()) if c['operation']==1 else model.inverse_transform(q.copy())
        checked=bool(c['bits']==3 and c['check']);consistent=not any('not strictly' in str(w.message) for w in caught)
        names=model.get_feature_names_out().tolist() if c['naming'] else []
        source=dict(metadata=[model.n_features_in_,int(checked),int(consistent)],**arrays(z),trace=calls+rows,names=names)
        records.append(dict(config=c,source=source))
        header=[c['n'],c['p'],3,x.nnz,q.nnz,c['mode'],c['bits'],c['validate'],c['accept'],c['check'],c['operation'],c['naming']]
        requests.append(' '.join(map(str,header))+'\n'+encode(x)+encode(q))
    a.report.parent.mkdir(exist_ok=True,parents=True);a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(records,indent=2)+'\n')
    p=subprocess.run([str(a.executable.resolve())],input=''.join(requests),capture_output=True,text=True)
    a.report.with_suffix('.stderr.log').write_text(p.stderr)
    if p.returncode:a.report.with_name(a.report.stem+'_failure.json').write_text(json.dumps(dict(stdout=p.stdout,stderr=p.stderr),indent=2)+'\n')
    assert p.returncode==0,(p.stdout[-1000:],p.stderr[-2000:])
    lines=iter(p.stdout.splitlines());failures=[]
    for index,record in enumerate(records):
        native={}
        for field in ['metadata','shape','indptr','indices','data','trace']:native[field]=np.fromstring(next(lines),sep=' ').tolist()
        count=int(next(lines));native['names']=[next(lines) for _ in range(count)];record['native']=native;record['differences']=[]
        for field,wanted in record['source'].items():
            got=native[field]
            if field=='data':same=np.shape(got)==np.shape(wanted) and np.allclose(got,wanted,rtol=2e-14,atol=1e-15,equal_nan=True)
            else:same=got==wanted
            if not same:record['differences'].append(field)
        if record['differences']:failures.append(index)
    assert next(lines,None) is None;assert frozen=={p:sha(p) for p in frozen}
    a.report.write_text(json.dumps(dict(configurations=len(records),failures=failures,records=records,inputs_sha256=frozen,rtol=2e-14,atol=1e-15,
        versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)),indent=2)+'\n')
    print('CSR FunctionTransformer:',len(records),'configurations; failures',failures[:30],flush=True);raise SystemExit(bool(failures))


if __name__=='__main__':main()
