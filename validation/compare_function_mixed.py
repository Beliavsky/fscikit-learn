"""Storage-changing FunctionTransformer callbacks and strict inverse error semantics."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.sparse as sp
import sklearn
from sklearn.preprocessing import FunctionTransformer
from compare_function_csr import sparse


def configurations():
    for (n,p),layout,store,mode,(validate,accept),check,operation in itertools.product(
            [(1,1),(7,3),(251,2)],range(3),range(2),range(3),[(0,0),(1,1)],range(2),range(3)):
        for input_storage,bits in itertools.product(range(2),[1,2,3]):
            for forward_storage in range(2) if bits&1 else [input_storage]:
                for inverse_storage in range(2) if bits&2 else [forward_storage]:
                    if input_storage==forward_storage==inverse_storage:continue
                    yield dict(n=n,p=p,layout=layout,store=store,mode=mode,validate=validate,accept=accept,check=check,operation=operation,
                        input_storage=input_storage,bits=bits,forward_storage=forward_storage,inverse_storage=inverse_storage)


def fixture(c):
    rng=np.random.RandomState(61);x=rng.uniform(.2,3,size=(c['n'],c['p']));q=rng.uniform(.2,3,size=(3,c['p']))
    x[::3,::2]=0;q[::2,::2]=0
    return sparse(x,c['layout']),sparse(q,c['layout'])


def encode(c,x,q):
    header=[c['n'],c['p'],3,x.nnz,q.nnz,c['input_storage'],c['forward_storage'],c['inverse_storage'],c['bits'],c['check'],c['validate'],c['accept'],c['operation'],c['mode'],c['store']]
    def matrix(a):return ''.join(' '.join(map(str,v))+'\n' for v in [a.indptr+1,a.indices+1])+' '.join(format(v,'.17g') for v in a.data)+'\n'
    return ' '.join(map(str,header))+'\n'+matrix(x)+matrix(q)


def source(c):
    sx,sq=fixture(c);x=sx if c['input_storage'] else sx.toarray();q=sq if c['input_storage'] else sq.toarray()
    calls=[0,0];rows=[0,0]
    def convert(value,storage):
        if storage:
            if sp.issparse(value):return value.copy()
            return sparse(np.asarray(value),1) if c['store'] else sp.csr_matrix(value)
        return value.toarray() if sp.issparse(value) else np.asarray(value).copy()
    def forward(value):
        calls[0]+=1;rows[0]+=value.shape[0]
        return convert(value*2,c['forward_storage'])
    def inverse(value):
        calls[1]+=1;rows[1]+=value.shape[0]
        value=value/(2 if c['mode']==2 else 2+c['mode'])
        if c['mode']==2:
            if sp.issparse(value):value=sp.csr_matrix((value.data.copy(),value.indices.copy(),value.indptr.copy()),shape=(value.shape[0],value.shape[1]+1))
            else:value=np.column_stack([value,np.zeros(len(value))])
        return convert(value,c['inverse_storage'])
    model=FunctionTransformer(func=forward if c['bits']&1 else None,inverse_func=inverse if c['bits']&2 else None,
        validate=bool(c['validate']),accept_sparse=bool(c['accept']),check_inverse=bool(c['check']))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');model.fit(x)
        if c['operation']==0:z=model.transform(x)
        elif c['operation']==1:z=model.transform(q)
        else:z=model.inverse_transform(sq if c['forward_storage'] else sq.toarray())
    checked=c['bits']==3 and bool(c['check']);consistent=not any('not strictly' in str(w.message) for w in caught)
    if sp.issparse(z):shape=[1,*z.shape,z.nnz];ptr=(z.indptr+1).tolist();col=(z.indices+1).tolist();data=z.data.tolist()
    else:shape=[0,*z.shape,-1];ptr=[];col=[];data=z.ravel().tolist()
    return dict(metadata=[model.n_features_in_,int(checked),int(consistent)],shape=shape,indptr=ptr,indices=col,data=data,trace=calls+rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    import sklearn.preprocessing._function_transformer,sklearn.utils.validation
    files=[Path(__file__),root/'validation/compare_function_csr.py',a.executable,root/'src/sklearn_function_transformer.f90',root/'app/reference_function_mixed_driver.f90',Path(sklearn.preprocessing._function_transformer.__file__),Path(sklearn.utils.validation.__file__)]
    frozen={str(p.resolve()):sha(p) for p in files};records=[];accepted=[];requests=[];rejected=[]
    for c in configurations():
        x,q=fixture(c);text=encode(c,x,q);record=dict(config=c)
        try:record['source']=source(c)
        except (ValueError,TypeError) as error:
            record['source_error']=str(error);rejected.append((record,text))
        else:accepted.append(record);requests.append(text)
        records.append(record)
    a.report.parent.mkdir(exist_ok=True,parents=True);a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(records,indent=2)+'\n')
    p=subprocess.run([str(a.executable.resolve())],input=''.join(requests),capture_output=True,text=True)
    a.report.with_suffix('.stderr.log').write_text(p.stderr)
    if p.returncode:a.report.with_name(a.report.stem+'_failure.json').write_text(json.dumps(dict(stdout=p.stdout,stderr=p.stderr),indent=2)+'\n')
    assert p.returncode==0,(p.stdout[-1000:],p.stderr[-2000:]);lines=iter(p.stdout.splitlines())
    for record in accepted:
        native={field:np.fromstring(next(lines),sep=' ').tolist() for field in ['metadata','shape','indptr','indices','data','trace']}
        record['native']=native;record['differences']=[]
        for field,wanted in record['source'].items():
            got=native[field]
            same=np.shape(got)==np.shape(wanted) and np.allclose(got,wanted,rtol=3e-14,atol=1e-15,equal_nan=True) if field=='data' else got==wanted
            if not same:record['differences'].append(field)
    assert next(lines,None) is None
    for record,text in rejected:
        p=subprocess.run([str(a.executable.resolve())],input=text,capture_output=True,text=True)
        record['returncode']=p.returncode;record['differences']=[]
        expected='FunctionTransformer inverse roundtrip storage differs' if 'Can only compare' in record['source_error'] else 'inverse check arrays cannot be broadcast'
        record['native_error']=expected;record['native_error_observed']=expected in p.stdout
        record['output_sha256']=hashlib.sha256((p.stdout+p.stderr).encode()).hexdigest()
        if not(p.returncode and 'fscikit-learn:' in p.stdout and expected in p.stdout and not any(s in p.stderr for s in ['SIGFPE','SIGSEGV','Fortran runtime error'])):
            record['differences'].append('paired_rejection');record['stdout']=p.stdout;record['stderr']=p.stderr
    assert frozen=={p:sha(p) for p in frozen};failures=[i for i,r in enumerate(records) if r['differences']]
    a.report.write_text(json.dumps(dict(configurations=len(records),accepted=len(accepted),rejected=len(rejected),failures=failures,records=records,inputs_sha256=frozen,
        rtol=3e-14,atol=1e-15,versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)),indent=2)+'\n')
    print('Mixed FunctionTransformer:',len(records),'configurations;',len(accepted),'accepted;',len(rejected),'rejected; failures',failures[:30],flush=True)
    raise SystemExit(bool(failures))


if __name__=='__main__':main()
