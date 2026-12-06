"""Compare owned mixed-storage FeatureUnion routes with installed sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.sparse as sp
import sklearn
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import FunctionTransformer,StandardScaler,MaxAbsScaler,RobustScaler,QuantileTransformer
from sklearn.impute import SimpleImputer,MissingIndicator
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA,TruncatedSVD


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sparse(x,layout):
    if layout==0:return sp.csr_matrix(x)
    ptr=[0];col=[];data=[]
    for row in x:
        for j in range(len(row)-1,-1,-1):
            if layout==1:col.append(j);data.append(row[j])
            elif row[j]!=0:col.extend([j,j]);data.extend([row[j]/2]*2)
        ptr.append(len(col))
    return sp.csr_matrix((data,col,ptr),shape=x.shape)


def fixture(c):
    rng=np.random.RandomState(61);x=rng.uniform(.1,3,(c['n'],4));q=rng.uniform(.1,3,(c['m'],4))
    x[::3,::2]=0;q[::2,::2]=0
    return sparse(x,c['layout']),sparse(q,c['layout'])


def matrices(value):
    if sp.issparse(value):
        v=value.tocsr();return dict(shape=[1,*v.shape,v.nnz],indptr=(v.indptr+1).tolist(),indices=(v.indices+1).tolist(),data=v.data.tolist())
    v=np.asarray(value);return dict(shape=[0,*v.shape,-1],indptr=[],indices=[],data=v.ravel().tolist())


def source(c):
    calls=[0,0]
    def dd(x):calls[0]+=1;return 2*(x.toarray() if sp.issparse(x) else x)
    def ss(x):calls[1]+=1;return 3*x if sp.issparse(x) else sparse(3*x,c['layout'])
    def build(code):
        if code==0:return 'drop'
        if code==1:return 'passthrough'
        if code in (2,3):return FunctionTransformer(dd if code==2 else ss,check_inverse=False,feature_names_out='one-to-one')
        if code==4:return StandardScaler(with_mean=False)
        if code==5:return MaxAbsScaler()
        if code==6:return RobustScaler(with_centering=False)
        if code==7:return QuantileTransformer(n_quantiles=5,subsample=1000,random_state=17)
        if code==8:return VarianceThreshold()
        if code==9:return SimpleImputer()
        if code==10:return MissingIndicator(features='all')
        if code==11:return PCA(n_components=2,svd_solver='covariance_eigh')
        if code==12:return TruncatedSVD(n_components=2,algorithm='randomized',random_state=17)
        if code==13:return FeatureUnion([('sparse',build(3)),('original','passthrough')])
        raise AssertionError(code)
    names=['a','b','c'];weights=dict(zip(names,[0.,-2.,.5])) if c['weight'] else None
    model=FeatureUnion([(n,build(b)) for n,b in zip(names,c['branches'])],transformer_weights=weights)
    sx,sq=fixture(c);x=sx if c['input'] else sx.toarray()
    query_sparse=bool(c['input'])^(c['operation']==3);q=sq if query_sparse else sq.toarray()
    results=[];width=-1
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if c['operation'] in (1,3):model.fit(x)
        else:
            v=model.fit_transform(x);width=v.shape[1];results.append(matrices(v))
        if c['operation']!=2:results.append(matrices(model.transform(q)))
    return dict(metadata=[4,width,*calls],matrices=results)


def configurations():
    codes=[0,1,2,3,13]
    for n,input_storage,layout,weight,operation,first,second,third in itertools.product([0,1,7],range(2),range(3),range(2),range(4),codes,codes,[0,3,13]):
        yield dict(n=n,m=0 if n==0 else 3,input=input_storage,layout=layout,weight=weight,operation=operation,branches=[first,second,third])
    for code,input_storage,layout,weight,operation in itertools.product(range(4,13),range(2),range(3),range(2),range(4)):
        yield dict(n=7,m=3,input=input_storage,layout=layout,weight=weight,operation=operation,branches=[code,3,1])
    for branches,input_storage,layout,weight,operation in itertools.product([[9,10,7],[9,9,0],[7,7,0]],range(2),range(3),range(2),range(4)):
        yield dict(n=7,m=3,input=input_storage,layout=layout,weight=weight,operation=operation,branches=branches)


def encode(c):
    x,q=fixture(c);lines=[' '.join(map(str,[c['n'],4,c['m'],x.nnz,q.nnz,c['input'],c['layout'],*c['branches'],c['weight'],c['operation']]))]
    for v in [x,q]:
        lines+=[' '.join(map(str,v.indptr+1)),' '.join(map(str,v.indices+1)),' '.join(format(v,'.17g') for v in v.data)]
    return '\n'.join(lines)+'\n'


def parse(lines,index,count):
    metadata=list(map(int,lines[index].split()));index+=1;values=[]
    for _ in range(count):
        shape=list(map(int,lines[index].split()));ptr=list(map(int,lines[index+1].split()));col=list(map(int,lines[index+2].split()));data=list(map(float,lines[index+3].split()))
        values.append(dict(shape=shape,indptr=ptr,indices=col,data=data));index+=4
    return dict(metadata=metadata,matrices=values),index


def equivalent(a,b,rtol=3e-11,atol=1e-13):
    if a['metadata']!=b['metadata'] or len(a['matrices'])!=len(b['matrices']):return False
    for x,y in zip(a['matrices'],b['matrices']):
        if any(x[k]!=y[k] for k in ['shape','indptr','indices']):return False
        if len(x['data'])!=len(y['data']) or not np.allclose(x['data'],y['data'],rtol=rtol,atol=atol,equal_nan=True):return False
    return True


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];records=[]
    inputs=[Path(__file__),root/'src/sklearn_feature_composition.f90',root/'src/sklearn.f90',root/'app/reference_union_mixed_driver.f90',a.executable,Path(sys.executable)]
    from sklearn import pipeline
    import scipy.sparse._construct as construct
    inputs.extend([Path(pipeline.__file__),Path(construct.__file__)])
    frozen={str(p.resolve()):sha(p) for p in inputs}
    for c in configurations():
        try:records.append(dict(config=c,source=source(c)))
        except (ValueError,TypeError) as error:records.append(dict(config=c,source_error=str(error),source_error_type=type(error).__name__))
    a.report.parent.mkdir(parents=True,exist_ok=True)
    a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(dict(records=records,inputs_sha256=frozen),indent=2)+'\n')
    p=subprocess.run([str(a.executable)],input=''.join(encode(r['config']) for r in records if 'source' in r),capture_output=True,text=True)
    a.report.with_suffix('.stderr.log').write_text(p.stderr)
    failures=[];index=0;lines=p.stdout.splitlines()
    if p.returncode:failures.append(dict(returncode=p.returncode,stderr=p.stderr[-4000:]))
    else:
        for i,r in enumerate(records):
            if 'source_error' in r:
                rejection=subprocess.run([str(a.executable)],input=encode(r['config']),capture_output=True,text=True)
                r.update(returncode=rejection.returncode,stdout=rejection.stdout,stderr=rejection.stderr)
                expected=('RobustScaler source sparse column has more stored entries than rows' if 6 in r['config']['branches'] else 'QuantileTransformer stored column exceeds padded sample size')
                r['native_error']=expected;r['native_error_observed']=expected in rejection.stdout
                if not rejection.returncode or not r['native_error_observed'] or any(s in rejection.stderr for s in ['SIGFPE','SIGSEGV','Fortran runtime error']):failures.append(i)
                continue
            value,index=parse(lines,index,2 if r['config']['operation']==0 else 1);r['native']=value
            if not equivalent(value,r['source']):failures.append(i)
        assert index==len(lines),(index,len(lines))
    assert frozen=={path:sha(path) for path in frozen}
    result=dict(configurations=len(records),records=records,failures=failures,inputs_sha256=frozen,rtol=3e-11,atol=1e-13,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
    a.report.write_text(json.dumps(result,indent=2)+'\n')
    print('Mixed FeatureUnion:',len(records),'configurations; failures',failures[:20],flush=True)
    raise SystemExit(bool(failures))


if __name__=='__main__':main()
