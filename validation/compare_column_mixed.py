"""Compare ColumnTransformer density, CSR gathers and mixed recursive graphs."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.sparse as sp
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import FunctionTransformer,StandardScaler,MaxAbsScaler,RobustScaler,QuantileTransformer
from sklearn.impute import SimpleImputer,MissingIndicator
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA,TruncatedSVD
from compare_union_mixed import fixture,sparse,matrices,sha


def columns(selection,which):
    if selection==0:return [0,2] if which==0 else [1]
    if selection==1:return [3,0,3] if which==0 else [2,0]
    if selection==2:return [True,False,True,False] if which==0 else [False,True,False,False]
    if selection==3:return None
    if selection==4:return [] if which==0 else [1]
    if selection==5:return []
    return [i%4 for i in range(selection-1000)]


def source(c):
    calls=[0,0];selectors=[0]
    def dd(x):calls[0]+=1;return 2*(x.toarray() if sp.issparse(x) else x)
    def ss(x):calls[1]+=1;return 3*x if sp.issparse(x) else sparse(3*x,c['layout'])
    def empty(x):return sp.csr_matrix((x.shape[0],0))
    def zero(x):return sp.csr_matrix(x.shape)
    def build(code):
        if code==0:return 'drop'
        if code==1:return 'passthrough'
        if code in (2,3,15,16):
            return FunctionTransformer({2:dd,3:ss,15:empty,16:zero}[code],check_inverse=False,feature_names_out='one-to-one')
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
        if code==14:return ColumnTransformer([('original','passthrough',[0]),('sparse',build(3),[0])],sparse_threshold=1)
        if code==17:return FeatureUnion([('columns',build(14)),('original','passthrough')])
        raise AssertionError(code)
    def choose(which):
        if c['selection']!=3:return columns(c['selection'],which)
        def callback(x):selectors[0]+=1;return [x.shape[1]-1,0] if which==0 else [1]
        return callback
    names=['a','b','remainder'];weights=dict(zip(names,[0.,-2.,.5])) if c['weight'] else None
    model=ColumnTransformer([(names[i],build(c['branches'][i]),choose(i)) for i in range(2)],
        remainder=build(c['branches'][2]),sparse_threshold=c['threshold'],transformer_weights=weights,
        verbose_feature_names_out=bool(c['verbose']))
    sx,sq=fixture(c);x=sx if c['input'] else sx.toarray()
    q=sq if bool(c['input'])^(c['operation']==3) else sq.toarray()
    results=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if c['operation'] in (1,3):model.fit(x)
        else:results.append(matrices(model.fit_transform(x)))
        if c['operation']!=2:results.append(matrices(model.transform(q)))
        features=model.get_feature_names_out().tolist()
    indices=getattr(model,'output_indices_',{});slices=[]
    for name in names:
        item=indices.get(name,slice(0,0));slices.extend([item.start,item.stop])
    width=max((v.stop for v in indices.values()),default=0)
    return dict(metadata=[4,width,int(getattr(model,'sparse_output_',False)),*calls,*selectors],slices=slices,names=features,matrices=results)


def configurations():
    for inp,layout,threshold,selection,a,b,weight,remainder,operation in itertools.product(range(2),range(3),[0.,.3,.5,1.],range(6),range(4),range(4),range(2),[0,1,3],[0,3]):
        yield dict(n=7,m=3,input=inp,layout=layout,threshold=threshold,selection=selection,branches=[a,b,remainder],weight=weight,operation=operation,verbose=1)
    for code,inp,layout,threshold,selection,weight,operation in itertools.product(range(4,13),range(2),range(3),[0.,.3,1.],[0,1],range(2),[0,3]):
        yield dict(n=7,m=3,input=inp,layout=layout,threshold=threshold,selection=selection,branches=[code,3,1],weight=weight,operation=operation,verbose=1)
    for pair,inp,layout,threshold,selection,weight,operation in itertools.product([[13,3],[14,1],[13,14],[14,13],[17,3]],range(2),range(3),[0.,.3,1.],[0,1],range(2),[0,3]):
        yield dict(n=7,m=3,input=inp,layout=layout,threshold=threshold,selection=selection,branches=[*pair,1],weight=weight,operation=operation,verbose=1)
    for length,layout,weight,operation in itertools.product([8,24,32,257,511,1024],range(3),range(2),[0,3]):
        yield dict(n=7,m=3,input=1,layout=layout,threshold=1.,selection=1000+length,branches=[1,16,0],weight=weight,operation=operation,verbose=1)
    for inp,threshold,branches,operation,n,m,verbose,selection in itertools.product(range(2),[0.,1.],[[15,0,0],[15,16,0],[1,3,0]],range(4),[0,7],[0,3],[0,1],[0,1]):
        yield dict(n=n,m=m,input=inp,layout=0,threshold=threshold,selection=selection,branches=branches,weight=0,operation=operation,verbose=verbose)
    # Exact non-dyadic density boundary, and zero versus the least positive DP.
    ratio=2/3
    for inp,threshold,operation in itertools.product(range(2),[np.nextafter(ratio,0),ratio,np.nextafter(ratio,1)],[0,3]):
        yield dict(n=3,m=3,input=inp,layout=0,threshold=float(threshold),selection=0,branches=[3,0,0],weight=0,operation=operation,verbose=1)
    for inp,threshold,operation in itertools.product(range(2),[0.,np.nextafter(0.,1.)],[0,3]):
        yield dict(n=1,m=3,input=inp,layout=0,threshold=float(threshold),selection=0,branches=[3,0,0],weight=0,operation=operation,verbose=1)


def encode(c):
    x,q=fixture(c);fields=[c['n'],4,c['m'],x.nnz,q.nnz,c['input'],c['layout'],*c['branches'],c['weight'],c['operation'],c['selection'],c['verbose'],format(c['threshold'],'.17g')]
    lines=[' '.join(map(str,fields))]
    for v in [x,q]:lines+=[' '.join(map(str,v.indptr+1)),' '.join(map(str,v.indices+1)),' '.join(format(v,'.17g') for v in v.data)]
    return '\n'.join(lines)+'\n'


def parse(lines,index,count):
    meta=list(map(int,lines[index].split()));slices=list(map(int,lines[index+1].split()));names=lines[index+2].split('|')[:-1];index+=3;values=[]
    for _ in range(count):
        shape=list(map(int,lines[index].split()));ptr=list(map(int,lines[index+1].split()));col=list(map(int,lines[index+2].split()));data=list(map(float,lines[index+3].split()))
        values.append(dict(shape=shape,indptr=ptr,indices=col,data=data));index+=4
    return dict(metadata=meta,slices=slices,names=names,matrices=values),index


def equivalent(a,b):
    if any(a[k]!=b[k] for k in ['metadata','slices','names']):return False
    if len(a['matrices'])!=len(b['matrices']):return False
    for x,y in zip(a['matrices'],b['matrices']):
        if any(x[k]!=y[k] for k in ['shape','indptr','indices']):return False
        if len(x['data'])!=len(y['data']) or not np.allclose(x['data'],y['data'],rtol=3e-11,atol=1e-13,equal_nan=True):return False
    return True


def error_family(record):
    error=record['source_error']
    if record['source_error_type']=='ZeroDivisionError':return 'ColumnTransformer sparse density has zero total size'
    if 'not unique' in error:return 'composition output feature names are not unique'
    if error=='blocks must be 2-D' or ('could not broadcast input array' in error and 'into shape (3,)' in error):
        return 'ColumnTransformer sparse stack of dense branches is unsupported'
    if 'No feature in X meets the variance threshold' in error:return 'no feature meets variance threshold'
    if 'could not broadcast input array' in error:
        return 'RobustScaler source sparse column has more stored entries than rows' if 6 in record['config']['branches'] else 'QuantileTransformer stored column exceeds padded sample size'
    if 'For a sparse output, all columns should' in error:return 'ColumnTransformer sparse output requires nonempty branches'
    raise AssertionError((record['config'],record['source_error_type'],error))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1]
    from sklearn.compose import _column_transformer
    import scipy.sparse._compressed as compressed
    import scipy.sparse._construct as construct
    inputs=[Path(__file__),root/'validation/compare_union_mixed.py',root/'src/sklearn_feature_composition.f90',root/'app/reference_column_mixed_driver.f90',a.executable,Path(sys.executable),Path(_column_transformer.__file__),Path(compressed.__file__),Path(construct.__file__)]
    frozen={str(p.resolve()):sha(p) for p in inputs};records=[]
    for c in configurations():
        try:records.append(dict(config=c,source=source(c)))
        except (ValueError,TypeError,ZeroDivisionError) as e:records.append(dict(config=c,source_error=str(e),source_error_type=type(e).__name__))
    a.report.parent.mkdir(parents=True,exist_ok=True)
    a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(dict(records=records,inputs_sha256=frozen),indent=2)+'\n')
    p=subprocess.run([str(a.executable)],input=''.join(encode(r['config']) for r in records if 'source' in r),capture_output=True,text=True)
    a.report.with_suffix('.stderr.log').write_text(p.stderr)
    failures=[];index=0;lines=p.stdout.splitlines()
    if p.returncode:failures.append(dict(returncode=p.returncode,stderr=p.stderr[-4000:],stdout_tail=p.stdout[-2000:]))
    else:
        for i,r in enumerate(records):
            if 'source_error' in r:
                expected=error_family(r);q=subprocess.run([str(a.executable)],input=encode(r['config']),capture_output=True,text=True)
                r.update(returncode=q.returncode,stdout=q.stdout,stderr=q.stderr,native_error=expected,native_error_observed=expected in q.stdout)
                if not q.returncode or not r['native_error_observed'] or any(s in q.stderr for s in ['SIGFPE','SIGSEGV','Fortran runtime error']):failures.append(i)
                continue
            value,index=parse(lines,index,2 if r['config']['operation']==0 else 1);r['native']=value
            if not equivalent(value,r['source']):failures.append(i)
        assert index==len(lines),(index,len(lines))
    assert frozen=={path:sha(path) for path in frozen}
    a.report.write_text(json.dumps(dict(configurations=len(records),records=records,failures=failures,inputs_sha256=frozen,rtol=3e-11,atol=1e-13,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__)),indent=2)+'\n')
    print('Mixed ColumnTransformer:',len(records),'configurations; failures',failures[:20],flush=True)
    raise SystemExit(bool(failures))


if __name__=='__main__':main()
