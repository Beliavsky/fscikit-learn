"""Independent coordinate/SVM heads and regressor chains against sklearn 1.6.1."""
from pathlib import Path
import argparse,concurrent.futures,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.linear_model import ElasticNet,Lasso,ElasticNetCV,LassoCV,_coordinate_descent
from sklearn.svm import SVR,NuSVR,LinearSVR,_classes
from sklearn.multioutput import MultiOutputRegressor,RegressorChain
from compare_union_mixed import sparse
from compare_svr_composition import sha


def configurations():
    shapes=[(0,0,0,2),(0,1,1,3),(1,0,1,2),(1,1,0,3)]
    for seed,kind,layout,shape,(graph,order,cv),variant in itertools.product([17,61],range(7),range(3),shapes,[(0,0,0),(1,0,0),(1,1,0),(1,2,3)],range(2)):
        inp,query,weighted,k=shape
        yield dict(seed=seed,kind=kind,layout=layout,input=inp,query=query,weighted=weighted,k=k,graph=graph,order=order,cv=cv,
                   variant=variant,limit=2 if variant==0 else 200,prefit=1,refits=2)
    for kind,(graph,cv),k,inp,query in itertools.product([4,5],[(0,0),(1,0),(1,3)],[1,2],range(2),range(2)):
        yield dict(seed=17,kind=kind,layout=0,input=inp,query=query,weighted=1,k=k,graph=graph,order=0,cv=cv,
                   variant=2,limit=200,prefit=1,refits=1)
    for (graph,cv),inp,query,layout in itertools.product([(0,0),(1,0),(1,3)],range(2),range(2),range(3)):
        yield dict(seed=17,kind=6,layout=layout,input=inp,query=query,weighted=1,k=2,graph=graph,order=1,cv=cv,
                   variant=1,limit=0,prefit=1,refits=2)


def fixture(c):
    rng=np.random.RandomState(c['seed']);n=18 if c['seed']==17 else 24
    x=rng.normal(0,.5,(n,3));q=rng.normal(0,.5,(4,3));x[::3,::2]=0;q[::2,::2]=0
    y=x@np.array([[2.,-1.,.5],[-1.3,3.,1.2],[.7,-.3,2.]])[:,:c['k']]+rng.normal(0,.03,(n,c['k']))
    w=rng.uniform(.1,2,n);w[::7]=0
    if c['variant']==2 and c['kind'] in (4,5):q=q@x.T;x=x@x.T
    return sparse(x,c['layout']),sparse(q,c['layout']),y,w


def source(c):
    x,q,y,w=fixture(c);x=x if c['input'] else x.toarray();q=q if c['query'] else q.toarray();kind=c['kind']
    options=dict(max_iter=c['limit'])
    if kind<4:
        options.update(tol=1e-8,selection='random' if c['variant'] else 'cyclic',random_state=17)
        if kind<2:
            options.update(alpha=.03,warm_start=True)
            if kind==0:options['l1_ratio']=.4
        else:
            options.update(alphas=[.3,.03,.003],cv=3,precompute=False)
            if kind==2:options['l1_ratio']=[.4,.8]
    else:
        options.update(C=1.3,tol=1e-6)
        if kind<6:
            options.update(gamma=.3,kernel='precomputed' if c['variant']==2 else 'linear' if c['variant']==1 else 'rbf')
            if kind==4:options['epsilon']=.07
            else:options['nu']=.3
        else:options.update(epsilon=.07,random_state=17,loss='squared_epsilon_insensitive' if c['variant'] else 'epsilon_insensitive',dual=False if c['variant'] else 'auto')
    base=[ElasticNet,Lasso,ElasticNetCV,LassoCV,SVR,NuSVR,LinearSVR][kind](**options)
    fit_kwargs={'sample_weight':w} if c['weighted'] else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if c['prefit']:base.fit(x,2*y[:,0]+1,**fit_kwargs)
        order=None if c['order']==0 else list(range(c['k']-1,-1,-1)) if c['order']==1 else 'random'
        model=MultiOutputRegressor(base) if c['graph']==0 else RegressorChain(base,order=order,cv=c['cv'] or None,random_state=17)
        for _ in range(c['refits']):model.fit(x,y,**fit_kwargs)
        heads=[]
        for h in model.estimators_:
            coef=h.coef_ if kind<4 or kind==6 else h.dual_coef_
            if sp.issparse(coef):coef=coef.toarray()
            support=h.support_.tolist() if kind in (4,5) else []
            params=[float(getattr(h,'alpha_',.03)),float(getattr(h,'l1_ratio_',.4 if kind in (0,2) else 1.))] if kind<4 else [float(h._gamma),1.3] if kind<6 else [.07,1.3]
            heads.append(dict(metadata=[int(h.n_features_in_),int(h.n_iter_),int(h.fit_status_) if kind in (4,5) else -1,len(support)],support=support,coef=np.asarray(coef).ravel().tolist(),values=[float(np.asarray(h.intercept_).ravel()[0]),*params]))
        sx=fixture(c)[0];sx=sx if c['query'] else sx.toarray()
        pred=np.asarray(model.predict(q));train=np.asarray(model.predict(sx));scores=[model.score(sx,y),model.score(sx,y,sample_weight=w)]
    return dict(order=list(range(c['k'])) if c['graph']==0 else np.asarray(model.order_).tolist(),heads=heads,
                matrices=[dict(shape=list(a.shape),data=a.ravel().tolist()) for a in [pred,train]],scores=scores)


def encode(c):
    x,q,y,w=fixture(c);header=[len(y),x.shape[1],4,c['k'],x.nnz,q.nnz]+[c[k] for k in ['kind','graph','input','query','weighted','order','cv','limit','variant','prefit','refits']]
    lines=[' '.join(map(str,header))]
    for a in [x,q]:lines+=[' '.join(map(str,a.indptr+1)),' '.join(map(str,a.indices+1)),' '.join(format(v,'.17g') for v in a.data)]
    return '\n'.join(lines+[' '.join(format(v,'.17g') for v in a) for a in [y.T.ravel(),w]])+'\n'


def parse(lines,i,k):
    order=list(map(int,lines[i].split()));i+=1;assert len(order)==k;heads=[]
    for _ in range(k):
        meta=list(map(int,lines[i].split()));support=list(map(int,lines[i+1].split()));ncoef=int(lines[i+2]);coef=list(map(float,lines[i+3].split()));values=list(map(float,lines[i+4].split()));i+=5
        assert len(meta)==4 and len(coef)==ncoef and len(values)==3
        heads.append(dict(metadata=meta,support=support,coef=coef,values=values))
    arrays=[]
    for _ in range(2):
        shape=list(map(int,lines[i].split()));data=list(map(float,lines[i+1].split()));i+=2;assert len(data)==np.prod(shape)
        arrays.append(dict(shape=shape,data=data))
    scores=list(map(float,lines[i].split()));assert len(scores)==2
    return dict(order=order,heads=heads,matrices=arrays,scores=scores),i+1


def differences(a,b):
    errors=[]
    if a['order']!=b['order']:errors.append('order')
    for j,(v,w) in enumerate(zip(a['heads'],b['heads'])):
        if v['metadata']!=w['metadata'] or v['support']!=w['support']:errors.append('head metadata '+str(j))
        for key in ['coef','values']:
            if len(v[key])!=len(w[key]) or not np.allclose(v[key],w[key],rtol=3e-6,atol=3e-6,equal_nan=True):errors.append('head '+key+' '+str(j))
    for j,(v,w) in enumerate(zip(a['matrices'],b['matrices'])):
        if v['shape']!=w['shape'] or not np.allclose(v['data'],w['data'],rtol=3e-6,atol=3e-6,equal_nan=True):errors.append('predictions '+str(j))
    if not np.allclose(a['scores'],b['scores'],rtol=3e-6,atol=3e-6,equal_nan=True):errors.append('scores')
    return errors


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();root=Path(__file__).resolve().parents[1]
    files=[Path(__file__),root/'validation/compare_union_mixed.py',root/'app/reference_multioutput_bases_driver.f90',Path(sys.executable),a.executable,Path(_coordinate_descent.__file__),Path(_classes.__file__),Path(sklearn.multioutput.__file__),*root.glob('src/*.f90')]
    frozen={str(p.resolve()):sha(p) for p in files};records=[]
    for c in configurations():
        try:records.append(dict(config=c,source=source(c)))
        except (ValueError,TypeError,UnboundLocalError) as e:records.append(dict(config=c,source_error=str(e),source_error_type=type(e).__name__))
    a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(dict(records=records,inputs_sha256=frozen),indent=2)+'\n')
    accepted=[r for r in records if 'source' in r];p=subprocess.run([str(a.executable.resolve())],input=''.join(encode(r['config']) for r in accepted),text=True,capture_output=True)
    a.report.with_suffix('.stdout.log').write_text(p.stdout);a.report.with_suffix('.stderr.log').write_text(p.stderr);failures=[];i=0
    if p.returncode:failures.append(dict(returncode=p.returncode,stdout=p.stdout[-1000:],stderr=p.stderr[-2000:]))
    else:
        lines=p.stdout.splitlines()
        for j,r in enumerate(records):
            if 'source' not in r:continue
            r['native'],i=parse(lines,i,r['config']['k']);errors=differences(r['native'],r['source'])
            if errors:failures.append(dict(index=j,differences=errors))
        assert i==len(lines)
    def reject(item):
        j,r=item;c=r['config'];p=subprocess.run([str(a.executable.resolve())],input=encode(c),text=True,capture_output=True)
        if r['source_error_type']=='UnboundLocalError':expected='coordinate CV cannot select from nonfinite fold errors'
        else:expected='kernel SVM precomputed inputs must be dense' if c['input'] else 'kernel SVM precomputed matrix must be square' if c['variant']==2 and c['graph'] and c['k']>1 else 'cannot use CSR input in kernel SVM trained on dense data'
        r.update(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,native_error=expected)
        r['native_error_observed']=bool(p.returncode) and expected in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
        return None if r['native_error_observed'] else j
    errors=[(j,r) for j,r in enumerate(records) if 'source_error' in r]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:failures.extend(dict(index=j,rejection=True) for j in pool.map(reject,errors) if j is not None)
    assert frozen=={p:sha(p) for p in frozen}
    a.report.write_text(json.dumps(dict(configurations=len(records),accepted=len(accepted),rejected=len(errors),records=records,failures=failures,inputs_sha256=frozen,rtol=3e-6,atol=3e-6),indent=2)+'\n')
    print('Multioutput bases:',len(records),'configurations;',len(failures),'failures',failures[:10],flush=True);raise SystemExit(bool(failures))


if __name__=='__main__':main()
