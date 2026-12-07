"""Pairwise tags, weighted model selection, curves and permutations against sklearn 1.6.1."""
from pathlib import Path
import argparse, concurrent.futures, itertools, json, os, subprocess, sys, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.svm import SVR,NuSVR,LinearSVR,SVC,NuSVC,_classes,_base
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold,cross_validate,cross_val_predict,GridSearchCV,validation_curve,learning_curve,permutation_test_score,_validation,_search
from compare_svr_composition import sha


def base_configurations():
    for seed,kind,graph,weighted,kernel,rank in itertools.product([17,61],range(6),range(4),range(2),range(3),[1,2]):
        if kind==2 and kernel!=0:continue
        if kind>=4 and (graph==2 or rank==2):continue
        if graph==2 and rank==2:continue
        yield dict(seed=seed,kind=kind,graph=graph,weighted=weighted,kernel=kernel,rank=rank,limit=200)


def configurations():
    yield from base_configurations()
    for c in base_configurations():
        if c['kind']==5 and c['kernel']!=2:yield dict(**c,nu_parameter=1)


def fixture(c):
    rng=np.random.RandomState(c['seed']);x=rng.normal(0,.5,(24,4))
    y=x@np.array([2.,-1.3,.7,.1])+rng.normal(0,.03,24)
    labels=np.where(np.arange(24)%2,3,8);w=rng.uniform(.1,2,24);w[::7]=0
    if c['kernel']:
        d=np.sum((x[:,None,:]-x[None,:,:])**2,axis=2);x=np.exp(-.3*d)
    return x,y,labels,w


def source(c):
    x,y,labels,w=fixture(c);kind=c['kind'];kwargs={'sample_weight':w} if c['weighted'] else {}
    common=dict(tol=1e-6,max_iter=c['limit'])
    if kind==0:leaf=SVR(C=1.3,gamma=.3,epsilon=.07,**common)
    elif kind==1:leaf=NuSVR(C=1.3,gamma=.3,nu=.3,**common)
    elif kind==2:leaf=LinearSVR(C=1.3,epsilon=.07,random_state=17,**common)
    elif kind==3:leaf=KernelRidge(alpha=.3,kernel='rbf',gamma=.3)
    elif kind==4:leaf=SVC(C=1.3,gamma=.3,**common)
    else:leaf=NuSVC(nu=.3,gamma=.3,**common)
    if c['kernel']==1:leaf.set_params(kernel='precomputed')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');leaf.fit(x,labels if kind>=4 else 2*y+1,**kwargs)
        graph=c['graph']
        if graph==0:model=leaf
        elif graph==1:model=Pipeline([('regression',leaf)])
        elif graph==2:model=TransformedTargetRegressor(regressor=leaf,transformer=StandardScaler())
        else:model=Pipeline([('pass','passthrough'),('regression',leaf)])
        target=labels if kind>=4 else y if c['rank']==1 else y[:,None]
        fit_kwargs={('regression__' if graph in (1,3) else '')+'sample_weight':w} if c['weighted'] else {}
        cv=KFold(3);scoring='accuracy' if kind>=4 else 'neg_mean_squared_error'
        r=cross_validate(model,x,target,cv=cv,scoring=scoring,return_train_score=True,params=fit_kwargs,error_score='raise')
        pred=cross_val_predict(model,x,target,cv=cv,params=fit_kwargs)
        auto=cross_validate(model,x,target,cv=cv,params=fit_kwargs,error_score='raise')
        name='alpha' if kind==3 else 'C';values=[.1,.3] if kind==3 else [.7,1.3]
        if kind==5 and c.get('nu_parameter',0):name='nu';values=[.2,.3]
        if c['kernel']==2:name='kernel';values=['linear','precomputed']
        if graph in (1,3):name='regression__'+name
        if graph==2:name='regressor__'+name
        search=GridSearchCV(model,{name:values},cv=cv,scoring=scoring,error_score='raise');search.fit(x,target,**fit_kwargs)
        train_curve,test_curve=validation_curve(model,x,target,param_name=name,param_range=values,cv=cv,scoring=scoring,params=fit_kwargs,error_score='raise')
        sizes,train_learning,test_learning=learning_curve(model,x,target,train_sizes=[.5,1.],cv=cv,scoring=scoring,params=fit_kwargs,error_score='raise')
        score,permuted,pvalue=permutation_test_score(model,x,target,cv=cv,scoring=scoring,n_permutations=2,random_state=17,params=fit_kwargs)
    arrays=[r['test_score'][:,None],r['train_score'][:,None],np.asarray(pred).reshape(24,1),auto['test_score'][:,None],
            np.stack([search.cv_results_[f'split{i}_test_score'] for i in range(3)],axis=1),np.asarray(search.predict(x)).reshape(24,1),
            train_curve,test_curve,train_learning,test_learning,np.array([score,pvalue,*permuted])[:,None]]
    return dict(matrices=[dict(shape=list(a.shape),data=a.ravel().tolist()) for a in arrays],metadata=[int(search.best_index_),*sizes.tolist()])


def encode(c):
    x,y,labels,w=fixture(c)
    header=[24,x.shape[1]]+[c[k] for k in ['kind','graph','weighted','rank','kernel','limit']]+[c.get('nu_parameter',0)]
    return ' '.join(map(str,header))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in a) for a in [x.T.ravel(),y,labels,w])+'\n'


def parse(lines,i):
    arrays=[]
    for _ in range(11):
        shape=list(map(int,lines[i].split()));data=list(map(float,lines[i+1].split()));i+=2
        assert len(shape)==2 and len(data)==np.prod(shape)
        arrays.append(dict(shape=shape,data=data))
    metadata=list(map(int,lines[i].split()));assert len(metadata)==3
    return dict(matrices=arrays,metadata=metadata),i+1


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1]
    paths=[Path(__file__),root/'validation/compare_svr_composition.py',root/'app/reference_svr_selection_driver.f90',Path(sys.executable),a.executable,
           Path(_classes.__file__),Path(_base.__file__),Path(_validation.__file__),Path(_search.__file__),Path(sklearn.pipeline.__file__),Path(sklearn.compose._target.__file__),*root.glob('src/*.f90')]
    frozen={str(p.resolve()):sha(p) for p in paths};records=[]
    for c in configurations():
        try:records.append(dict(config=c,source=source(c)))
        except (ValueError,TypeError) as e:records.append(dict(config=c,source_error=str(e),source_error_type=type(e).__name__))
    a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(dict(records=records,inputs_sha256=frozen),indent=2)+'\n')
    accepted=[r for r in records if 'source' in r]
    p=subprocess.run([str(a.executable.resolve())],input=''.join(encode(r['config']) for r in accepted),text=True,capture_output=True)
    a.report.with_suffix('.stdout.log').write_text(p.stdout);a.report.with_suffix('.stderr.log').write_text(p.stderr)
    failures=[];i=0
    if p.returncode:failures.append(dict(returncode=p.returncode,stdout=p.stdout[-2000:],stderr=p.stderr[-2000:]))
    else:
        lines=p.stdout.splitlines()
        for j,r in enumerate(records):
            if 'source' not in r:continue
            native,i=parse(lines,i);r['native']=native
            if native['metadata']!=r['source']['metadata']:failures.append(dict(index=j,metadata=True))
            for k,(v,w) in enumerate(zip(native['matrices'],r['source']['matrices'])):
                if v['shape']!=w['shape'] or not np.allclose(v['data'],w['data'],rtol=3e-6,atol=3e-6,equal_nan=True):failures.append(dict(index=j,matrix=k))
        assert i==len(lines)
    errors=[(j,r) for j,r in enumerate(records) if 'source_error' in r]
    def reject(item):
        j,r=item;c=r['config'];p=subprocess.run([str(a.executable.resolve())],input=encode(c),text=True,capture_output=True)
        if c['kind']==5 and 'Invalid parameter' in r['source_error']:expected='unsupported native search parameter: C'
        else:expected={3:'precomputed kernel column count must match reference rows',4:'SVC precomputed training matrix must be square',5:'NuSVC precomputed training matrix must be square'}.get(c['kind'],'kernel SVM precomputed matrix must be square')
        r.update(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,native_error=expected)
        r['native_error_observed']=bool(p.returncode) and expected in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
        return None if r['native_error_observed'] else j
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        failures.extend(dict(index=j,rejection=True) for j in pool.map(reject,errors) if j is not None)
    assert frozen=={p:sha(p) for p in frozen}
    a.report.write_text(json.dumps(dict(configurations=len(records),accepted=len(accepted),rejected=len(errors),records=records,failures=failures,inputs_sha256=frozen,rtol=3e-6,atol=3e-6),indent=2)+'\n')
    print('SVM model selection:',len(records),'configurations;',len(failures),'failures',failures[:10],flush=True)
    raise SystemExit(bool(failures))


if __name__=='__main__':main()
