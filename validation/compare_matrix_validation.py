"""Actual sklearn 1.6.1 matrix-target CV scores, folds and OOF prediction oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import warnings

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.model_selection import cross_validate,cross_val_score,cross_val_predict,check_cv
from sklearn.multioutput import MultiOutputClassifier,MultiOutputRegressor,ClassifierChain,RegressorChain
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LinearRegression,Ridge,MultiTaskElasticNet,MultiTaskLasso,MultiTaskElasticNetCV,MultiTaskLassoCV
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor,RadiusNeighborsClassifier,RadiusNeighborsRegressor
from sklearn.dummy import DummyClassifier,DummyRegressor
from sklearn.neural_network import MLPClassifier,MLPRegressor
from sklearn.tree import DecisionTreeClassifier,ExtraTreeClassifier,DecisionTreeRegressor,ExtraTreeRegressor
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,RandomForestRegressor,ExtraTreesRegressor


def estimator(kind,p,basekind,warm):
    if kind in [30,31]:return (MLPClassifier if kind==30 else MLPRegressor)(hidden_layer_sizes=(3,),activation='tanh',solver='sgd',random_state=42,max_iter=4,batch_size=7,shuffle=False,alpha=.01,learning_rate_init=.02,tol=1e-8,n_iter_no_change=100,momentum=.4,warm_start=warm)
    if kind in [24,25]:return (KNeighborsClassifier if kind==24 else KNeighborsRegressor)(n_neighbors=3,algorithm='brute',metric='precomputed' if p>3 else 'minkowski')
    if kind in [26,27]:return (RadiusNeighborsClassifier if kind==26 else RadiusNeighborsRegressor)(radius=3.,algorithm='brute',metric='precomputed' if p>3 else 'minkowski')
    if kind==28:return DummyClassifier(random_state=42,constant=0)
    if kind==29:return DummyRegressor(constant=0.,quantile=.5)
    if kind==1:return MultiOutputClassifier(GaussianNB())
    if kind==2:return ClassifierChain(GaussianNB())
    if kind==3:return OneVsRestClassifier(GaussianNB())
    if kind==4:return MultiOutputRegressor(Ridge(alpha=.3) if basekind==2 else LinearRegression())
    if kind==5:return RegressorChain(Ridge(alpha=.3) if basekind==2 else LinearRegression())
    if kind==6:return LinearRegression()
    if kind==7:return Ridge(alpha=.3)
    if kind==8:return KernelRidge(alpha=.3,kernel='precomputed' if p>3 else 'linear')
    if kind==9:return GaussianProcessRegressor(kernel=RBF(1.),alpha=.01,optimizer=None)
    if kind in [10,11]:return (MultiTaskElasticNet if kind==10 else MultiTaskLasso)(
        alpha=.05,tol=1e-8,max_iter=5000,warm_start=warm)
    if kind in [20,21]:
        opts=dict(alphas=[.02,.1,.5],cv=3,tol=1e-8,max_iter=5000)
        if kind==20:opts['l1_ratio']=[.3,.8]
        return (MultiTaskElasticNetCV if kind==20 else MultiTaskLassoCV)(**opts)
    cls={12:DecisionTreeClassifier,13:ExtraTreeClassifier,14:RandomForestClassifier,15:ExtraTreesClassifier,
        16:DecisionTreeRegressor,17:ExtraTreeRegressor,18:RandomForestRegressor,19:ExtraTreesRegressor}[kind]
    opts=dict(max_depth=3,random_state=42,max_features=p)
    if kind in [14,15,18,19]:opts.update(n_estimators=5,warm_start=warm)
    return cls(**opts)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--exe',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--from-case',type=int,default=1)
    a=ap.parse_args();exe=a.exe.resolve()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p.resolve()):sha(p) for p in [exe,Path(__file__)]}
    rng=np.random.default_rng(331991)
    cases=accepted=rejected=warning_cases=values_checked=0;maximum=0.
    by_model={};by_operation={}
    def compare(actual,expected,context,exact=False):
        nonlocal values_checked,maximum
        actual=np.asarray(actual);expected=np.asarray(expected)
        assert actual.shape==expected.shape,(context,actual.shape,expected.shape)
        assert np.allclose(actual,expected,rtol=0 if exact else 2e-8,atol=0 if exact else 2e-10,equal_nan=True),(
            context,actual,expected)
        finite=np.isfinite(actual)&np.isfinite(expected)
        if finite.any():maximum=max(maximum,float(np.max(np.abs(actual[finite]-expected[finite]))))
        values_checked+=actual.size
    def case(kind,operation,method='predict',q=2,weighted=False,metrics=None,custom=None,basekind=1,
             targetkind=None,warm=False,variant='random',pairwise=False):
        nonlocal cases,accepted,rejected,warning_cases
        cases+=1
        n=24;p=3
        x=rng.normal(size=(n,p));x[:,0]+=np.arange(n)/20
        classifier=kind in [1,2,3,12,13,14,15]
        if classifier:
            y=rng.integers(0,2,(n,q));y[:4]=np.arange(4)[:,None]%2
            if variant=='rare':y[:,0]=0;y[0,0]=1
            elif variant=='foreign':y=3*y+2
            elif variant=='constant':y[:]=5
            elif variant=='multiclass':y=np.resize(np.arange(3),(n,q))
        else:
            y=rng.normal(0,.05,(n,q))+x@rng.normal(size=(p,q))
        if pairwise:x=x@x.T;p=n
        w=rng.uniform(.1,2.,n) if weighted else None
        if weighted:w[:2]=0
        if targetkind is None:targetkind=0 if classifier else 1
        if metrics is None:metrics=['auto']
        target=y.astype(bool) if targetkind==2 else y.astype(float if targetkind==1 else int)
        splits=custom
        if custom=='reverse':
            splits=[(tr[::-1],te[::-1]) for tr,te in check_cv(3,y=target,classifier=classifier).split(x,target)]
        elif custom=='overlap':
            splits=[(np.arange(4,n),np.arange(8)),(np.arange(8),np.arange(4,n))]
        elif custom=='bad_bounds':splits=[(np.arange(1,n),np.array([n])),(np.arange(n-1),np.array([0]))]
        cv=3 if splits is None else splits
        model=estimator(kind,p,basekind,warm)
        fit_params={} if w is None else {'sample_weight':w}
        scoring=None if metrics==['auto'] else (metrics[0] if len(metrics)==1 else {m:m for m in metrics})
        expected=None;error=None;expected_folds=None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                if warm:model.fit(x,target,**fit_params)
                if operation=='validate':
                    expected=cross_validate(model,x,target,cv=cv,scoring=scoring,params=fit_params,
                        return_train_score=True,return_estimator=True,return_indices=True,error_score='raise')
                elif operation=='score':
                    expected=cross_val_score(model,x,target,cv=cv,scoring=scoring,params=fit_params,error_score='raise')
                else:expected=cross_val_predict(model,x,target,cv=cv,method=method,params=fit_params)
            except (ValueError,TypeError,AttributeError,IndexError) as exc:error=exc
        warning_cases+=bool(caught)
        if cases<a.from_case:return
        bits=lambda row:' '.join(map(str,np.asarray(row,dtype=np.float64).view(np.int64)))
        nf=3 if splits is None else len(splits)
        lines=[f'{operation} {method}',
            f'{kind} {basekind} {n} {p} {q} {nf} {-1 if w is None else len(w)} {targetkind} '
            f'{int(splits is not None)} {int(warm)} {len(metrics)}']
        lines += [bits(row) for row in x]+[bits(row) for row in y]
        if w is not None:lines += [bits(w)]
        if splits is not None:
            for tr,te in splits:
                lines += [f'{len(tr)} {len(te)}',' '.join(map(str,tr+1)),' '.join(map(str,te+1))]
        lines+=metrics
        native=subprocess.run([str(exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=120)
        context=(cases,kind,operation,method,q,weighted,metrics,variant,custom)
        if error is not None:
            assert native.returncode!=0 and 'fscikit-learn:' in native.stdout,(
                context,type(error).__name__,str(error),native.stdout,native.stderr)
            rejected+=1
        else:
            assert native.returncode==0,(context,native.stdout,native.stderr)
            rows=iter(native.stdout.splitlines())
            if operation=='validate':
                folds,nm=map(int,next(rows).split());assert folds==len(expected['indices']['test']) and nm==len(metrics)
                for i in range(folds):
                    ntr,nte=map(int,next(rows).split())
                    tr=np.fromstring(next(rows),sep=' ',dtype=int)-1;te=np.fromstring(next(rows),sep=' ',dtype=int)-1
                    assert len(tr)==ntr and len(te)==nte
                    compare(tr,expected['indices']['train'][i],context,True)
                    compare(te,expected['indices']['test'][i],context,True)
                    test=np.fromstring(next(rows),sep=' ');train=np.fromstring(next(rows),sep=' ')
                    suffix=['score'] if len(metrics)==1 else metrics
                    compare(test,[expected['test_'+m][i] for m in suffix],context)
                    compare(train,[expected['train_'+m][i] for m in suffix],context)
            elif operation=='score':
                assert int(next(rows))==len(expected)
                compare(np.fromstring(next(rows),sep=' '),expected,context)
            else:
                header=next(rows).split()
                if header[0]=='list':
                    assert isinstance(expected,list) and int(header[1])==len(expected)
                    for j,ep in enumerate(expected):
                        nc,width=map(int,next(rows).split());classes=np.fromstring(next(rows),sep=' ',dtype=int)
                        compare(classes,np.unique(target[:,j]),context,True)
                        assert nc==len(classes)
                        value=np.array([np.fromstring(next(rows),sep=' ') for _ in range(n)])
                        compare(value,ep,context)
                else:
                    assert header[0]=='array' and not isinstance(expected,list)
                    width,vector=map(int,header[1:]);assert vector==int(np.ndim(expected)==1),context
                    value=np.array([np.fromstring(next(rows),sep=' ') for _ in range(n)])
                    if vector:value=value[:,0]
                    compare(value,expected,context,exact=classifier and method=='predict')
            accepted+=1;by_model[kind]=by_model.get(kind,0)+1;by_operation[operation]=by_operation.get(operation,0)+1
        print('Matrix CV case:',cases,'PASS',context[1:],flush=True)
    for kind in range(1,22):
        classifier=kind in [1,2,3,12,13,14,15]
        metric='f1_samples' if classifier else 'neg_mean_squared_error'
        case(kind,'validate',q=2,metrics=[metric,'accuracy' if classifier else 'r2'])
        case(kind,'predict',q=2)
    for kind in [1,2,3,4,5,6,7,8,12,14,16,18]:
        case(kind,'score',weighted=True,metrics=['auto'])
        case(kind,'predict',q=1,custom='reverse')
    for kind in [1,2,3,12,13,14,15]:
        for method in ['predict_proba','predict_log_proba','decision_function']:
            case(kind,'predict',method,q=2,variant='foreign')
            case(kind,'predict',method,q=1)
        case(kind,'predict','predict_proba',q=2,variant='rare')
    for kind in [6,7,8,9,10,11,12,14,16,18,20,21]:
        case(kind,'validate',warm=True,metrics=['accuracy' if kind in [12,14] else 'neg_mean_squared_error'])
    case(4,'validate',weighted=True,basekind=2,metrics=['neg_mean_squared_error'])
    case(8,'predict',pairwise=True);case(8,'validate',pairwise=True,weighted=True,metrics=['r2'])
    case(1,'validate',targetkind=2,metrics=['f1_samples'])
    case(1,'predict',custom='overlap');case(7,'validate',custom='bad_bounds')
    for kind in [10,11]:case(kind,'validate')
    # New tree/forest scorer adapters must be exercised through actual fitting,
    # in addition to the separate OOF probability/list ordering comparisons.
    for kind in [12,13,14,15]:
        for q in [1,2]:
            for metric in ['roc_auc','neg_log_loss','average_precision']:
                case(kind,'validate',q=q,metrics=[metric])
    assert all(sha(p)==digest for p,digest in frozen.items())
    report=dict(verification_complete=a.from_case==1,from_case=a.from_case,sklearn=sklearn.__version__,numpy=np.__version__,
        cases=cases,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values_checked,
        max_absolute_error=maximum,accepted_by_model=by_model,accepted_by_operation=by_operation,inputs_sha256=frozen,
        tolerance=dict(rtol=2e-8,atol=2e-10),oracle='actual sklearn matrix-target CV and estimator fitting')
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
