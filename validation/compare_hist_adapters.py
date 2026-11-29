"""Compare histogram Pipeline, CV and scalar parameter-search integration."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_validate,cross_val_predict,GridSearchCV,RandomizedSearchCV

ROOT=Path(__file__).resolve().parents[1]


def fixtures():
    losses=['squared_error','absolute_error','quantile','poisson','gamma','binary','multiclass','one_class']
    for seed,loss,variant in itertools.product([0,17],losses,range(8)):
        kind=0 if loss in losses[:5] else {'binary':1,'multiclass':2,'one_class':3}[loss]
        operations=[0,0,1,1,2,2,3,4];processors=[-1,1,0,2,3,1,-1,2]
        method='predict'
        if kind and variant==4:method='predict_proba'
        if kind and variant==5:method='decision_function'
        scoring='auto'
        if variant%3:
            scoring='neg_mean_squared_error' if kind==0 else 'neg_log_loss' if kind<3 else 'auto'
        if kind==1 and variant==5:scoring='roc_auc'
        yield dict(seed=seed,loss=loss,kind=kind,variant=variant,operation=operations[variant],
                   processor=processors[variant],weighted=variant%2,prefit=0 if variant<2 else 2 if variant in [2,3,6,7] else 1,
                   early=[0,1,1,0,0,2,1,1][variant],axis=variant%2,method=method,scoring=scoring,
                   categorical=variant in [1,2,4,6,7],infinity=variant in [2,4,6],missing=variant!=0)
    for seed,loss,axis,operation in itertools.product([0,17],['squared_error','binary','multiclass'],range(9),[3,4]):
        if axis==7 and loss=='squared_error':continue
        yield dict(seed=seed,loss=loss,kind=0 if loss=='squared_error' else 1 if loss=='binary' else 2,
                   variant=20+axis,operation=operation,processor=0 if axis%2 else -1,weighted=axis%2,
                   prefit=2,early=0 if axis==8 else 1,axis=axis,method='predict',scoring='auto',categorical=True,
                   infinity=True,missing=True)


def data(c):
    rng=np.random.RandomState(c['seed']+1401);n=144;p=3;m=11
    x=rng.normal(size=(n,p));q=rng.normal(size=(m,p));signal=x[:,0]+.4*x[:,1]*x[:,2]
    cat=np.zeros(p,int)
    if c['categorical']:
        cat[1]=1;ids=rng.randint(3,size=n);levels=np.array([-2.,3.25,9.])
        x[:,1]=levels[ids];q[:,1]=rng.choice(levels,size=m);q[0,1]=999;q[1,1]=np.nan
        signal+=np.array([1.,-1.,.5])[ids]
    y=signal+.1*rng.normal(size=n)
    if c['loss'] in ['poisson','gamma']:y=np.exp(.2*signal)
    if c['kind']==1:y=np.where(signal>np.median(signal),7,-3)
    if c['kind']==2:y=np.array([-3,7,11])[np.digitize(signal,np.quantile(signal,[.3,.7]))]
    if c['kind']==3:y=np.full(n,7)
    if c['missing']:x[::13,0]=np.nan;q[2,0]=np.nan
    if c['infinity']:x[1,0]=np.inf;x[2,0]=-np.inf;q[3,0]=np.inf
    w=rng.uniform(.1,2,size=n);w[::17]=0
    return x,q,y,w,cat


def estimator(c,x,y,cat):
    kw=dict(max_iter=5,max_leaf_nodes=7,max_depth=4,min_samples_leaf=3,max_bins=15,learning_rate=.2,
            l2_regularization=.3,max_features=.65,random_state=c['seed'],early_stopping=False,
            validation_fraction=.2,n_iter_no_change=3,categorical_features=cat.astype(bool) if cat.any() else None)
    if c['prefit']==2:
        kw['interaction_cst']=[[0,1],[1,2]]
        if c['kind']<2:kw['monotonic_cst']=[1,0,0]
        if c['kind']:
            kw['class_weight']=dict(zip(range(len(np.unique(y))),[.7,1.3,2.1][:len(np.unique(y))]))
    if c['kind']:model=HistGradientBoostingClassifier(**kw)
    else:model=HistGradientBoostingRegressor(**kw,loss=c['loss'],quantile=.3 if c['loss']=='quantile' else None)
    if c['prefit']:
        model.set_params(max_iter=9).fit(x,y,sample_weight=np.ones(len(y)))
        model.set_params(max_iter=5,warm_start=True)
    model.set_params(early_stopping='auto' if c['early']==2 else c['early']==1,
                     scoring=None if c['early']==1 else 'loss')
    if c['processor']>=0:
        steps=[]
        if c['processor']==1:steps.append(('prepare',StandardScaler()))
        if c['processor']==2:steps.append(('prepare',SimpleImputer()))
        if c['processor']==3:steps.append(('prepare','passthrough'))
        model=Pipeline(steps+[('hist',model)])
    return model


def final(model):
    return model.steps[-1][1] if isinstance(model,Pipeline) else model


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--limit',type=int)
    args=ap.parse_args();exe=args.executable.resolve();cases=0;checks=0;max_error=0.;contexts={}
    for c in fixtures():
        x,q,y,w,cat=data(c);n,p=x.shape;m=len(q);model=estimator(c,x,y,cat)
        prefix='hist__' if c['processor']>=0 else ''
        fit_kw={prefix+'sample_weight':w} if c['weighted'] else {}
        expected=[]
        def add(value,exact=False,text=False):
            expected.append((np.asarray(value).ravel(order='F') if not text else value,exact,text))
        def emit_histogram(fitted):
            if c['kind']:
                add(fitted.predict(q),True);add(fitted.predict_proba(q));add(fitted.decision_function(q))
            else:add(fitted.predict(q))
            core=final(fitted)
            add([core.n_iter_,p,core.n_trees_per_iteration_,core.max_depth or 0,core.max_leaf_nodes or 0,
                 int(core.do_early_stopping_)],True)
            add(core._baseline_prediction);add(core.train_score_);add(core.validation_score_)
            add(np.zeros(p) if core.is_categorical_ is None else core.is_categorical_,True)
            add(core.classes_ if c['kind'] else [],True)
            add(np.array([[len(t[k].nodes) for k in range(core.n_trees_per_iteration_)] for t in core._predictors]),True)
            if not c['weighted']:
                add(core._compute_partial_dependence_recursion(np.arange(3.)[:,None],np.array([0],np.int32)))
            else:add([])
        scoring=None if c['scoring']=='auto' else c['scoring']
        if c['operation']==0:
            model.fit(x,y,**fit_kw);emit_histogram(model)
        elif c['operation']==1:
            result=cross_validate(model,x,y,cv=3,scoring=scoring,params=fit_kw,return_estimator=True,
                                  return_train_score=True,return_indices=True,error_score='raise')
            add(result['test_score']);add(result['train_score'])
            for fold,fitted in enumerate(result['estimator']):
                add(result['indices']['train'][fold]+1,True);add(result['indices']['test'][fold]+1,True)
                emit_histogram(fitted)
        elif c['operation']==2:
            result=cross_val_predict(model,x,y,cv=3,method=c['method'],params=fit_kw)
            if result.ndim==1:result=result[:,None]
            add(result.shape,True);add(result,c['method']=='predict' and c['kind']>0)
        else:
            axis_names=['max_depth','validation_fraction','scoring','max_leaf_nodes','categorical_features',
                        'interaction_cst','early_stopping','class_weight','scoring']
            axis_values=[[None,2],[None,.2,5],[None,'loss'],[None,4],[None],
                         [None,'no_interactions'],[False,'auto'],[None,'balanced'],['loss','unused_scorer']]
            axis_name=axis_names[c['axis']]
            params={prefix+'learning_rate':[.1,.35],prefix+axis_name:axis_values[c['axis']]}
            kwargs=dict(cv=3,scoring=scoring,return_train_score=True,error_score='raise')
            if c['operation']==3:search=GridSearchCV(model,params,**kwargs)
            else:search=RandomizedSearchCV(model,params,n_iter=3,random_state=c['seed'],**kwargs)
            search.fit(x,y,**fit_kw);r=search.cv_results_;count=len(r['params'])
            add([count,search.best_index_+1],True)
            add(np.stack([r[f'split{k}_test_score'] for k in range(3)],axis=1))
            add(np.stack([r[f'split{k}_train_score'] for k in range(3)],axis=1))
            for key in ['mean_test_score','std_test_score','mean_train_score','std_train_score']:add(r[key])
            add(r['rank_test_score'],True);add(search.best_score_)
            for candidate in r['params']:
                for key in [prefix+'learning_rate',prefix+axis_name]:
                    value=candidate[key]
                    kind=5 if value is None else 3 if isinstance(value,bool) else 2 if isinstance(value,int) else 4 if isinstance(value,str) else 1
                    add([kind],True)
                    if kind==4:add(value,text=True)
                    elif kind==5:add([])
                    else:add([int(value) if kind in [2,3] else value],kind in [2,3])
            emit_histogram(search.best_estimator_)
        add([getattr(final(model),'n_iter_',0)],True)
        lines=[f"{c['kind']} {c['operation']} {c['processor']} {n} {p} {m} {c['weighted']} {c['prefit']} {c['seed']} {c['early']} {c['axis']}",
               f"{c['loss']} {c['scoring']} {c['method']}"]
        lines+=[' '.join(format(v,'.17g') for v in row) for row in x]
        lines+=[' '.join(format(v,'.17g') for v in row) for row in q]
        lines+=[' '.join(map(str,y)),' '.join(format(v,'.17g') for v in w),' '.join(map(str,cat))]
        run=subprocess.run([str(exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,cwd=ROOT)
        assert run.returncode==0,(c,run.stdout[-1500:],run.stderr[-2000:])
        actual=run.stdout.splitlines();assert len(actual)==len(expected),(c,len(actual),len(expected))
        for i,(want,exact,text) in enumerate(expected):
            if text:assert actual[i].strip()==want,(c,i,actual[i],want)
            else:
                got=np.fromstring(actual[i],sep=' ')
                if exact:np.testing.assert_array_equal(got,want,err_msg=f'{c}, field {i}')
                else:
                    np.testing.assert_allclose(got,want,rtol=3e-10,atol=3e-10,equal_nan=True,err_msg=f'{c}, field {i}')
                    finite=np.isfinite(got)&np.isfinite(want)
                    max_error=max(max_error,float(np.max(np.abs(got[finite]-want[finite]),initial=0)))
            checks+=1
        cases+=1;contexts[c['operation']]=contexts.get(c['operation'],0)+1
        if cases%48==0:print(cases,'histogram adapter fixtures passed',flush=True)
        if args.limit and cases>=args.limit:break
    source=Path(sklearn.__file__).parent
    files=['base.py','pipeline.py','model_selection/_validation.py','model_selection/_search.py',
           'model_selection/_split.py','ensemble/_hist_gradient_boosting/gradient_boosting.py']
    native=['src/sklearn_sgd_clone.f90','src/sklearn_base_dispatch.f90','src/sklearn_parameter_space.f90',
            'src/sklearn_search_adapters.f90','src/sklearn_search.f90','src/sklearn_validation.f90',
            'app/reference_hist_adapters_driver.f90','validation/compare_hist_adapters.py']
    report=dict(verification_complete=True,fixtures=cases,comparison_groups=checks,contexts=contexts,
                max_absolute_error=max_error,rtol=3e-10,atol=3e-10,sklearn=sklearn.__version__,numpy=np.__version__,
                native_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                source_sha256={f:hashlib.sha256((source/f).read_bytes()).hexdigest() for f in files},
                inputs_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in native})
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(checks,'comparison groups /',cases,'histogram adapter fixtures passed')

if __name__=='__main__':main()
