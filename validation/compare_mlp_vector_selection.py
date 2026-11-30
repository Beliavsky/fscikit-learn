"""Actual sklearn vector MLP scoring, CV/search and incremental learning curves."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='2')
import numpy as np
import sklearn
from sklearn.neural_network import MLPClassifier,MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import get_scorer
from sklearn.model_selection import cross_validate,cross_val_score,cross_val_predict,learning_curve,validation_curve,permutation_test_score,GridSearchCV,RandomizedSearchCV


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p.resolve()):sha(p) for p in [a.exe,Path(__file__)]}
    rng=np.random.default_rng(306276);cases=accepted=rejected=warning_cases=values=0;maximum=0.;by_task={};by_op={};incremental_accepted=0
    def compare(v,e,ctx,exact=False):
        nonlocal values,maximum
        v=np.asarray(v);e=np.asarray(e);assert v.shape==e.shape,(ctx,v.shape,e.shape)
        assert np.allclose(v,e,rtol=0 if exact else 2e-8,atol=0 if exact else 2e-10,equal_nan=True),(ctx,v,e)
        finite=np.isfinite(v)&np.isfinite(e)
        if finite.any():maximum=max(maximum,float(np.max(np.abs(v[finite]-e[finite]))))
        values+=v.size
    def case(task,op='validate',prefix=-1,metric=None,method='predict',controls=None,warm=False,weighted=False,incremental=False,variant='random'):
        nonlocal cases,accepted,rejected,warning_cases,incremental_accepted
        cases+=1;n=30;x=rng.normal(size=(n,3))
        y=rng.integers(0,3 if variant=='multiclass' else 2,n) if task==0 else x@rng.normal(size=3)+rng.normal(0,.08,n)
        if task==0:
            y[:4]=np.arange(4)%2
            if variant=='foreign':y=3*y+2
            elif variant=='rare':y[:]=0;y[0]=1
            elif variant=='constant':y[:]=0
        kwargs=dict(hidden_layer_sizes=(3,),activation='tanh',solver='sgd',random_state=42,max_iter=4,batch_size=7,shuffle=False,alpha=.01,learning_rate_init=.02,tol=1e-8,n_iter_no_change=100,momentum=.4,warm_start=warm)
        base=(MLPClassifier if task==0 else MLPRegressor)(**kwargs)
        if prefix<0:model=base;path=''
        elif prefix==0:model=Pipeline([('model',base)]);path='model__'
        elif prefix==1:model=Pipeline([('scale',StandardScaler()),('model',base)]);path='model__'
        elif prefix==2:model=Pipeline([('scale',StandardScaler()),('pca',PCA(n_components=2,svd_solver='full')),('model',base)]);path='model__'
        else:model=Pipeline([('skip','passthrough'),('nested',Pipeline([('scale',StandardScaler()),('model',base)]))]);path='nested__model__'
        controls={} if controls is None else controls;full={path+k:v for k,v in controls.items()}
        w=rng.uniform(.1,2.,n) if weighted else None
        if w is not None:w[:2]=0
        fit_params={} if w is None else {path+'sample_weight':w}
        if metric is None:metric='accuracy' if task==0 else 'neg_mean_squared_error'
        scoring=None if metric=='auto' else metric;pname=path+'alpha';params={pname:[.001,.01,.1]}
        expected=None;error=None;ctx=(cases,task,op,prefix,metric,method,controls,warm,weighted,incremental,variant)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                model.set_params(**full)
                if warm:model.fit(x,y,**fit_params)
                if op=='direct':
                    model.fit(x,y,**fit_params);expected=[model.score(x,y) if scoring is None else get_scorer(metric)(model,x,y)]
                elif op=='validate':expected=cross_validate(model,x,y,cv=3,scoring=scoring,params=fit_params,return_train_score=True,return_indices=True,error_score='raise')
                elif op=='score':expected=cross_val_score(model,x,y,cv=3,scoring=scoring,params=fit_params,error_score='raise')
                elif op=='predict':expected=cross_val_predict(model,x,y,cv=3,method=method,params=fit_params)
                elif op=='learning':expected=learning_curve(model,x,y,cv=3,scoring=scoring,train_sizes=[.5,1.],params=fit_params,exploit_incremental_learning=incremental,error_score='raise')
                elif op=='curve':expected=validation_curve(model,x,y,cv=3,scoring=scoring,param_name=pname,param_range=params[pname],params=fit_params,error_score='raise')
                elif op=='permutation':expected=permutation_test_score(model,x,y,cv=3,scoring=scoring,n_permutations=3,random_state=42,params=fit_params)
                else:
                    kw=dict(cv=3,scoring=scoring,return_train_score=True,error_score='raise')
                    search=GridSearchCV(model,params,**kw) if op=='grid' else RandomizedSearchCV(model,params,n_iter=2,random_state=42,**kw)
                    search.fit(x,y,**fit_params);expected=search.cv_results_
            except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError) as exc:error=exc
        warning_cases+=bool(caught)
        bits=lambda v:' '.join(map(str,np.asarray(v,dtype=np.float64).view(np.int64)))
        lines=[f'{op} {method}',f'{task} {prefix} {n} 3 {int(warm)} {int(weighted)} {int(incremental)} {len(full)}']
        lines += [bits(r) for r in x]+[bits(y)]
        if w is not None:lines += [bits(w)]
        lines += [metric]
        for name,value in full.items():
            kind=5 if value is None else 4 if isinstance(value,str) else 3 if isinstance(value,bool) else 2 if isinstance(value,int) else 1
            lines += [f'{name} {kind}']
            if kind==4:lines += [value]
            elif kind!=5:lines += [bits([value])]
        native=subprocess.run([str(a.exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=120)
        if error is not None:
            assert native.returncode!=0 and 'fscikit-learn:' in native.stdout,(ctx,str(error),native.stdout,native.stderr)
            rejected+=1
        else:
            assert native.returncode==0,(ctx,native.stdout,native.stderr)
            rows=iter(native.stdout.splitlines());vector=lambda:np.fromstring(next(rows),sep=' ')
            if op=='validate':
                for i in range(3):compare(vector(),expected['indices']['train'][i],ctx,True);compare(vector(),expected['indices']['test'][i],ctx,True)
                compare(vector(),expected['test_score'],ctx);compare(vector(),expected['train_score'],ctx)
            elif op in ['score','direct']:compare(vector(),expected,ctx)
            elif op=='predict':compare(np.array([vector() for _ in range(n)]),np.asarray(expected).reshape(n,-1),ctx,task==0 and method=='predict')
            elif op=='learning':
                compare(vector(),expected[0],ctx,True);compare(vector(),expected[2].ravel('F'),ctx);compare(vector(),expected[1].ravel('F'),ctx)
            elif op=='curve':compare(vector(),expected[1].ravel('F'),ctx);compare(vector(),expected[0].ravel('F'),ctx)
            elif op=='permutation':compare(vector(),[expected[0],expected[2]],ctx);compare(vector(),expected[1],ctx)
            else:
                compare(vector(),expected['mean_test_score'],ctx);compare(vector(),expected['mean_train_score'],ctx)
                compare(vector(),expected['rank_test_score'],ctx,True);compare(vector(),[search.best_index_,search.best_score_],ctx)
            assert next(rows,None) is None,ctx
            accepted+=1;by_task[task]=by_task.get(task,0)+1;by_op[op]=by_op.get(op,0)+1
            incremental_accepted+=op=='learning' and incremental
        print('MLP vector case:',ctx,'PASS',flush=True)
    for task in [0,1]:
        for prefix in [-1,0,1,2,3]:
            for op in ['direct','validate','score','predict','learning','curve','permutation','grid','random']:case(task,op,prefix)
            for op in ['validate','predict','learning','permutation','grid']:case(task,op,prefix,warm=True)
            case(task,prefix=prefix,metric='auto');case(task,prefix=prefix,weighted=True)
            case(task,'learning',prefix,incremental=True)
        for solver in ['adam','lbfgs']:
            for op in ['validate','predict','learning','grid','permutation']:case(task,op,controls={'solver':solver})
            case(task,'learning',controls={'solver':solver},incremental=True)
        for controls in [{'shuffle':True},{'early_stopping':True},{'learning_rate':'adaptive'},{'hidden_layer_sizes':4},{'alpha':-1.},{'unknown':1.}]:
            case(task,controls=controls);case(task,'learning',controls=controls,incremental=True)
    for variant in ['random','multiclass','foreign','rare','constant']:
        for method in ['predict','predict_proba','predict_log_proba','decision_function']:case(0,'predict',method=method,variant=variant)
        for metric in ['neg_log_loss','roc_auc','average_precision','f1_macro','neg_mean_squared_error']:case(0,'score',metric=metric,variant=variant)
    for metric in ['r2','explained_variance','neg_mean_absolute_error']:case(1,'direct',metric=metric)
    assert all(sha(p)==digest for p,digest in frozen.items())
    report=dict(verification_complete=True,sklearn=sklearn.__version__,cases=cases,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values,max_absolute_error=maximum,accepted_by_task=by_task,accepted_by_operation=by_op,incremental_accepted=incremental_accepted,inputs_sha256=frozen,tolerance=dict(rtol=2e-8,atol=2e-10))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
