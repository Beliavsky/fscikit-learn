"""Actual sklearn matrix-target classifier Pipeline model-selection comparisons."""
import argparse,hashlib,json,subprocess,warnings,os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='2')
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from pathlib import Path
import numpy as np
import sklearn
from sklearn.model_selection import cross_validate,cross_val_score,cross_val_predict,learning_curve,validation_curve,permutation_test_score,GridSearchCV,RandomizedSearchCV,check_cv
from compare_matrix_validation import estimator as native_estimator
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import RidgeClassifier,RidgeClassifierCV

def estimator(kind,p,basekind,warm):
    if kind==36:return GaussianNB()
    if kind==37:return RidgeClassifier()
    if kind==38:return RidgeClassifierCV()
    return native_estimator(kind,p,basekind,warm)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True);ap.add_argument('--search-exe',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--from-case',type=int,default=1)
    a=ap.parse_args();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p.resolve()):sha(p) for p in [a.exe,a.search_exe,Path(__file__),Path(__file__).with_name('compare_matrix_validation.py')]}
    rng=np.random.default_rng(306274);cases=accepted=rejected=warning_cases=values_checked=0;maximum=0.
    by_model={};by_op={}
    def compare(v,e,ctx,exact=False):
        nonlocal maximum,values_checked
        v=np.asarray(v);e=np.asarray(e);assert v.shape==e.shape,(ctx,v.shape,e.shape)
        assert np.allclose(v,e,rtol=0 if exact else 2e-8,atol=0 if exact else 2e-10,equal_nan=True),(ctx,v,e)
        finite=np.isfinite(v)&np.isfinite(e)
        if finite.any():maximum=max(maximum,float(np.max(np.abs(v[finite]-e[finite]))))
        values_checked+=v.size
    def case(kind,op='validate',q=2,method='predict',metric=None,weighted=False,controls=None,pairwise=False,targetkind=None,multi=False,warm=False,incremental=False,foreign=False,prefix=1,parameter=None,grouped=False):
        nonlocal cases,accepted,rejected,warning_cases
        cases+=1;n=30;p=3;x=rng.normal(size=(n,p));classifier=True
        if classifier:y=rng.integers(0,3 if multi else 2,(n,q));y[:4]=np.arange(4)[:,None]%2
        else:y=x@rng.normal(size=(p,q))+rng.normal(0,.08,(n,q))
        if targetkind is None:targetkind=0 if classifier else 1
        if foreign:y=3*y+2
        target=y.astype(bool) if targetkind==2 else y.astype(float if targetkind==1 else int)
        if pairwise:x=np.sqrt(np.sum((x[:,None,:]-x[None,:,:])**2,axis=2));p=n
        w=rng.uniform(.2,2.,n) if weighted else None
        if w is not None:w[:2]=0
        base=estimator(kind,p,1,warm)
        if prefix<0:model=base
        elif prefix==0:model=Pipeline([('model',base)])
        elif prefix==1:model=Pipeline([('scale',StandardScaler()),('model',base)])
        elif prefix==2:model=Pipeline([('scale',StandardScaler()),('pca',PCA(n_components=2,svd_solver='full')),('model',base)])
        else:model=Pipeline([('skip','passthrough'),('nested',Pipeline([('scale',StandardScaler()),('model',base)]))])
        path='' if prefix<0 else 'nested__model' if prefix==3 else 'model'
        controls={} if controls is None else controls
        groups=np.arange(n)//3 if grouped else None
        if metric is None:metric='accuracy'
        scoring=None if metric=='auto' else metric
        if kind==38:pname='fit_intercept';prange=[False,True]
        elif kind==36:pname='var_smoothing';prange=[1e-9,1e-5,.01]
        elif kind==28:pname='strategy';prange=['most_frequent','prior']
        elif kind in [12,13,14,15]:pname='max_depth';prange=[1,2,3]
        elif kind in [20,21]:pname='cv';prange=[2,3]
        elif kind==24:pname='n_neighbors';prange=[1,3,5]
        elif kind==26:pname='radius';prange=[1.5,3.,6.]
        elif kind==29:pname='strategy';prange=['mean','median']
        else:pname='alpha';prange=[.001,.01,.1]
        pname=path+'__'+pname if path else pname
        if parameter is not None:pname,prange=parameter
        first=prange[0];pkind=3 if isinstance(first,bool) else 2 if isinstance(first,int) else 4 if isinstance(first,str) else 1
        grid={pname:prange};fit_params={} if w is None else {(path+'__sample_weight' if path else 'sample_weight'):w};error=None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                model.set_params(**controls)
                if warm:model.fit(x,target,**fit_params)
                if op=='validate':expected=cross_validate(model,x,target,cv=3,scoring=scoring,params=fit_params,return_indices=True,return_train_score=True,error_score='raise')
                elif op=='score':expected=cross_val_score(model,x,target,cv=3,scoring=scoring,params=fit_params,error_score='raise')
                elif op=='predict':expected=cross_val_predict(model,x,target,cv=3,method=method,params=fit_params)
                elif op=='learning':expected=learning_curve(model,x,target,cv=3,scoring=scoring,train_sizes=[.5,1.],params=fit_params,return_times=True,error_score='raise',exploit_incremental_learning=incremental)
                elif op=='curve':expected=validation_curve(model,x,target,cv=3,scoring=scoring,param_name=pname,param_range=prange,params=fit_params,error_score='raise')
                elif op=='permutation':expected=permutation_test_score(model,x,target,cv=3,scoring=scoring,n_permutations=3,random_state=42,params=fit_params,groups=groups)
                else:
                    search=GridSearchCV(model,grid,cv=3,scoring=scoring,return_train_score=True,error_score='raise') if op=='grid' else RandomizedSearchCV(model,grid,cv=3,scoring=scoring,n_iter=2,random_state=42,return_train_score=True,error_score='raise')
                    search.fit(x,target,**fit_params);expected=search.predict(x)
            except (ValueError,TypeError,AttributeError,IndexError) as exc:error=exc
        warning_cases+=bool(caught)
        if cases<a.from_case:return
        bits=lambda row:' '.join(map(str,np.asarray(row,dtype=np.float64).view(np.int64)))
        def kindof(value):
            return 6 if isinstance(value,(list,tuple,np.ndarray)) else 5 if value is None else 4 if isinstance(value,str) else 3 if isinstance(value,(bool,np.bool_)) else 2 if isinstance(value,(int,np.integer)) else 1
        lines=[f'{op} {method}',f'{kind if prefix<0 else 32+prefix} {kind} {n} {p} {q} 3 {-1 if w is None else n} {targetkind} 0 {int(warm)} 1']
        lines += [bits(row) for row in x]+[bits(row) for row in y]
        if w is not None:lines += [bits(w)]
        lines += [metric,str(len(controls))]
        for name,value in controls.items():
            k=kindof(value);lines += [f'{name} {k}']
            if k==4:lines += [value]
            elif k==6:lines += [str(len(value)),bits(value)]
            elif k!=5:lines += [bits([value])]
        if op=='learning':lines += [f'2 1 0 42 {int(incremental)}',bits([.5,1.])]
        elif op=='curve':
            lines += [f'{pname} {len(prange)} {pkind}']
            lines += prange if pkind==4 else [bits(prange)]
        elif op=='permutation':
            lines += [f'3 42 {-1 if groups is None else n}']
            if groups is not None:lines += [' '.join(map(str,groups))]
        elif op in ['grid','random']:
            lines += ['1 2 42 1 1 none predict','1',f'{pname} {len(prange)} {pkind}']
            lines += prange if pkind==4 else [bits(prange)]
        ctx=(cases,kind,op,q,method,metric,weighted,controls,pairwise,multi,warm,incremental,foreign,prefix,parameter,grouped)
        exe=a.search_exe if op in ['grid','random'] else a.exe
        native=subprocess.run([str(exe.resolve())],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=240)
        if error is not None:
            assert native.returncode!=0 and 'fscikit-learn:' in native.stdout,(ctx,type(error).__name__,str(error),native.stdout,native.stderr)
            rejected+=1
        else:
            assert native.returncode==0,(ctx,native.stdout,native.stderr)
            rows=iter(native.stdout.splitlines());vector=lambda:np.fromstring(next(rows),sep=' ')
            def prediction(expected):
                header=next(rows).split()
                if header[0]=='list':
                    assert isinstance(expected,list) and len(expected)==int(header[1]),ctx
                    for j,e in enumerate(expected):
                        nc,width=map(int,next(rows).split());classes=np.fromstring(next(rows),sep=' ',dtype=int)
                        compare(classes,np.unique(target[:,j]),ctx,True)
                        compare(np.array([vector() for _ in range(n)]),e,ctx)
                else:
                    assert header[0]=='array' and not isinstance(expected,list),ctx
                    width,one=map(int,header[1:]);assert one==int(np.ndim(expected)==1),ctx
                    value=np.array([vector() for _ in range(n)])
                    if one:value=value[:,0]
                    compare(value,expected,ctx,exact=classifier and method=='predict')
            if op=='validate':
                nf,nm=map(int,next(rows).split());assert (nf,nm)==(3,1)
                for i in range(nf):
                    ntr,nte=map(int,next(rows).split());compare(vector()-1,expected['indices']['train'][i],ctx,True);compare(vector()-1,expected['indices']['test'][i],ctx,True)
                    compare(vector(),[expected['test_score'][i]],ctx);compare(vector(),[expected['train_score'][i]],ctx)
            elif op=='score':assert int(next(rows))==3;compare(vector(),expected,ctx)
            elif op=='predict':prediction(expected)
            elif op in ['learning','curve']:
                ns,nf=map(int,next(rows).split())
                if op=='learning':compare(vector(),expected[0],ctx,True);tr,te=expected[1:3]
                else:tr,te=expected
                assert tr.shape==(ns,nf),ctx
                for i in range(ns):compare(vector(),tr[i],ctx);compare(vector(),te[i],ctx)
            elif op=='permutation':
                assert int(next(rows))==3;value=vector();compare(value[0],expected[0],ctx);compare(value[1],expected[2],ctx,True);compare(vector(),expected[1],ctx)
            else:
                nc,nf,nm,best,available,fitted=map(int,next(rows).split());r=search.cv_results_
                assert (nc,nf,nm,best,available,fitted)==(len(r['params']),3,1,search.best_index_+1,1,1),ctx
                compare(float(next(rows)),search.best_score_,ctx);assert next(rows).strip()=='score'
                for i in range(nc):
                    ni=int(next(rows));params={}
                    for j in range(ni):
                        name,k=next(rows).split();k=int(k);v=next(rows).strip();params[name]=float(v) if k==1 else int(v) if k==2 else bool(int(v)) if k==3 else None if k==5 else v
                    assert params==r['params'][i],ctx
                    for key in ['mean_test_score','std_test_score','rank_test_score','mean_train_score','std_train_score']:compare(vector(),[r[key][i]],ctx,key=='rank_test_score')
                    for j in range(nf):compare(vector(),[r[f'split{j}_test_score'][i]],ctx);compare(vector(),[r[f'split{j}_train_score'][i]],ctx)
                prediction(expected)
            assert next(rows,None) is None,ctx
            accepted+=1;by_model[kind]=by_model.get(kind,0)+1;by_op[op]=by_op.get(op,0)+1
        print('Pipeline matrix selection case:',ctx,'PASS',flush=True)
    kinds=[12,13,14,15,24,26,28,30,37,38]
    for kind in kinds:
        for op in ['validate','score','predict','learning','curve','permutation','grid','random']:case(kind,op)
        for q in [1,3]:case(kind,q=q);case(kind,'predict',q=q)
        case(kind,weighted=True);case(kind,'score',metric='auto')
        for op in ['validate','predict','learning','permutation','grid']:case(kind,op,warm=True)
        for prefix in [0,2,3]:
            case(kind,prefix=prefix);case(kind,'predict',prefix=prefix);case(kind,'grid',prefix=prefix)
        case(kind,'learning',incremental=True)
    for kind in kinds:
        for method in ['predict_proba','predict_log_proba','decision_function']:
            for q in [1,2,3]:case(kind,'predict',q=q,method=method)
        for metric in ['f1_samples','neg_log_loss','roc_auc','average_precision','roc_auc_ovr','neg_mean_squared_error']:
            case(kind,metric=metric);case(kind,'score',q=1,metric=metric)
        case(kind,'predict',q=3,multi=True)
        case(kind,foreign=True);case(kind,'predict',foreign=True)
        case(kind,targetkind=1);case(kind,targetkind=2)
    for kind in [12,14,28,30]:
        case(kind,'permutation',warm=True,grouped=True)
        case(kind,'curve',prefix=2,parameter=('pca__n_components',[1,2]))
        case(kind,'grid',prefix=1,parameter=('scale__with_std',[False,True]))
    for kind in [24,26]:
        for op in ['validate','predict','learning','curve','grid','permutation']:
            case(kind,op,prefix=0,pairwise=True)
        case(kind,prefix=1,pairwise=True);case(kind,prefix=3,pairwise=True)
    for controls in [{'missing__alpha':1.},{'model__missing':1.},{'model__l1_ratio':.2}]:case(12,'validate',controls=controls)
    for kind in [36,37]:
        for op in ['validate','score','predict','learning','curve','permutation','grid','random']:
            case(kind,op,q=1)
        for method in ['predict_proba','predict_log_proba','decision_function']:
            case(kind,'predict',q=1,method=method)
        for metric in ['accuracy','neg_mean_squared_error','roc_auc','neg_log_loss','average_precision','top_k_accuracy']:
            case(kind,'score',q=1,metric=metric)
        for prefix in [0,2,3]:case(kind,q=1,prefix=prefix);case(kind,'predict',q=1,prefix=prefix)
        case(kind,q=1,weighted=True);case(kind,q=2)
    for kind in [37,38]:
        for op in ['validate','score','predict','learning','curve','permutation','grid','random']:
            case(kind,op,prefix=-1)
        case(kind,'predict',prefix=-1,method='decision_function')
        case(kind,'score',prefix=-1,q=1,metric='roc_auc')
    assert all(sha(p)==digest for p,digest in frozen.items())
    report=dict(verification_complete=a.from_case==1,from_case=a.from_case,sklearn=sklearn.__version__,numpy=np.__version__,cases=cases,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values_checked,max_absolute_error=maximum,accepted_by_model=by_model,accepted_by_operation=by_op,inputs_sha256=frozen,oracle='actual sklearn matrix-target classifier Pipeline model selection',tolerance=dict(rtol=2e-8,atol=2e-10))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
