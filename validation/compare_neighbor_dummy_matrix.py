"""Actual sklearn neighbor/dummy matrix model selection and response adapters."""
import argparse,hashlib,json,subprocess,warnings
from pathlib import Path
import numpy as np
import sklearn
from sklearn.model_selection import cross_validate,cross_val_score,cross_val_predict,learning_curve,validation_curve,permutation_test_score,GridSearchCV,RandomizedSearchCV,check_cv
from compare_matrix_validation import estimator


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True);ap.add_argument('--search-exe',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--from-case',type=int,default=1)
    a=ap.parse_args();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p.resolve()):sha(p) for p in [a.exe,a.search_exe,Path(__file__),Path(__file__).with_name('compare_matrix_validation.py')]}
    rng=np.random.default_rng(195729);cases=accepted=rejected=warning_cases=values_checked=0;maximum=0.
    by_model={};by_op={}
    def compare(v,e,ctx,exact=False):
        nonlocal maximum,values_checked
        v=np.asarray(v);e=np.asarray(e);assert v.shape==e.shape,(ctx,v.shape,e.shape)
        assert np.allclose(v,e,rtol=0 if exact else 2e-8,atol=0 if exact else 2e-10,equal_nan=True),(ctx,v,e)
        finite=np.isfinite(v)&np.isfinite(e)
        if finite.any():maximum=max(maximum,float(np.max(np.abs(v[finite]-e[finite]))))
        values_checked+=v.size
    def case(kind,op='validate',q=2,method='predict',metric=None,weighted=False,controls=None,pairwise=False,targetkind=None,multi=False):
        nonlocal cases,accepted,rejected,warning_cases
        cases+=1;n=30;p=3;x=rng.normal(size=(n,p));classifier=kind in [24,26,28]
        if classifier:y=rng.integers(0,3 if multi else 2,(n,q));y[:4]=np.arange(4)[:,None]%2
        else:y=x@rng.normal(size=(p,q))+rng.normal(0,.08,(n,q))
        if targetkind is None:targetkind=0 if classifier else 1
        target=y.astype(bool) if targetkind==2 else y.astype(float if targetkind==1 else int)
        if pairwise:x=np.sqrt(np.sum((x[:,None,:]-x[None,:,:])**2,axis=2));p=n
        w=rng.uniform(.2,2.,n) if weighted else None
        if w is not None:w[:2]=0
        model=estimator(kind,p,1,False);controls={} if controls is None else controls;model.set_params(**controls)
        if metric is None:metric='accuracy' if classifier else 'neg_mean_squared_error'
        scoring=None if metric=='auto' else metric
        pname='n_neighbors' if kind in [24,25] else 'radius' if kind in [26,27] else 'strategy'
        prange=[1,3,5] if pname=='n_neighbors' else [2.,3.] if pname=='radius' else ['prior','most_frequent'] if kind==28 else ['mean','median']
        pkind=2 if pname=='n_neighbors' else 1 if pname=='radius' else 4
        grid={pname:prange};fit_params={} if w is None else dict(sample_weight=w);error=None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                if op=='validate':expected=cross_validate(model,x,target,cv=3,scoring=scoring,params=fit_params,return_indices=True,return_train_score=True,error_score='raise')
                elif op=='score':expected=cross_val_score(model,x,target,cv=3,scoring=scoring,params=fit_params,error_score='raise')
                elif op=='predict':expected=cross_val_predict(model,x,target,cv=3,method=method,params=fit_params)
                elif op=='learning':expected=learning_curve(model,x,target,cv=3,scoring=scoring,train_sizes=[.5,1.],params=fit_params,return_times=True,error_score='raise')
                elif op=='curve':expected=validation_curve(model,x,target,cv=3,scoring=scoring,param_name=pname,param_range=prange,params=fit_params,error_score='raise')
                elif op=='permutation':expected=permutation_test_score(model,x,target,cv=3,scoring=scoring,n_permutations=3,random_state=42,params=fit_params)
                else:
                    search=GridSearchCV(model,grid,cv=3,scoring=scoring,return_train_score=True,error_score='raise') if op=='grid' else RandomizedSearchCV(model,grid,cv=3,scoring=scoring,n_iter=2,random_state=42,return_train_score=True,error_score='raise')
                    search.fit(x,target,**fit_params);expected=search.predict(x)
            except (ValueError,TypeError,AttributeError,IndexError) as exc:error=exc
        warning_cases+=bool(caught)
        if cases<a.from_case:return
        bits=lambda row:' '.join(map(str,np.asarray(row,dtype=np.float64).view(np.int64)))
        def kindof(value):
            return 6 if isinstance(value,(list,tuple,np.ndarray)) else 5 if value is None else 4 if isinstance(value,str) else 3 if isinstance(value,(bool,np.bool_)) else 2 if isinstance(value,(int,np.integer)) else 1
        lines=[f'{op} {method}',f'{kind} 1 {n} {p} {q} 3 {-1 if w is None else n} {targetkind} 0 0 1']
        lines += [bits(row) for row in x]+[bits(row) for row in y]
        if w is not None:lines += [bits(w)]
        lines += [metric,str(len(controls))]
        for name,value in controls.items():
            k=kindof(value);lines += [f'{name} {k}']
            if k==4:lines += [value]
            elif k==6:lines += [str(len(value)),bits(value)]
            elif k!=5:lines += [bits([value])]
        if op=='learning':lines += ['2 1 0 42 0',bits([.5,1.])]
        elif op=='curve':
            lines += [f'{pname} {len(prange)} {pkind}']
            lines += prange if pkind==4 else [bits(prange)]
        elif op=='permutation':lines += ['3 42 -1']
        elif op in ['grid','random']:
            lines += ['1 2 42 1 1 none predict','1',f'{pname} {len(prange)} {pkind}']
            lines += prange if pkind==4 else [bits(prange)]
        ctx=(cases,kind,op,q,method,metric,weighted,controls,pairwise,multi)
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
                        name,k=next(rows).split();k=int(k);v=next(rows).strip();params[name]=float(v) if k==1 else int(v) if k==2 else v
                    assert params==r['params'][i],ctx
                    for key in ['mean_test_score','std_test_score','rank_test_score','mean_train_score','std_train_score']:compare(vector(),[r[key][i]],ctx,key=='rank_test_score')
                    for j in range(nf):compare(vector(),[r[f'split{j}_test_score'][i]],ctx);compare(vector(),[r[f'split{j}_train_score'][i]],ctx)
                prediction(expected)
            assert next(rows,None) is None,ctx
            accepted+=1;by_model[kind]=by_model.get(kind,0)+1;by_op[op]=by_op.get(op,0)+1
        print('Neighbor/dummy case:',ctx,'PASS',flush=True)
    for kind in range(24,30):
        for op in ['validate','score','predict','learning','curve','permutation','grid','random']:case(kind,op)
        case(kind,'score',metric='auto');case(kind,'predict',q=1);case(kind,weighted=True)
    names=['roc_auc','average_precision','neg_log_loss','neg_brier_score','top_k_accuracy','roc_auc_ovo','roc_auc_ovr','roc_auc_ovo_weighted','roc_auc_ovr_weighted']
    for kind in [24,26,28]:
        for q in [1,2]:
            for method in ['predict_proba','predict_log_proba','decision_function']:case(kind,'predict',q=q,method=method)
            for metric in names:case(kind,q=q,metric=metric)
        case(kind,targetkind=2);case(kind,targetkind=1);case(kind,metric='auto',multi=True)
    for kind in [24,25,26,27]:
        case(kind,controls={'weights':'distance'})
        for op in ['validate','predict','learning','curve','grid','permutation']:case(kind,op,pairwise=True)
    for kind in [26,27]:case(kind,controls={'radius':.001});case(kind,'predict',controls={'radius':.001})
    for label in [0,99,'most_frequent',None]:
        for op,method in [('predict','predict'),('predict','predict_proba'),('validate','predict')]:case(26,op,method=method,controls={'radius':.001,'outlier_label':label})
    for strategy in ['most_frequent','uniform','stratified']:
        for op,method in [('validate','predict'),('predict','predict'),('predict','predict_proba')]:case(28,op,method=method,controls={'strategy':strategy})
    for strategy in ['median','quantile']:
        case(29,controls={'strategy':strategy,'quantile':.2});case(29,'predict',controls={'strategy':strategy,'quantile':.2})
    for kind in [28,29]:
        case(kind,controls={'strategy':'constant','constant':0})
        case(kind,'predict',q=1,controls={'strategy':'constant','constant':0})
        case(kind,weighted=True,controls={'strategy':'constant','constant':[0,1]})
    assert all(sha(p)==digest for p,digest in frozen.items())
    report=dict(verification_complete=a.from_case==1,from_case=a.from_case,sklearn=sklearn.__version__,numpy=np.__version__,cases=cases,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values_checked,max_absolute_error=maximum,accepted_by_model=by_model,accepted_by_operation=by_op,inputs_sha256=frozen,oracle='actual sklearn neighbor/dummy matrix fitting, scoring and model selection',tolerance=dict(rtol=2e-8,atol=2e-10))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
