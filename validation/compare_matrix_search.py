"""Actual sklearn matrix GridSearchCV/RandomizedSearchCV fits and complete score tables."""
import argparse,hashlib,json,subprocess,warnings
from pathlib import Path
import numpy as np
import sklearn
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV,check_cv
from compare_matrix_validation import estimator


def grid_for(kind):
    if kind in [1,3]:return {'estimator__var_smoothing':[1e-9,.01,.1]}
    if kind==2:return {'base_estimator__var_smoothing':[1e-9,.01,.1]}
    if kind==4:return {'estimator__fit_intercept':[False,True]}
    if kind==5:return {'base_estimator__alpha':[.1,.5,1.]}
    if kind==6:return {'fit_intercept':[False,True]}
    if kind in [7,8,9]:return {'alpha':[.1,.5,1.]}
    if kind in [10,11]:return {'alpha':[.01,.05,.2]}
    if kind in [20,21]:return {'cv':[2,3]}
    return {'max_depth':[1,2,4]}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--from-case',type=int,default=1)
    a=ap.parse_args();exe=a.exe.resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p.resolve()):sha(p) for p in [exe,Path(__file__),Path(__file__).with_name('compare_matrix_validation.py')]}
    rng=np.random.default_rng(995313);cases=accepted=rejected=warning_cases=values_checked=0;maximum=0.
    by_model={};by_operation={}
    def compare(v,e,ctx,exact=False):
        nonlocal values_checked,maximum
        v=np.asarray(v);e=np.asarray(e);assert v.shape==e.shape,(ctx,v.shape,e.shape)
        assert np.allclose(v,e,rtol=0 if exact else 2e-8,atol=0 if exact else 2e-10,equal_nan=True),(ctx,v,e)
        finite=np.isfinite(v)&np.isfinite(e)
        if finite.any():maximum=max(maximum,float(np.max(np.abs(v[finite]-e[finite]))))
        values_checked+=v.size
    def case(kind,operation='grid',q=2,weighted=False,metrics=None,custom=False,warm=False,
             targetkind=None,pairwise=False,grid=None,refitmode=1,niter=3,response='predict',train=True,foreign=False):
        nonlocal cases,accepted,rejected,warning_cases
        cases+=1;n=30;p=3;x=rng.normal(size=(n,p));classifier=kind in [1,2,3,12,13,14,15]
        if classifier:y=rng.integers(0,2,(n,q));y[:4]=np.arange(4)[:,None]%2
        else:y=x@rng.normal(size=(p,q))+rng.normal(0,.08,(n,q))
        if classifier and foreign:y=3*y+2
        if targetkind is None:targetkind=0 if classifier else 1
        target=y.astype(bool) if targetkind==2 else y.astype(float if targetkind==1 else int)
        if pairwise:x=x@x.T;p=n
        w=rng.uniform(.1,2.,n) if weighted else None
        basekind=2 if kind in [4,5] else 1;model=estimator(kind,p,basekind,warm)
        if metrics is None:metrics=['accuracy' if classifier else 'neg_mean_squared_error']
        scoring=None if metrics==['auto'] else (metrics[0] if len(metrics)==1 else {m:m for m in metrics})
        refit_name=metrics[-1] if len(metrics)>1 else 'none'
        refit=False if refitmode==0 else ((lambda r:len(r['params'])-1) if refitmode==2 else (metrics[-1] if len(metrics)>1 else True))
        if grid is None:grid=grid_for(kind)
        grids=grid if isinstance(grid,list) else [grid]
        splits=None
        if custom:splits=[(tr[::-1],te[::-1]) for tr,te in check_cv(3,y=target,classifier=classifier).split(x,target)]
        cv=3 if splits is None else splits
        opts=dict(cv=cv,scoring=scoring,refit=refit,return_train_score=train,error_score='raise')
        search=GridSearchCV(model,grid,**opts) if operation=='grid' else RandomizedSearchCV(model,grid,n_iter=niter,random_state=42,**opts)
        error=None;expected_response=None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                if warm:model.fit(x,target,**({} if w is None else dict(sample_weight=w)))
                search.fit(x,target,**({} if w is None else dict(sample_weight=w)))
                if refitmode:expected_response=getattr(search,response)(x)
            except (ValueError,TypeError,AttributeError,IndexError,KeyError) as exc:error=exc
        warning_cases+=bool(caught)
        if cases<a.from_case:return
        bits=lambda row:' '.join(map(str,np.asarray(row,dtype=np.float64).view(np.int64)))
        lines=[f'{operation} predict',f'{kind} {basekind} {n} {p} {q} 3 {-1 if w is None else n} {targetkind} {int(custom)} {int(warm)} {len(metrics)}']
        lines += [bits(row) for row in x]+[bits(row) for row in y]
        if w is not None:lines += [bits(w)]
        if custom:
            for tr,te in splits:lines += [f'{len(tr)} {len(te)}',' '.join(map(str,tr+1)),' '.join(map(str,te+1))]
        lines += metrics+[f'{len(grids)} {niter} 42 {refitmode} {int(train)} {refit_name} {response}']
        for g in grids:
            lines += [str(len(g))]
            for name,items in g.items():
                first=items[0]
                k=3 if isinstance(first,(bool,np.bool_)) else 2 if isinstance(first,(int,np.integer)) else 4 if isinstance(first,str) else 5 if first is None else 1
                lines += [f'{name} {len(items)} {k}']
                lines += list(map(str,items)) if k==4 else [bits([0]*len(items) if k==5 else items)]
        ctx=(cases,kind,operation,q,weighted,metrics,custom,warm,refitmode,response)
        native=subprocess.run([str(exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=240)
        if error is not None:
            assert native.returncode!=0 and 'fscikit-learn:' in native.stdout,(ctx,type(error).__name__,str(error),native.stdout,native.stderr)
            rejected+=1
        else:
            assert native.returncode==0,(ctx,native.stdout,native.stderr)
            rows=iter(native.stdout.splitlines());nc,nf,nm,best,available,fitted=map(int,next(rows).split())
            er=search.cv_results_;assert (nc,nf,nm)==(len(er['params']),3,len(metrics)),ctx
            assert best==getattr(search,'best_index_',-1)+1,(ctx,best,getattr(search,'best_index_',None),er['params'])
            assert available==int(hasattr(search,'best_score_')) and fitted==int(hasattr(search,'best_estimator_')),ctx
            compare(float(next(rows)),getattr(search,'best_score_',np.nan),ctx)
            names=[next(rows).strip() for _ in range(nm)]
            expected_names=['score'] if nm==1 else metrics;assert names==expected_names,(ctx,names,expected_names)
            def vector():return np.fromstring(next(rows),sep=' ')
            for i in range(nc):
                ni=int(next(rows));params={}
                for j in range(ni):
                    name,k=next(rows).split();k=int(k);v=next(rows).strip()
                    params[name]=float(v) if k==1 else int(v) if k==2 else bool(int(v)) if k==3 else v if k==4 else None
                assert params==er['params'][i],(ctx,params,er['params'][i])
                compare(vector(),[er['mean_test_'+m][i] for m in names],ctx)
                compare(vector(),[er['std_test_'+m][i] for m in names],ctx)
                compare(vector(),[er['rank_test_'+m][i] for m in names],ctx,True)
                if train:
                    compare(vector(),[er['mean_train_'+m][i] for m in names],ctx)
                    compare(vector(),[er['std_train_'+m][i] for m in names],ctx)
                for fold in range(nf):
                    compare(vector(),[er[f'split{fold}_test_'+m][i] for m in names],ctx)
                    if train:compare(vector(),[er[f'split{fold}_train_'+m][i] for m in names],ctx)
            if refitmode:
                header=next(rows).split()
                if header[0]=='list':
                    assert isinstance(expected_response,list) and len(expected_response)==int(header[1]),ctx
                    for j,ep in enumerate(expected_response):
                        size,width=map(int,next(rows).split());classes=np.fromstring(next(rows),sep=' ',dtype=int)
                        compare(classes,np.unique(target[:,j]),ctx,True);assert size==len(classes)
                        compare(np.array([vector() for _ in range(n)]),ep,ctx)
                else:
                    assert header[0]=='array' and not isinstance(expected_response,list),ctx
                    width,one=map(int,header[1:]);assert one==int(np.ndim(expected_response)==1),ctx
                    pred=np.array([vector() for _ in range(n)])
                    if one:pred=pred[:,0]
                    compare(pred,expected_response,ctx,exact=classifier and response=='predict')
            assert next(rows,None) is None,ctx
            accepted+=1;by_model[kind]=by_model.get(kind,0)+1;by_operation[operation]=by_operation.get(operation,0)+1
        print('Matrix search case:',ctx,'PASS',flush=True)
    for kind in range(1,22):case(kind);case(kind,'random',custom=True)
    for kind in [1,2,3,4,5,6,7,8,9,10,11,12,14,16,18]:case(kind,weighted=True)
    for kind in [1,2,3,4,5,6,7,8,9,10,11,12,14,16,18,20,21]:
        case(kind,metrics=['f1_samples','accuracy'] if kind in [1,2,3,12,14] else ['neg_mean_squared_error','r2'])
    for kind in [7,8,10,12,14,16,18]:
        case(kind,refitmode=0);case(kind,refitmode=2,train=False);case(kind,warm=True)
    for kind in [1,2,3,12,14]:
        case(kind,q=1,targetkind=2)
        for response in ['predict_proba','predict_log_proba','decision_function']:case(kind,response=response)
    for kind in [7,8,9,10]:case(kind,grid=[dict(alpha=[.1,.5]),dict(alpha=[1.])],niter=8,operation='random')
    case(7,grid={'alpha':[.1,.5],'fit_intercept':[False,True]})
    case(8,pairwise=True,weighted=True,grid={'alpha':[.1,.5],'kernel':['linear','precomputed']})
    case(9,grid={'alpha':[.1,.5],'normalize_y':[False,True]})
    case(10,grid={'alpha':[.01,.05],'l1_ratio':[.3,.8]})
    case(4,grid={'estimator__alpha':[.1,.5],'estimator__fit_intercept':[False,True]})
    case(7,grid={});case(12,grid={})
    for kind in [10,11,20,21]:case(kind,metrics=['auto'])
    for kind in [7,12]:
        metrics=['f1_samples','accuracy'] if kind==12 else ['neg_mean_squared_error','r2']
        case(kind,metrics=metrics,refitmode=0);case(kind,metrics=metrics,refitmode=2)
    for kind in [1,2,3,12,14]:case(kind,q=1,foreign=True,response='predict_proba')
    assert all(sha(p)==digest for p,digest in frozen.items())
    report=dict(verification_complete=a.from_case==1,from_case=a.from_case,sklearn=sklearn.__version__,numpy=np.__version__,
        cases=cases,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values_checked,
        max_absolute_error=maximum,accepted_by_model=by_model,accepted_by_operation=by_operation,inputs_sha256=frozen,
        oracle='actual sklearn matrix GridSearchCV/RandomizedSearchCV fits, candidate tables, ranks and refit predictions',
        tolerance=dict(rtol=2e-8,atol=2e-10))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
