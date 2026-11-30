"""Actual sklearn matrix permutation tests, row/group shuffling and warm fold reuse."""
import argparse,hashlib,json,subprocess,warnings
from pathlib import Path
import numpy as np
import sklearn
from sklearn.model_selection import permutation_test_score,check_cv
from sklearn.linear_model import SGDRegressor,SGDClassifier
from compare_matrix_validation import estimator


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--from-case',type=int,default=1)
    a=ap.parse_args();exe=a.exe.resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p.resolve()):sha(p) for p in [exe,Path(__file__),Path(__file__).with_name('compare_matrix_validation.py')]}
    rng=np.random.default_rng(116709);cases=accepted=rejected=warning_cases=values_checked=0;maximum=0.
    by_model={};by_target={}
    def compare(v,e,ctx,exact=False):
        nonlocal values_checked,maximum
        v=np.asarray(v);e=np.asarray(e);assert v.shape==e.shape,(ctx,v.shape,e.shape)
        assert np.allclose(v,e,rtol=0 if exact else 2e-8,atol=0 if exact else 2e-10,equal_nan=True),(ctx,v,e)
        finite=np.isfinite(v)&np.isfinite(e)
        if finite.any():maximum=max(maximum,float(np.max(np.abs(v[finite]-e[finite]))))
        values_checked+=v.size
    def case(kind,q=2,grouped=None,weighted=False,warm=False,custom=False,targetkind=None,
             metric=None,pairwise=False,seed=42,nperm=4,vector=False,multiclass=False):
        nonlocal cases,accepted,rejected,warning_cases
        cases+=1;n=30;p=3;x=rng.normal(size=(n,p));classifier=kind in [1,2,3,12,13,14,15,23]
        if vector:q=1
        if classifier:
            y=rng.integers(0,3 if multiclass else 2,(n,q));y[:4]=np.arange(4)[:,None]%2
        else:y=x@rng.normal(size=(p,q))+rng.normal(0,.08,(n,q))
        if targetkind is None:targetkind=0 if classifier else 1
        target=y.astype(bool) if targetkind==2 else y.astype(float if targetkind==1 else int)
        if vector:target=target[:,0]
        if pairwise:x=x@x.T;p=n
        w=rng.uniform(.1,2.,n) if weighted else None
        if w is not None:w[:2]=0
        groups=None
        if grouped=='blocks':groups=np.arange(n)//3*7-11
        elif grouped=='singleton':groups=np.arange(n)*3-17
        elif grouped=='all':groups=np.zeros(n,dtype=int)
        elif grouped=='bad':groups=np.arange(n-1)
        if kind in [22,23]:
            cls=SGDRegressor if kind==22 else SGDClassifier
            opts=dict(learning_rate='constant',eta0=.01,max_iter=5,tol=None,shuffle=False,random_state=42,penalty=None,warm_start=warm)
            if kind==23:opts['loss']='log_loss'
            model=cls(**opts)
        else:model=estimator(kind,p,2 if kind in [4,5] else 1,warm)
        if metric is None:metric='accuracy' if classifier and (q==1 or vector) else 'f1_samples' if classifier else 'neg_mean_squared_error'
        score=None if metric=='auto' else metric
        if metric in ['nan_score','inf_score','negative_inf_score']:
            special={'nan_score':np.nan,'inf_score':np.inf,'negative_inf_score':-np.inf}[metric]
            score=lambda model,x,y:special
        splits=None
        if custom:splits=[(tr[::-1],te[::-1]) for tr,te in check_cv(3,y=target,classifier=classifier).split(x,target)]
        cv=3 if splits is None else splits;fit_params={} if w is None else dict(sample_weight=w)
        error=None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                if warm:model.fit(x,target,**fit_params)
                expected=permutation_test_score(model,x,target,groups=groups,cv=cv,n_permutations=nperm,
                    random_state=seed,scoring=score,params=fit_params)
            except (ValueError,TypeError,AttributeError,IndexError) as exc:error=exc
        warning_cases+=bool(caught)
        if cases<a.from_case:return
        bits=lambda row:' '.join(map(str,np.asarray(row,dtype=np.float64).view(np.int64)))
        op='permutation_vector' if vector else 'permutation'
        lines=[f'{op} predict',f'{kind} {2 if kind in [4,5] else 1} {n} {p} {q} 3 {-1 if w is None else n} {targetkind} {int(custom)} {int(warm)} 1']
        lines += [bits(row) for row in x]+[bits(row) for row in y]
        if w is not None:lines += [bits(w)]
        if custom:
            for tr,te in splits:lines += [f'{len(tr)} {len(te)}',' '.join(map(str,tr+1)),' '.join(map(str,te+1))]
        lines += [metric,f'{nperm} {seed} {-1 if groups is None else len(groups)}']
        if groups is not None:lines += [' '.join(map(str,groups))]
        ctx=(cases,kind,vector,q,grouped,weighted,warm,custom,metric,seed,nperm,multiclass)
        native=subprocess.run([str(exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=240)
        if error is not None:
            assert native.returncode!=0 and 'fscikit-learn:' in native.stdout,(ctx,type(error).__name__,str(error),native.stdout,native.stderr)
            rejected+=1
        else:
            assert native.returncode==0,(ctx,native.stdout,native.stderr)
            rows=iter(native.stdout.splitlines());assert int(next(rows))==nperm,ctx
            observed,pvalue=np.fromstring(next(rows),sep=' ')
            compare(observed,expected[0],ctx);compare(pvalue,expected[2],ctx,True)
            compare(np.fromstring(next(rows),sep=' '),expected[1],ctx)
            assert next(rows,None) is None,ctx
            accepted+=1;by_model[kind]=by_model.get(kind,0)+1;by_target[op]=by_target.get(op,0)+1
        print('Permutation case:',ctx,'PASS',flush=True)
    for kind in range(1,22):case(kind);case(kind,grouped='blocks',custom=True)
    for kind in [1,2,3,4,5,6,7,8,9,10,11,12,14,16,18]:case(kind,weighted=True)
    for kind in [7,8,9,10,11,12,13,14,15,16,17,18,19,20,21]:case(kind,warm=True)
    for kind in [10,11,14,15,18,19]:case(kind,warm=True,grouped='blocks',seed=2026)
    for kind in [1,2,3,12,14]:case(kind,q=1,targetkind=2)
    for kind in [1,7,10,14]:case(kind,grouped='singleton');case(kind,grouped='all',seed=0)
    case(8,pairwise=True,weighted=True,custom=True);case(8,pairwise=True,grouped='blocks')
    for kind in [10,11,20,21]:case(kind,metric='auto')
    for kind in [1,2,3,12,14]:case(kind,multiclass=True,metric='auto')
    for nperm in [0,-1]:case(7,nperm=nperm)
    case(7,seed=-1);case(7,grouped='bad')
    for metric in ['nan_score','inf_score','negative_inf_score']:case(7,metric=metric)
    for kind in [6,7,14,15,18,19,22,23]:
        case(kind,vector=True,warm=True);case(kind,vector=True,warm=True,grouped='blocks',weighted=True)
    assert all(sha(p)==digest for p,digest in frozen.items())
    report=dict(verification_complete=a.from_case==1,from_case=a.from_case,sklearn=sklearn.__version__,numpy=np.__version__,
        cases=cases,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values_checked,
        max_absolute_error=maximum,accepted_by_model=by_model,accepted_by_target=by_target,inputs_sha256=frozen,
        oracle='actual sklearn permutation_test_score; grouped row permutations, fold-state reuse and p-values',
        tolerance=dict(rtol=2e-8,atol=2e-10))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
