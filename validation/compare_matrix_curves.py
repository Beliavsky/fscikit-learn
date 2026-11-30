"""Actual sklearn matrix learning_curve/validation_curve fit and score comparisons."""
import argparse,hashlib,json,subprocess,warnings
from pathlib import Path
import numpy as np
import sklearn
from sklearn.model_selection import learning_curve,validation_curve,check_cv
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import SGDRegressor
from compare_matrix_validation import estimator


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--from-case',type=int,default=1)
    a=ap.parse_args();exe=a.exe.resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p.resolve()):sha(p) for p in [exe,Path(__file__),Path(__file__).with_name('compare_matrix_validation.py')]}
    rng=np.random.default_rng(448193);cases=accepted=rejected=warnings_seen=values_checked=0;maximum=0.
    by_model={};by_operation={}
    def compare(v,e,ctx,exact=False):
        nonlocal maximum,values_checked
        v=np.asarray(v);e=np.asarray(e);assert v.shape==e.shape,(ctx,v.shape,e.shape)
        assert np.allclose(v,e,rtol=0 if exact else 2e-8,atol=0 if exact else 2e-10,equal_nan=True),(ctx,v,e)
        finite=np.isfinite(v)&np.isfinite(e)
        if finite.any():maximum=max(maximum,float(np.max(np.abs(v[finite]-e[finite]))))
        values_checked+=v.size
    def case(kind,op='learning',q=2,weighted=False,shuffle=False,incremental=False,basekind=1,
             metric=None,sizes=None,sizekind=1,custom=False,warm=False,targetkind=None,pairwise=False,
             parameter=None,param_values=None,paramkind=None):
        nonlocal cases,accepted,rejected,warnings_seen
        cases+=1;n=30;p=3;x=rng.normal(size=(n,p));classifier=kind in [1,2,3,12,13,14,15]
        if classifier:
            y=rng.integers(0,2,(n,q));y[:4]=np.arange(4)[:,None]%2
        else:y=x@rng.normal(size=(p,q))+rng.normal(0,.05,(n,q))
        if targetkind is None:targetkind=0 if classifier else 1
        target=y.astype(bool) if targetkind==2 else y.astype(float if targetkind==1 else int)
        if pairwise:x=x@x.T;p=n
        w=rng.uniform(.2,2.,n) if weighted else None
        model=estimator(kind,p,basekind,warm)
        if kind==4 and basekind==3:model=MultiOutputRegressor(SGDRegressor(random_state=42,shuffle=False,learning_rate='constant',eta0=.01,penalty=None))
        if metric is None:metric='accuracy' if classifier else 'neg_mean_squared_error'
        score=None if metric=='auto' else metric
        splits=None
        if custom:splits=[(tr[::-1],te[::-1]) for tr,te in check_cv(3,y=target,classifier=classifier).split(x,target)]
        cv=3 if splits is None else splits;fit_params={} if w is None else dict(sample_weight=w)
        if sizes is None:sizes=[1.,.5,.5,.8]
        sizes=np.asarray(sizes,dtype=float if sizekind==1 else int)
        if parameter is None:parameter='max_depth' if kind in range(12,20) else 'alpha'
        if param_values is None:param_values=[1,2,4] if parameter=='max_depth' else [.1,.5,1.]
        if paramkind is None:paramkind=2 if parameter=='max_depth' else 1
        error=None;expected=None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                if warm:model.fit(x,target,**fit_params)
                if op=='learning':
                    expected=learning_curve(model,x,target,cv=cv,train_sizes=sizes,scoring=score,
                        shuffle=shuffle,random_state=42,exploit_incremental_learning=incremental,
                        return_times=True,error_score='raise',params=fit_params)
                else:
                    expected=validation_curve(model,x,target,cv=cv,param_name=parameter,param_range=param_values,
                        scoring=score,error_score='raise',params=fit_params)
            except (ValueError,TypeError,AttributeError,IndexError) as exc:error=exc
        warnings_seen+=bool(caught)
        if cases<a.from_case:return
        bits=lambda row:' '.join(map(str,np.asarray(row,dtype=np.float64).view(np.int64)))
        lines=[f'{op} predict',f'{kind} {basekind} {n} {p} {q} 3 {-1 if w is None else n} {targetkind} {int(custom)} {int(warm)} 1']
        lines += [bits(row) for row in x]+[bits(row) for row in y]
        if w is not None:lines += [bits(w)]
        if custom:
            for tr,te in splits:lines += [f'{len(tr)} {len(te)}',' '.join(map(str,tr+1)),' '.join(map(str,te+1))]
        lines += [metric]
        if op=='learning':lines += [f'{len(sizes)} {sizekind} {int(shuffle)} 42 {int(incremental)}',bits(sizes)]
        else:
            lines += [f'{parameter} {len(param_values)} {paramkind}']
            lines += list(map(str,param_values)) if paramkind==4 else [bits(param_values)]
        ctx=(cases,kind,op,q,weighted,shuffle,incremental,basekind,metric,custom,warm,parameter)
        result=subprocess.run([str(exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=180)
        if error is not None:
            assert result.returncode!=0 and 'fscikit-learn:' in result.stdout,(ctx,type(error).__name__,str(error),result.stdout,result.stderr)
            rejected+=1
        else:
            assert result.returncode==0,(ctx,result.stdout,result.stderr)
            rows=iter(result.stdout.splitlines());ns,nf=map(int,next(rows).split())
            if op=='learning':
                compare(np.fromstring(next(rows),sep=' ',dtype=int),expected[0],ctx,True)
                train,test=expected[1:3];assert np.all(expected[3]>=0) and np.all(expected[4]>=0)
            else:train,test=expected
            assert train.shape==(ns,nf),(ctx,train.shape,ns,nf)
            for j in range(ns):
                compare(np.fromstring(next(rows),sep=' '),train[j],ctx)
                compare(np.fromstring(next(rows),sep=' '),test[j],ctx)
            accepted+=1;by_model[kind]=by_model.get(kind,0)+1;by_operation[op]=by_operation.get(op,0)+1
        print('Matrix curve case:',ctx,'PASS',flush=True)
    for kind in range(1,22):
        case(kind);case(kind,shuffle=True,custom=True)
    for kind in [1,2,3,4,5,6,7,8,9,10,11,12,14,16,18]:case(kind,weighted=True)
    for kind in [6,7,8,9,10,11,12,14,16,18,20,21]:case(kind,warm=True,sizekind=2,sizes=[20,8,8,16])
    for kind in [7,8,10,11,12,13,14,15,16,17,18,19]:
        case(kind,'curve');case(kind,'curve',weighted=True)
    case(6,'curve',parameter='fit_intercept',param_values=[False,True],paramkind=3)
    case(4,'curve',basekind=2,parameter='estimator__alpha')
    case(5,'curve',basekind=2,parameter='base_estimator__alpha')
    for kind in [1,2,3,12,14]:case(kind,q=1,targetkind=2)
    for kind in [7,8]:case(kind,sizekind=2,sizes=[0,8]);case(kind,sizes=[.1,1.1])
    case(8,pairwise=True,weighted=True);case(8,'curve',pairwise=True,weighted=True)
    case(8,'curve',pairwise=True,parameter='kernel',param_values=['linear','precomputed'],paramkind=4)
    for kind in [1,2,3,4,7]:case(kind,incremental=True)
    case(4,incremental=True,basekind=3);case(4,incremental=True,basekind=3,shuffle=True)
    case(4,incremental=True,basekind=3,weighted=True)
    case(3,incremental=True,q=1)
    for kind in [10,11,20,21]:case(kind,metric='auto')
    case(9,'curve');case(9,'curve',parameter='normalize_y',param_values=[False,True],paramkind=3)
    for kind in [20,21]:
        case(kind,'curve',parameter='cv',param_values=[2,3],paramkind=2)
        case(kind,'curve',parameter='alpha')
    case(20,'curve',parameter='l1_ratio',param_values=[.3,.8])
    case(21,'curve',parameter='l1_ratio',param_values=[.3,.8])
    case(11,'curve',parameter='l1_ratio',param_values=[.3,.8])
    assert all(sha(p)==digest for p,digest in frozen.items())
    report=dict(verification_complete=a.from_case==1,from_case=a.from_case,sklearn=sklearn.__version__,numpy=np.__version__,
        cases=cases,accepted=accepted,source_rejections=rejected,warning_cases=warnings_seen,values_checked=values_checked,
        max_absolute_error=maximum,accepted_by_model=by_model,accepted_by_operation=by_operation,inputs_sha256=frozen,
        oracle='actual sklearn matrix-target learning_curve/validation_curve fitting',tolerance=dict(rtol=2e-8,atol=2e-10))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
