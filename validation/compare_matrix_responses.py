"""sklearn response-method/metadata oracle on native wrapper responses."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import warnings

import numpy as np
import sklearn
from sklearn.base import BaseEstimator,ClassifierMixin
from sklearn.metrics import get_scorer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputClassifier,ClassifierChain
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import SGDClassifier


class FrozenClassifier(ClassifierMixin,BaseEstimator):
    pass


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--exe',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--from-case',type=int,default=1)
    a=ap.parse_args();exe=a.exe.resolve()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p.resolve()):sha(p) for p in [exe,Path(__file__)]}
    names=['roc_auc','average_precision','neg_log_loss','neg_brier_score','top_k_accuracy',
        'roc_auc_ovo','roc_auc_ovo_weighted','roc_auc_ovr','roc_auc_ovr_weighted']
    rng=np.random.default_rng(982718)
    cases=accepted=rejected=warning_cases=probes=source_fit_rejections=0;max_error=0.
    by_name={n:0 for n in names};by_model={};response_failures=0;fixtures=0
    def run(name,method,mode,basekind,y,train,w=None,kind=0):
        n,k=y.shape
        bits=lambda row:' '.join(map(str,np.asarray(row,dtype=np.float64).view(np.int64)))
        lines=[f'{name} {method}',f'{mode} {basekind} {n} {k} {-1 if w is None else len(w)} {kind}']
        lines += [bits(row) for row in y]+[' '.join(map(str,row)) for row in train]
        if w is not None:lines += [bits(w)]
        return subprocess.run([str(exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=60)
    def explicit_error(result):
        return result.returncode!=0 and 'fscikit-learn:' in result.stdout
    def fixture(mode,basekind,k,variant,n=14):
        nonlocal cases,accepted,rejected,warning_cases,max_error,probes,source_fit_rejections,fixtures,response_failures
        fixtures+=1
        train=rng.integers(0,2,(n,k));train[:2]=np.arange(2)[:,None]
        if variant=='first_constant':train[:,0]=0
        elif variant=='all_constant':train[:]=0
        elif variant=='constant_mixed':train[:]=np.arange(k)%2
        elif variant=='foreign_labels':train=train*3+2
        elif variant=='multiclass':train=np.resize(np.arange(3),(n,k))
        y=rng.integers(0,2,(n,k))
        if variant=='foreign_labels':y=y*3+2
        if variant=='multiclass':y[:]=train
        if variant in ['all_constant','constant_mixed']:y[:]=train
        x=np.column_stack([np.arange(1,n+1)/10,np.sin(np.arange(1,n+1))])
        base=GaussianNB() if basekind==1 else SGDClassifier(loss='log_loss' if basekind==2 else 'hinge',
            max_iter=12,tol=None,random_state=42)
        source=([None,MultiOutputClassifier,ClassifierChain,OneVsRestClassifier][mode])(base)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                source.fit(x,train)
                fit_error=None
            except (ValueError,TypeError) as exc:
                fit_error=exc
        if fit_error is not None:
            result=run('probe','predict_proba',mode,basekind,y,train)
            assert explicit_error(result),(mode,basekind,k,variant,fit_error,result.stdout,result.stderr)
            source_fit_rejections+=1
            return
        model=FrozenClassifier();model.classes_=source.classes_
        for method in ['predict_proba','decision_function']:
            probes+=1
            available=hasattr(source,method);error=None;actual_source=None
            if available:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    try:actual_source=getattr(source,method)(x)
                    except (ValueError,TypeError,IndexError,AttributeError) as exc:error=exc
            native=run('probe',method,mode,basekind,y,train)
            if not available or error is not None:
                assert explicit_error(native),(mode,basekind,k,variant,method,error,native.stdout,native.stderr)
                response_failures+=1
                if available:
                    def failed_response(x,error=error):raise type(error)(str(error))
                    failed_response.__name__=method
                    setattr(model,method,failed_response)
                continue
            assert native.returncode==0,(mode,basekind,k,variant,method,native.stdout,native.stderr)
            rows=iter(native.stdout.splitlines())
            count=int(next(rows))
            if mode==1:
                value=[]
                assert count==len(actual_source)
                for j in range(count):
                    nc,width=map(int,next(rows).split())
                    classes=np.fromstring(next(rows),sep=' ',dtype=int)
                    assert nc==len(classes) and np.array_equal(classes,source.classes_[j])
                    matrix=np.array([np.fromstring(next(rows),sep=' ') for _ in range(n)])
                    assert matrix.shape==actual_source[j].shape==(n,width)
                    value.append(matrix)
            else:
                value=np.array([np.fromstring(next(rows),sep=' ') for _ in range(n)])
                assert value.shape==(n,count)
                if np.ndim(actual_source)==1:
                    assert count==1;value=value[:,0]
                assert value.shape==np.shape(actual_source)
            def response(x,value=value):return value
            response.__name__=method;setattr(model,method,response)
        w=rng.uniform(.01,2.,n);w[:2]=0
        for name in names:
            for weight in [None,w]:
                cases+=1
                if cases<a.from_case:continue
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    try:
                        expected=get_scorer(name)(model,x,y,**({} if weight is None else {'sample_weight':weight}))
                        error=None
                    except (ValueError,TypeError,IndexError,AttributeError) as exc:error=exc
                warning_cases+=bool(caught)
                actual=run(name,'score',mode,basekind,y,train,weight)
                if error is not None:
                    assert explicit_error(actual),(cases,mode,basekind,k,variant,name,type(error).__name__,
                        str(error),actual.stdout,actual.stderr)
                    rejected+=1
                else:
                    assert actual.returncode==0,(cases,mode,basekind,k,variant,name,actual.stdout,actual.stderr)
                    value=float(actual.stdout.strip())
                    assert np.isclose(value,expected,rtol=3e-12,atol=3e-13,equal_nan=True),(
                        cases,mode,basekind,k,variant,name,expected,value)
                    if np.isfinite(value) and np.isfinite(expected):max_error=max(max_error,abs(value-expected))
                    accepted+=1;by_name[name]+=1
                    by_model[mode]=by_model.get(mode,0)+1
                if cases%100==0:print('Matrix response cases:',cases,flush=True)
    for mode in [1,2,3]:
        for basekind in [1,2,3]:
            for k in [1,2,3]:fixture(mode,basekind,k,'balanced')
        for variant in ['first_constant','all_constant','constant_mixed','foreign_labels','multiclass']:
            for k in [1,2,3]:fixture(mode,1,k,variant)
    if a.from_case==1:assert all(by_name.values()),by_name
    assert all(sha(p)==digest for p,digest in frozen.items())
    report=dict(verification_complete=a.from_case==1,from_case=a.from_case,sklearn=sklearn.__version__,
        numpy=np.__version__,fixtures=fixtures,cases=cases,accepted=accepted,source_rejections=rejected,
        warning_cases=warning_cases,max_absolute_error=max_error,accepted_by_name=by_name,accepted_by_model=by_model,
        response_probes=probes,response_failures=response_failures,source_fit_rejections=source_fit_rejections,
        inputs_sha256=frozen,oracle='actual sklearn wrapper availability and shapes; frozen native response values')
    a.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
