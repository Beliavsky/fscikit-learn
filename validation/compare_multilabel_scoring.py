"""Multilabel ranking and matrix prediction scorer oracles (sklearn 1.6.1)."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import warnings

import numpy as np
import sklearn
from sklearn.base import BaseEstimator,ClassifierMixin,RegressorMixin
from sklearn.metrics import roc_auc_score,average_precision_score,get_scorer
from sklearn.metrics._scorer import _SCORERS


class ClassResponse(ClassifierMixin,BaseEstimator):
    def predict(self,x):return self.prediction


class RegressionResponse(RegressorMixin,BaseEstimator):
    def predict(self,x):return self.prediction


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--exe',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--from-case',type=int,default=1,help='Partial preflight only; final verification requires 1')
    a=ap.parse_args();exe=a.exe.resolve()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p.resolve()):sha(p) for p in [exe,Path(__file__)]}
    rng=np.random.default_rng(771912)
    cases=accepted=rejected=warning_cases=values_checked=0;max_error=0.
    groups={'ranking':0,'matrix_scorer':0};by_name={}
    def run(name,avg,mode,y,p,w=None,limit=None,pos=1,targetkind=0):
        n,k=y.shape
        bits=lambda row:' '.join(map(str,np.asarray(row,dtype=np.float64).view(np.int64)))
        lines=[f'{name} {"none" if avg is None else avg}',
            f'{mode} {n} {k} {-1 if w is None else len(w)} {int(avg is None)} {int(limit is not None)} {pos} {targetkind}']
        lines += [bits(row) for row in y]+[bits(row) for row in p]
        if w is not None:lines += [bits(w)]
        if limit is not None:lines += [bits([limit])]
        return subprocess.run([str(exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=60)
    def verify(name,avg,mode,y,p,w=None,limit=None,pos=1,targetkind=0,model=None):
        nonlocal cases,accepted,rejected,warning_cases,values_checked,max_error
        cases+=1
        if cases<a.from_case:return
        groups['ranking' if mode==0 else 'matrix_scorer']+=1
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                if mode==0:
                    kwargs=dict(average=avg,sample_weight=w)
                    if name=='roc_auc':kwargs['max_fpr']=limit
                    else:kwargs['pos_label']=pos
                    expected=(roc_auc_score if name=='roc_auc' else average_precision_score)(y,p,**kwargs)
                else:
                    target=y.astype(bool) if targetkind==2 else y.astype(float if targetkind==1 else int)
                    kwargs={} if w is None else {'sample_weight':w}
                    expected=get_scorer(name)(model,np.zeros((len(y),2)),target,**kwargs)
                error=None
            except (ValueError,TypeError,NotImplementedError,ZeroDivisionError,IndexError,AttributeError) as exc:
                error=type(exc).__name__
        warning_cases+=bool(caught)
        actual=run(name,avg,mode,y,p,w,limit,pos,targetkind)
        if error:
            assert actual.returncode!=0 and 'fscikit-learn:' in actual.stdout,(
                cases,name,avg,mode,error,actual.stdout,actual.stderr)
            rejected+=1
        else:
            assert actual.returncode==0,(cases,name,avg,mode,actual.stdout,actual.stderr)
            rows=actual.stdout.splitlines();value=np.fromstring(rows[1],sep=' ')
            expected=np.atleast_1d(expected)
            assert int(rows[0])==len(value)==len(expected)
            assert np.allclose(value,expected,rtol=3e-12,atol=3e-13,equal_nan=True),(
                cases,name,avg,mode,w,expected,value,y,p)
            finite=np.isfinite(value)&np.isfinite(expected)
            if finite.any():max_error=max(max_error,float(np.max(np.abs(value[finite]-expected[finite]))))
            values_checked+=len(value);accepted+=1
            by_name[name]=by_name.get(name,0)+1
            if mode:assert np.array_equal(np.array([np.fromstring(row,sep=' ') for row in rows[2:]]),model.prediction)
        if cases%100==0:print('Multilabel cases:',cases,flush=True)
    for n,k in [(8,2),(31,4),(129,9),(7,1)]:
        for pattern in range(7):
            y=rng.integers(0,2,(n,k));p=rng.normal(size=(n,k))
            if pattern==1:y[:]=0
            elif pattern==2:y[:]=1
            elif pattern==3:y[:,0]=0;y[0,:]=1
            elif pattern==4:y=2*y-1
            elif pattern==5:y+=2
            elif pattern==6:y-=1
            w=rng.uniform(.01,3.,n);w[:2]=0
            for name in ['roc_auc','average_precision']:
                for avg in ['macro','weighted','micro','samples',None]:
                    for weight in [None,w]:verify(name,avg,0,y,p,weight)
    y=np.array([[0,1,0],[1,0,1],[1,1,0],[0,0,1]])
    p=np.array([[.1,.8,.2],[.9,.1,.6],[.8,.7,.3],[.2,.4,.7]])
    for name in ['roc_auc','average_precision']:
        for avg in ['macro','weighted','micro','samples',None,'invalid']:
            for w in [np.zeros(4),[1.,-1.,1.,-1.],[2.,-1.,2.,-1.],np.ones(3),[np.nan]*4,[np.inf]*4]:
                verify(name,avg,0,y,p,w)
    for limit in [0.,.1,.5,1.,2.,np.nan,np.inf]:
        for avg in ['macro','weighted','micro','samples',None]:verify('roc_auc',avg,0,y,p,limit=limit)
    for pos in [-1,0,1,2]:verify('average_precision','macro',0,y,p,pos=pos)
    for constant in [0,1,2]:
        for w in [[np.nan]*4,[np.inf]*4,np.zeros(4)]:
            for avg in ['macro','weighted','samples',None]:verify('roc_auc',avg,0,y*0+constant,p,w)
    for bad in [np.nan,np.inf,-np.inf]:
        changed=p.copy();changed[0,0]=bad
        for name in ['roc_auc','average_precision']:verify(name,'macro',0,y,changed)
    # Reject multiclass multioutput target formats.
    for name in ['roc_auc','average_precision']:verify(name,'macro',0,np.arange(12).reshape(4,3)%3,p)
    predict_names=sorted(n for n,s in _SCORERS.items() if s._response_method=='predict')
    for mode,k in [(1,3),(2,3),(3,3),(1,1),(3,2),(4,3),(5,2)]:
        n=12;y=rng.integers(0,2,(n,k));train=rng.integers(0,2,(n,k))
        train[:2,:]=np.arange(2)[:,None]
        if mode>=4:y=y.astype(float)+.1;train=train.astype(float)+1
        baseline=run('accuracy' if mode<4 else 'neg_mean_squared_error','macro',mode,y,train,targetkind=1)
        assert baseline.returncode==0,baseline.stderr
        rows=baseline.stdout.splitlines()
        model=(ClassResponse if mode<4 else RegressionResponse)()
        model.prediction=np.array([np.fromstring(row,sep=' ') for row in rows[2:]])
        if mode<4:
            model.prediction=model.prediction.astype(int)
            model.classes_=np.arange(k) if mode==3 and k>1 else [np.unique(train[:,j]) for j in range(k)]
        w=rng.uniform(.01,2.,n);w[:2]=0
        for name in predict_names:
            for weight in [None,w]:
                verify(name,'macro',mode,y,train,weight,targetkind=1,model=model)
        if mode<4:
            for name in ['f1_samples','precision_samples','recall_samples','jaccard_samples']:
                for kind in [0,2]:verify(name,'macro',mode,y,train,w,targetkind=kind,model=model)
    assert all(by_name.get(n,0)>0 for n in ['f1_samples','precision_samples','recall_samples','jaccard_samples'])
    assert all(sha(p)==digest for p,digest in frozen.items())
    report=dict(verification_complete=a.from_case==1,from_case=a.from_case,
        sklearn=sklearn.__version__,numpy=np.__version__,cases=cases,
        accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values_checked,
        max_absolute_error=max_error,groups=groups,accepted_by_name=by_name,inputs_sha256=frozen,
        oracle='direct multilabel metrics; named prediction scorers on frozen native wrapper responses')
    a.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['accepted_by_name','inputs_sha256']}))


if __name__=='__main__':main()
