"""Bagging boosting children, seeded sampling, OOB and warm-start source checks."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import warnings
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import sklearn
from sklearn.ensemble import (BaggingClassifier,BaggingRegressor,HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,GradientBoostingClassifier,GradientBoostingRegressor)
from sklearn.ensemble._bagging import _generate_bagging_indices
from compare_calibrated_boosting import parse

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    for seed,mode,family in itertools.product([0,7,42],range(2),range(2)):
        for variant,k in itertools.product(range(8 if family==0 else 6),[2,3] if mode==0 else [0]):
            rng=np.random.RandomState(seed+1807);n,m,d=48,13,4
            x=rng.normal(size=(n,d));q=rng.normal(size=(m,d))
            x[:,2]=np.arange(n)%3;q[:,2]=np.arange(m)%3
            y=(np.arange(n)%k)*7-5 if mode==0 else 2*x[:,0]-x[:,1]+.1*rng.normal(size=n)
            w=.3+rng.uniform(size=n);w[0]=0
            if variant>=6:
                x[::9,0]=np.nan;x[2::13,1]=np.inf;x[4::17,3]=-np.inf
                q[::4,0]=np.nan;q[1::4,1]=-np.inf
                if variant==7:q[::5,2]=9
            yield dict(seed=seed,mode=mode,family=family,variant=variant,k=k),x,y,w,q

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);ap.add_argument('--profile',required=True)
    args=ap.parse_args();exe=args.executable.resolve();digest=sha(exe)
    checks=[];configs=[];errors={}
    for index,(c,x,y,w,q) in enumerate(fixtures()):
        seed,mode,family,variant,k=c.values();classifier=mode==0
        options=dict(max_depth=2,min_samples_leaf=3,random_state=0,warm_start=True)
        if family==0:
            cls=HistGradientBoostingClassifier if classifier else HistGradientBoostingRegressor
            options.update(max_iter=6,max_bins=16,early_stopping=False)
            if variant==7:options['categorical_features']=[2]
        else:
            cls=GradientBoostingClassifier if classifier else GradientBoostingRegressor
            options['n_estimators']=6
        base=cls(**options)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');base.fit(x,y,sample_weight=w)
        base.set_params(**{'max_iter' if family==0 else 'n_estimators':3})
        kwargs=dict(n_estimators=5,random_state=seed)
        if variant==1:kwargs.update(max_samples=30,max_features=3)
        if variant==2:kwargs.update(bootstrap=False,max_samples=30,max_features=2)
        if variant==3:kwargs.update(bootstrap_features=True,max_features=3)
        if variant==4:kwargs.update(n_estimators=12,oob_score=True,max_samples=.6)
        if variant==5:kwargs.update(n_estimators=2,warm_start=True,max_samples=.7,max_features=3)
        parent=(BaggingClassifier if classifier else BaggingRegressor)(base,**kwargs)
        wanted={}
        for stage in range(1,3 if variant==5 else 2):
            if stage==2:parent.set_params(n_estimators=5)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');parent.fit(x,y,sample_weight=w if variant%2==1 else None)
            prefix=f's{stage}_'
            wanted[prefix+'prediction']=parent.predict(q)[:,None]
            if classifier:
                wanted[prefix+'probability']=parent.predict_proba(q)
                wanted[prefix+'classes']=parent.classes_[None]
            if variant==4:
                wanted[prefix+'oob']=parent.oob_decision_function_ if classifier else parent.oob_prediction_[:,None]
                wanted[prefix+'oob_score']=np.array([[parent.oob_score_]])
            seeds=np.random.RandomState(seed).randint(2147483647,size=len(parent.estimators_))
            for b,child in enumerate(parent.estimators_,1):
                features,samples=_generate_bagging_indices(int(seeds[b-1]),parent.bootstrap_features,parent.bootstrap,
                    x.shape[1],len(x),parent._max_features,parent._max_samples)
                wanted[prefix+f'features{b}']=features[None]+1
                wanted[prefix+f'samples{b}']=samples[None]+1
                wanted[prefix+f'state{b}']=np.array([[child.n_iter_ if family==0 else child.n_estimators_,child.random_state]])
                wanted[prefix+f'response{b}']=child.predict_proba(q[:,features]) if classifier else child.predict(q[:,features])[:,None]
        wanted['caller']=np.array([[6,0]])
        payload=[' '.join(map(str,[*c.values(),len(x),len(q),x.shape[1]]))]
        payload+=[' '.join(map(str,[*row,target,weight])) for row,target,weight in zip(x,y,w)]
        payload+=[' '.join(map(str,row)) for row in q]
        run=subprocess.run([str(exe)],input='\n'.join(payload)+'\n',capture_output=True,text=True)
        assert run.returncode==0,(c,run.stdout[-300:],run.stderr[-2500:])
        actual=parse(run.stdout);assert actual.keys()==wanted.keys(),(c,actual.keys(),wanted.keys())
        for key,expected in wanted.items():
            got=actual[key]
            if any(word in key for word in ['classes','features','samples','state','caller']) or classifier and key.endswith('prediction'):
                np.testing.assert_array_equal(got,expected,err_msg=str((c,key)))
            else:
                np.testing.assert_array_equal(np.isnan(got),np.isnan(expected),err_msg=str((c,key)))
                np.testing.assert_allclose(got,expected,atol=3e-11,rtol=3e-11,err_msg=str((c,key)))
                finite=np.isfinite(expected)
                field=key.split('_',1)[-1]
                errors[field]=max(errors.get(field,0.),float(np.max(abs(got[finite]-expected[finite]),initial=0)))
            checks.append(dict(fixture=index,field=key,passed=True))
        configs.append(c)
        if (index+1)%25==0:print(index+1,'boosting bagging fixtures passed',flush=True)
    assert sha(exe)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,fixtures=len(configs),
        comparison_groups=len(checks),checks=checks,configurations=configs,max_absolute_errors=errors,
        sklearn=sklearn.__version__,executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'boosting bagging groups passed')

if __name__=='__main__':main()
