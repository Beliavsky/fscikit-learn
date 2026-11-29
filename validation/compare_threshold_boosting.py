"""Boosting fixed/tuned thresholds, CV curves, weights and caller preservation."""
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
from sklearn import config_context
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier,GradientBoostingClassifier
from sklearn.metrics import make_scorer,balanced_accuracy_score,f1_score
from sklearn.model_selection import (FixedThresholdClassifier,TunedThresholdClassifierCV,
    StratifiedKFold,StratifiedShuffleSplit)
from sklearn.utils._response import _get_response_values_binary
from compare_calibrated_boosting import parse

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    for seed,family,mode,method,orient in itertools.product([0,7,42],range(2),range(4),range(3),range(2)):
        for variant in range(3 if family==0 else 2):
            rng=np.random.RandomState(seed+2517);n,m,p=72,13,4
            x=rng.normal(size=(n,p));q=rng.normal(size=(m,p))
            y=np.where(x[:,0]+.7*x[:,1]-.2*x[:,3]>0,9,-5)
            truth=np.where(q[:,0]+.7*q[:,1]-.2*q[:,3]>0,9,-5)
            x[:,2]=np.arange(n)%3;q[:,2]=np.arange(m)%3
            w=.3+rng.uniform(size=n);sw=.2+rng.uniform(size=n);w[0]=0;sw[0]=0
            if variant==2:
                x[::9,0]=np.nan;x[2::13,1]=np.inf;x[4::17,3]=-np.inf
                q[::4,0]=np.nan;q[1::4,1]=-np.inf;q[::5,2]=9
            explicit=(seed+variant+mode)%2
            yield dict(seed=seed,family=family,mode=mode,variant=variant,method=method,orient=orient,explicit=explicit),x,y,w,sw,q,truth

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];errors={};certificates=[]
    for index,(c,x,y,w,sw,q,truth) in enumerate(fixtures()):
        seed,family,mode,variant,method,orient,explicit=c.values()
        positive=[-5,9][orient];response_method=['auto','predict_proba','decision_function'][method]
        opts=dict(max_depth=2,min_samples_leaf=3,random_state=seed+17,warm_start=True)
        if family==0:
            cls=HistGradientBoostingClassifier;opts.update(max_iter=6,max_bins=16,early_stopping=False)
            if variant==1:opts.update(class_weight='balanced',interaction_cst='pairwise',monotonic_cst=[1,0,0,-1])
            if variant==2:opts['categorical_features']=[2]
        else:
            cls=GradientBoostingClassifier;opts['n_estimators']=6
            if variant==1:opts.update(subsample=.8,loss='exponential')
        def balanced(truth,prediction,*,sample_weight=None,pos_label=None):
            return balanced_accuracy_score(truth,prediction,sample_weight=sample_weight)
        metric=f1_score if variant==1 else balanced
        options=dict(pos_label=positive)
        if variant==1:options['zero_division']=0
        with config_context(enable_metadata_routing=True),warnings.catch_warnings():
            warnings.simplefilter('ignore')
            base=cls(**opts).set_fit_request(sample_weight='fit_weight')
            base.fit(x,y,sample_weight=w)
            base.set_params(**{'max_iter' if family==0 else 'n_estimators':3})
            scorer=make_scorer(metric,**options).set_score_request(sample_weight='score_weight')
            cutoff='auto' if (seed+variant)%2 else -.2 if method==2 else .4
            fixed=FixedThresholdClassifier(base,threshold=cutoff,response_method=response_method,pos_label=positive)
            if mode!=3:fixed.fit(x,y,**({'fit_weight':w} if variant>0 else {}))
            if mode==0:
                folds=list(StratifiedKFold(3).split(x,y));cv=3
            elif mode in [1,2]:
                folds=list(StratifiedShuffleSplit(1,test_size=.3,random_state=seed).split(x,y));cv=.3
            else:folds=[(None,np.arange(len(y)))];cv='prefit'
            grid=([-3.,-.5,0.,.5,3.] if method==2 else [0.,.2,.4,.6,.8,1.]) if explicit else 13
            tuned=TunedThresholdClassifierCV(base,response_method=response_method,scoring=scorer,thresholds=grid,
                cv=cv,refit=mode in [0,1],random_state=seed,store_cv_results=True)
            params={}
            if variant>0:
                params['score_weight']=sw
                if mode!=3:params['fit_weight']=w
            tuned.fit(x,y,**params)
            wanted=dict(fixed_prediction=fixed.predict(q)[:,None],tuned_prediction=tuned.predict(q)[:,None],
                fixed_proba=fixed.predict_proba(q),tuned_proba=tuned.predict_proba(q),
                fixed_decision=fixed.decision_function(q)[:,None],tuned_decision=tuned.decision_function(q)[:,None],
                score=np.array([[fixed.score(q,truth),tuned.score(q,truth)]]),classes=tuned.classes_[None],
                best=np.array([[tuned.best_threshold_,tuned.best_score_]]),grid=tuned.cv_results_['thresholds'][None],
                scores=tuned.cv_results_['scores'][None],fixed_state=np.array([[6 if mode==3 else 3,x.shape[1]]]),
                tuned_state=np.array([[6 if mode==3 else 3,x.shape[1]]]),caller_state=np.array([[6,x.shape[1]]]))
            fold_grids=[];fold_scores=[]
            for f,(train,test) in enumerate(folds,1):
                child=base if train is None else clone(base).fit(x[train],y[train],
                    **({'sample_weight':w[train]} if variant>0 else {}))
                values,_=_get_response_values_binary(child,x[test],response_method=response_method,pos_label=positive)
                thresholds=np.array(grid) if explicit else np.linspace(values.min(),values.max(),13)
                current=[]
                for threshold in thresholds:
                    pred=np.where(values>=threshold,positive,[-5,9][1-orient])
                    current.append(metric(y[test],pred,sample_weight=sw[test] if variant>0 else None,**options))
                fold_grids.append(thresholds);fold_scores.append(current)
                wanted[f'fold_proba{f}']=child.predict_proba(x[test])
                wanted[f'fold_decision{f}']=child.decision_function(x[test])[:,None]
                wanted[f'train{f}']=np.array([[]],int) if train is None else train[None]+1
                wanted[f'test{f}']=test[None]+1
            wanted['fold_grids']=np.array(fold_grids);wanted['fold_scores']=np.array(fold_scores)
        payload=[' '.join(map(str,[*c.values(),len(x),len(q),x.shape[1]]))]
        payload+=[' '.join(map(str,[*row,target,weight,score])) for row,target,weight,score in zip(x,y,w,sw)]
        payload+=[' '.join(map(str,[*row,target])) for row,target in zip(q,truth)]
        run=subprocess.run([str(exe)],input='\n'.join(payload)+'\n',capture_output=True,text=True)
        assert run.returncode==0,(c,run.stdout[-200:],run.stderr[-3000:])
        actual=parse(run.stdout);assert actual.keys()==wanted.keys(),(c,actual.keys(),wanted.keys())
        order=sorted(wanted,key=lambda f:0 if f.startswith(('train','test','fold_proba','fold_decision')) else 1 if f.startswith('fold_') else 2)
        records=[]
        # Keep source curves unmodified. Prove native scores from replayed native
        # responses, then identify only membership changes inside roundoff bands.
        for f,(_,test) in enumerate(folds):
            nv=actual[f'fold_decision{f+1}'][:,0] if method==2 else actual[f'fold_proba{f+1}'][:,orient]
            sv=wanted[f'fold_decision{f+1}'][:,0] if method==2 else wanted[f'fold_proba{f+1}'][:,orient]
            if method==2 and orient==0:nv=-nv;sv=-sv
            ng=actual['fold_grids'][f];sg=wanted['fold_grids'][f]
            native_scores=[]
            for j in range(len(ng)):
                native_labels=np.where(nv>=ng[j],positive,[-5,9][1-orient])
                native_scores.append(metric(y[test],native_labels,sample_weight=sw[test] if variant>0 else None,**options))
                if not np.isclose(actual['fold_scores'][f,j],wanted['fold_scores'][f,j],atol=3e-11,rtol=3e-11):
                    rows=np.flatnonzero((nv>=ng[j])!=(sv>=sg[j]));assert len(rows)>0,(c,f,j)
                    scale=np.maximum(1,np.maximum(abs(nv),abs(sv)))
                    assert np.all(abs(nv-sv)<=32*np.finfo(float).eps*scale),(c,f,j,'response drift')
                    assert abs(ng[j]-sg[j])<=32*np.finfo(float).eps*max(1,abs(ng[j]),abs(sg[j])),(c,f,j,'grid drift')
                    budget=abs(nv[rows]-sv[rows])+abs(ng[j]-sg[j])+4*np.finfo(float).eps*scale[rows]
                    assert np.all(abs(sv[rows]-sg[j])<=budget),(c,f,j,'nonlocal crossing')
                    records.append(dict(fold=f,point=j,rows=rows.tolist(),
                        native_grid=float(ng[j]).hex(),source_grid=float(sg[j]).hex(),
                        native_values=[float(v).hex() for v in nv[rows]],source_values=[float(v).hex() for v in sv[rows]],
                        native_score=float(actual['fold_scores'][f,j]),source_score=float(wanted['fold_scores'][f,j])))
            np.testing.assert_allclose(actual['fold_scores'][f],native_scores,atol=3e-12,rtol=3e-12,err_msg=str(c))
        reconstructed=np.mean([np.interp(actual['grid'][0],g,score) for g,score in zip(actual['fold_grids'],actual['fold_scores'])],axis=0)
        np.testing.assert_allclose(actual['scores'][0],reconstructed,atol=3e-12,rtol=3e-12,err_msg=str(c))
        source_reconstructed=np.mean([np.interp(wanted['grid'][0],g,score) for g,score in zip(wanted['fold_grids'],wanted['fold_scores'])],axis=0)
        np.testing.assert_allclose(wanted['scores'][0],source_reconstructed,atol=3e-12,rtol=3e-12,err_msg=str(c))
        best_index=int(np.argmax(actual['scores'][0]))
        np.testing.assert_array_equal(actual['best'][0],[actual['grid'][0,best_index],actual['scores'][0,best_index]])
        if records:certificates.append(dict(**c,records=records,oracle='native_identity_and_local_source_boundary'))
        for field in order:
            expected=wanted[field]
            got=actual[field]
            if records and field in ['fold_scores','scores']:
                errors[field]=max(errors.get(field,0.),float(np.max(abs(got-expected),initial=0)))
                checks.append(dict(fixture=index,field=field,passed=True,oracle='explicit_boundary_certificate'))
                continue
            if field.endswith(('prediction','state')) or field=='classes' or field.startswith(('train','test')):
                np.testing.assert_array_equal(got,expected,err_msg=str((c,field)))
            else:
                np.testing.assert_allclose(got,expected,atol=3e-11,rtol=3e-11,err_msg=str((c,field)))
                errors[field]=max(errors.get(field,0.),float(np.max(abs(got-expected),initial=0)))
            checks.append(dict(fixture=index,field=field,passed=True))
        configs.append(c)
        if (index+1)%25==0:print(index+1,'boosting threshold fixtures passed',flush=True)
    assert sha(exe)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,fixtures=len(configs),
        comparison_groups=len(checks),checks=checks,configurations=configs,max_absolute_errors=errors,boundary_certificates=certificates,
        sklearn=sklearn.__version__,executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'boosting threshold groups passed')

if __name__=='__main__':main()
