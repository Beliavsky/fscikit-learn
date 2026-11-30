"""Actual sklearn RidgeClassifier/ClassifierCV matrix fits and stored CV errors."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.linear_model import RidgeClassifier,RidgeClassifierCV


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p.resolve()):sha(p) for p in [a.exe,Path(__file__)]}
    rng=np.random.default_rng(306275);cases=accepted=rejected=warning_cases=values=0;maximum=0.;by_task={};by_q={};alpha_ties=[]
    def compare(v,e,ctx,exact=False):
        nonlocal values,maximum
        v=np.asarray(v);e=np.asarray(e);assert v.shape==e.shape,(ctx,v.shape,e.shape)
        assert np.allclose(v,e,rtol=0 if exact else 3e-8,atol=0 if exact else 3e-10,equal_nan=True),(ctx,v,e)
        finite=np.isfinite(v)&np.isfinite(e)
        if finite.any():maximum=max(maximum,float(np.max(np.abs(v[finite]-e[finite]))))
        values+=v.size
    def case(task,n,p,q,intercept,weighting,class_weights,variant='random'):
        nonlocal cases,accepted,rejected,warning_cases
        cases+=1;ctx=(cases,task,n,p,q,intercept,weighting,class_weights,variant)
        x=rng.normal(size=(n,p));y=rng.integers(0,2,(n,q));y[:4]=np.arange(4)[:,None]%2
        if variant=='constant':y[:]=1
        elif variant=='empty_head':y[:,0]=0
        elif variant=='foreign':y=3*y+2
        elif variant=='multiclass':y[:,0]=np.resize(np.arange(3),n)
        elif variant=='zero_x':x[:]=0
        elif variant=='duplicate_x':x[:,1:]=x[:,:1]
        w=None if weighting==0 else rng.uniform(.1,3.,n)
        if weighting==2:w[:2]=0
        elif weighting==3:w[:]=0
        classes=np.unique(y);cw=rng.uniform(.2,2.,(len(classes),q))
        if class_weights==0:kw=None
        elif class_weights==1:kw='balanced'
        else:
            kw=dict(zip(map(int,classes),cw[:,0]))
        model=RidgeClassifier(alpha=.3,fit_intercept=intercept,class_weight=kw) if task==0 else RidgeClassifierCV(alphas=[.01,.1,1.,10.],fit_intercept=intercept,class_weight=kw,store_cv_results=True)
        error=None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:model.fit(x,y,sample_weight=w);pred=model.predict(x);decision=model.decision_function(x);score=model.score(x,y,sample_weight=w)
            except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError,np.linalg.LinAlgError) as exc:error=exc
        warning_cases+=bool(caught)
        bits=lambda r:' '.join(map(str,np.asarray(r,dtype=np.float64).view(np.int64)))
        lines=[f'{task} {n} {p} {q} {len(classes)} {int(w is not None)} {int(class_weights==1)} {int(class_weights==2)} {int(intercept)}']
        lines += [bits(r) for r in x]+[bits(r) for r in y]
        if w is not None:lines += [bits(w)]
        if class_weights==2:lines += [bits(r) for r in cw]
        native=subprocess.run([str(a.exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=120)
        if error is not None:
            assert native.returncode!=0,(ctx,'Source rejected but native accepted',str(error),native.stdout)
            rejected+=1
        else:
            assert native.returncode==0,(ctx,native.stdout,native.stderr)
            rows=iter(native.stdout.splitlines());nc,heads,multi=map(int,next(rows).split())
            assert (nc,heads,multi)==(len(model.classes_),np.asarray(model.coef_).reshape(-1,p).shape[0],int(model._label_binarizer.y_type_.startswith('multilabel'))),ctx
            vector=lambda:np.fromstring(next(rows),sep=' ')
            compare(vector(),model.classes_,ctx,True)
            native_coef=np.array([vector() for _ in range(heads)])
            compare(native_coef,np.asarray(model.coef_).reshape(heads,p),ctx)
            compare(vector(),np.broadcast_to(model.intercept_,(heads,)),ctx)
            compare(np.array([vector() for _ in range(n)]),np.asarray(decision).reshape(n,heads),ctx)
            compare(np.array([vector() for _ in range(n)]),np.asarray(pred).reshape(n,q),ctx,True)
            compare(vector(),[score],ctx)
            if task:
                stats=vector();native_scores=vector()
                expected=np.asarray(model.cv_results_).reshape(n,heads,4)
                expected_scores=-np.array([np.mean(expected[:,:,j].ravel()) for j in range(4)])
                compare(native_scores,expected_scores,ctx)
                actual=np.array([[vector() for _ in range(n)] for _ in range(4)]).transpose(1,2,0)
                compare(actual,expected,ctx)
                if stats[0]!=model.alpha_:
                    # The regularization parameter is unidentifiable for these exact
                    # designs/targets. Certify the whole objective and fitted state,
                    # and report the differing numerical tie break explicitly.
                    assert np.all(x==0) or (intercept and np.all(y==y[:1])),ctx
                    candidates=np.array([.01,.1,1.,10.])
                    assert stats[0] in candidates and model.alpha_ in candidates,ctx
                    assert np.ptp(native_scores)<1e-12*(1+np.max(np.abs(native_scores))),ctx
                    assert np.ptp(expected_scores)<1e-12*(1+np.max(np.abs(expected_scores))),ctx
                    assert stats[1]==native_scores.max(),ctx
                    assert abs(model.best_score_-expected_scores.max())<5e-15*(1+abs(model.best_score_)),ctx
                    compare(stats[1:],[model.best_score_],ctx)
                    alpha_ties.append(dict(case=cases,variant=variant,q=q,weighting=weighting,
                        native_alpha=float(stats[0]),source_alpha=float(model.alpha_),
                        native_score_spread=float(np.ptp(native_scores)),source_score_spread=float(np.ptp(expected_scores)),
                        max_coefficient_difference=float(np.max(np.abs(native_coef-np.asarray(model.coef_).reshape(heads,p)))),
                        input_sha256=hashlib.sha256(('\n'.join(lines)+'\n').encode()).hexdigest()))
                else:compare(stats,[model.alpha_,model.best_score_],ctx)
            assert next(rows,None) is None,ctx
            accepted+=1;by_task[task]=by_task.get(task,0)+1;by_q[q]=by_q.get(q,0)+1
        print('Ridge matrix classification case:',ctx,'PASS',flush=True)
    for task in [0,1]:
        for n,p in [(12,1),(18,3),(12,15)]:
            for q in [1,2,3,5]:
                for intercept in [False,True]:
                    for weighting in [0,1,2]:
                        for cw in [0,1,2]:case(task,n,p,q,intercept,weighting,cw)
        for q in [1,2,3]:
            for variant in ['constant','empty_head','foreign','multiclass','zero_x','duplicate_x']:
                for weighting in [0,1]:case(task,24,3,q,True,weighting,0,variant)
            case(task,12,3,q,True,3,0)
    assert all(sha(p)==digest for p,digest in frozen.items())
    report=dict(verification_complete=True,sklearn=sklearn.__version__,cases=cases,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values,max_absolute_error=maximum,accepted_by_task=by_task,accepted_by_q=by_q,alpha_tie_certificates=alpha_ties,inputs_sha256=frozen,tolerance=dict(rtol=3e-8,atol=3e-10))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
