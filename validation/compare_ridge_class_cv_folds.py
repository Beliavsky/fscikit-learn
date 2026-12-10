"""RidgeClassifierCV explicit folds and supplied plans versus sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,json,subprocess,warnings
import numpy as np
import sklearn
from sklearn.linear_model import RidgeClassifierCV


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    args=ap.parse_args();assert sklearn.__version__=='1.6.1'
    out=args.report.parent/(args.report.stem+'_data');out.mkdir(exist_ok=True)
    cases=[]
    def case(x,y,w,vector,cv,plans,intercept,weight_mode,class_mode,alphas=None,store=False):
        return dict(x=x,y=y,w=w,vector=vector,cv=cv,plans=plans,intercept=intercept,
            weight_mode=weight_mode,class_mode=class_mode,alphas=np.array([.1,1.,10.]) if alphas is None else np.asarray(alphas),store=store)
    for seed in [7,42]:
        rng=np.random.RandomState(seed)
        for n,p in [(18,3),(9,12)]:
            x=rng.randn(n,p);w=.25+rng.rand(n)*2
            binary=np.where(np.arange(n)%4==0,9,-3)[:,None]
            multi=np.resize([-4,7,21],n)[:,None]
            indicator=rng.randint(0,2,(n,3));indicator[:4]=np.arange(4)[:,None]%2
            tasks=[(binary,True),(binary,False),(multi,True),(indicator[:,:2],False),(indicator,False)]
            half=n//2
            ordinary=[(np.arange(half),np.arange(half,n)),(np.arange(half,n),np.arange(half))]
            repeated=[(np.r_[np.arange(n-2),0,0][::-1],np.array([n-1,n-2,n-1])),
                      (np.arange(1,n),np.array([0,1]))]
            for y,vector in tasks:
                for intercept in [False,True]:
                    for cv,plans in [(3,None),(0,ordinary),(0,repeated)]:
                        for weight_mode in [0,1,2]:
                            for class_mode in ([0,1,2] if y.shape[1]==1 else [0,1]):
                                cases.append(case(x,y,w.copy() if weight_mode!=2 else np.full(n,2.),vector,cv,plans,
                                    intercept,weight_mode,class_mode))
    rng=np.random.RandomState(815);x=rng.randn(12,3);y=np.resize([-3,9],12)[:,None];w=np.ones(12)
    for vector in [False,True]:
        cases.append(case(x,y,w,vector,3,None,True,0,0,alphas=[0.,1.,10.]))
    plans=[(np.array([],dtype=int),np.array([0,1])),(np.arange(2,12),np.array([0,1]))]
    cases.append(case(x,y,w,True,0,plans,True,0,0))
    plans=[(np.arange(2,12),np.array([],dtype=int)),(np.arange(2,12),np.array([0,1]))]
    cases.append(case(x,y,w,True,0,plans,True,0,0))
    for intercept in [False,True]:
        z=w.copy();z[:2]=0
        plans=[(np.array([0,1]),np.arange(2,12)),(np.arange(2,12),np.array([0,1]))]
        cases.append(case(x,y,z,True,0,plans,intercept,1,0))
    # A fold trained on one label may produce the source prediction IndexError.
    # GridSearchCV records its scoring failure as NaN and still refits globally.
    cases.append(case(np.arange(6.)[:,None]-2.5,np.array([7,7,7,9,9,9])[:,None],np.ones(6),
        True,0,[(np.array([0,1,2]),np.array([3,4,5]))],False,0,0))

    cases.append(case(x,y,w,True,0,None,True,0,0,store=True))
    retained=case(x,y,w,True,3,None,True,0,0);retained['reuse']=True;cases.append(retained)
    def class_weights(c):
        labels=np.unique(c['y']);return .5+np.arange(len(labels))*.75
    def frame(c):
        x,y,w=c['x'],c['y'],c['w'];n,p=x.shape;cw=class_weights(c)
        plans=c['plans'];count=0 if plans is None else len(plans) if len(plans) else -1
        head=f"{n} {p} {y.shape[1]} {int(c['vector'])} {c['cv']} {count} {int(c['intercept'])} {c['weight_mode']} {c['class_mode']} {-1 if c.get('reuse') else int(c['store'])} {len(c['alphas'])} {len(cw)}\n"
        text=head+''.join(' '.join(f'{v:.17g}' for v in a)+'\n' for a in [x.ravel(),y.ravel(),w,cw,c['alphas']])
        for train,test in plans or []:
            text+=f'{len(train)} {len(test)}\n'
            if len(train):text+=' '.join(str(v+1) for v in train)+'\n'
            if len(test):text+=' '.join(str(v+1) for v in test)+'\n'
        return text
    def fit(c,alphas,previous=None):
        cw=None if c['class_mode']==0 else 'balanced' if c['class_mode']==1 else dict(zip(map(int,np.unique(c['y'])),class_weights(c)))
        options=dict(alphas=np.asarray(alphas).copy(),fit_intercept=c['intercept'],
            cv=c['plans'] if c['plans'] is not None else c['cv'] or None,class_weight=cw,store_cv_results=c['store'])
        model=RidgeClassifierCV(**options) if previous is None else previous.set_params(**options)
        return model.fit(c['x'],c['y'][:,0] if c['vector'] else c['y'],
                sample_weight=None if c['weight_mode']==0 else float(c['w'][0]) if c['weight_mode']==2 else c['w'])
    expected=[]
    for c in cases:
        with warnings.catch_warnings(record=True) as caught,np.errstate(all='ignore'):
            warnings.simplefilter('always');model=fit(c,c['alphas'],model if c.get('reuse') else None);scores=[fit(c,[a]).best_score_ for a in c['alphas']]
            target=c['y'][:,0] if c['vector'] else c['y'];heads=np.asarray(model.coef_).reshape(-1,c['x'].shape[1]).shape[0]
            prediction=np.asarray(model.predict(c['x'])).reshape(c['y'].shape)
            expected.append(dict(classes=model.classes_.tolist(),heads=heads,
                multilabel=int(model._label_binarizer.y_type_.startswith('multilabel')),alpha=float(model.alpha_),best=float(model.best_score_),
                scores=scores,coef=np.asarray(model.coef_).reshape(heads,-1).tolist(),intercept=np.broadcast_to(model.intercept_,(heads,)).tolist(),
                decision=np.asarray(model.decision_function(c['x'])).reshape(len(target),heads).tolist(),prediction=prediction.tolist(),
                fitted_score=[model.score(c['x'],target),model.score(c['x'],target,sample_weight=c['w'])],
                results=np.asarray(model.cv_results_).reshape(len(c['y']),heads,len(c['alphas'])).tolist() if hasattr(model,'cv_results_') else None,
                warnings=[str(w.message) for w in caught]))
    inp,output=out/'input.txt',out/'output.txt';inp.write_text(''.join(map(frame,cases)))
    (out/'source.json').write_text(json.dumps(expected,indent=2)+'\n')
    with inp.open() as stdin,output.open('w') as stdout:subprocess.run([str(args.executable.resolve())],stdin=stdin,stdout=stdout,check=True)
    tokens=iter(output.read_text().split());failures=[];groups=0
    for index,(c,e) in enumerate(zip(cases,expected)):
        n,p=c['x'].shape;q=c['y'].shape[1];take=lambda count:np.array([float(next(tokens)) for _ in range(count)])
        nc,heads,outputs,multilabel=map(int,take(4));assert heads==e['heads'] and outputs==(q if e['multilabel'] else 1)
        classes=take(nc);header=take(2);scores=take(len(c['alphas']));coef=take(heads*p).reshape((heads,p),order='F')
        intercept=take(heads);decision=take(n*heads).reshape((n,heads),order='F');prediction=take(n*q).reshape((n,q),order='F');fitted=take(2)
        shape=take(3).astype(int);stored=take(int(np.prod(shape))).reshape(shape,order='F')
        wanted=np.asarray(e['results']) if e['results'] is not None else np.empty((0,0,0));assert list(shape)==list(wanted.shape)
        for field,got,want,exact in [('classes',classes,e['classes'],True),('multilabel',[multilabel],[e['multilabel']],True),
                ('alpha',header[:1],[e['alpha']],True),('best_score',header[1:],[e['best']],False),('candidate_scores',scores,e['scores'],False),
                ('coefficients',coef,e['coef'],False),('intercepts',intercept,e['intercept'],False),('decisions',decision,e['decision'],False),
                ('predictions',prediction,e['prediction'],True),('fitted_scores',fitted,e['fitted_score'],False),('stored_results',stored,wanted,False)]:
            groups+=1;same=np.array_equal(got,want,equal_nan=True) if exact else np.allclose(got,want,rtol=3.e-8,atol=3.e-8,equal_nan=True)
            if not same:failures.append(dict(case=index,field=field,actual=np.asarray(got).tolist(),expected=np.asarray(want).tolist()))
    assert next(tokens,None) is None
    invalid=[case(x,y,w,True,3,None,True,0,0,store=True),case(x,y,w,True,1,None,True,0,0),
        case(x,y,w,True,0,[],True,0,0),case(x,y,w,True,0,[(np.array([],dtype=int),np.array([0]))],True,0,0),
        case(x,y,w,True,0,[(np.array([len(y)]),np.array([0]))],True,0,0),case(x,y,w,True,3,None,True,0,0,alphas=[-1.,1.,10.])]
    rejected=[]
    for index,c in enumerate(invalid):
        try:
            with warnings.catch_warnings(),np.errstate(all='ignore'):
                warnings.simplefilter('ignore');fit(c,c['alphas'])
        except (ValueError,IndexError) as exc:source_error=str(exc)
        else:raise AssertionError('source accepted invalid classifier CV input')
        native=subprocess.run([str(args.executable.resolve())],input=frame(c),capture_output=True,text=True)
        assert native.returncode!=0 and 'fscikit-learn:' in native.stdout
        rejected.append(dict(case=index,input=frame(c),source_error=source_error,stdout=native.stdout,stderr=native.stderr))
    (out/'rejections.json').write_text(json.dumps(rejected,indent=2)+'\n')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    args.report.write_text(json.dumps(dict(cases=len(cases),groups=groups,matching_rejections=len(rejected),failures=failures,
        artifacts={str(p.resolve()):sha(p) for p in [inp,output,out/'source.json',out/'rejections.json']}),indent=2)+'\n')
    print(len(cases),'classifier CV configurations,',groups,'groups,',len(failures),'differences,',len(rejected),'matching rejections')
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
