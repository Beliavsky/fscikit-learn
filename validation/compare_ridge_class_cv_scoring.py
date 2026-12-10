"""RidgeClassifierCV registered scorer responses versus sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,json,subprocess,warnings
import numpy as np
import sklearn
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import get_scorer_names


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    args=ap.parse_args();assert sklearn.__version__=='1.6.1'
    out=args.report.parent/(args.report.stem+'_data');out.mkdir(exist_ok=True)
    cases=[]
    def case(x,y,w,vector,cv,plans,intercept,weight_mode,class_mode,alphas=None,store=False,scoring='auto'):
        return dict(x=x,y=y,w=w,vector=vector,cv=cv,plans=plans,intercept=intercept,
            weight_mode=weight_mode,class_mode=class_mode,alphas=np.array([.1,1.,10.]) if alphas is None else np.asarray(alphas),store=store,scoring=scoring)
    names=get_scorer_names();assert len(names)==56
    rng=np.random.RandomState(42)
    def add(x,y,w,vector,cv,mode,balanced,scorer,intercept=True):
        cases.append(case(x,y,w,vector,cv,None,intercept,mode,balanced,store=cv==0,scoring=scorer))
    for n,p in [(18,3),(9,12)]:
        x=rng.randn(n,p);w=.25+rng.rand(n)*2
        binary=(np.arange(n)%4==0).astype(int)[:,None];multi=np.resize([0,1,2],n)[:,None]
        indicator=rng.randint(0,2,(n,3));indicator[:4]=np.arange(4)[:,None]%2
        tasks=[(binary,True),(np.where(binary==0,-3,9),True),(multi,True),
               (np.array([-4,7,21])[multi],True),(indicator[:,:2],False),(indicator,False)]
        for y,vector in tasks:
            for cv in [0,3]:
                for mode,balanced in [(0,0),(1,1)]:
                    for scorer in names:add(x,y,w,vector,cv,mode,balanced,scorer)
                for scorer in ['accuracy','roc_auc','f1_macro','neg_mean_squared_error','average_precision','top_k_accuracy']:
                    for mode in [0,1]:add(x,y,w,vector,cv,mode,0,scorer,False)
    x=rng.randn(12,3);w=.25+rng.rand(12)*2;w[0]=0
    for y in [np.resize([0,1],12)[:,None],np.resize([0,1,2],12)[:,None],rng.randint(0,2,(12,2))]:
        for scorer in names:add(x,y,w,y.shape[1]==1,0,1,0,scorer)
    w=np.ones(12)
    for y,vector in [(np.ones((12,1),dtype=int),True),(np.ones((12,3),dtype=int),False),
                     (2+3*rng.randint(0,2,(12,2)),False),(-1+2*rng.randint(0,2,(12,2)),False)]:
        for cv in [0,3]:
            for scorer in names:add(x,y,w,vector,cv,0,0,scorer)
    plan=[(np.array([0,1,2]),np.array([3,4,5]))]
    for scorer in names:
        cases.append(case(np.array([-3.,-2.,-1.,1.,2.,3.])[:,None],np.array([1,1,1,0,1,0])[:,None],
            np.ones(6),True,0,plan,False,0,0,scoring=scorer))
    # Named LOO predictions remain available when storage is later disabled.
    y=np.resize([0,1],12)[:,None]
    cases.append(case(x,y,w,True,0,None,True,0,0,store=True,scoring='accuracy'))
    c=case(x,y,w,True,3,None,True,0,0,scoring='balanced_accuracy');c['reuse']=True;cases.append(c)
    def class_weights(c):
        labels=np.unique(c['y']);return .5+np.arange(len(labels))*.75
    def frame(c):
        x,y,w=c['x'],c['y'],c['w'];n,p=x.shape;cw=class_weights(c)
        plans=c['plans'];count=0 if plans is None else len(plans) if len(plans) else -1
        head=f"{n} {p} {y.shape[1]} {int(c['vector'])} {c['cv']} {count} {int(c['intercept'])} {c['weight_mode']} {c['class_mode']} {-1 if c.get('reuse') else int(c['store'])} {len(c['alphas'])} {len(cw)}\n"
        text=head+c['scoring']+'\n'+''.join(' '.join(f'{v:.17g}' for v in a)+'\n' for a in [x.ravel(),y.ravel(),w,cw,c['alphas']])
        for train,test in plans or []:
            text+=f'{len(train)} {len(test)}\n'
            if len(train):text+=' '.join(str(v+1) for v in train)+'\n'
            if len(test):text+=' '.join(str(v+1) for v in test)+'\n'
        return text
    def fit(c,alphas,previous=None):
        cw=None if c['class_mode']==0 else 'balanced' if c['class_mode']==1 else dict(zip(map(int,np.unique(c['y'])),class_weights(c)))
        options=dict(alphas=np.asarray(alphas).copy(),fit_intercept=c['intercept'],
            cv=c['plans'] if c['plans'] is not None else c['cv'] or None,class_weight=cw,store_cv_results=c['store'],scoring=None if c['scoring']=='auto' else c['scoring'])
        model=RidgeClassifierCV(**options) if previous is None else previous.set_params(**options)
        return model.fit(c['x'],c['y'][:,0] if c['vector'] else c['y'],
                sample_weight=None if c['weight_mode']==0 else float(c['w'][0]) if c['weight_mode']==2 else c['w'])
    expected=[];accepted=[];rejected=[];source_cases=[]
    for original_id,c in enumerate(cases):
        try:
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
        except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError,np.linalg.LinAlgError) as exc:
            rejected.append(dict(case=original_id,scoring=c['scoring'],cv=c['cv'],input=frame(c),source_type=type(exc).__name__,source_error=str(exc)))
            continue
        accepted.append(c);source_cases.append(dict(case=original_id,scoring=c['scoring'],cv=c['cv'],zero_weights=int(np.count_nonzero(c['w']==0)),loo=c['cv']==0 and c['plans'] is None,plans=0 if c['plans'] is None else len(c['plans'])))
    all_cases=cases;cases=accepted
    inp,output=out/'input.txt',out/'output.txt';inp.write_text(''.join(map(frame,cases)))
    (out/'source.json').write_text(json.dumps(expected,indent=2)+'\n')
    (out/'source_cases.json').write_text(json.dumps(source_cases,indent=2)+'\n')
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
            if not same:
                record=dict(case=index,source_case=source_cases[index],field=field,actual=np.asarray(got).tolist(),expected=np.asarray(want).tolist())
                if field=='stored_results':
                    bad=~np.isclose(got,want,rtol=3.e-8,atol=3.e-8,equal_nan=True)
                    positions=np.argwhere(bad)
                    record['only_nonfinite_zero_weight_rows']=bool(np.all(c['w'][positions[:,0]]==0) and np.all(~np.isfinite(got[bad])) and np.all(~np.isfinite(np.asarray(want)[bad])))
                    record['mismatched_rows']=np.unique(positions[:,0]).tolist()
                failures.append(record)
    assert next(tokens,None) is None
    for c in [case(x,y,w,True,cv,None,True,0,0,scoring='not_a_scorer') for cv in [0,3]]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');fit(c,c['alphas'])
        except (ValueError,TypeError) as exc:
            rejected.append(dict(case='invalid_name',scoring=c['scoring'],cv=c['cv'],input=frame(c),source_type=type(exc).__name__,source_error=str(exc)))
        else:raise AssertionError('source accepted bad scorer name')
    for record in rejected:
        native=subprocess.run([str(args.executable.resolve())],input=record['input'],capture_output=True,text=True)
        if native.returncode==0:
            failures.append(dict(case=record['case'],field='rejection',scoring=record['scoring'],source_error=record['source_error']))
        else:
            assert 'fscikit-learn:' in native.stdout,(record,native.stdout,native.stderr)
        record.update(stdout=native.stdout,stderr=native.stderr,returncode=native.returncode)
    (out/'rejections.json').write_text(json.dumps(rejected,indent=2)+'\n')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    args.report.write_text(json.dumps(dict(configurations=len(all_cases),cases=len(cases),groups=groups,named_scorers=names,matching_rejections=len(rejected),failures=failures,
        artifacts={str(p.resolve()):sha(p) for p in [inp,output,out/'source.json',out/'source_cases.json',out/'rejections.json']}),indent=2)+'\n')
    print(len(all_cases),'generated,',len(cases),'accepted classifier scorer configurations,',groups,'groups,',len(failures),'differences,',len(rejected),'matching rejections')
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
