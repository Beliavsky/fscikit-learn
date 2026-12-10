"""Dense RidgeClassifierCV square/wide Gram routes versus sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,json,subprocess,warnings
import numpy as np
import sklearn
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import get_scorer_names,get_scorer
from sklearn.linear_model._ridge import _IdentityClassifier
from sklearn.preprocessing import LabelBinarizer
from sklearn.utils.class_weight import compute_sample_weight


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    args=ap.parse_args();assert sklearn.__version__=='1.6.1'
    out=args.report.parent/(args.report.stem+'_data');out.mkdir(exist_ok=True)
    cases=[]
    def case(x,y,w,vector,cv,plans,intercept,weight_mode,class_mode,alphas=None,store=False,scoring='auto'):
        return dict(x=x,y=y,w=w,vector=vector,cv=cv,plans=plans,intercept=intercept,
            weight_mode=weight_mode,class_mode=class_mode,alphas=np.array([.1,1.,10.]) if alphas is None else np.asarray(alphas),store=store,scoring=scoring)
    names=get_scorer_names();rng=np.random.RandomState(718)
    for n,p in [(6,6),(5,9),(9,20),(3,12)]:
        base=rng.randn(n,p);positive=.25+rng.rand(n)
        for variant in ['normal','zeros','duplicate']:
            xx=base.copy()
            if variant=='zeros':xx[:]=0
            if variant=='duplicate':xx[:,1]=xx[:,0]
            binary=np.resize([-3,9],n)[:,None]
            tasks=[(binary,True),(binary,False),(np.resize([-4,7,21],n)[:,None],True),(rng.randint(0,2,(n,2)),False)]
            for yy,vector in tasks:
                for intercept in [False,True]:
                    configurations=[(np.ones(n),0,0),(positive,1,0),(positive,1,1),(np.full(n,2.),2,2 if yy.shape[1]==1 else 0)]
                    zero=positive.copy();zero[0]=0;configurations.append((zero,1,0))
                    for ww,mode,balanced in configurations:
                        for scoring in ['auto','accuracy','neg_mean_squared_error']:
                            cases.append(case(xx,yy,ww,vector,0,None,intercept,mode,balanced,store=True,scoring=scoring))
    x=base;y=binary;w=positive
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
    def response_boundary(c,e,stored,scores,coef):
        if c['cv']!=0 or c['plans'] is not None or not c['store']:return None
        source=np.asarray(e['results'])
        if not np.allclose(stored,source,rtol=3e-8,atol=3e-8,equal_nan=True):return None
        if c['scoring']=='auto':
            if np.all(c['x']==0) and np.array_equal(coef,e['coef']) and np.ptp(scores)<1e-12*max(1,np.max(np.abs(scores))) and np.ptp(e['scores'])<1e-12*max(1,np.max(np.abs(e['scores']))):
                return dict(kind='zero_design_alpha_tie',max_coefficient_difference=0,source_score_range=float(np.ptp(e['scores'])),native_score_range=float(np.ptp(scores)))
            return None
        source_choice=np.argmax(source,axis=1);native_choice=np.argmax(stored,axis=1)
        changed=np.argwhere(source_choice!=native_choice)
        if len(changed)==0:return None
        gaps=[]
        for row,alpha in changed:
            gaps.extend([source[row,source_choice[row,alpha],alpha]-source[row,native_choice[row,alpha],alpha],stored[row,native_choice[row,alpha],alpha]-stored[row,source_choice[row,alpha],alpha]])
        if not np.all(np.isfinite(gaps)) or max(np.abs(gaps))>1e-12:return None
        yy=c['y'][:,0] if c['vector'] else c['y']
        coded=LabelBinarizer(pos_label=1,neg_label=-1).fit_transform(yy)
        weight=np.ones(len(yy)) if c['weight_mode']==0 else np.full(len(yy),c['w'][0]) if c['weight_mode']==2 else c['w']
        if c['class_mode']!=0:
            cw='balanced' if c['class_mode']==1 else dict(zip(np.unique(yy),class_weights(c)))
            weight=weight*compute_sample_weight(cw,yy)
        scorer=get_scorer(c['scoring']);identity=_IdentityClassifier(np.arange(coded.shape[1]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');replayed=[scorer(identity,stored[:,:,a],coded.argmax(axis=1),sample_weight=weight) for a in range(len(c['alphas']))]
        if not np.allclose(replayed,scores,rtol=3e-8,atol=3e-8,equal_nan=True):return None
        return dict(kind='loo_response_tie',max_class_gap=float(max(np.abs(gaps))),changed_rows=np.unique(changed[:,0]).tolist(),source_rescoring_matches_native=True)

    def boundary(c,e,stored,scores,coef):
        result=response_boundary(c,e,stored,scores,coef)
        if result is not None:return result
        if c['scoring']!='auto' or not c['intercept'] or c['cv']!=0 or c['plans'] is not None:return None
        source=np.asarray(e['results'])
        if not np.allclose(stored,source,rtol=3e-8,atol=3e-8,equal_nan=True):return None
        yy=c['y'][:,0] if c['vector'] else c['y']
        coded=LabelBinarizer(pos_label=1,neg_label=-1).fit_transform(yy)
        weight=np.ones(len(yy)) if c['weight_mode']==0 else np.full(len(yy),c['w'][0]) if c['weight_mode']==2 else c['w']
        if c['class_mode']:
            cw='balanced' if c['class_mode']==1 else dict(zip(np.unique(yy),class_weights(c)))
            weight=weight*compute_sample_weight(cw,yy)
        active=np.flatnonzero(weight>0)
        if len(active)!=2:return None
        analytic=-weight.sum()*np.sum((coded[active[0]].astype(float)-coded[active[1]])**2)/(len(yy)*coded.shape[1])
        if not np.allclose(scores,analytic,rtol=3e-8,atol=3e-8) or not np.allclose(e['scores'],analytic,rtol=3e-8,atol=3e-8):return None
        return dict(kind='two_positive_weight_loo_alpha_tie',active_rows=active.tolist(),analytic_score=float(analytic),native_candidate_scores=scores.tolist(),source_candidate_scores=e['scores'])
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
                record['numerical_boundary']=boundary(c,e,stored,scores,coef)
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
    args.report.write_text(json.dumps(dict(configurations=len(all_cases),cases=len(cases),groups=groups,named_scorers=names,scoring_choices=['auto','accuracy','neg_mean_squared_error'],matching_rejections=len(rejected),failures=failures,
        artifacts={str(p.resolve()):sha(p) for p in [inp,output,out/'source.json',out/'source_cases.json',out/'rejections.json']}),indent=2)+'\n')
    print(len(all_cases),'generated,',len(cases),'accepted classifier scorer configurations,',groups,'groups,',len(failures),'differences,',len(rejected),'matching rejections')
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
