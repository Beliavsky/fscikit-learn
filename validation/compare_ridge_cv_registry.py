"""RidgeCV shared regression scorer registry, sklearn 1.6.1."""
from pathlib import Path
import argparse, hashlib, json, subprocess, warnings, copy
import numpy as np
import sklearn
from sklearn.linear_model import RidgeCV

def main():
    p=argparse.ArgumentParser();p.add_argument('--executable',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    args=p.parse_args();assert sklearn.__version__=='1.6.1'
    folder=args.report.parent/(args.report.stem+'_data');folder.mkdir(exist_ok=True)
    names=['d2_absolute_error_score','explained_variance','neg_max_error','neg_mean_absolute_error',
        'neg_mean_absolute_percentage_error','neg_mean_gamma_deviance','neg_mean_poisson_deviance',
        'neg_mean_squared_error','neg_mean_squared_log_error','neg_median_absolute_error',
        'neg_root_mean_squared_error','neg_root_mean_squared_log_error','r2']
    cases=[]
    for seed in [7,42]:
        rng=np.random.RandomState(seed)
        for n,k in [(12,3),(6,9)]:
            x=rng.randn(n,k)*.2;y=10+x@rng.randn(k)*.1+rng.randn(n)*.03;w=.25+rng.rand(n)*2
            for fi in [False,True]:
                for cv in [0,3]:
                    for score in names:
                        for mode in ([0] if cv==0 and score=='neg_max_error' else [0,1]):
                            cases.append((x,y,w,cv,fi,mode,cv==0,score))
    for score in ['neg_mean_squared_log_error','neg_root_mean_squared_log_error',
                  'neg_mean_gamma_deviance','neg_mean_poisson_deviance']:
        cases.append((x,-y,w,3,True,0,False,score))
    alphas=np.array([.1,1.,10.])
    def frame(c):
        x,y,w,cv,fi,mode,store,score=c
        head=f'{len(y)} {x.shape[1]} {cv} {int(fi)} {mode} {int(store)} 3\n{score}\n'
        return head+''.join(' '.join(f'{v:.17g}' for v in a)+'\n' for a in [x.ravel(),y,w,alphas])
    def options(c):
        x,y,w,cv,fi,mode,store,score=c
        return dict(cv=cv or None,fit_intercept=fi,store_cv_results=store,
                    scoring=score)
    def weight(c):return None if c[5]==0 else float(c[2][0]) if c[5]==2 else c[2]
    model=RidgeCV();expected=[];valid=[];rejected=[]
    original_count=len(cases)
    for c in cases:
        trial=copy.deepcopy(model)
        try:
            with warnings.catch_warnings(record=True) as caught,np.errstate(all='ignore'):
                warnings.simplefilter('always');trial.set_params(alphas=alphas.copy(),**options(c));trial.fit(c[0],c[1],sample_weight=weight(c))
                scores=[RidgeCV(alphas=[a],**options(c)).fit(c[0],c[1],sample_weight=weight(c)).best_score_ for a in alphas]
        except (ValueError,TypeError) as error:
            rejected.append((c,type(error).__name__,str(error)))
            continue
        model=trial;valid.append(c)
        expected.append(dict(header=[float(model.alpha_),float(model.best_score_),float(model.intercept_)],
            coefficients=model.coef_.tolist(),scores=scores,
            results=model.cv_results_.tolist() if hasattr(model,'cv_results_') else None,
            warnings=[str(w.message) for w in caught]))
    cases=valid
    inp,output=folder/'input.txt',folder/'output.txt';inp.write_text(''.join(map(frame,cases)))
    (folder/'source.json').write_text(json.dumps(expected,indent=2)+'\n')
    with inp.open() as stdin,output.open('w') as stdout:subprocess.run([str(args.executable.resolve())],stdin=stdin,stdout=stdout,check=True)
    tokens=iter(output.read_text().split());failures=[];groups=0
    for index,(c,e) in enumerate(zip(cases,expected)):
        take=lambda n:np.array([float(next(tokens)) for _ in range(n)])
        header=take(3);coef=take(c[0].shape[1]);shape=[int(next(tokens)),int(next(tokens))]
        results=take(shape[0]*shape[1]).reshape(shape,order='F');scores=take(3)
        assert shape==([0,0] if e['results'] is None else list(np.array(e['results']).shape))
        for name,got,want,exact in [('alpha',header[:1],e['header'][:1],True),('best_score',header[1:2],e['header'][1:2],False),
                ('intercept',header[2:],e['header'][2:],False),('coefficients',coef,e['coefficients'],False),
                ('candidate_scores',scores,e['scores'],False)]+([] if e['results'] is None else [('cv_results',results,e['results'],False)]):
            groups+=1
            same=np.array_equal(got,want,equal_nan=True) if exact else np.allclose(got,want,atol=3.e-8,rtol=3.e-8,equal_nan=True)
            if not same:failures.append(dict(case=index,field=name,cv=c[3],scorer=c[7],actual=got.tolist(),expected=want))
    assert next(tokens,None) is None
    x,y,w,_,_,_,_,_=cases[0]
    invalid=[(x,y,w,0,True,1,True,'neg_max_error'),(x,y,w,0,True,0,True,'not_a_scorer')]
    for c in invalid:
        try:
            with warnings.catch_warnings(),np.errstate(all='ignore'):
                warnings.simplefilter('ignore');RidgeCV(alphas=alphas.copy(),**options(c)).fit(c[0],c[1],sample_weight=weight(c))
        except (ValueError,TypeError):pass
        else:raise AssertionError('source accepted invalid registry scorer')
        result=subprocess.run([str(args.executable.resolve())],input=frame(c),text=True,capture_output=True)
        assert result.returncode!=0 and 'fscikit-learn:' in result.stdout
    for c,kind,message in rejected:
        result=subprocess.run([str(args.executable.resolve())],input=frame(c),text=True,capture_output=True)
        assert result.returncode!=0 and 'fscikit-learn:' in result.stdout,(c[7],kind,message,result)
    (folder/'source_rejections.json').write_text(json.dumps([dict(scorer=c[7],source_type=k,source_message=m) for c,k,m in rejected],indent=2)+'\n')
    (folder/'rejected_input.txt').write_text(''.join(frame(c) for c,_,_ in rejected)+''.join(map(frame,invalid)))
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    args.report.write_text(json.dumps(dict(cases=len(cases),total_configurations=original_count,groups=groups,matching_rejections=len(invalid)+len(rejected),failures=failures,
        artifacts={str(p.resolve()):sha(p) for p in [inp,output,folder/'source.json',folder/'source_rejections.json',folder/'rejected_input.txt']}),indent=2)+'\n')
    print(len(cases),'scoring cases,',groups,'groups,',len(failures),'differences,',len(invalid)+len(rejected),'matching rejections')
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
