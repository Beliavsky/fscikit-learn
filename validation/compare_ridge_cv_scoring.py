"""RidgeCV named/default scoring and stored predictions, sklearn 1.6.1."""
from pathlib import Path
import argparse, hashlib, json, subprocess, warnings
import numpy as np
import sklearn
from sklearn.linear_model import RidgeCV

def main():
    p=argparse.ArgumentParser();p.add_argument('--executable',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    args=p.parse_args();assert sklearn.__version__=='1.6.1'
    folder=args.report.parent/(args.report.stem+'_data');folder.mkdir(exist_ok=True)
    cases=[]
    for seed in [7,42]:
        rng=np.random.RandomState(seed)
        for n,k in [(12,3),(5,9),(8,1)]:
            x=rng.randn(n,k);y=x@rng.randn(k)+.5+rng.randn(n)*.3;w=.25+rng.rand(n)*2
            for fi in [False,True]:
                for cv in [0,2,3]:
                    for score in [0,1,2]:
                        for mode in ([0,1] if cv==0 and score!=0 else [0,1,2]):
                            weight=w.copy() if mode!=2 else np.full(n,2.)
                            cases.append((x,y,weight,cv,fi,mode,cv==0,score))
    alphas=np.array([.1,1.,10.])
    def frame(c):
        x,y,w,cv,fi,mode,store,score=c
        head=f'{len(y)} {x.shape[1]} {cv} {int(fi)} {mode} {int(store)} {score} 3\n'
        return head+''.join(' '.join(f'{v:.17g}' for v in a)+'\n' for a in [x.ravel(),y,w,alphas])
    def options(c):
        x,y,w,cv,fi,mode,store,score=c
        return dict(cv=cv or None,fit_intercept=fi,store_cv_results=store,
                    scoring=[None,'neg_mean_squared_error','r2'][score])
    def weight(c):return None if c[5]==0 else float(c[2][0]) if c[5]==2 else c[2]
    model=RidgeCV();expected=[]
    for c in cases:
        with warnings.catch_warnings(record=True) as caught,np.errstate(all='ignore'):
            warnings.simplefilter('always');model.set_params(alphas=alphas.copy(),**options(c));model.fit(c[0],c[1],sample_weight=weight(c))
            scores=[RidgeCV(alphas=[a],**options(c)).fit(c[0],c[1],sample_weight=weight(c)).best_score_ for a in alphas]
        expected.append(dict(header=[float(model.alpha_),float(model.best_score_),float(model.intercept_)],
            coefficients=model.coef_.tolist(),scores=scores,
            results=model.cv_results_.tolist() if hasattr(model,'cv_results_') else None,
            warnings=[str(w.message) for w in caught]))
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
    invalid=[]
    for score in [1,2]:
        invalid.append((x,y,w,0,True,2,True,score))
        zeros=w.copy();zeros[0]=0;invalid.append((x,y,zeros,0,True,1,True,score))
        invalid.append((x[:1],y[:1],w[:1],0,True,0,True,score))
    for c in invalid:
        try:
            with warnings.catch_warnings(),np.errstate(all='ignore'):
                warnings.simplefilter('ignore');RidgeCV(alphas=alphas.copy(),**options(c)).fit(c[0],c[1],sample_weight=weight(c))
        except (ValueError,TypeError):pass
        else:raise AssertionError('source accepted an invalid explicit scorer case')
        result=subprocess.run([str(args.executable.resolve())],input=frame(c),text=True,capture_output=True)
        assert result.returncode!=0 and 'fscikit-learn:' in result.stdout
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    args.report.write_text(json.dumps(dict(cases=len(cases),groups=groups,matching_rejections=len(invalid),failures=failures,
        artifacts={str(p.resolve()):sha(p) for p in [inp,output,folder/'source.json']}),indent=2)+'\n')
    print(len(cases),'scoring cases,',groups,'groups,',len(failures),'differences,',len(invalid),'matching rejections')
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
