"""Per-target penalty RidgeCV versus sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,json,subprocess,warnings
import numpy as np
import sklearn
from sklearn.linear_model import RidgeCV

def main():
    p=argparse.ArgumentParser();p.add_argument('--executable',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    args=p.parse_args();assert sklearn.__version__=='1.6.1'
    folder=args.report.parent/(args.report.stem+'_data');folder.mkdir(exist_ok=True)
    cases=[];alphas=np.array([.1,1.,10.])
    for seed in [7,42]:
        rng=np.random.RandomState(seed)
        for n,k in [(12,3),(6,10)]:
            x=rng.randn(n,k)
            for outputs in [1,2,3]:
                y=x@rng.randn(k,outputs)+rng.randn(n,outputs)*.2+.75;w=.5+rng.rand(n)
                for fi in [False,True]:
                    for score in ['auto','neg_mean_squared_error','r2','neg_mean_absolute_error','neg_max_error']:
                        modes=[0] if score=='neg_max_error' else [0,1,2] if score=='auto' else [0,1]
                        for mode in modes:
                            cases.append((x,y,w.copy() if mode!=2 else np.full(n,2.),0,fi,mode,True,score))
    x=np.arange(24.).reshape(8,3)/8;y=np.column_stack([np.arange(8.)+1,np.arange(8.)+3]);w=np.ones(8)
    for score in ['neg_mean_gamma_deviance','neg_mean_poisson_deviance']:
        cases.append((x,y,w,0,True,0,True,score))
    def frame(c):
        x,y,w,cv,fi,mode,store,score=c;n,k=x.shape
        head=f'{n} {k} {y.shape[1]} {cv} {int(fi)} {mode} {int(store)} 1 3\n{score}\n'
        return head+''.join(' '.join(f'{v:.17g}' for v in a)+'\n' for a in [x.ravel(),y.ravel(),w,alphas])
    def fit(c,values):
        x,y,w,cv,fi,mode,store,score=c
        return RidgeCV(alphas=values.copy(),cv=cv or None,fit_intercept=fi,store_cv_results=store,
            alpha_per_target=True,scoring=None if score=='auto' else score).fit(x,y,sample_weight=None if mode==0 else float(w[0]) if mode==2 else w)
    expected=[];last_results=None
    for c in cases:
        with warnings.catch_warnings(record=True) as caught,np.errstate(all='ignore'):
            warnings.simplefilter('always');model=fit(c,alphas);scores=[fit(c,np.array([a])).best_score_ for a in alphas]
        if c[6]:last_results=model.cv_results_.copy()
        expected.append(dict(header=[float(np.atleast_1d(model.alpha_)[0]),float(np.atleast_1d(model.best_score_)[0])],coefficients=np.asarray(model.coef_).reshape(c[1].shape[1],-1).tolist(),
            intercepts=np.atleast_1d(model.intercept_).tolist(),predictions=np.asarray(model.predict(c[0])).reshape(c[1].shape).tolist(),
            scores=np.asarray(scores).reshape(3,c[1].shape[1]).mean(axis=1).tolist(),selected=np.atleast_1d(model.alpha_).tolist(),best=np.atleast_1d(model.best_score_).tolist(),target_scores=np.asarray(scores).reshape(3,c[1].shape[1]).T.tolist(),results=None if last_results is None else last_results.tolist(),warnings=[str(w.message) for w in caught]))
    inp,output=folder/'input.txt',folder/'output.txt';inp.write_text(''.join(map(frame,cases)))
    (folder/'source.json').write_text(json.dumps(expected,indent=2)+'\n')
    with inp.open() as stdin,output.open('w') as stdout:subprocess.run([str(args.executable.resolve())],stdin=stdin,stdout=stdout,check=True)
    tokens=iter(output.read_text().split());failures=[];groups=0
    for i,(c,e) in enumerate(zip(cases,expected)):
        n,k=c[0].shape;m=c[1].shape[1];take=lambda count:np.array([float(next(tokens)) for _ in range(count)])
        header=take(2);intercept=take(m);coef=take(m*k).reshape((m,k),order='F');prediction=take(n*m).reshape((n,m),order='F')
        shape=[int(next(tokens)) for _ in range(3)];stored=take(int(np.prod(shape))).reshape(shape,order='F');scores=take(3)
        count=int(next(tokens));selected=take(count);best=take(count);target_scores=take(count*3).reshape((count,3),order='F')
        assert count==m
        wanted=np.asarray(e['results']);assert shape==list(wanted.shape),(i,shape,wanted.shape)
        for name,got,want,exact in [('alpha',header[:1],e['header'][:1],True),('best_score',header[1:],e['header'][1:],False),
            ('intercepts',intercept,e['intercepts'],False),('coefficients',coef,e['coefficients'],False),
            ('predictions',prediction,e['predictions'],False),('candidate_scores',scores,e['scores'],False),('stored',stored,wanted,False),('selected_alphas',selected,e['selected'],True),('best_scores',best,e['best'],False),('target_scores',target_scores,e['target_scores'],False)]:
            groups+=1;same=np.array_equal(got,want,equal_nan=True) if exact else np.allclose(got,want,rtol=3.e-8,atol=3.e-8,equal_nan=True)
            if not same:failures.append(dict(case=i,field=name,actual=got.tolist(),expected=np.asarray(want).tolist()))
    assert next(tokens,None) is None
    invalid=[(x,y,w,3,True,0,False,'auto'),(x,y,w,3,True,0,False,'r2')]
    for c in invalid:
        try:
            with warnings.catch_warnings(),np.errstate(all='ignore'):
                warnings.simplefilter('ignore');fit(c,alphas)
        except ValueError:pass
        else:raise AssertionError('source accepted per-target selection with explicit CV')
        result=subprocess.run([str(args.executable.resolve())],input=frame(c),text=True,capture_output=True)
        assert result.returncode!=0 and 'fscikit-learn:' in result.stdout
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    args.report.write_text(json.dumps(dict(cases=len(cases),groups=groups,matching_rejections=len(invalid),failures=failures,
        artifacts={str(p.resolve()):sha(p) for p in [inp,output,folder/'source.json']}),indent=2)+'\n')
    print(len(cases),'matrix-target cases,',groups,'groups,',len(failures),'differences,',len(invalid),'matching rejections')
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
