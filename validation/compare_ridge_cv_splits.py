"""RidgeCV iterable split protocol, source 1.6.1, native one-based indices."""
from pathlib import Path
import argparse, hashlib, json, subprocess, warnings
import numpy as np
import sklearn
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold,GroupKFold,TimeSeriesSplit

def main():
    p=argparse.ArgumentParser();p.add_argument('--executable',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    args=p.parse_args();assert sklearn.__version__=='1.6.1'
    folder=args.report.parent/(args.report.stem+'_data');folder.mkdir(exist_ok=True)
    cases=[];alphas=np.array([.1,1.,10.])
    for seed in [7,42]:
        rng=np.random.RandomState(seed)
        for n,k in [(12,3),(8,11)]:
            x=rng.randn(n,k);y=x@rng.randn(k)+rng.randn(n)*.2;w=.5+rng.rand(n)
            splitters=[list(KFold(3).split(x)),list(GroupKFold(3).split(x,groups=np.arange(n)%3)),
                list(TimeSeriesSplit(3).split(x)),[(np.array([n-1,1,1,0,3]),np.array([2,2,0,4]))],
                [(np.array([],dtype=int),np.array([0,1])),(np.arange(n//2),np.arange(n//2,n))],
                [(np.arange(n//2),np.array([],dtype=int)),(np.arange(n//2),np.arange(n//2,n))]]
            for fi in [False,True]:
                for folds in splitters:
                    for scorer in ['auto','neg_mean_squared_error','neg_mean_absolute_error']:
                        for mode in [0,1,2]:
                            cases.append((x,y,w.copy() if mode!=2 else np.full(n,2.),fi,mode,scorer,folds,False))
    def frame(c):
        x,y,w,fi,mode,scorer,folds,store=c
        parts=[f'{len(y)} {x.shape[1]} 0 {int(fi)} {mode} {int(store)} 3 {len(folds)}\n{scorer}\n']
        parts+=[' '.join(f'{v:.17g}' for v in a)+'\n' for a in [x.ravel(),y,w,alphas]]
        for train,test in folds:
            parts.append(f'{len(train)} {len(test)}\n')
            if len(train):parts.append(' '.join(map(str,train+1))+'\n')
            if len(test):parts.append(' '.join(map(str,test+1))+'\n')
        return ''.join(parts)
    def fit(c,alpha_values):
        x,y,w,fi,mode,scorer,folds,store=c
        return RidgeCV(alphas=alpha_values.copy(),cv=folds,fit_intercept=fi,scoring=None if scorer=='auto' else scorer,
            store_cv_results=store).fit(x,y,sample_weight=None if mode==0 else float(w[0]) if mode==2 else w)
    expected=[]
    for c in cases:
        with warnings.catch_warnings(record=True) as caught,np.errstate(all='ignore'):
            warnings.simplefilter('always');model=fit(c,alphas)
            scores=[fit(c,np.array([a])).best_score_ for a in alphas]
        expected.append(dict(header=[float(model.alpha_),float(model.best_score_),float(model.intercept_)],
            coefficients=model.coef_.tolist(),scores=scores,warnings=[str(w.message) for w in caught]))
    inp,output=folder/'input.txt',folder/'output.txt';inp.write_text(''.join(map(frame,cases)))
    (folder/'source.json').write_text(json.dumps(expected,indent=2)+'\n')
    with inp.open() as stdin,output.open('w') as stdout:subprocess.run([str(args.executable.resolve())],stdin=stdin,stdout=stdout,check=True)
    tokens=iter(output.read_text().split());failures=[];groups=0
    for i,(c,e) in enumerate(zip(cases,expected)):
        take=lambda n:np.array([float(next(tokens)) for _ in range(n)])
        header=take(3);coef=take(c[0].shape[1]);shape=take(2);assert np.array_equal(shape,[0,0]);scores=take(3)
        for name,got,want,exact in [('alpha',header[:1],e['header'][:1],True),('best_score',header[1:2],e['header'][1:2],False),
            ('intercept',header[2:],e['header'][2:],False),('coefficients',coef,e['coefficients'],False),('candidate_scores',scores,e['scores'],False)]:
            groups+=1;same=np.array_equal(got,want,equal_nan=True) if exact else np.allclose(got,want,rtol=3.e-8,atol=3.e-8,equal_nan=True)
            if not same:failures.append(dict(case=i,field=name,actual=got.tolist(),expected=want))
    assert next(tokens,None) is None
    x,y,w,fi,mode,scorer,folds,store=cases[0]
    invalid=[(x,y,w,fi,mode,scorer,[],False),
        (x,y,w,fi,mode,scorer,[(np.array([],int),np.array([0]))],False),
        (x,y,w,fi,mode,scorer,[(np.array([0,1]),np.array([len(y)]))],False),
        (x,y,w,fi,mode,scorer,folds,True)]
    for c in invalid:
        try:
            with warnings.catch_warnings(),np.errstate(all='ignore'):
                warnings.simplefilter('ignore');fit(c,alphas)
        except (ValueError,IndexError):pass
        else:raise AssertionError('source accepted invalid explicit split configuration')
        result=subprocess.run([str(args.executable.resolve())],input=frame(c),text=True,capture_output=True)
        assert result.returncode!=0 and 'fscikit-learn:' in result.stdout
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    args.report.write_text(json.dumps(dict(cases=len(cases),groups=groups,matching_rejections=len(invalid),failures=failures,
        artifacts={str(p.resolve()):sha(p) for p in [inp,output,folder/'source.json']}),indent=2)+'\n')
    print(len(cases),'explicit-split cases,',groups,'groups,',len(failures),'differences,',len(invalid),'matching rejections')
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
