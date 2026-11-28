"""Gaussian/Categorical NB weighted score on full and streamed fitted states."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.naive_bayes import GaussianNB,CategoricalNB


def fixtures():
    for kind,k,seed,control,weighted,stream,fixed in itertools.product(range(2),[1,2,3],[0,7,42],range(3),range(2),range(2),range(2)):
        yield dict(kind=kind,k=k,seed=seed,control=control,weighted=weighted,stream=stream,fixed=fixed)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=[Path(__file__),args.executable,*[root/p for p in ['src/sklearn_naive_bayes.f90','src/sklearn_categorical_nb.f90',
        'app/reference_nb_weighted_scores_driver.f90']],*[Path(sklearn.__file__).parent/p for p in
        ['naive_bayes.py','base.py','metrics/_classification.py','utils/validation.py']]]
    hashes={str(p):sha(p) for p in files};cases=list(fixtures());expected=[];stages=[];payload=str(len(cases))+'\n'
    with warnings.catch_warnings(),np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        for index,c in enumerate(cases):
            k=c['k'];n=30;p=3;m=9;rng=np.random.RandomState(c['seed'])
            labels=np.array([-4,7,19][:k]);yi=np.arange(n)%k;qi=np.arange(m)%k;y=labels[yi]
            if c['kind']==0:
                x=yi[:,None]*6+rng.normal(0,.2,(n,p));q=qi[:,None]*6+rng.normal(0,.05,(m,p))
                if c['control']==1:x[:]=yi[:,None]*6;q[:]=qi[:,None]*6
                elif c['control']==2:x[:]=1;q[:]=1
                prior=np.ones(k)/k if c['fixed'] else None
                model=GaussianNB(var_smoothing=0 if c['control']==1 else 1e-9,priors=prior)
            else:
                x=np.repeat(yi[:,None],p,axis=1).astype(float);q=np.repeat(qi[:,None],p,axis=1).astype(float)
                if c['control']==2:x[:]=0;q[:]=1
                prior=np.ones(k)/k if c['fixed'] else None
                model=CategoricalNB(alpha=1 if c['control']==0 else 0,min_categories=4,class_prior=prior)
            truth=labels[qi].copy();truth[1::2]=labels[(qi[1::2]+1)%k] if k>1 else 43
            w=rng.randint(1,5,n)/2
            qw=np.array([np.ones(m),np.arange(1,m+1),np.arange(m)%2,
                np.resize([-.5,2.],m),-np.arange(1,m+1),np.resize([-3.,1.],m),
                np.eye(1,m,3).ravel(),np.full(m,1e-200),
                np.r_[np.nan,np.ones(m-1)],np.r_[np.inf,np.ones(m-1)],
                np.r_[1.,np.inf,np.ones(m-2)],np.r_[-np.inf,np.ones(m-1)],
                np.r_[np.inf,-np.inf,np.ones(m-2)]])
            payload+=' '.join(map(str,[c['kind'],k,p,n,m,c['stream'],c['weighted'],c['control'],c['fixed'],len(qw)]))+'\n'
            payload+=' '.join(map(str,labels[::-1]))+'\n'
            for row,label,weight in zip(x,y,w):payload+=' '.join(format(v,'.17g') for v in [*row,label,weight])+'\n'
            for row,label in zip(q,truth):payload+=' '.join(format(v,'.17g') for v in [*row,label])+'\n'
            for weight in qw:payload+=' '.join(format(v,'.17g') for v in weight)+'\n'
            if c['fixed']:payload+=' '.join(map(str,prior))+'\n'
            steps=3 if c['stream'] else 1
            for step in range(steps):
                first=step*n//steps;last=(step+1)*n//steps
                weight=w[first:last] if c['weighted'] else None
                if c['stream']:model.partial_fit(x[first:last],y[first:last],classes=labels[::-1],sample_weight=weight)
                else:model.fit(x,y,sample_weight=weight)
                expected.append(dict(classes=model.classes_.tolist(),prediction=model.predict(q).tolist(),features=[p],
                    unweighted=[model.score(q,truth)],weighted=[model.score(q,truth,sample_weight=weight) for weight in qw]))
                stages.append(dict(case=index,step=step))
    run=subprocess.run([str(args.executable)],input=payload,capture_output=True,text=True)
    assert run.returncode==0,(run.stdout[-1000:],run.stderr[-2000:])
    lines=iter(run.stdout.splitlines());actual=[];checks=[];index=-1
    for line in lines:
        parts=line.split()
        if not parts:continue
        if parts[0]=='BEGIN':index+=1;actual.append({})
        elif parts[0]=='END':assert actual[index].keys()==expected[index].keys()
        else:
            field=parts[0];values=np.fromstring(next(lines),sep=' ');assert len(values)==int(parts[1])
            actual[index][field]=values.tolist();want=np.asarray(expected[index][field])
            passed=np.array_equal(values,want) if field in ['classes','prediction','features'] else np.allclose(values,want,atol=3e-12,rtol=3e-12,equal_nan=True)
            checks.append(dict(stage=index,field=field,passed=bool(passed)))
    assert len(actual)==len(expected);assert hashes=={p:sha(p) for p in hashes}
    gaps=[c for c in checks if not c['passed']]
    report=dict(cases=cases,stages=stages,actual=actual,expected=expected,checks=checks,gaps=gaps,
                hashes=hashes,strict_parity=not gaps,sklearn_version=sklearn.__version__)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(len(cases),'fixtures;',len(actual),'states;',len(checks),'groups;',len(gaps),'gaps',flush=True)
    if gaps:print(gaps[:12],flush=True)
    raise SystemExit(bool(gaps))


if __name__=='__main__':main()
