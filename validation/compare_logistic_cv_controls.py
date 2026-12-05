"""Typed class-weight setters and allowed explicit CV multiclass modes versus sklearn."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from sklearn.linear_model import LogisticRegressionCV


def fixtures():
    base=dict(k=3,intercept=1,weighted=0,refit=1,scoring='accuracy',maxiter=200)
    for k,intercept,weighted,refit,scoring in itertools.product([2,3],range(2),range(2),range(2),['accuracy','neg_log_loss']):
        yield {**base,**dict(k=k,intercept=intercept,weighted=weighted,refit=refit,scoring=scoring)}
    for k,refit,maxiter in itertools.product([2,3],range(2),[0,2]):yield {**base,**dict(k=k,refit=refit,maxiter=maxiter)}


def run(executable,report,solver='lbfgs'):
    import sklearn.linear_model._logistic as source
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(source.__file__)]};records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-logistic-cv-lbfgs-inputs-') as temporary:
        inp=Path(temporary)/'input.txt';out=Path(temporary)/'output.txt'
        for number,c in enumerate(fixtures()):
            n=49;p=3;k=c['k'];rng=np.random.RandomState(1337+k)
            x=rng.normal(size=(n,p));query=rng.normal(size=(9,p));classes=np.array([-5,2,9])[:k]
            y=classes[np.arange(n)%k];truth=np.resize(classes,9);weight=rng.uniform(.2,2,n);test_weight=np.ones(9)
            balanced=number%3==0;custom=number%3==1
            cw='balanced' if balanced else dict(zip(map(int,classes),np.linspace(.4,2.,k))) if custom else None
            multi='auto' if number%2==0 else 'ovr' if k==2 else 'multinomial'
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model=LogisticRegressionCV(Cs=[1.,.1,.1],cv=3,max_iter=c['maxiter'],tol=1e-9,solver=solver,fit_intercept=bool(c['intercept']),
                    refit=bool(c['refit']),scoring=c['scoring'],class_weight=cw,multi_class=multi).fit(x,y,sample_weight=weight if c['weighted'] else None)
            rows=[f'{n} {p} 9 3 0 {c["weighted"]} {1 if balanced else 2 if custom else 0}',f'3 3 {c["maxiter"]} 1e-9 {c["intercept"]} {c["refit"]} {c["scoring"]}','1 .1 .1']
            rows.extend(' '.join(format(t,'.17g') for t in row) for row in x);rows+=[' '.join(map(str,y))]
            if c['weighted']:rows+=[' '.join(format(t,'.17g') for t in weight)]
            rows.extend(' '.join(format(t,'.17g') for t in row) for row in query)
            rows+=[' '.join(map(str,truth)),' '.join(map(str,test_weight))]
            if custom:rows+=[str(k),' '.join(map(str,cw.values()))]
            inp.write_text('\n'.join(rows)+'\n')
            native=subprocess.run([str(executable),str(inp),str(out),solver,'typed',multi],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];metrics={};actual={}
            if native.returncode:differences.append('native execution')
            else:
                for line in out.read_text().splitlines():
                    name,*values=line.split();actual[name]=np.array(list(map(float,values)))
                paths=np.stack([model.coefs_paths_[label] for label in (model.classes_[1:] if k==2 else model.classes_)])
                expected=dict(cw=np.array([n/(k*np.sum(y==label)) if balanced else cw.get(int(label),1.) if custom else 1. for label in classes]),classes=model.classes_,selected=model.C_,grid=model.Cs_,paths=paths,coef=model.coef_,bias=model.intercept_,
                              proba=model.predict_proba(query),predict=model.predict(query),native_iterations=model.n_iter_[0])
                for name,wanted in expected.items():
                    wanted=np.asarray(wanted).ravel(order='F');value=actual[name]
                    if name in ['classes','predict','native_iterations']:
                        if not np.array_equal(value,wanted):differences.append(name)
                    elif not np.allclose(value,wanted,rtol=3e-7,atol=3e-9):differences.append(name)
                    metrics[name]=float(np.max(abs(value-wanted)))
            records.append(dict(case=number,config=c,differences=differences,metrics=metrics,
                source_expected=None if native.returncode else {key:np.asarray(value).tolist() for key,value in expected.items()},
                native_output=out.read_text() if out.exists() else '',source_warnings=[str(t.message) for t in caught],stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']];report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(dict(solver=solver,configurations=len(records),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('LogisticRegressionCV typed controls:',len(records),'cases; strict differences:',failures,flush=True)
    return not failures

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--solver',choices=['lbfgs','newton-cg','newton-cholesky'],default='lbfgs');a=ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(),a.report,a.solver))
