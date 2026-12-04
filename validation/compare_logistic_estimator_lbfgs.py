"""Public dense/CSR LogisticRegression L-BFGS comparisons, preserving strict gaps."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


def fixtures():
    base=dict(n=49,p=5,k=3,intercept=1,storage=0,weighted=0,penalty=0,solver=0,C=1.,tol=1e-9,maxiter=200,kind='ordinary')
    for k,intercept,storage,weighted,penalty,maxiter in itertools.product([2,3],range(2),range(4),range(2),range(2),[0,2,200]):
        yield {**base,**dict(k=k,intercept=intercept,storage=storage,weighted=weighted,penalty=penalty,maxiter=maxiter)}
    for storage,kind in itertools.product(range(4),['signed','zero','wide']):
        yield {**base,**dict(storage=storage,kind=kind,weighted=1,p=35 if kind=='wide' else 5)}
    for change in [dict(C=0),dict(C=-1),dict(C=float('nan')),dict(C=float('inf')),dict(tol=-1),dict(tol=float('nan')),dict(tol=float('inf')),
                   dict(maxiter=-1),dict(penalty=-1),dict(solver=-1),dict(kind='one_class'),dict(kind='nan'),dict(kind='inf'),dict(kind='weight_inf',weighted=1)]:
        yield {**base,**change}


def run(executable,report,start=0,limit=None):
    import sklearn.linear_model._logistic as source
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(source.__file__)]};records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-logistic-estimator-inputs-') as temporary:
        path=Path(temporary)/'input.txt'
        for number,c in enumerate(fixtures()):
            if number<start or limit is not None and number>=start+limit:continue
            n,p,k=c['n'],c['p'],c['k'];rng=np.random.RandomState(417+n+p+k)
            x=rng.normal(size=(n,p));x[abs(x)<.5]=0;query=rng.normal(size=(9,p));query[abs(query)<.5]=0
            y=np.array([-5,2,9])[np.arange(n)%k];weight=rng.uniform(.1,2,n)
            if c['kind']=='signed':weight[::3]*=-1
            if c['kind']=='zero':weight[:]=0
            if c['kind']=='one_class':y[:]=2
            if c['kind']=='nan':x[0,0]=np.nan
            if c['kind']=='inf':x[0,0]=np.inf
            if c['kind']=='weight_inf':weight[0]=np.inf
            train=csr_matrix(x) if c['storage']%2 else x;test=csr_matrix(query) if c['storage']>=2 else query
            error=None
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    model=LogisticRegression(C=c['C'],tol=c['tol'],max_iter=c['maxiter'],fit_intercept=bool(c['intercept']),
                        penalty='l1' if c['penalty']<0 else None if c['penalty'] else 'l2',solver='bad' if c['solver']<0 else 'lbfgs').fit(train,y,sample_weight=weight if c['weighted'] else None)
                    z=model.decision_function(test)
                    if z.ndim==1:z=z[:,None]
                    prob=model.predict_proba(test);pred=model.predict(test);score=model.score(train,y)
            except Exception as exc:error=type(exc).__name__+': '+str(exc)
            rows=[' '.join(map(str,[n,p,len(query),c['intercept'],c['storage'],c['weighted'],c['penalty'],c['solver'],c['C'],c['tol'],c['maxiter']]))]
            rows.extend(' '.join(format(t,'.17g') for t in row) for row in x)
            rows.extend(' '.join(format(t,'.17g') for t in row) for row in query)
            rows+=[' '.join(map(str,y)),' '.join(format(t,'.17g') for t in weight)];path.write_text('\n'.join(rows)+'\n')
            native=subprocess.run([str(executable),str(path)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[];metrics={}
            if error is not None:
                if native.returncode==0 or 'fscikit-learn:' not in native.stdout+native.stderr:differences.append('controlled rejection')
            elif native.returncode:differences.append('native execution')
            else:
                lines=native.stdout.splitlines();metadata=list(map(int,lines[0].split()))
                if metadata[0]!=model.n_iter_[0]:differences.append('n_iter')
                converged=not any(isinstance(t.message,ConvergenceWarning) for t in caught)
                if metadata[1]!=int(converged):differences.append('converged')
                if lines[1].strip()!='lbfgs':differences.append('actual solver')
                if not np.array_equal(np.fromstring(lines[2],sep=' ',dtype=int),model.classes_):differences.append('classes')
                for name,line,wanted,rtol,atol in [('coefficients',3,model.coef_,3e-7,3e-9),('intercept',4,model.intercept_,3e-7,3e-9),
                                                ('decision',5,z,3e-7,3e-9),('probability',6,prob,3e-7,3e-9),('score',8,score,0,1e-14)]:
                    value=np.fromstring(lines[line],sep=' ').reshape(np.asarray(wanted).shape,order='F')
                    if not np.allclose(value,wanted,rtol=rtol,atol=atol,equal_nan=True):differences.append(name)
                    with np.errstate(invalid='ignore'):metrics[name]=float(np.nanmax(abs(value-wanted))) if np.any(np.isfinite(value)&np.isfinite(wanted)) else None
                if not np.array_equal(np.fromstring(lines[7],sep=' ',dtype=int),pred):differences.append('prediction')
            records.append(dict(case=number,config=c,source_error=error,source_warnings=[str(t.message) for t in caught],differences=differences,
                metrics=metrics,source_iterations=None if error else int(model.n_iter_[0]),
                source_model=None if error else dict(classes=model.classes_.tolist(),coefficients=model.coef_.tolist(),intercept=model.intercept_.tolist(),
                    decision=z.tolist(),probability=prob.tolist(),prediction=pred.tolist(),score=float(score)),
                effective_weight_mass=float(np.sum(weight)) if c['weighted'] else float(n),
                weighted_class_masses={str(int(label)):float(np.sum(weight[y==label])) if c['weighted'] else float(np.sum(y==label)) for label in np.unique(y)},
                stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']];report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records),failures=failures,paired_rejections=sum(t['source_error'] is not None and not t['differences'] for t in records),records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Logistic estimator L-BFGS:',len(records),'cases; strict differences:',failures,flush=True)
    return not failures

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--start',type=int,default=0);ap.add_argument('--limit',type=int);a=ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(),a.report,a.start,a.limit))
