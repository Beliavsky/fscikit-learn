"""Internal logistic L-BFGS kernel against installed sklearn/SciPy primary code."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from sklearn.linear_model._linear_loss import LinearModelLoss
from sklearn._loss.loss import HalfBinomialLoss,HalfMultinomialLoss


def fixtures():
    for c,p,intercept,storage,weighted,maxiter in itertools.product([1,3,5],[3,35],range(2),range(2),range(2),[0,2,200]):
        yield dict(n=43,p=p,c=c,intercept=intercept,storage=storage,weighted=weighted,maxiter=maxiter,kind='ordinary')
    for c,storage,kind in itertools.product([1,3],range(2),['signed','zero','tails']):
        yield dict(n=17,p=3,c=c,intercept=1,storage=storage,weighted=1,maxiter=30,kind=kind)


def run(executable,report,start=0,limit=None):
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    import sklearn.linear_model._linear_loss as linear_loss,sklearn._loss._loss as cython_loss
    import scipy.optimize._lbfgsb as lbfgsb
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(linear_loss.__file__),Path(cython_loss.__file__),Path(lbfgsb.__file__)]}
    records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-logistic-lbfgs-inputs-') as temporary:
        path=Path(temporary)/'input.txt'
        for number,c in enumerate(fixtures()):
            if number<start or limit is not None and number>=start+limit:continue
            n,p,k=c['n'],c['p'],c['c'];rng=np.random.RandomState(7781+n+p+k)
            x=rng.normal(size=(n,p));x[abs(x)<.6]=0
            target=rng.randint(0,2 if k==1 else k,n);weight=rng.uniform(.1,2,n) if c['weighted'] else np.ones(n)
            point=np.asfortranarray(rng.normal(size=(k,p+c['intercept']))*.12);alpha=.13;tol=1e-9
            if c['kind']=='signed':weight[::3]*=-1
            if c['kind']=='zero':weight[:]=0
            if c['kind']=='tails':point*=350
            matrix=csr_matrix(x) if c['storage'] else np.ascontiguousarray(x)
            loss=LinearModelLoss(base_loss=HalfBinomialLoss() if k==1 else HalfMultinomialLoss(n_classes=k),fit_intercept=bool(c['intercept']))
            initial=point.ravel(order='F')
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                wanted_loss,wanted_gradient=loss.loss_gradient(initial,matrix,target.astype(float),weight,alpha)
                result=minimize(loss.loss_gradient,initial,method='L-BFGS-B',jac=True,args=(matrix,target.astype(float),weight,alpha),
                    options=dict(maxiter=c['maxiter'],maxls=50,gtol=tol,ftol=64*np.finfo(float).eps))
            raw=x@point[:,:p].T
            if c['intercept']:raw+=point[:,p]
            rows=[' '.join(map(str,[n,p,k,c['intercept'],c['storage'],c['maxiter'],tol,alpha,1]))]
            rows.extend(' '.join(format(t,'.17g') for t in row) for row in x)
            rows+=[' '.join(map(str,target)),' '.join(format(t,'.17g') for t in weight)]
            rows.extend(' '.join(format(t,'.17g') for t in row) for row in point)
            path.write_text('\n'.join(rows)+'\n')
            native=subprocess.run([str(executable),str(path)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];metrics={};metadata=None
            if native.returncode:differences.append('native execution')
            else:
                lines=native.stdout.splitlines();actual_loss=float(lines[0]);gradient=np.fromstring(lines[1],sep=' ');actual_raw=np.fromstring(lines[2],sep=' ').reshape(n,k,order='F')
                metadata=list(map(int,lines[3].split()));solved=np.fromstring(lines[4],sep=' ')
                for name,value,wanted,rtol,atol in [('loss',actual_loss,wanted_loss,3e-13,3e-13),('gradient',gradient,wanted_gradient,3e-12,3e-13),
                        ('raw',actual_raw,raw,3e-13,3e-13),('solution',solved,result.x,3e-7,3e-9)]:
                    if not np.allclose(value,wanted,rtol=rtol,atol=atol,equal_nan=True):differences.append(name)
                    with np.errstate(invalid='ignore'):metrics[name]=float(np.nanmax(abs(value-wanted))) if np.any(np.isfinite(value)&np.isfinite(wanted)) else None
                if metadata[0]!=min(result.nit,c['maxiter']):differences.append('n_iter')
                if metadata[1]!=int(result.success):differences.append('converged')
            records.append(dict(case=number,config=c,differences=differences,metrics=metrics,source_iterations=result.nit,source_success=bool(result.success),source_message=str(result.message),
                source_solution=result.x.tolist(),source_loss=float(wanted_loss),source_gradient=wanted_gradient.tolist(),source_warnings=[str(t.message) for t in caught],native_metadata=metadata,stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']];report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Logistic L-BFGS:',len(records),'cases; strict differences:',failures,flush=True)
    return not failures

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--start',type=int,default=0);ap.add_argument('--limit',type=int);a=ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(),a.report,a.start,a.limit))
