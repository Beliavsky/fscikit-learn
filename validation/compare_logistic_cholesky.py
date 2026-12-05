"""Full logistic Hessians, Newton-Cholesky gauges, fallback and iteration contracts."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model._linear_loss import LinearModelLoss
from sklearn._loss.loss import HalfBinomialLoss,HalfMultinomialLoss
from sklearn.linear_model._glm._newton_solver import NewtonCholeskySolver

def fixtures():
    for c,p,intercept,storage,alpha,maxiter in itertools.product([1,2,3],[1,4,23],range(2),range(2),[0.,.13],[0,2,100]):
        yield dict(n=43,p=p,c=c,intercept=intercept,storage=storage,alpha=alpha,maxiter=maxiter,kind='ordinary')
    for c,storage,kind in itertools.product([1,3],range(2),['signed','zero','tails','collinear','ill_conditioned']):
        yield dict(n=17,p=3,c=c,intercept=1,storage=storage,alpha=0. if kind in ['collinear','ill_conditioned'] else .13,maxiter=30,kind=kind)
    for c,storage,kind,maxiter in itertools.product([1,3],range(2),['collinear','ill_conditioned'],[1,2]):
        yield dict(n=17,p=3,c=c,intercept=1,storage=storage,alpha=0.,maxiter=maxiter,kind=kind)

def run(executable,report,start=0,limit=None):
    import sklearn.linear_model._glm._newton_solver as newton,sklearn.linear_model._linear_loss as linear,sklearn._loss._loss as cython
    import scipy.linalg._flapack as lapack
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(newton.__file__),Path(linear.__file__),Path(cython.__file__),Path(lapack.__file__)]}
    records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-logistic-cholesky-inputs-') as directory:
        inp=Path(directory)/'input.txt'
        for number,c in enumerate(fixtures()):
            if number<start or limit is not None and number>=start+limit:continue
            n,p,k=c['n'],c['p'],c['c'];rng=np.random.RandomState(7781+n+p+k)
            x=rng.normal(size=(n,p));x[abs(x)<.6]=0;target=rng.randint(0,2 if k==1 else k,n)
            weight=rng.uniform(.1,2,n);point=np.asfortranarray(rng.normal(size=(k,p+c['intercept']))*.12);tol=1e-9
            if c['kind']=='signed':weight[::3]*=-1
            if c['kind']=='zero':weight[:]=0
            if c['kind']=='tails':point*=350
            if c['kind']=='collinear':x[:,2]=x[:,1]
            if c['kind']=='ill_conditioned':x[:,2]=x[:,1]+1e-14*x[:,0]
            matrix=csr_matrix(x) if c['storage'] else np.ascontiguousarray(x)
            loss=LinearModelLoss(base_loss=HalfBinomialLoss() if k==1 else HalfMultinomialLoss(n_classes=k),fit_intercept=bool(c['intercept']))
            initial=point.ravel(order='F');source_error=None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    expected_loss=loss.loss(initial,matrix,target.astype(float),weight,c['alpha'])
                    gradient,hessian,hwarning=loss.gradient_hessian(initial,matrix,target.astype(float),weight,c['alpha'])
                    solver=NewtonCholeskySolver(coef=initial.copy(),linear_loss=loss,l2_reg_strength=c['alpha'],tol=tol,max_iter=c['maxiter'],n_threads=1)
                    solved=solver.solve(matrix,target.astype(float),weight).ravel(order='F')
                except ZeroDivisionError as error:source_error=str(error)
            rows=[' '.join(map(str,[n,p,k,c['intercept'],c['storage'],c['maxiter'],tol,c['alpha']]))]
            rows+=[' '.join(format(v,'.17g') for v in row) for row in x]
            rows+=[' '.join(map(str,target)),' '.join(format(v,'.17g') for v in weight)]
            rows+=[' '.join(format(v,'.17g') for v in row) for row in point];inp.write_text('\n'.join(rows)+'\n')
            native=subprocess.run([str(executable),str(inp)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];metrics={};metadata=[]
            if source_error:
                if not native.returncode:differences.append('source rejection')
            elif native.returncode:differences.append('native execution')
            else:
                lines=native.stdout.splitlines();actual_loss=float(lines[0]);actual_g=np.fromstring(lines[1],sep=' ')
                actual_warning=int(lines[2]);actual_h=np.fromstring(lines[3],sep=' ').reshape(hessian.shape,order='F')
                metadata=list(map(int,lines[4].split()));actual_point=np.fromstring(lines[5],sep=' ')
                comparisons=[('loss',actual_loss,expected_loss,3e-13,3e-13),('gradient',actual_g,gradient,3e-12,3e-13),('point',actual_point,solved,3e-7,3e-9)]
                if not hwarning:comparisons.append(('hessian',actual_h,hessian,3e-12,3e-13))
                for name,value,wanted,rtol,atol in comparisons:
                    if not np.allclose(value,wanted,rtol=rtol,atol=atol,equal_nan=True):differences.append(name)
                    with np.errstate(invalid='ignore'):error=np.asarray(abs(value-wanted))
                    metrics[name]=float(np.nanmax(error)) if np.any(np.isfinite(error)) else None
                if bool(actual_warning)!=bool(hwarning):differences.append('hessian warning')
                if metadata[0]!=solver.iteration:differences.append('n_iter')
                if bool(metadata[1])!=bool(solver.converged):differences.append('converged')
                if bool(metadata[2])!=bool(solver.use_fallback_lbfgs_solve):differences.append('fallback')
            records.append(dict(case=number,config=c,differences=differences,metrics=metrics,source_error=source_error,native_metadata=metadata,
                source_iterations=None if source_error else solver.iteration,source_converged=None if source_error else bool(solver.converged),
                source_fallback=None if source_error else bool(solver.use_fallback_lbfgs_solve),source_point=None if source_error else solved.tolist(),
                source_warnings=[str(t.message) for t in caught],stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']];report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records),paired_rejections=sum(bool(t['source_error']) and not t['differences'] for t in records),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Logistic Newton-Cholesky:',len(records),'cases; strict differences:',failures,flush=True);return not failures

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--limit',type=int);a=ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(),a.report,a.start,a.limit))
