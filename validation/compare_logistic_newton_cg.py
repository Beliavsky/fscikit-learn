"""Newton-CG gradients, Hessian-vector products and optimizer paths against sklearn."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model._linear_loss import LinearModelLoss
from sklearn._loss.loss import HalfBinomialLoss,HalfMultinomialLoss
from sklearn.utils.optimize import _newton_cg

def fixtures():
    for c,p,intercept,storage,weighted,maxiter in itertools.product([1,2,3],[1,4,23],range(2),range(2),range(2),[0,2,100]):
        yield dict(n=43,p=p,c=c,intercept=intercept,storage=storage,weighted=weighted,maxiter=maxiter,kind='ordinary')
    for c,storage,kind in itertools.product([1,3],range(2),['signed','zero','tails']):
        yield dict(n=17,p=3,c=c,intercept=1,storage=storage,weighted=1,maxiter=30,kind=kind)

def run(executable,report,start=0,limit=None):
    import sklearn.utils.optimize as optimizer,sklearn.linear_model._linear_loss as linear,sklearn._loss._loss as cython
    import scipy.optimize._linesearch as linesearch,scipy.optimize._dcsrch as dcsrch
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(optimizer.__file__),Path(linear.__file__),Path(cython.__file__),Path(linesearch.__file__),Path(dcsrch.__file__)]}
    records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-logistic-newton-cg-inputs-') as temporary:
        inp=Path(temporary)/'input.txt'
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
            initial=point.ravel(order='F');args=(matrix,target.astype(float),weight,alpha)
            source_error=None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    expected_loss=loss.loss(initial,*args);expected_gradient,hessp=loss.gradient_hessian_product(initial,*args)
                    expected_product=hessp((.7-point).ravel(order='F'))
                    solved,iterations=_newton_cg(loss.gradient_hessian_product,loss.loss,loss.gradient,initial,args=args,tol=tol,maxiter=c['maxiter'])
                except ZeroDivisionError as error:
                    source_error=dict(type=type(error).__name__,message=str(error))
            rows=[' '.join(map(str,[n,p,k,c['intercept'],c['storage'],c['maxiter'],tol,alpha]))]
            rows+=[' '.join(format(v,'.17g') for v in row) for row in x]
            rows+=[' '.join(map(str,target)),' '.join(format(v,'.17g') for v in weight)]
            rows+=[' '.join(format(v,'.17g') for v in row) for row in point];inp.write_text('\n'.join(rows)+'\n')
            native=subprocess.run([str(executable),str(inp)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];metrics={};metadata=[]
            if source_error:
                if not native.returncode:differences.append('source rejection')
                elif 'requires nonzero total sample weight' not in native.stdout+native.stderr:differences.append('rejection reason')
            elif native.returncode:differences.append('native execution')
            else:
                lines=native.stdout.splitlines();actual_loss=float(lines[0]);gradient=np.fromstring(lines[1],sep=' ');product=np.fromstring(lines[2],sep=' ')
                metadata=list(map(int,lines[3].split()));actual_point=np.fromstring(lines[4],sep=' ')
                for name,value,wanted,rtol,atol in [('loss',actual_loss,expected_loss,3e-13,3e-13),('gradient',gradient,expected_gradient,3e-12,3e-13),
                        ('hessian_product',product,expected_product,3e-12,3e-13),('point',actual_point,solved,3e-7,3e-9)]:
                    if not np.allclose(value,wanted,rtol=rtol,atol=atol,equal_nan=True):differences.append(name)
                    with np.errstate(invalid='ignore'):error=np.asarray(abs(value-wanted))
                    metrics[name]=float(np.nanmax(error)) if np.any(np.isfinite(error)) else None
                if metadata[0]!=iterations:differences.append('n_iter')
                converged=iterations<c['maxiter'] and not any('Line Search failed' in str(item.message) for item in caught)
                if bool(metadata[1])!=converged:differences.append('converged')
            records.append(dict(case=number,config=c,differences=differences,metrics=metrics,native_metadata=metadata,
                source_error=source_error,source_iterations=None if source_error else iterations,source_point=None if source_error else solved.tolist(),
                source_gradient=None if source_error else expected_gradient.tolist(),source_hessian_product=None if source_error else expected_product.tolist(),
                source_warnings=[str(item.message) for item in caught],stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[item['case'] for item in records if item['differences']];report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records),paired_rejections=sum(bool(t['source_error']) and not t['differences'] for t in records),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Logistic Newton-CG:',len(records),'cases; strict differences:',failures,flush=True)
    return not failures

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--limit',type=int);a=ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(),a.report,a.start,a.limit))
