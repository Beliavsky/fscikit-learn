"""Standard LOBPCG Source iterates and true returned-state residuals."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse.linalg import lobpcg
import importlib
source=importlib.import_module('scipy.sparse.linalg._eigen.lobpcg.lobpcg')


def run(executable,report,allow_dependent=False):
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(source.__file__)]}
    records=[];source_failures=[]
    configurations=[dict(n=n,k=k,seed=seed,kind=kind,max_iter=cap) for (n,k),seed,kind,cap in
        itertools.product([(12,3),(32,3),(80,4)],[0,7],['diagonal','spd'],[0,20,500])]
    configurations.append(dict(n=32,k=3,seed=7,kind='dependent',max_iter=500))
    with tempfile.TemporaryDirectory(prefix='fsklearn-lobpcg-inputs-') as tmp:
        file=Path(tmp)/'input.txt'
        for number,c in enumerate(configurations):
            n,k=c['n'],c['k'];rng=np.random.RandomState(c['seed']);initial=rng.normal(size=(n,k));tol=1e-9
            if c['kind']=='dependent':initial[:]=1
            a=np.diag(np.arange(1,n+1.))
            if c['kind']=='spd':
                g=rng.normal(size=(n,n))/np.sqrt(n);a=g@g.T+np.diag(np.linspace(.1,1,n))
            error=None
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:expected,q=lobpcg(a,initial.copy(),tol=tol,maxiter=c['max_iter'],largest=False)
                except Exception as exc:error=type(exc).__name__+': '+str(exc)
            file.write_text(' '.join(map(str,[n,k,tol,c['max_iter']]))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in a)+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in initial)+'\n')
            p=subprocess.run([str(executable),str(file)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];metrics={}
            if p.returncode:differences.append('native process')
            else:
                lines=p.stdout.splitlines();info,iterations=map(int,lines[0].split())
                if error is not None:
                    if info>=0:differences.append('Source rejection')
                elif info<0:
                    reference_residual=np.linalg.norm(a@q-q*expected,axis=0)
                    limited=(c['kind']=='dependent' and np.linalg.matrix_rank(initial)<k and max(reference_residual)>tol)
                    source_failures.append(dict(case=number,native_info=info,initial_rank=int(np.linalg.matrix_rank(initial)),
                        source_residuals=reference_residual.tolist(),scope='rank-deficient initial block'))
                    if not (allow_dependent and limited):differences.append('native breakdown')
                else:
                    values=np.fromstring(lines[1],sep=' ');v=np.fromstring(lines[2],sep=' ').reshape(n,k,order='F');residual=np.fromstring(lines[3],sep=' ')
                    for j in range(k):
                        if v[np.argmax(abs(v[:,j])),j]<0:v[:,j]*=-1
                        if q[np.argmax(abs(q[:,j])),j]<0:q[:,j]*=-1
                    true_residual=np.linalg.norm(a@v-v*values,axis=0)
                    for name,actual,wanted in [('values',values,expected),('vectors',v,q),('residuals',residual,true_residual)]:
                        passed=np.allclose(actual,wanted,rtol=3e-7,atol=3e-9)
                        if not passed:differences.append(name)
                        metrics[name]=float(np.max(np.abs(actual-wanted)))
                    if info==0 and max(true_residual)>tol*1.01:differences.append('false convergence')
                    if info==1 and max(true_residual)<=tol*.99:differences.append('false nonconvergence')
                    if not np.allclose(v.T@v,np.eye(k),rtol=0,atol=1e-10):differences.append('orthonormality')
            records.append(dict(case=number,config=c,source_error=error,differences=differences,metrics=metrics,stdout=p.stdout,stderr=p.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[r['case'] for r in records if r['differences']]
    report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(dict(configurations=len(records),failures=failures,source_failures=source_failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Standard LOBPCG:',len(records),'cases; differences:',failures,flush=True)
    return not failures

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--executable',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--allow-dependent-breakdown',action='store_true');a=p.parse_args()
    raise SystemExit(not run(a.executable.resolve(),a.report,a.allow_dependent_breakdown))
