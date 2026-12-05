"""Symmetric indefinite solves and LAPACK condition thresholds versus SciPy."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.linalg.lapack import get_lapack_funcs

def run(executable,report):
    records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-symmetric-step-') as directory:
        inp=Path(directory)/'input.txt'
        for case,(n,kind) in enumerate(itertools.product([1,2,5,31,65,129],['spd','indefinite','singular','ill_conditioned','diagonal','lower_unused'])):
            rng=np.random.RandomState(1705+n);q,_=np.linalg.qr(rng.normal(size=(n,n)))
            values=np.linspace(.5,3,n)
            if kind=='indefinite':values[::2]*=-1
            h=q@np.diag(values)@q.T
            if kind=='singular':h[-1,:]=0;h[:,-1]=0
            if kind=='ill_conditioned':h=np.diag(values);h[-1,-1]=1e-20
            if kind=='diagonal':h=np.diag(values)
            if kind=='lower_unused':h[np.tril_indices(n,-1)]+=rng.normal(size=n*(n-1)//2)*.1
            g=rng.normal(size=n);sysv,sycon,lamch,lange,lwork=get_lapack_funcs(('sysv','sycon','lamch','lange','sysv_lwork'),(h,))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                factor,piv,solution,info=sysv(h.copy(),-g,lower=0,lwork=int(lwork(n,lower=0)[0]))
                rcond=0.
                if info==0:rcond,cond_info=sycon(factor,piv,float(lange('1',h)),lower=0)
                source_ok=info==0 and cond_info==0 and not rcond<lamch('E')
            rows=[str(n)]+[' '.join(format(v,'.17g') for v in row) for row in h]+[' '.join(format(v,'.17g') for v in g)]
            inp.write_text('\n'.join(rows)+'\n');native=subprocess.run([str(executable),str(inp)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];actual_rcond=None;error=None
            if native.returncode:differences.append('execution')
            else:
                lines=native.stdout.splitlines();ok=bool(int(lines[0]));actual_rcond=float(lines[1]);actual=np.fromstring(lines[2],sep=' ')
                if ok!=source_ok:differences.append('status')
                if not np.allclose(actual_rcond,rcond,rtol=3e-11,atol=1e-20,equal_nan=True):differences.append('rcond')
                if source_ok:
                    error=float(abs(actual-solution).max())
                    if not np.allclose(actual,solution,rtol=3e-10,atol=3e-11):differences.append('solution')
            records.append(dict(case=case,n=n,kind=kind,differences=differences,source_ok=bool(source_ok),source_rcond=float(rcond),
                native_rcond=actual_rcond,maximum_solution_error=error,stdout=native.stdout,stderr=native.stderr))
    failures=[item['case'] for item in records if item['differences']]
    report.write_text(json.dumps(dict(configurations=len(records),failures=failures,records=records,executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest()),indent=2)+'\n')
    print('Symmetric LAPACK solve:',len(records),'cases; differences:',failures,flush=True);return not failures

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(),a.report))
