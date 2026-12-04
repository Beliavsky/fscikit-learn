"""Observe sklearn's Wolfe1, precision fallback and Wolfe2/zoom branch results."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn.utils.optimize as optimize

def run(executable,report):
    records=[];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    import scipy.optimize._linesearch as linesearch,scipy.optimize._dcsrch as dcsrch
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(optimize.__file__),Path(linesearch.__file__),Path(dcsrch.__file__)]}
    fixtures=[(1,1.,-1.,0.,0),(1,1.,-1.e9,2.,1),(2,1.,-1.e9,2.,1),(3,1.,-1.e9,2.,1),
              (4,1.,-1.,1.e16,1),(1,1.,-1.,.5,1),(1,1.,-1.,.500000000001,1),(1,1.,0.,0.,0)]
    with tempfile.TemporaryDirectory(prefix='fsklearn-logistic-cg-wolfe-') as directory:
        inp=Path(directory)/'input.txt'
        for number,(kind,value,direction,older,has_older) in enumerate(fixtures):
            def fun(x):return float((1.e16 if kind==4 else 0)+x[0]**(2 if kind in [1,4] else 2*kind)/(2 if kind in [1,4] else 2*kind))
            def grad(x):return np.array([x[0]**(1 if kind in [1,4] else 2*kind-1)])
            x=np.array([value]);pk=np.array([direction]);old=fun(x);g=grad(x);observed={}
            original1=optimize.line_search_wolfe1;original2=optimize.line_search_wolfe2
            def first(*args,**kwargs):
                ret=original1(*args,**kwargs);observed['first_ok']=ret[0] is not None;return ret
            def second(*args,**kwargs):
                observed['second_called']=True;return original2(*args,**kwargs)
            optimize.line_search_wolfe1=first;optimize.line_search_wolfe2=second
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    result=optimize._line_search_wolfe12(fun,grad,x,pk,g,old,older if has_older else None);source_ok=True
                except optimize._LineSearchError:result=None;source_ok=False
                finally:optimize.line_search_wolfe1=original1;optimize.line_search_wolfe2=original2
            source_path=1 if observed.get('first_ok') else 3 if observed.get('second_called') else 2
            inp.write_text(' '.join(map(str,[kind,value,direction,older,has_older]))+'\n')
            native=subprocess.run([str(executable),str(inp)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[]
            actual=[]
            if native.returncode:differences.append('execution')
            else:
                lines=native.stdout.splitlines();ok,path=map(int,lines[0].split());actual=np.fromstring(lines[1],sep=' ')
                if bool(ok)!=source_ok:differences.append('success')
                if path!=source_path:differences.append('branch')
                if source_ok and not np.allclose(actual,[result[0],result[3]],rtol=3e-12,atol=1e-15):differences.append('step or loss')
            records.append(dict(case=number,fixture=[kind,value,direction,older,has_older],differences=differences,
                source_ok=source_ok,source_path=source_path,source_step=None if result is None else result[0],source_loss=None if result is None else result[3],
                native_output=actual.tolist() if len(actual) else [],stdout=native.stdout,stderr=native.stderr,source_warnings=[str(t.message) for t in caught]))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']]
    report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(dict(configurations=len(records),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Newton-CG Wolfe search:',len(records),'cases; differences:',failures,flush=True);return not failures

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(),a.report))
