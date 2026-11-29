"""Exact prefix values and sklearn instability warnings for native numeric dtypes."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
import sklearn
from sklearn.utils.extmath import stable_cumsum

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
DTYPES=[np.float64,np.float32,np.int32,np.int64,np.bool_]

def typed(shape,dtype,rng,pattern=False):
    count=int(np.prod(shape)) if shape else 1
    if pattern:
        if dtype==np.bool_:values=np.resize([True,False,True,False],count)
        elif dtype==np.int32:values=np.resize([2**30,1,-2**30,1],count)
        else:values=np.resize([1.e16,1.,-1.e16,1.],count)
    elif dtype==np.bool_:values=rng.randint(0,2,size=count)
    elif dtype==np.int32:values=rng.randint(-2**30,2**30,size=count)
    elif dtype==np.int64:values=rng.randint(-2**62,2**62,size=count,dtype=np.int64)
    else:values=rng.normal(size=count)
    return np.array(values,dtype=dtype).reshape(shape,order='F').copy(order='F')

def fixtures():
    rng=np.random.RandomState(409)
    lengths=[0,1,2,7,8,9,127,128,129,8191,8192,8193,10003,16385]
    for dtype,n,pattern in itertools.product(DTYPES,lengths,[False,True]):
        x=typed((n,),dtype,rng,pattern)
        for axis in [None,0,-1]:yield x,axis,0.,0.
    shapes=[(1,1),(1,8),(2,7),(7,2),(1,8193),(8193,1),(8193,2),(2,8193),(3,128),(128,3),(3,129),(129,3),(2,0),(0,2)]
    for dtype,shape,pattern in itertools.product(DTYPES,shapes,[False,True]):
        x=typed(shape,dtype,rng,pattern)
        for axis in [None,0,1,-1,-2]:yield x,axis,1.e-5,1.e-8
    for dtype in DTYPES:
        for value in [0.,-0.,3.,-4.]:
            for axis in [None,0,-1]:yield np.array(value,dtype=dtype),axis,0.,0.
    special=[[-0.,-0.,0.,-0.],[np.inf,1.,-np.inf,np.nan],[np.nan,np.inf,-np.inf,0.],
        [1.e308,1.e308,-1.e308,-1.e308],[np.nextafter(0.,1.),-np.nextafter(0.,1.),-0.,0.],
        [1.e16,1.,-1.e16,1.]*2,[1.e-300,1.e-320,-1.e-300,1.e-320]*2]
    tolerances=[(1.e-5,1.e-8),(0.,0.),(-1.,-1.),(np.nan,np.nan),(np.inf,0.),(0.,np.inf),(-np.inf,0.)]
    for values,(rtol,atol) in itertools.product(special,tolerances):
        x=np.array(values)
        yield x,None,rtol,atol
        for axis in [None,0,1]:yield x.reshape(2,-1).copy(order='F'),axis,rtol,atol
    for shape in [(10003,2),(2,10003),(129,128)]:
        for axis in [None,0,1]:yield typed(shape,np.float64,rng,True),axis,0.,0.

def payload(x,axis,rtol,atol):
    kind=DTYPES.index(x.dtype.type);shape=list(x.shape)+[1,1]
    header=[kind,x.ndim,*shape[:2],99 if axis is None else axis,rtol,atol]
    values=x.ravel(order='F')
    if x.dtype.kind=='b':data=' '.join('.true.' if v else '.false.' for v in values)
    elif x.dtype.kind in 'iu':data=' '.join(str(int(v)) for v in values)
    else:data=' '.join(format(float(v),'.17g') for v in values)
    return ' '.join(map(str,header))+'\n'+data+'\n'

def parse(text,dtype):
    words=iter(text.split());assert next(words)=='unstable';bad=bool(int(next(words)))
    assert next(words)=='result';n=int(next(words));values=np.array([float(next(words)) for _ in range(n)])
    assert next(words)=='input';n=int(next(words))
    caster=int if dtype.kind in 'biu' else float
    original=np.array([caster(next(words)) for _ in range(n)],dtype=dtype)
    assert next(words,None) is None
    return values,bad,original

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    assert np.getbufsize()==8192;exe=args.executable.resolve();before=sha(exe)
    checks=[];failures=[];warnings_seen=[];dtype_counts={};values_compared=0;unstable_count=0
    for index,(x,axis,rtol,atol) in enumerate(fixtures()):
        key=x.dtype.name;dtype_counts[key]=dtype_counts.get(key,0)+1;error=None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:wanted=stable_cumsum(x,axis=axis,rtol=rtol,atol=atol)
            except (IndexError,ValueError) as exc:error=str(exc)
        run=subprocess.run([str(exe)],input=payload(x,axis,rtol,atol),capture_output=True,text=True)
        if error:
            assert run.returncode!=0 and 'empty axis' in run.stdout+run.stderr,(index,error,run.stdout,run.stderr)
            failures.append(dict(fixture=index,error=error,passed=True));continue
        assert run.returncode==0,(index,x.shape,axis,run.stdout,run.stderr)
        actual,bad,original=parse(run.stdout,x.dtype)
        flat=wanted.ravel(order='F');np.testing.assert_array_equal(actual,flat,err_msg=str((index,key,x.shape,axis)))
        zeros=flat==0;np.testing.assert_array_equal(np.signbit(actual[zeros]),np.signbit(flat[zeros]))
        source_bad=any('cumsum was found to be unstable' in str(w.message) for w in caught)
        assert bad==source_bad,(index,key,x.shape,axis,rtol,atol,bad,source_bad)
        np.testing.assert_array_equal(original,x.ravel(order='F'))
        if x.dtype.kind=='f':
            zeros=original==0;np.testing.assert_array_equal(np.signbit(original[zeros]),np.signbit(x.ravel(order='F')[zeros]))
        unstable_count+=bad;values_compared+=actual.size
        for field in ['prefix_values_and_zero_signs','instability_warning','input_preservation']:
            checks.append(dict(fixture=index,field=field,passed=True))
        if caught:warnings_seen.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        if (index+1)%200==0:print(index+1,'stable_cumsum fixtures passed',flush=True)
    guards=[]
    cases=[('empty_vector',np.empty(0),None),('empty_flat',np.empty((0,2)),None),
        ('empty_axis0',np.empty((0,2)),0),('empty_axis1',np.empty((2,0)),1),
        ('axis_vector',np.ones(1),1),('axis_scalar',np.array(1.),-2),('axis_matrix',np.ones((1,1)),2),
        ('dtype',np.array(['abc']),None)]
    for name,x,axis in cases:
        try:stable_cumsum(x,axis=axis)
        except Exception as exc:error=str(exc)
        else:raise AssertionError(('Source accepted',name))
        run=subprocess.run([str(exe),name],capture_output=True,text=True)
        message='unsupported stable_cumsum dtype' if name=='dtype' else 'axis out of bounds' if name.startswith('axis_') else 'empty axis'
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        assert 'Fortran runtime error' not in run.stderr and 'SIGFPE' not in run.stderr
        guards.append(dict(case=name,oracle='source_failure',source_error=error,passed=True))
    assert sha(exe)==before;source=Path(sklearn.__file__).parent
    report=dict(verification_complete=True,profile=args.profile,fixtures=sum(dtype_counts.values()),
        dtype_fixtures=dtype_counts,comparison_groups=len(checks),compared_prefix_values=values_compared,
        checks=checks,source_rejections=failures,guards=guards,source_warnings=warnings_seen,
        instability_flags=unstable_count,prefix_and_warning_exact=True,numpy_buffer_size=np.getbufsize(),
        executable_sha256=before,validator_sha256=sha(__file__),source_sha256={'utils/extmath.py':sha(source/'utils/extmath.py')})
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(report['fixtures'],'fixtures /',len(checks),'groups /',unstable_count,'instability flags: PASS',flush=True)

if __name__=='__main__':main()
