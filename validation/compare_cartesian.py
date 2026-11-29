"""Mixed numeric promotion, streaming order and supplied-buffer casts vs sklearn."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
import sklearn
from sklearn.utils.extmath import cartesian

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
DTYPES=[np.float64,np.float32,np.int32,np.int64,np.bool_,np.int8,np.int16,np.complex128,np.complex64]

def sample(dtype):
    if np.dtype(dtype).kind=='b':return np.array([False,True,True],dtype=dtype)
    if np.dtype(dtype).kind in 'iu':
        if dtype==np.int64:values=[0,-1,2**53+1,-2**53-1,2**54+2**30+1,np.iinfo(dtype).max,np.iinfo(dtype).min]
        else:values=[0,-1,1,np.iinfo(dtype).max,np.iinfo(dtype).min]
        return np.array(values,dtype=dtype)
    values=[-0.,1.25,-2.75,np.nan,np.inf,-np.inf,2.**31,2.**63]
    if np.dtype(dtype).kind=='c':
        out=np.empty(len(values),dtype=dtype);out.real=values;out.imag=[-0.,3.,-4.,1.,0.,np.nan,7.,0.]
        return out
    if dtype==np.float64:values += [1.e300,-1.e300]
    return np.array(values,dtype=dtype)

def fixtures():
    for first,second,empty in itertools.product(DTYPES,DTYPES,[False,True]):
        axes=[sample(first)[:0 if empty else 3],sample(second)[:3]]
        yield 'promotion',axes,None,None
    rng=np.random.RandomState(882)
    for count in [1,2,3,4,7,16,31,32,33,62,63]:
        for repeat in range(4):
            axes=[sample(DTYPES[int(rng.randint(9))])[:1] for _ in range(count)]
            if count<=7:axes[-1]=sample(DTYPES[repeat])[:3]
            yield 'axis_count',axes,None,None
    for source,target in itertools.product(DTYPES,DTYPES):
        axes=[sample(source)];yield 'buffer_cast',axes,target,(len(axes[0]),3)
    for target,rows in itertools.product(DTYPES,[0,1,5]):
        yield 'singleton_broadcast',[np.array([-0.]),np.array([3+4j],dtype=np.complex64)],target,(rows,4)
    for target in DTYPES:
        yield 'empty_buffer',[np.empty(0,dtype=np.int64),np.array([np.nan],dtype=np.float32)],target,(0,3)
    yield 'zero_product',[np.zeros(50000,dtype=np.int32),np.zeros(50000,dtype=np.int32),np.empty(0,dtype=np.int32)],None,None
    for source,target in itertools.product(DTYPES,DTYPES):
        yield 'three_axes',[sample(source)[:2],sample(target)[:2],np.array([True,False])],None,None

def encode(values):
    if not len(values):return '\n'
    if values.dtype.kind=='b':text=' '.join('.true.' if v else '.false.' for v in values)
    elif values.dtype.kind in 'iu':text=' '.join(str(int(v)) for v in values)
    elif values.dtype.kind=='c':text=' '.join(f'({float(v.real):.17g},{float(v.imag):.17g})' for v in values)
    else:text=' '.join(format(float(v),'.17g') for v in values)
    return text+'\n'

def exact(actual,wanted):
    assert actual.dtype==wanted.dtype
    if wanted.dtype.kind=='c':
        exact(actual.real,wanted.real);exact(actual.imag,wanted.imag)
    else:
        np.testing.assert_array_equal(actual,wanted)
        if wanted.dtype.kind=='f':
            zeros=wanted==0;np.testing.assert_array_equal(np.signbit(actual[zeros]),np.signbit(wanted[zeros]))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();before=sha(exe);cases=list(fixtures());payload=[str(len(cases))]
    for _,axes,target,shape in cases:
        payload.append(' '.join(map(str,[int(target is not None),len(axes),0,0 if shape is None else shape[0],0 if shape is None else shape[1]])))
        for axis in axes:payload.extend([f'{DTYPES.index(axis.dtype.type)} {len(axis)}',encode(axis)])
        if target is not None:payload.append(str(DTYPES.index(target)))
    run=subprocess.run([str(exe)],input='\n'.join(payload)+'\n',capture_output=True,text=True)
    assert run.returncode==0,(run.stdout[-1000:],run.stderr);words=iter(run.stdout.split())
    checks=[];warns=[];counts={};compared=0;dtype_counts={}
    def read_values(dtype,count):
        if np.dtype(dtype).kind=='c':
            out=np.empty(count,dtype=dtype);out.real=[float(next(words)) for _ in range(count)];out.imag=[float(next(words)) for _ in range(count)]
        else:
            cast=int if np.dtype(dtype).kind in 'biu' else float
            out=np.array([cast(next(words)) for _ in range(count)],dtype=dtype)
        return out
    for index,(category,axes,target,shape) in enumerate(cases):
        counts[category]=counts.get(category,0)+1
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if target is None:wanted=cartesian(axes)
            else:
                buffer=np.full(shape,88,dtype=target,order='F');wanted=cartesian(axes,out=buffer);assert wanted is buffer
        if caught:warns.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        assert next(words)=='case' and int(next(words))==index+1 and next(words)=='result'
        kind,rows,cols=[int(next(words)) for _ in range(3)];actual=read_values(DTYPES[kind],rows*cols).reshape((rows,cols),order='F')
        assert actual.shape==wanted.shape,(index,category,actual.shape,wanted.shape)
        try:exact(actual,wanted)
        except AssertionError as error:raise AssertionError((index,category,[a.dtype.name for a in axes],target,actual,wanted)) from error
        compared+=actual.size;dtype_counts[wanted.dtype.name]=dtype_counts.get(wanted.dtype.name,0)+1
        for j,axis in enumerate(axes):
            assert next(words)=='axis' and int(next(words))==j+1 and int(next(words))==len(axis)
            original=read_values(axis.dtype,len(axis));exact(original,axis);compared+=len(axis)
        for field in ['shape_dtype_and_exact_values','signed_zero_nan_components','input_axes_unchanged']:
            checks.append(dict(fixture=index,field=field,passed=True))
    assert next(words,None) is None;guards=[]
    for name,axes,buffer in [('empty_list',[],None),('many_axes',[np.ones(1) for _ in range(64)],None),
        ('rows',[np.array([1,2])],np.zeros((1,1))),('columns',[np.array([1,2]),np.array([3,4])],np.zeros((4,1)))]:
        try:cartesian(axes,out=buffer)
        except (ValueError,IndexError) as exc:error=str(exc)
        else:raise AssertionError('Source accepted invalid cartesian input')
        result=subprocess.run([str(exe),name],capture_output=True,text=True)
        message='one to 63 axes' if name in ['empty_list','many_axes'] else 'rows cannot broadcast' if name=='rows' else 'too few columns'
        assert result.returncode!=0 and message in result.stdout+result.stderr
        guards.append(dict(case=name,oracle='source_failure',source_error=error,passed=True))
    for name,message in [('unallocated','axis is unallocated'),('unsupported','unsupported cartesian dtype'),('index_range','native index range')]:
        result=subprocess.run([str(exe),name],capture_output=True,text=True)
        assert result.returncode!=0 and message in result.stdout+result.stderr
        assert 'Fortran runtime error' not in result.stderr and 'SIGFPE' not in result.stderr
        guards.append(dict(case=name,oracle='native_representation_guard',passed=True))
    assert 50000*50000>np.iinfo(np.int32).max and sha(exe)==before
    root=Path(sklearn.__file__).parent
    report=dict(verification_complete=True,profile=args.profile,fixtures=len(cases),categories=counts,
        comparison_groups=len(checks),checks=checks,compared_values=compared,output_dtype_fixtures=dtype_counts,
        all_values_dtype_and_signed_zeros_exact=True,source_warning_fixtures=warns,guards=guards,
        executable_sha256=before,validator_sha256=sha(__file__),source_sha256={'utils/extmath.py':sha(root/'utils/extmath.py')})
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(len(cases),'fixtures /',len(checks),'groups /',len(guards),'guards: PASS',flush=True)

if __name__=='__main__':main()
