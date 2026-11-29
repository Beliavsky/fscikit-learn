"""Public real64 norm/softmax APIs against sklearn, including raw CSR storage."""
import argparse
from decimal import Decimal,localcontext
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
from scipy.sparse import csr_matrix
import sklearn
from sklearn.utils.extmath import row_norms,squared_norm,softmax

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def encode(values):return ' '.join(format(float(v),'.17g') for v in np.asarray(values).ravel(order='F'))+'\n'

def parse(text):
    words=iter(text.split());result={}
    for label in words:
        count=int(next(words));result[label]=np.array([float(next(words)) for _ in range(count)])
    return result

def fixtures():
    rng=np.random.RandomState(821)
    shapes=[(0,0),(0,5),(4,0),(1,1),(3,4),(5,7),(2,127),(2,128),(2,129),(1,1025)]
    for shape,scale in itertools.product(shapes,[0.,1.e-162,1.e-160,1.e-154,1.e-20,1.,1.e100,1.e150,1.e154,1.e200]):
        x=rng.normal(size=shape)*scale
        yield 0,x
        yield 2,x
        if shape[1]:
            yield 5,x;yield 6,x
    for n in [0,1,3,7,8,16,127,128,129,1025,10003]:
        for scale in [1.e-162,1.e-160,1.,1.e150,1.e200]:yield 1,rng.normal(size=n)*scale
    for shape in [(0,2,3),(2,0,3),(2,3,0),(1,1,1),(3,4,5),(2,129,3)]:
        for scale in [1.e-160,1.,1.e150]:yield 3,rng.normal(size=shape)*scale
    for value in [0.,-0.,3.,-4.,np.inf,-np.inf,np.nan,1.e-162,1.e154,1.e200]:yield 4,np.array([value])
    special=[
        [[np.inf,0.,-np.inf],[np.nan,1.,2.],[-np.inf,-np.inf,-np.inf]],
        [[-np.inf,0.,1.],[np.nan,np.inf,0.],[np.inf,np.inf,1.]],
        [[1.e308,-1.e308,0.],[-1.e308,1.e308,1.e307],[0.,-0.,0.]],
        [[0.,-700.,-745.],[0.,-744.,-746.],[1000.,1001.,1002.]],
        [[np.nextafter(0.,1.),-np.nextafter(0.,1.),1.e-160]],
    ]
    for x in special:
        x=np.array(x,dtype=np.float64)
        for op in [0,2,5,6]:yield op,x
        yield 1,x.ravel(order='F')
    for n,m,raw in itertools.product([0,1,5,19],[0,1,7,100000000],[False,True]):
        for scale in [0.,1.e-160,1.,1.e154,1.e200]:
            pointers=[0];indices=[];values=[]
            for i in range(n):
                count=int(rng.randint(0,8)) if m else 0
                columns=rng.randint(m,size=count) if m else []
                if raw and count>1:columns[-1]=columns[0]
                indices.extend(columns);values.extend(rng.normal(size=count)*scale);pointers.append(len(indices))
            yield 7,csr_matrix((np.array(values,dtype=np.float64),np.array(indices,dtype=np.int32),np.array(pointers,dtype=np.int32)),shape=(n,m))
    for values in [[3.,-4.,0.],[np.inf,0.,-np.inf],[np.nan,1.,2.],[1.e-160,-1.e-160,0.]]:
        yield 7,csr_matrix((np.array(values),np.array([2,2,0]),np.array([0,3,3])),shape=(2,4))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();before=sha(exe);checks=[];certificates=[];warnings_seen=[];counts={};compared=0;max_relative=0.
    def compare(actual,wanted,op,index,field,terms=None,root=False):
        nonlocal compared,max_relative
        actual=np.asarray(actual);wanted=np.asarray(wanted).ravel(order='F');assert actual.shape==wanted.shape
        np.testing.assert_array_equal(np.isnan(actual),np.isnan(wanted))
        np.testing.assert_array_equal(np.isposinf(actual),np.isposinf(wanted));np.testing.assert_array_equal(np.isneginf(actual),np.isneginf(wanted))
        finite=np.isfinite(wanted);a=actual[finite];b=wanted[finite]
        error=np.abs(a-b);ulp=np.maximum(np.abs(b)*np.finfo(float).eps,np.nextafter(0.,1.))
        allowed=3.e-14*np.abs(b)+4*ulp
        failed=error>allowed
        if np.any(failed):
            assert terms is not None,(index,op,field,a,b,error,allowed)
            for row in np.flatnonzero(finite)[np.flatnonzero(failed)]:
                values=terms[row];assert np.all(np.isfinite(values))
                with localcontext() as context:
                    context.prec=100
                    exact=sum((Decimal.from_float(float(v))**2 for v in values),Decimal(0))
                    steps=max(1,2*len(values)+2);unit=Decimal(2)**-53;gamma=steps*unit/(1-steps*unit)
                    bound=gamma*exact+Decimal(max(1,len(values)))*(Decimal(2)**-1074)
                    lower=max(Decimal(0),exact-bound);upper=exact+bound
                    if root:lower=lower.sqrt();upper=upper.sqrt()
                    # Include final result rounding for each backend.
                    pad=Decimal(4)*unit*max(upper,Decimal(2)**-1074);lower-=pad;upper+=pad
                    for value in [actual[row],wanted[row]]:
                        assert lower<=Decimal.from_float(float(value))<=upper,(index,op,field,row,value,str(lower),str(upper))
                    certificates.append(dict(fixture=index,operation=op,field=field,row=int(row),terms=len(values),
                        native=float(actual[row]),source=float(wanted[row]),lower=str(lower),upper=str(upper),passed=True))
        nonzero=b!=0
        if np.any(nonzero):max_relative=max(max_relative,float(np.max(error[nonzero]/np.abs(b[nonzero]))))
        compared+=actual.size;checks.append(dict(fixture=index,field=field,passed=True))
    for index,(op,x) in enumerate(fixtures()):
        counts[str(op)]=counts.get(str(op),0)+1
        if op==7:
            head=[op,*x.shape,1,x.nnz];payload=' '.join(map(str,head))+'\n'+' '.join(map(str,x.indptr+1))+'\n'
            if x.nnz:payload+=' '.join(map(str,x.indices+1))+'\n'+encode(x.data)
        else:
            dims=list(x.shape)+[1,1,1];head=[op,*dims[:3],0];payload=' '.join(map(str,head))+'\n'+encode(x)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if op in [0,7]:expected=dict(norm=row_norms(x),square=row_norms(x,squared=True))
            elif op in [1,2,3,4]:expected=dict(value=np.array([squared_norm(x[0] if op==4 else np.asfortranarray(x))]))
            else:
                source_input=x.copy();result=softmax(source_input,copy=op==5)
                if op==6:assert result is source_input
                else:
                    assert not np.shares_memory(result,source_input)
                    np.testing.assert_array_equal(source_input,x)
                expected=dict(value=result)
                checks.append(dict(fixture=index,field='source_copy_ownership',passed=True))
        if caught:warnings_seen.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        run=subprocess.run([str(exe)],input=payload,capture_output=True,text=True)
        assert run.returncode==0,(index,op,run.stdout,run.stderr);actual=parse(run.stdout)
        for key,wanted in expected.items():
            terms=None
            if op==0:terms=[x[row,:] for row in range(x.shape[0])]
            elif op==7:terms=[x.data[x.indptr[row]:x.indptr[row+1]] for row in range(x.shape[0])]
            elif op in [1,2,3,4]:terms=[x.ravel(order='F')]
            compare(actual[key],wanted,op,index,key,terms,root=key=='norm')
        original=x.data if op==7 else x.ravel(order='F')
        if op==6:original=expected['value'].ravel(order='F')
        compare(actual['input'],original,op,index,'input')
        if op!=6:
            np.testing.assert_array_equal(actual['input'],original)
            zero=(original==0);np.testing.assert_array_equal(np.signbit(actual['input'][zero]),np.signbit(original[zero]))
        if op==7:
            np.testing.assert_array_equal(actual['indptr'],x.indptr+1);np.testing.assert_array_equal(actual['indices'],x.indices+1)
            checks.append(dict(fixture=index,field='unchanged_CSR_structure',passed=True))
        if (index+1)%200==0:print(index+1,'numeric extmath fixtures passed',flush=True)
    guards=[]
    for name,shape in [('empty_columns',(3,0)),('empty_both',(0,0))]:
        try:softmax(np.empty(shape))
        except ValueError as e:error=str(e)
        else:raise AssertionError('Source accepted empty columns')
        run=subprocess.run([str(exe),name],capture_output=True,text=True)
        assert run.returncode!=0 and 'at least one column' in run.stdout+run.stderr
        guards.append(dict(case=name,oracle='source_failure',source_error=error,passed=True))
    for name,message in [('csr_pointer','CSR pointer'),('csr_column','CSR column')]:
        run=subprocess.run([str(exe),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr
        assert 'Fortran runtime error' not in run.stderr and 'SIGFPE' not in run.stderr
        guards.append(dict(case=name,oracle='native_CSR_representation_guard',passed=True))
    assert sha(exe)==before;root=Path(sklearn.__file__).parent
    report=dict(verification_complete=True,profile=args.profile,fixtures=sum(counts.values()),operations=counts,
        comparison_groups=len(checks),compared_values=compared,checks=checks,guards=guards,source_warnings=warnings_seen,
        numerical_certificates=certificates,max_relative_error=max_relative,executable_sha256=before,validator_sha256=sha(__file__),
        source_sha256={p:sha(root/p) for p in ['utils/extmath.py','utils/sparsefuncs_fast.pyx']})
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(report['fixtures'],'fixtures /',len(checks),'groups /',len(certificates),'rounding certificates: PASS',flush=True)

if __name__=='__main__':main()
