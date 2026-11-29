"""Log determinants, nonfinite control and certified LU backend rounding differences."""
import argparse
from decimal import Decimal,localcontext
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
import sklearn
from sklearn.utils.extmath import fast_logdet
from fast_logdet_sources import sources,factor_oracle

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    yield 'empty',np.empty((0,0))
    atoms=[-np.inf,-1.,-0.,0.,1.,np.inf,np.nan]
    for values in itertools.product(atoms,repeat=4):yield 'all_2x2_nonfinite',np.array(values).reshape(2,2)
    rng=np.random.RandomState(1739)
    for n in [1,2,3,4,5,8,12,16,17,24,32,33,48,64]:
        for repeat in range(8):
            a=rng.normal(size=(n,n));yield 'general',a
            yield 'SPD',a.T@a+np.eye(n)*.5
            diagonal=np.exp(rng.uniform(-700,700,size=n))*rng.choice([-1.,1.],size=n)
            yield 'diagonal_extremes',np.diag(diagonal)
    for n in [1,2,3,4,7,16,33]:
        for _ in range(40):
            a=rng.normal(size=(n,n));positions=rng.choice(n*n,size=min(4,n*n),replace=False)
            a.flat[positions]=rng.choice([np.nan,np.inf,-np.inf,0.],size=len(positions))
            yield 'nonfinite_random',a
    tiny=np.nextafter(0.,1.);normal=np.finfo(float).tiny
    for p,q,tail in itertools.product([0.,tiny,2*tiny,normal/4,normal/2,normal,2*normal,-tiny],
                                     [0.,tiny,2*tiny,normal/4,normal/2,normal,-tiny],[0.,1.,2.]):
        yield 'subnormal_control',np.array([[p,1.],[q,tail]])
    for n in [2,3,4,6]:
        for _ in range(12):
            a=rng.randint(-20,21,size=(n,n)).astype(float);a[-1]=a[0]
            yield 'exact_singular',a
            for shifts in [1,8,128]:
                b=a.copy();b[-1,-1]=np.nextafter(b[-1,-1],np.inf)
                for _ in range(shifts-1):b[-1,-1]=np.nextafter(b[-1,-1],np.inf)
                yield 'near_singular',b
    for a,b,c in [(1.3,3.14159,.7),(1.7,.9,.4),(3.,1.,1.),(7.,3.,2.)]:
        yield 'reciprocal_scaling',np.array([[a,b],[c,(c/a)*b]])

def equivalent(a,b):
    if np.isnan(a) or np.isnan(b):return bool(np.isnan(a) and np.isnan(b))
    if not np.isfinite(a) or not np.isfinite(b):return bool(a==b)
    return bool(abs(a-b)<=3.e-12+3.e-13*abs(b))

def from_factor(lu,pivots,info):
    if info:return -np.inf
    sign=-1 if np.count_nonzero(pivots!=np.arange(1,len(lu)+1))%2 else 1
    value=0.
    with np.errstate(all='ignore'):
        for diagonal in np.diag(lu):
            if diagonal<0:sign=-sign
            value+=float(np.log(abs(diagonal)))
    return value if sign>0 else -np.inf

def rational_inverse(a):
    n=len(a);rows=[[Fraction(float(v)) for v in row]+[Fraction(int(i==j)) for j in range(n)] for i,row in enumerate(a)]
    determinant=Fraction(1)
    for k in range(n):
        pivot=next((i for i in range(k,n) if rows[i][k]),None)
        if pivot is None:return Fraction(0),None
        if pivot!=k:rows[k],rows[pivot]=rows[pivot],rows[k];determinant=-determinant
        value=rows[k][k];determinant*=value;rows[k]=[v/value for v in rows[k]]
        for i in range(n):
            if i!=k:
                value=rows[i][k];rows[i]=[v-value*w for v,w in zip(rows[i],rows[k])]
    return determinant,[row[n:] for row in rows]

def residual(a,lu,pivots):
    n=len(a);pa=a.copy()
    for i,p in enumerate(pivots):pa[[i,p-1]]=pa[[p-1,i]]
    norm=max(sum(abs(Fraction(float(v))) for v in row) for row in a)
    errors=[];scales=[]
    for i in range(n):
        error=Fraction(0);scale=Fraction(0)
        for j in range(n):
            terms=[Fraction(1 if i==k else float(lu[i,k]))*Fraction(float(lu[k,j])) for k in range(min(i,j)+1)]
            error+=abs(Fraction(float(pa[i,j]))-sum(terms));scale+=sum(map(abs,terms))
        errors.append(error);scales.append(scale)
    error=max(errors);eta=error/(norm+max(scales)) if norm+max(scales) else Fraction(0)
    assert eta<=Fraction(64*n,2**53),(float(eta),n)
    return error,eta,norm

def certificate(a,native,source,nlu,npiv,ninfo,slu,spiv,sinfo):
    n=len(a);assert n<=6 and np.all(np.isfinite(a)) and np.all(np.isfinite(nlu)) and np.all(np.isfinite(slu))
    determinant,inverse=rational_inverse(a)
    ne,net,norm=residual(a,nlu,npiv);se,seta,_=residual(a,slu,spiv)
    result=dict(exact_determinant=str(determinant),native=float(native) if np.isfinite(native) else str(native),
        source=float(source) if np.isfinite(source) else str(source),input=a.tolist(),native_lu=nlu.tolist(),
        native_pivots=npiv.tolist(),source_lu=slu.tolist(),source_pivots=spiv.tolist(),
        native_backward_error=float(net),source_backward_error=float(seta),native_info=ninfo,source_info=sinfo,passed=True)
    if determinant==0:result['kind']='exact_singular_backend_rounding';return result
    invnorm=max(sum(map(abs,row)) for row in inverse);nr=invnorm*ne;sr=invnorm*se
    result.update(native_rho=float(nr),source_rho=float(sr),condition_inf=float(invnorm*norm))
    if max(nr,sr)>=1:
        assert invnorm*norm*Fraction(64*n,2**53)>=1
        result['kind']='near_singular_sign_boundary';return result
    assert determinant>0 and np.isfinite(native) and np.isfinite(source)
    with localcontext() as context:
        context.prec=100
        exact=(Decimal(determinant.numerator)/Decimal(determinant.denominator)).ln()
        for value,rho in [(native,nr),(source,sr)]:
            r=Decimal(rho.numerator)/Decimal(rho.denominator)
            bound=-n*(1-r).ln()+Decimal(64*n)*(Decimal(2)**-53)*(1+abs(exact))
            assert abs(Decimal.from_float(float(value))-exact)<=bound,(value,str(exact),str(bound))
        result.update(kind='nonsingular_forward_log_bound',exact_logdet=str(exact))
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();before=sha(exe);pins=sources();factor,oracle=factor_oracle()
    cases=list(fixtures());payload=str(len(cases))+'\n'+''.join(f'{len(a)} {len(a)}\n'+' '.join(format(float(v),'.17g') for v in a.ravel(order='F'))+'\n' for _,a in cases)
    run=subprocess.run([str(exe)],input=payload,capture_output=True,text=True)
    assert run.returncode==0,(run.stdout[-1000:],run.stderr);words=iter(run.stdout.split())
    checks=[];certs=[];warns=[];counts={};max_error=0.;finite_values=0;factor_values=0;factor_equal=0
    for index,(kind,a) in enumerate(cases):
        counts[kind]=counts.get(kind,0)+1;n=len(a)
        assert next(words)=='case';number,size,ninfo,sign=[int(next(words)) for _ in range(4)]
        assert number==index+1 and size==n and 0<=ninfo<=n and sign in [-1,0,1]
        native,ld=[float(next(words)) for _ in range(2)];npiv=np.array([int(next(words)) for _ in range(n)])
        nlu=np.array([float(next(words)) for _ in range(n*n)]).reshape((n,n),order='F')
        original=np.array([float(next(words)) for _ in range(n*n)]).reshape((n,n),order='F')
        np.testing.assert_array_equal(original,a);zeros=a==0;np.testing.assert_array_equal(np.signbit(original[zeros]),np.signbit(a[zeros]))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');wanted=fast_logdet(a)
        if caught:warns.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        slu,spiv,sinfo=factor(a);assert equivalent(from_factor(slu,spiv,sinfo),wanted),(index,kind,'Source factor replay')
        assert equivalent(from_factor(nlu,npiv,ninfo),native),(index,kind,'native factor replay')
        if not equivalent(native,wanted):
            assert kind in ['exact_singular','near_singular'],(index,kind,a,native,wanted,nlu,slu,npiv,spiv)
            record=certificate(a,native,wanted,nlu,npiv,ninfo,slu,spiv,sinfo);record.update(fixture=index,category=kind);certs.append(record)
        elif np.isfinite(native) and np.isfinite(wanted):max_error=max(max_error,abs(native-wanted));finite_values+=1
        equal=np.array_equal(npiv,spiv) and np.array_equal(nlu,slu,equal_nan=True) and ninfo==sinfo
        factor_equal+=int(equal);factor_values+=n*n
        for field in ['public_logdet_or_certified_boundary','native_factor_replay','source_factor_replay','input_and_signed_zero_preservation']:
            checks.append(dict(fixture=index,field=field,passed=True))
        if (index+1)%1000==0:print(index+1,'fast_logdet fixtures passed',flush=True)
    assert next(words,None) is None;guards=[]
    for name,a in [('rectangular',np.ones((2,3))),('empty_rectangle',np.empty((0,1)))]:
        try:fast_logdet(a)
        except ValueError as error:message=str(error)
        else:raise AssertionError('Source accepted rectangle')
        guard=subprocess.run([str(exe),name],capture_output=True,text=True)
        assert guard.returncode!=0 and 'square matrix' in guard.stdout+guard.stderr
        assert 'Fortran runtime error' not in guard.stderr and 'SIGFPE' not in guard.stderr
        guards.append(dict(case=name,source_error=message,passed=True))
    assert sha(exe)==before and sha(oracle['path'])==oracle['sha256']
    source=Path(sklearn.__file__).parent
    report=dict(verification_complete=True,profile=args.profile,fixtures=len(cases),categories=counts,
        comparison_groups=len(checks),checks=checks,source_warning_fixtures=warns,numerical_certificates=certs,
        directly_matching_fixtures=len(cases)-len(certs),regular_max_absolute_error=max_error,finite_direct_values=finite_values,
        factor_values=factor_values,source_factor_value_matches=factor_equal,guards=guards,
        executable_sha256=before,validator_sha256=sha(__file__),supporting_sources_sha256=pins,factor_oracle=oracle,
        source_sha256={'utils/extmath.py':sha(source/'utils/extmath.py')})
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(len(cases),'fixtures /',len(checks),'groups /',len(certs),'certified backend boundaries: PASS',flush=True)

if __name__=='__main__':main()
