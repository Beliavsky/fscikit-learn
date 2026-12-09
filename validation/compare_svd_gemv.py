"""Exact SVD GEMV arithmetic against pinned NumPy/OpenBLAS, plus BLAS identities."""
from pathlib import Path
import argparse,ctypes as ct,hashlib,itertools,json,os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--library',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    assert np.__version__=='2.2.6'
    cookie=os.add_dll_directory('C:/Programs/Octave-11.1.0/mingw64/bin')
    source=next((Path(np.__file__).parent.parent/'numpy.libs').glob('*openblas*.dll'))
    source_lib=ct.CDLL(str(source));native_lib=ct.CDLL(str(a.library.resolve()))
    source_fn=source_lib.scipy_dgemv_64_;entry='fsk_svd_numpy_dgemv_'if hasattr(native_lib,'fsk_svd_numpy_dgemv_')else'__fsk_svd_blas_updates_MOD_svd_gemv';native_fn=getattr(native_lib,entry)
    source_lib.scipy_openblas_get_corename64_.restype=ct.c_char_p
    assert source_lib.scipy_openblas_get_corename64_()==b'SkylakeX'
    pointer=lambda v:v.ctypes.data_as(ct.POINTER(ct.c_double))
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    shapes=list(itertools.product(range(1,13),repeat=2))+[(m,n)for m in [15,16,17,31,32,33,2047,2048,2049,2051]for n in [1,2,3,4,5,7,9]]
    shapes += [(n,m)for m,n in shapes[-70:]]+[(0,5),(5,0)]
    failures=[];source_hash=hashlib.sha256();native_hash=hashlib.sha256();max_error=0.;cases=0
    base=list(itertools.product(shapes,['N','T','C'],[(1,1),(2,1),(1,3),(-2,-3)],range(2),[(1.,0.),(-.713,.219),(0.,1.)]));extra=itertools.product(shapes,['N','T','C'],[(5,1),(1,5)],range(2),[(1.,0.),(-.713,.219),(0.,1.)])
    prefix={}
    for (m,n),trans,(incx,incy),padding,(alpha,beta) in itertools.chain(base,extra):
        seed=471+cases;cases+=1;rng=np.random.RandomState(seed);lda=max(1,m+padding)
        mat=np.array(rng.normal(size=(lda,max(1,n))),order='F');lx=n if trans=='N'else m;ly=m if trans=='N'else n
        x=rng.normal(size=max(1,1+max(0,lx-1)*abs(incx)));y=rng.normal(size=max(1,1+max(0,ly-1)*abs(incy)))
        want=y.copy();actual=y.copy();mat_before=mat.copy();x_before=x.copy()
        for fun,int_type,target in [(source_fn,ct.c_int64,want),(native_fn,ct.c_int,actual)]:
            args=[int_type(v)for v in [m,n,lda,incx,incy]];am=ct.c_double(alpha);bm=ct.c_double(beta)
            fun(ct.c_char_p(trans.encode()),ct.byref(args[0]),ct.byref(args[1]),ct.byref(am),pointer(mat),ct.byref(args[2]),pointer(x),ct.byref(args[3]),ct.byref(bm),pointer(target),ct.byref(args[4]),ct.c_size_t(1))
        assert np.array_equal(mat,mat_before)and np.array_equal(x,x_before)
        source_hash.update(want.tobytes());native_hash.update(actual.tobytes())
        if cases==len(base):prefix=dict(cases=len(base),source_output_sha256=source_hash.hexdigest(),native_output_sha256=native_hash.hexdigest())
        exact=np.array_equal(want.view(np.uint64),actual.view(np.uint64))
        error=float(np.max(abs(want-actual),initial=0)/(1+np.max(abs(want),initial=0)));max_error=max(max_error,error)
        assert error<3e-12,(m,n,trans,incx,incy,error)
        if m and n:
            xi=np.arange(lx)*incx+(0 if incx>0 else (lx-1)*-incx)
            yi=np.arange(ly)*incy+(0 if incy>0 else (ly-1)*-incy)
            matrix=mat[:m,:n]if trans=='N'else mat[:m,:n].T
            product=np.einsum('ij,j->i',matrix,x[xi],optimize=False)
            identity=beta*y[yi]+alpha*product
            identity_error=float(np.max(abs(actual[yi]-identity),initial=0)/(1+np.max(abs(identity),initial=0)))
            assert identity_error<3e-12,(m,n,trans,'BLAS identity',identity_error)
        if not exact:
            failures.append(dict(index=cases-1,m=m,n=n,trans=trans,incx=incx,incy=incy,padding=padding,alpha=alpha,beta=beta,
                max_scaled_error=error,first_different_indices=np.flatnonzero(want.view(np.uint64)!=actual.view(np.uint64))[:8].tolist()))
    result=dict(cases=cases,failures=failures,original_inventory=prefix,native_entry=entry,max_scaled_error=max_error,native_sha256=sha(a.library),source_sha256=sha(source),
        validator_sha256=sha(__file__),source_output_sha256=source_hash.hexdigest(),native_output_sha256=native_hash.hexdigest())
    a.report.write_text(json.dumps(result,indent=2)+'\n');print('SVD GEMV:',cases,'cases;',len(failures),'bit differences;',max_error,'scaled error',flush=True)
    return bool(failures)
if __name__=='__main__':raise SystemExit(main())
