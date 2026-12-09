"""Raw SVD rank-one updates against the pinned OpenBLAS DGER interface."""
from pathlib import Path
import argparse,ctypes as ct,hashlib,itertools,json,os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--library',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    assert np.__version__=='2.2.6'
    cookie=os.add_dll_directory('C:/Programs/Octave-11.1.0/mingw64/bin')
    source=next((Path(np.__file__).parent.parent/'numpy.libs').glob('*openblas*.dll'));source_lib=ct.CDLL(str(source));native_lib=ct.CDLL(str(a.library.resolve()))
    source_fn=source_lib.scipy_dger_64_;entry='fsk_svd_numpy_dger_'if hasattr(native_lib,'fsk_svd_numpy_dger_')else'__fsk_svd_blas_updates_MOD_svd_ger';native_fn=getattr(native_lib,entry)
    source_lib.scipy_openblas_get_corename64_.restype=ct.c_char_p;assert source_lib.scipy_openblas_get_corename64_()==b'SkylakeX'
    pointer=lambda v:v.ctypes.data_as(ct.POINTER(ct.c_double));sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    shapes=list(itertools.product(range(1,18),repeat=2))+[(m,n)for m in [31,32,33,63,64,65,2047,2048,2049]for n in [1,3,5]]+[(0,5),(5,0)]
    failures=[];source_hash=hashlib.sha256();native_hash=hashlib.sha256();cases=0
    base=list(itertools.product(shapes,[(1,1),(2,1),(1,3),(-2,-3)],range(2),[1.,-.713,0.]));extra=itertools.product(shapes,[(5,1),(1,5)],range(2),[1.,-.713,0.])
    prefix={}
    for (m,n),(incx,incy),padding,alpha in itertools.chain(base,extra):
        rng=np.random.RandomState(471+cases);cases+=1;lda=max(1,m+padding);matrix=np.array(rng.normal(size=(lda,max(1,n))),order='F')
        x=rng.normal(size=max(1,1+max(0,m-1)*abs(incx)));y=rng.normal(size=max(1,1+max(0,n-1)*abs(incy)));xb=x.copy();yb=y.copy()
        want=matrix.copy(order='F');actual=matrix.copy(order='F')
        for fun,int_type,target in [(source_fn,ct.c_int64,want),(native_fn,ct.c_int,actual)]:
            values=[int_type(v)for v in [m,n,incx,incy,lda]];am=ct.c_double(alpha)
            fun(ct.byref(values[0]),ct.byref(values[1]),ct.byref(am),pointer(x),ct.byref(values[2]),pointer(y),ct.byref(values[3]),pointer(target),ct.byref(values[4]))
        assert np.array_equal(x,xb)and np.array_equal(y,yb)
        source_hash.update(want.tobytes());native_hash.update(actual.tobytes())
        if cases==len(base):prefix=dict(cases=len(base),source_output_sha256=source_hash.hexdigest(),native_output_sha256=native_hash.hexdigest())
        if m and n:
            xi=np.arange(m)*incx+(0 if incx>0 else(m-1)*-incx);yi=np.arange(n)*incy+(0 if incy>0 else(n-1)*-incy)
            expected=matrix[:m,:n]+alpha*x[xi,None]*y[yi][None,:]
            assert np.allclose(actual[:m,:n],expected,atol=3e-12,rtol=3e-12)
        if not np.array_equal(want.view(np.uint64),actual.view(np.uint64)):
            failures.append(dict(index=cases-1,m=m,n=n,incx=incx,incy=incy,padding=padding,alpha=alpha))
    result=dict(cases=cases,failures=failures,original_inventory=prefix,native_entry=entry,source_output_sha256=source_hash.hexdigest(),native_output_sha256=native_hash.hexdigest(),
        native_sha256=sha(a.library),source_sha256=sha(source),validator_sha256=sha(__file__))
    a.report.write_text(json.dumps(result,indent=2)+'\n');print('SVD GER:',cases,'cases;',len(failures),'bit differences',flush=True);return bool(failures)
if __name__=='__main__':raise SystemExit(main())
