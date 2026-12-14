"""Raw NumPy dot versus the real compiled Fortran layout adapter."""
from pathlib import Path
import argparse,collections,ctypes as ct,hashlib,itertools,json,os,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--library',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 cookie=os.add_dll_directory('C:/Programs/Octave-11.1.0/mingw64/bin')
 lib=ct.CDLL(str(args.library.resolve()));fn=lib.reference_numpy_matvec
 ptr=ct.POINTER(ct.c_double);fn.argtypes=[ct.c_int]*4+[ptr]*3;fn.restype=None
 source=next((Path(np.__file__).parent.parent/'numpy.libs').glob('*openblas*.dll'))
 source_lib=ct.CDLL(str(source));source_lib.scipy_openblas_get_corename64_.restype=ct.c_char_p;source_lib.scipy_openblas_get_config64_.restype=ct.c_char_p
 core=source_lib.scipy_openblas_get_corename64_().decode();config=source_lib.scipy_openblas_get_config64_().decode()
 assert np.__version__=='2.2.6' and core=='SkylakeX' and 'OpenBLAS 0.3.29' in config,(np.__version__,core,config)
 paths=[Path(__file__),Path(np._core._multiarray_umath.__file__),source]
 frozen={str(p):sha(p) for p in paths};binary=sha(args.library);requests=hashlib.sha256();reference=hashlib.sha256();actual_hash=hashlib.sha256()
 shapes=list(itertools.product(range(1,10),repeat=2))+[(15,17),(17,15),(31,33),(33,31),(127,3),(128,3),(129,3),(257,3),(3,129),(129,1),(1,129),(2047,3),(2048,3),(2049,3),(3,2049),(4,2049),(5,2049),(2049,4),(2049,5),(0,0),(0,3),(3,0)]
 differences=[];groups=exact=0
 pointer=lambda a:a.ctypes.data_as(ptr)
 for (m,n),t,c,seed,scenario in itertools.product(shapes,range(2),range(2),[0,42],['normal','offset','cancellation','tiny','large','zero','nonfinite','zero_times_nonfinite']):
  r=np.random.RandomState(1709+m+3*n+seed);a=np.array(r.normal(size=(m,n)),order='F');x=r.normal(size=m if t else n)
  if scenario=='offset':a+=1e8;x+=1e8
  elif scenario=='cancellation':a[::2]*=1e16;x[::2]*=-1
  elif scenario=='tiny':a*=1e-150;x*=1e-150
  elif scenario=='large':a*=1e150;x*=1e150
  elif scenario=='zero':a[:]=0;a[::2]=-0.;a[:,1::2]=0.;x[::2]=-0.
  elif scenario=='nonfinite':
   if a.size:a.flat[0]=np.nan
   if x.size:x[-1]=np.inf
  elif scenario=='zero_times_nonfinite':
   if a.size:a.flat[0]=np.inf;a.flat[-1]=np.nan
   x[:]=0
  matrix=np.array(a,order='C' if c else 'F');matrix=matrix.T if t else matrix
  with warnings.catch_warnings(),np.errstate(all='ignore'):
   warnings.simplefilter('ignore');want=np.dot(matrix,x)
  got=np.empty(n if t else m);before=a.copy();xbefore=x.copy()
  requests.update(np.array([m,n,t,c,seed],dtype=np.int64).tobytes()+scenario.encode()+a.tobytes(order='F')+x.tobytes())
  fn(m,n,t,c,pointer(a),pointer(x),pointer(got));np.testing.assert_array_equal(a,before);np.testing.assert_array_equal(x,xbefore)
  groups+=1;reference.update(want.tobytes());actual_hash.update(got.tobytes())
  patterns=all(np.array_equal(f(got),f(want)) for f in [np.isnan,np.isposinf,np.isneginf])
  finite=np.isfinite(want)&np.isfinite(got)
  same=patterns and np.array_equal(got[finite].view(np.uint64),want[finite].view(np.uint64))
  if same:exact+=1
  else:
   delta=abs(got[finite]-want[finite]);bound=1+abs(want[finite]);error=float(np.max(delta/bound,initial=0))
   differences.append(dict(index=groups-1,m=m,n=n,transposed=t,c_order=c,seed=seed,scenario=scenario,nonfinite_patterns_match=patterns,max_scaled_error=error,first_values=got[:4].tolist(),first_reference=want[:4].tolist()))
 result=dict(status='validated_with_recorded_raw_differences' if differences else 'passed',configurations=groups,groups=groups,exact_groups=exact,difference_groups=len(differences),difference_counts=dict(collections.Counter(d['scenario'] for d in differences)),differences=differences,inputs=frozen,library_sha256=binary,input_sha256=requests.hexdigest(),reference_output_sha256=reference.hexdigest(),native_output_sha256=actual_hash.hexdigest(),numpy=np.__version__,openblas_core=core,openblas_config=config,no_substitutions=True)
 assert all(sha(p)==h for p,h in frozen.items()) and sha(args.library)==binary
 args.report.write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k not in ['differences','inputs']})

if __name__=='__main__':main()
