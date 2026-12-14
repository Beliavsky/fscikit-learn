"""Raw weighted F-factor product against NumPy/OpenBLAS NT dispatch."""
from pathlib import Path
import argparse,collections,ctypes as ct,hashlib,itertools,json,os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for d,r,seed,scenario in itertools.product(range(1,18),range(1,18),[0,42],['normal','offset','cancellation','tiny','large','zero','nonfinite']):
  yield d,r,seed,scenario
 boundary=[(97,97),(100,100),(101,101),(99,103),(191,31),(192,29),(193,29),(383,9),(384,9),(385,9),(65,383),(65,384),(65,385),(65,767),(65,768),(65,769),(193,385),(193,769),(1,31),(1,32),(1,33),(1,127),(1,128),(1,129),(0,0),(0,3),(3,0)]
 for (d,r),scenario in itertools.product(boundary,['normal','offset','cancellation','zero']):yield d,r,42,scenario

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--library',type=Path,action='append',required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 cookie=os.add_dll_directory('C:/Programs/Octave-11.1.0/mingw64/bin');ptr=ct.POINTER(ct.c_double)
 source=next((Path(np.__file__).parent.parent/'numpy.libs').glob('*openblas*.dll'));provider=ct.CDLL(str(source));provider.scipy_openblas_get_corename64_.restype=ct.c_char_p;provider.scipy_openblas_get_config64_.restype=ct.c_char_p
 core=provider.scipy_openblas_get_corename64_().decode();config=provider.scipy_openblas_get_config64_().decode();assert np.__version__=='2.2.6' and core=='SkylakeX' and 'OpenBLAS 0.3.29' in config
 frozen={str(p):sha(p) for p in [Path(__file__),Path(np._core._multiarray_umath.__file__),source]};libs={};records={}
 for path in args.library:
  label='optimized' if 'optimized' in path.stem else 'checked';assert label not in libs
  lib=ct.CDLL(str(path.resolve()));fn=lib.reference_ridge_covariance_product;fn.argtypes=[ct.c_int,ct.c_int,ptr,ptr,ptr];fn.restype=None
  libs[label]=(lib,fn,path);records[label]=dict(groups=0,exact_groups=0,differences=[])
 binaries={label:sha(path) for label,(_,_,path) in libs.items()};requests=hashlib.sha256();reference=hashlib.sha256();outputs={label:hashlib.sha256() for label in libs};count=0
 pointer=lambda a:a.ctypes.data_as(ptr)
 for index,(d,r,seed,scenario) in enumerate(fixtures()):
  rng=np.random.RandomState(2113+d+3*r+seed);q=np.array(rng.normal(size=(d,r)),order='F');w=rng.uniform(.2,2.,r)
  if scenario=='offset':q+=1e8
  elif scenario=='cancellation':w[::2]*=-1
  elif scenario=='tiny':q*=1e-150;w*=1e150
  elif scenario=='large':q*=1e150;w*=1e-150
  elif scenario=='zero':q[:]=-0.;q[:,1::2]=0.;w[:]=-1
  elif scenario=='nonfinite':
   if q.size:q.flat[0]=np.nan
   if r:w[-1]=np.inf
  with np.errstate(all='ignore'):want=np.dot(q*w,q.T)
  before=q.copy();wb=w.copy();requests.update(np.array([d,r,seed],dtype=np.int64).tobytes()+scenario.encode()+q.tobytes(order='F')+w.tobytes());reference.update(want.tobytes(order='F'))
  for label,(_,fn,_) in libs.items():
   got=np.empty((d,d),order='F');fn(d,r,pointer(q),pointer(w),pointer(got));np.testing.assert_array_equal(q,before);np.testing.assert_array_equal(w,wb)
   record=records[label];record['groups']+=1;outputs[label].update(got.tobytes(order='F'))
   patterns=all(np.array_equal(f(got),f(want)) for f in [np.isnan,np.isposinf,np.isneginf]);finite=np.isfinite(got)&np.isfinite(want)
   same=patterns and np.array_equal(got[finite].view(np.uint64),want[finite].view(np.uint64))
   if same:record['exact_groups']+=1
   else:
    error=float(np.max(abs(got[finite]-want[finite])/(1+abs(want[finite])),initial=0))
    record['differences'].append(dict(index=index,d=d,r=r,seed=seed,scenario=scenario,nonfinite_patterns_match=patterns,max_scaled_error=error,differing_finite_entries=int(np.count_nonzero(got[finite].view(np.uint64)!=want[finite].view(np.uint64)))))
  count+=1
 for label,record in records.items():record.update(difference_groups=len(record['differences']),difference_counts=dict(collections.Counter(v['scenario'] for v in record['differences'])),native_output_sha256=outputs[label].hexdigest())
 assert all(sha(p)==h for p,h in frozen.items()) and binaries=={label:sha(path) for label,(_,_,path) in libs.items()}
 result=dict(status='validated_with_recorded_raw_differences' if any(v['differences'] for v in records.values()) else 'passed',configurations=count,records=records,inputs=frozen,binaries=binaries,input_sha256=requests.hexdigest(),reference_output_sha256=reference.hexdigest(),numpy=np.__version__,openblas_core=core,openblas_config=config,no_substitutions=True)
 args.report.write_text(json.dumps(result,indent=2)+'\n');print(dict(configurations=count,records={key:{k:v for k,v in r.items() if k!='differences'} for key,r in records.items()}))

if __name__=='__main__':main()
