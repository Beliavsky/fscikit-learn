"""Exact _RidgeGCV diagonal arithmetic in checked and optimized native libraries."""
from pathlib import Path
import argparse,collections,ctypes as ct,hashlib,itertools,json,os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.linear_model._ridge import _RidgeGCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--library',type=Path,action='append',required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 assert len(args.library)==2 and np.__version__=='2.2.6' and sklearn.__version__=='1.6.1'
 cookie=os.add_dll_directory('C:/Programs/Octave-11.1.0/mingw64/bin');pointer=ct.POINTER(ct.c_double)
 frozen={str(p):sha(p) for p in [Path(__file__),Path(sklearn.__file__).parent/'linear_model/_ridge.py',Path(np._core._multiarray_umath.__file__)]}
 libs={};records={}
 for path in args.library:
  label='optimized' if 'optimized' in path.stem else 'checked';assert label not in libs
  lib=ct.CDLL(str(path.resolve()));fn=lib.reference_ridge_eigen_diagonal;fn.argtypes=[ct.c_int,ct.c_int,pointer,pointer,pointer];fn.restype=None
  libs[label]=(lib,fn,path);records[label]=dict(groups=0,exact_groups=0,differences=[])
 binaries={label:sha(path) for label,(_,_,path) in libs.items()}
 shapes=list(itertools.product(range(1,10),repeat=2))+[(1,127),(1,128),(1,129),(1,257),(3,127),(3,128),(3,129),(3,257),(7,129),(129,7),(129,129),(0,0),(0,3),(3,0),(1,0),(0,1)]
 scenarios=['normal','offset','cancellation','tiny','large','zero','nonfinite','zero_times_nonfinite']
 requests=hashlib.sha256();reference=hashlib.sha256();outputs={label:hashlib.sha256() for label in libs};cases=0
 ptr=lambda a:a.ctypes.data_as(pointer)
 for index,((m,n),seed,scenario) in enumerate(itertools.product(shapes,[0,42],scenarios)):
  r=np.random.RandomState(1907+m+3*n+seed);q=np.array(r.normal(size=(m,n)),order='F');w=r.uniform(.2,2.,n)
  if scenario=='offset':q+=1e8
  elif scenario=='cancellation':
   q[:]=1;w[:]=np.resize(np.array([1e16,1.,-1e16,1.,1.,1.,1.,1.]),n)
  elif scenario=='tiny':q*=1e-150;w*=1e150
  elif scenario=='large':q*=1e150;w*=1e150
  elif scenario=='zero':q[:]=-0.;q[:,1::2]=0.;w[:]=-1
  elif scenario=='nonfinite':
   if q.size:q.flat[0]=np.nan
   if n:w[-1]=np.inf
  elif scenario=='zero_times_nonfinite':
   q[:]=0
   if n:w[-1]=np.inf
  with np.errstate(all='ignore'):want=_RidgeGCV._decomp_diag(w,q)
  before=q.copy();wb=w.copy();requests.update(np.array([m,n,seed],dtype=np.int64).tobytes()+scenario.encode()+q.tobytes(order='F')+w.tobytes());reference.update(want.tobytes())
  for label,(_,fn,_) in libs.items():
   got=np.empty(m);fn(m,n,ptr(q),ptr(w),ptr(got));np.testing.assert_array_equal(q,before);np.testing.assert_array_equal(w,wb)
   record=records[label];record['groups']+=1;outputs[label].update(got.tobytes())
   patterns=all(np.array_equal(f(got),f(want)) for f in [np.isnan,np.isposinf,np.isneginf]);finite=np.isfinite(got)&np.isfinite(want)
   same=patterns and np.array_equal(got[finite].view(np.uint64),want[finite].view(np.uint64))
   if same:record['exact_groups']+=1
   else:
    with np.errstate(all='ignore'):error=float(np.max(abs(got[finite]-want[finite])/(1+abs(want[finite])),initial=0))
    record['differences'].append(dict(index=index,m=m,n=n,seed=seed,scenario=scenario,nonfinite_patterns_match=patterns,max_scaled_error=error))
  cases+=1
 for label,record in records.items():record.update(difference_groups=len(record['differences']),difference_counts=dict(collections.Counter(v['scenario'] for v in record['differences'])),native_output_sha256=outputs[label].hexdigest())
 assert all(sha(p)==h for p,h in frozen.items()) and binaries=={label:sha(path) for label,(_,_,path) in libs.items()}
 result=dict(status='validated_with_recorded_raw_differences' if any(r['differences'] for r in records.values()) else 'passed',configurations=cases,records=records,inputs=frozen,binaries=binaries,input_sha256=requests.hexdigest(),reference_output_sha256=reference.hexdigest(),numpy=np.__version__,sklearn=sklearn.__version__,no_substitutions=True)
 args.report.write_text(json.dumps(result,indent=2)+'\n');print(dict(configurations=cases,records={label:{k:v for k,v in r.items() if k!='differences'} for label,r in records.items()}))

if __name__=='__main__':main()
