"""Raw C-order products and sklearn batched sparse leverage, with no substitutions."""
from pathlib import Path
import argparse,collections,ctypes as ct,hashlib,itertools,json,os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy.sparse as sp
import scipy.sparse._sparsetools as sparse_tools
import scipy.sparse._compressed as compressed_source
import scipy.sparse._csr as csr_source
from sklearn.linear_model._ridge import _RidgeGCV
import sklearn.linear_model._ridge as ridge_source
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for n,d,seed,scenario in itertools.product(range(1,18),range(1,34),[0,42],['normal','offset','cancellation','tiny','large','zero','nonfinite']):
  yield n,d,seed,scenario
 boundary=[(97,97),(100,100),(101,101),(99,103),(29,191),(29,192),(29,193),(9,383),(9,384),(9,385),(65,383),(65,384),(65,385),(17,767),(17,768),(17,769),(193,385),(1,127),(1,128),(1,129),(0,0),(0,3),(3,0)]
 for (n,d),scenario in itertools.product(boundary,['normal','offset','cancellation','zero']):yield n,d,42,scenario

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--library',type=Path,action='append',required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 cookie=os.add_dll_directory('C:/Programs/Octave-11.1.0/mingw64/bin');ptr=ct.POINTER(ct.c_double);iptr=ct.POINTER(ct.c_int)
 source=next((Path(np.__file__).parent.parent/'numpy.libs').glob('*openblas*.dll'));provider=ct.CDLL(str(source));provider.scipy_openblas_get_corename64_.restype=ct.c_char_p;provider.scipy_openblas_get_config64_.restype=ct.c_char_p
 core=provider.scipy_openblas_get_corename64_().decode();config=provider.scipy_openblas_get_config64_().decode();assert np.__version__=='2.2.6' and core=='SkylakeX' and 'OpenBLAS 0.3.29' in config
 frozen={str(p):sha(p) for p in [Path(__file__),Path(np._core._multiarray_umath.__file__),source,Path(ridge_source.__file__),Path(sparse_tools.__file__),Path(compressed_source.__file__),Path(csr_source.__file__)]};libs={};records={}
 for path in args.library:
  label='optimized' if 'optimized' in path.stem else 'checked';assert label not in libs
  lib=ct.CDLL(str(path.resolve()));fn=lib.reference_ridge_leverage;fn.argtypes=[ct.c_int,ct.c_int,ptr,ptr,ptr,ptr];fn.restype=None
  sparse=lib.reference_ridge_sparse_leverage;sparse.argtypes=[ct.c_int,ct.c_int,ct.c_int,iptr,iptr,ptr,ptr,ptr,ptr,ct.c_int,ptr];sparse.restype=None
  libs[label]=(lib,fn,sparse,path);records[label]=dict(groups=0,exact_groups=0,differences=[])
 binaries={label:sha(path) for label,(_,_,_,path) in libs.items()};requests=hashlib.sha256();reference=hashlib.sha256();outputs={label:hashlib.sha256() for label in libs};count=sparse_count=0
 pointer=lambda a:a.ctypes.data_as(ptr)
 def record(label,index,field,got,want,case):
  r=records[label];r['groups']+=1;outputs[label].update(got.tobytes(order='F'))
  patterns=all(np.array_equal(f(got),f(want)) for f in [np.isnan,np.isposinf,np.isneginf]);finite=np.isfinite(got)&np.isfinite(want)
  same=patterns and np.array_equal(got[finite].view(np.uint64),want[finite].view(np.uint64))
  if same:r['exact_groups']+=1
  else:r['differences'].append(dict(index=index,field=field,case=case,nonfinite_patterns_match=patterns,max_scaled_error=float(np.max(abs(got[finite]-want[finite])/(1+abs(want[finite])),initial=0)),differing_finite_entries=int(np.count_nonzero(got[finite].view(np.uint64)!=want[finite].view(np.uint64)))))
 for index,(n,d,seed,scenario) in enumerate(fixtures()):
  rng=np.random.RandomState(901+n+3*d+seed);x=np.array(rng.normal(size=(n,d)),order='C');a=np.array(rng.normal(size=(d,d)),order='C')
  if scenario=='offset':x+=1e8;a+=1e8
  elif scenario=='cancellation':a[::2]*=-1
  elif scenario=='tiny':x*=1e-150;a*=1e150
  elif scenario=='large':x*=1e150;a*=1e-150
  elif scenario=='zero':x[:]=-0.;x[:,1::2]=0.;a[:]=-1
  elif scenario=='nonfinite':
   if x.size:x.flat[0]=np.nan
   if a.size:a.flat[-1]=np.inf
  with np.errstate(all='ignore'):want=x.dot(a);diag=(want*x).sum(axis=1)
  xf=np.array(x,order='F');af=np.array(a,order='F');before=xf.copy();ab=af.copy();case=dict(n=n,d=d,seed=seed,scenario=scenario)
  requests.update(json.dumps(case,sort_keys=True).encode()+xf.tobytes(order='F')+af.tobytes(order='F'));reference.update(want.tobytes(order='F')+diag.tobytes())
  for label,(_,fn,_,_) in libs.items():
   got=np.empty((n,d),order='F');gd=np.empty(n);fn(n,d,pointer(xf),pointer(af),pointer(got),pointer(gd));np.testing.assert_array_equal(xf,before);np.testing.assert_array_equal(af,ab)
   record(label,index,'product',got,want,case);record(label,index,'diagonal',gd,diag,case)
  count+=1
 for p,seed,intercept,weighted,storage in itertools.product([1,2,3,4,7,8,9,16,17,20,33],[0,42],[0,1],[0,1],['canonical','duplicates']):
  n=2*p+1;rng=np.random.RandomState(seed+73+p);x=sp.csr_matrix(rng.normal(size=(n,p)));x.data[::3]=0;x.eliminate_zeros()
  if storage=='duplicates':
   data=[];indices=[];indptr=[0]
   for i in range(n):
    for k in range(x.indptr[i+1]-1,x.indptr[i]-1,-1):
     indices.extend([int(x.indices[k])]*2);data.extend([x.data[k]*.25,x.data[k]*.75])
    indptr.append(len(data))
   x=sp.csr_matrix((data,indices,indptr),shape=x.shape)
  scale=np.sqrt(rng.uniform(.1,2.,n)) if weighted else np.ones(n);scale[::5]=0 if weighted else 1
  means=rng.normal(size=p);d=p+intercept;a=np.array(rng.normal(size=(d,d)),order='C');af=np.array(a,order='F');ip=np.array(x.indptr+1,dtype=np.int32);ix=np.array(x.indices+1,dtype=np.int32);data=np.array(x.data)
  want=_RidgeGCV(fit_intercept=bool(intercept))._sparse_multidot_diag(x,a,means,scale)
  case=dict(p=p,seed=seed,intercept=intercept,weighted=weighted,storage=storage)
  requests.update(json.dumps(case,sort_keys=True).encode()+ip.tobytes()+ix.tobytes()+data.tobytes()+af.tobytes(order='F')+means.tobytes()+scale.tobytes());reference.update(want.tobytes())
  saved=[v.copy() for v in [ip,ix,data,af,means,scale]]
  for label,(_,_,fn,_) in libs.items():
   got=np.empty(n);fn(n,p,len(data),ip.ctypes.data_as(iptr),ix.ctypes.data_as(iptr),pointer(data),pointer(af),pointer(means),pointer(scale),intercept,pointer(got))
   for actual,before in zip([ip,ix,data,af,means,scale],saved):np.testing.assert_array_equal(actual,before)
   record(label,sparse_count,'sparse_diagonal',got,want,case)
  sparse_count+=1
 for label,r in records.items():r.update(difference_groups=len(r['differences']),difference_counts=dict(collections.Counter(v['field'] for v in r['differences'])),native_output_sha256=outputs[label].hexdigest())
 assert all(sha(p)==h for p,h in frozen.items()) and binaries=={label:sha(path) for label,(_,_,_,path) in libs.items()}
 result=dict(status='validated_with_recorded_raw_differences' if any(v['differences'] for v in records.values()) else 'passed',configurations=count,sparse_configurations=sparse_count,records=records,inputs=frozen,binaries=binaries,input_sha256=requests.hexdigest(),reference_output_sha256=reference.hexdigest(),numpy=np.__version__,openblas_core=core,openblas_config=config,no_substitutions=True)
 args.report.write_text(json.dumps(result,indent=2)+'\n');print(dict(configurations=count,sparse_configurations=sparse_count,records={key:{k:v for k,v in r.items() if k!='differences'} for key,r in records.items()}))

if __name__=='__main__':main()
