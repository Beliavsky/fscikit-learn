"""Exact sparse SVM scale-gamma reductions against pinned SciPy/NumPy."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,struct,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
from sklearn.svm import SVC,NuSVC,SVR,NuSVR,OneClassSVM
import numpy as np
import scipy,scipy.sparse as sp,sklearn
from compare_kernel_svm_sparse import matrix,csr_payload

def fixtures():
 for n,p,layout,kind in itertools.product([1,7,8,9,127,128,129,257],[1,3,17],range(4),['ordinary','large','tiny','constant','cancellation','overflow']):
  yield dict(n=n,p=p,layout=layout,kind=kind)
 for n,p,layout,kind in itertools.product([8191,8192,8193,16385],[1,3],[0,2],['ordinary','large','cancellation','constant']):yield dict(n=n,p=p,layout=layout,kind=kind)
 for n,p in [(1,1),(129,17),(12,50000000)]:yield dict(n=n,p=p,layout=0,kind='empty')

def arrays(c):
 if c['kind']=='empty':return sp.csr_matrix((c['n'],c['p']))
 rng=np.random.RandomState(71);x=rng.normal(size=(c['n'],c['p']));x[abs(x)<.5]=0
 if c['kind']=='large':x*=1e100
 if c['kind']=='tiny':x*=1e-160
 if c['kind']=='constant':x[:]=3.25
 if c['kind']=='cancellation':x=np.resize([1e16,1.,-1e16,2.],x.shape)
 if c['kind']=='overflow':x*=1e300
 return matrix(x,c['layout'])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 assert np.getbufsize()==8192
 root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 import sklearn.svm._base as svm_base
 import sklearn.svm._libsvm_sparse as svm_backend
 import scipy.sparse._base as base
 import scipy.sparse._compressed as compressed
 import scipy.sparse._data as data
 import numpy._core._multiarray_umath as numpy_kernel
 files=[Path(__file__),a.executable,root/'src/sklearn_libsvm_sparse.f90',root/'app/reference_sparse_svm_gamma_driver.f90',root/'validation/compare_kernel_svm_sparse.py',Path(base.__file__),Path(compressed.__file__),Path(data.__file__),Path(sp._sparsetools.__file__),Path(numpy_kernel.__file__),Path(svm_base.__file__),Path(svm_backend.__file__),Path(sklearn.__file__).parent/'svm/src/libsvm/svm.cpp']
 frozen={str(p.resolve()):sha(p) for p in files};records=[];encoded=[]
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  for i,c in enumerate(fixtures()):
   x=arrays(c);variance=x.multiply(x).mean()-x.mean()**2;gamma=1/(x.shape[1]*variance) if variance!=0 else 1.
   bits=struct.pack('>d',float(gamma)).hex();records.append(dict(case=i,config=c,source=float(gamma),source_bits=bits,differences=[]));encoded.append(csr_payload(x))
 with tempfile.TemporaryDirectory(prefix='fsklearn-sparse-svm-gamma-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt';inp.write_text(str(len(records))+'\n'+''.join(encoded))
  p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);assert p.returncode==0,(p.stdout,p.stderr)
  lines=out.read_text().splitlines();assert len(lines)==len(records)
  for i,(record,line) in enumerate(zip(records,lines),1):
   ident,bits,state=line.split();assert int(ident)==i;value=struct.unpack('>d',bytes.fromhex(bits))[0];record.update(native=value,native_bits=bits.lower(),ieee_preserved=state=='1')
   if not ((np.isnan(value) and np.isnan(record['source'])) or bits.lower()==record['source_bits']):record['differences'].append('gamma_bits')
   if state!='1':record['differences'].append('IEEE')
 rejections=[];constant=sp.csr_matrix(np.full((257,17),3.25))
 for model in [SVC(),NuSVC(nu=.35),SVR(),NuSVR(),OneClassSVM()]:
  y=np.arange(257)%2 if isinstance(model,(SVC,NuSVC)) else np.arange(257,dtype=float)
  try:
   model.fit(constant.copy()) if isinstance(model,OneClassSVM) else model.fit(constant.copy(),y)
  except ValueError as e:rejections.append(dict(estimator=type(model).__name__,error=type(e).__name__+': '+str(e)))
  else:raise AssertionError(type(model).__name__+' unexpectedly accepted negative derived gamma')
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 result=dict(numpy_buffer_size=8192,negative_gamma_backend_rejections=rejections,configurations=len(records),failures=failures,records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),contract='exact finite/infinite gamma bits; NaN equivalence; whole IEEE status')
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print('Sparse SVM gamma',len(records),'cases; failures',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
