"""Compare native SVC calibration with the pinned installed sklearn LIBSVM."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.sparse as sp,sklearn
from sklearn.svm import SVC

def fixtures():
 for classes,kernel,sparse,seed,weights in itertools.product([2,3,4],['linear','rbf','poly','sigmoid','precomputed'],[0,1],[0,17],[0,1,2]):
  if sparse and kernel=='precomputed':continue
  yield dict(n=29,classes=classes,kernel=kernel,sparse=sparse,seed=seed,weights=weights,cap=10000)
 for n,seed in itertools.product([2,3,4,5,7],[0,1,17]):
  yield dict(n=n,classes=2,kernel='rbf',sparse=0,seed=seed,weights=0,cap=10000)
 for classes,sparse,cap in itertools.product([2,3],[0,1],[1,3]):
  yield dict(n=29,classes=classes,kernel='rbf',sparse=sparse,seed=17,weights=1,cap=cap)

def arrays(c):
 rng=np.random.RandomState(831);n=c['n'];k=c['classes'];x=rng.normal(size=(n,3));x[abs(x)<.4]=0
 y=np.resize(np.array([2,5,9,13])[:k],n);query=rng.normal(size=(9,3));query[abs(query)<.4]=0
 w=np.ones(n)
 if c['weights']:w=1+np.arange(n)%3;w=w.astype(float)
 if c['weights']==2 and n>7:w[4::7]=0
 cw=1+np.arange(k)/3
 if c['kernel']=='precomputed':query=query@x.T;x=x@x.T
 return x,y,query,w,cw

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--scale-gamma',action='store_true');a=ap.parse_args()
 import sklearn.svm._base as base
 import sklearn.svm._libsvm as libsvm
 import sklearn.svm._libsvm_sparse as sparse_libsvm
 root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 files=[Path(__file__),a.executable,root/'src/sklearn_svm.f90',root/'src/sklearn_svm_probability.f90',root/'app/reference_svc_probability_driver.f90',Path(base.__file__),Path(libsvm.__file__),Path(sparse_libsvm.__file__)]
 source=Path(sklearn.__file__).parent/'svm/src'
 files += [source/'libsvm/svm.cpp',source/'newrand/newrand.h']
 frozen={str(p.resolve()):sha(p) for p in files};configs=list(fixtures());records=[];encoded=[]
 for i,c in enumerate(configs):
  x,y,q,w,cw=arrays(c);balance=c['weights'];weights='balanced' if balance==1 else dict(zip(np.unique(y),cw)) if balance==2 else None
  model=SVC(C=1.3,kernel=c['kernel'],gamma='scale' if a.scale_gamma else .4,probability=True,random_state=c['seed'],tol=1e-6,max_iter=c['cap'],class_weight=weights)
  xx=sp.csr_matrix(x) if c['sparse'] else x;qq=sp.csr_matrix(q) if c['sparse'] else q
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');model.fit(xx,y,sample_weight=w)
  expected=dict(gamma=float(model._gamma),a=model.probA_.tolist(),b=model.probB_.tolist(),proba=model.predict_proba(qq).tolist(),log_proba=model.predict_log_proba(qq).tolist(),decision=model.decision_function(qq).reshape(len(q),-1).tolist(),prediction=model.predict(qq).tolist(),status=int(model.fit_status_),iterations=int(max(model.n_iter_)))
  records.append(dict(case=i,config=c,source=expected,differences=[]))
  header=f"{len(x)} {x.shape[1]} {len(q)} {c['classes']} {c['seed']} {c['sparse']} {balance} {c['cap']} {c['kernel']} {-1 if a.scale_gamma else .4} 1.3 1e-6\n"
  encoded.append(header+''.join(' '.join(format(v,'.17g') for v in arr.ravel(order='F'))+'\n' for arr in [x,y,w,cw,q]))
 with tempfile.TemporaryDirectory(prefix='fsklearn-svc-probability-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt';inp.write_text(str(len(configs))+'\n'+''.join(encoded))
  p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
  assert p.returncode==0,(p.stdout,p.stderr);lines=out.read_text().splitlines();assert len(lines)==7*len(configs)
  for record in records:
   i=record['case'];c=record['config'];k=c['classes'];block=lines[7*i:7*i+7];header_values=block[0].split();ident,status,iterations=map(int,header_values[:3]);assert ident==i+1
   native=dict(status=status,iterations=iterations,gamma=float(header_values[3]))
   for name,line,shape in zip(['a','b','proba','log_proba','decision','prediction'],block[1:],[(k*(k-1)//2,),(k*(k-1)//2,),(9,k),(9,k),(9,1 if k==2 else k),(9,)]):
    native[name]=np.fromstring(line,sep=' ').reshape(shape,order='F').tolist()
   record['native']=native
   for name,expected in record['source'].items():
    exact=name in ['prediction','status','iterations','gamma']
    if not (np.array_equal(native[name],expected) if exact else np.allclose(native[name],expected,rtol=3e-8,atol=3e-8)):
     record['differences'].append(name)
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 result=dict(scale_gamma=a.scale_gamma,configurations=len(records),failures=failures,records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),rtol=3e-8,atol=3e-8)
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print('SVC probability',len(records),'cases; failures',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
