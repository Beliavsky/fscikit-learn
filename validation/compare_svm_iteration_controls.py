"""Kernel SVM -1/zero/positive iteration budgets and stopping-boundary metadata."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.sparse as sp,sklearn
from sklearn.svm import SVC,NuSVC,SVR,NuSVR,OneClassSVM


def configurations():
 for family,storage,weighted,shrinking in itertools.product(range(5),range(3),range(2),range(2)):
  for k,probability in (itertools.product([2,4],range(2)) if family<2 else [(0,0)]):
   base=dict(family=family,storage=storage,weighted=weighted,shrinking=shrinking,k=k,probability=probability,shape=shrinking if family<2 else 0)
   for limit in [-2,-1,0,1,3,11]:yield dict(**base,limit=limit,boundary=False)
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');model,_,_,_=fit(dict(**base,limit=-1))
   count=int(np.max(np.atleast_1d(model.n_iter_)))
   for limit in [count,count+1]:yield dict(**base,limit=limit,boundary=True)


def arrays(c):
 rng=np.random.RandomState(43);k=max(2,c['k']);labels=np.resize(np.array([11,-7,4,19])[:k],24)
 centers=rng.normal(size=(k,3));x=rng.normal(scale=.5,size=(24,3))+centers[np.searchsorted(np.sort(np.unique(labels)),labels)]
 x[::3,2]=0;query=rng.normal(size=(7,3));target=np.sin(x[:,0])+x[:,1]*.3;weights=1+np.arange(24)%2/10;weights[0]=0
 if c['storage']==2:
  gram=np.exp(-.4*np.sum((x[:,None,:]-x[None,:,:])**2,axis=2));qgram=np.exp(-.4*np.sum((query[:,None,:]-x[None,:,:])**2,axis=2));x,query=gram,qgram
 return x,labels,target,weights,query


def fit(c):
 x,labels,target,w,query=arrays(c);xx=sp.csr_matrix(x) if c['storage']==1 else x;qq=sp.csr_matrix(query) if c['storage']==1 else query
 options=dict(kernel='precomputed' if c['storage']==2 else 'rbf',gamma=.4,tol=1e-6,max_iter=c['limit'],shrinking=bool(c['shrinking']))
 if c['family']<2:
  options.update(probability=bool(c['probability']),random_state=17,decision_function_shape='ovo' if c['shape'] else 'ovr')
  model=SVC(C=1.3,**options) if c['family']==0 else NuSVC(nu=.2,**options)
 elif c['family']==2:model=SVR(C=1.3,epsilon=.1,**options)
 elif c['family']==3:model=NuSVR(C=1.3,nu=.2,**options)
 else:model=OneClassSVM(nu=.2,**options)
 kwargs=dict(sample_weight=w) if c['weighted'] else {}
 if c['family']==4:model.fit(xx,**kwargs)
 else:model.fit(xx,labels if c['family']<2 else target,**kwargs)
 return model,xx,qq,kwargs


def oracle(c):
 model,x,query,weights=fit(c);k=c['k'];prediction=model.predict(query)
 decision=(model.decision_function(query) if c['family'] not in [2,3] else prediction).reshape(len(prediction),-1)
 prob=model.predict_proba(query) if c['family']<2 and c['probability'] else np.zeros((len(prediction),max(1,k)))
 dual=model.dual_coef_.toarray() if sp.issparse(model.dual_coef_) else model.dual_coef_
 return dict(classes=model.classes_.tolist() if c['family']<2 else [],support=model.support_.tolist(),dual=dual.tolist(),intercept=model.intercept_.tolist(),iterations=np.atleast_1d(model.n_iter_).tolist(),prediction=prediction.tolist(),decision=decision.tolist(),probability=prob.tolist(),meta=[model._gamma,model.n_features_in_,model.fit_status_,int(model.fit_status_==0)])


def encode(c):
 x,y,target,w,query=arrays(c);keys=['family','limit','storage','weighted','shrinking','probability','k','shape']
 return f'{len(x)} {x.shape[1]} {len(query)} '+' '.join(str(c[k]) for k in keys)+'\n'+''.join(' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in [x,y,target,w,query])


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();root=Path(__file__).resolve().parents[1]
 import sklearn.svm._base,sklearn.svm._classes,sklearn.svm._libsvm,sklearn.svm._libsvm_sparse
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 modules=[sklearn.svm._base,sklearn.svm._classes,sklearn.svm._libsvm,sklearn.svm._libsvm_sparse]
 files=[Path(__file__),a.executable,root/'app/reference_svm_iteration_driver.f90',*[root/'src'/(name+'.f90') for name in ['sklearn_svm','sklearn_nu_classification','sklearn_kernel_svm','sklearn_libsvm_solver']],*[Path(m.__file__) for m in modules]]
 frozen={str(p.resolve()):sha(p) for p in files};records=[];accepted=[];rejected=[]
 for i,c in enumerate(configurations()):
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');error=None
   try:expected=oracle(c)
   except (ValueError,TypeError,AttributeError) as e:expected=None;error=type(e).__name__+': '+str(e)
  record=dict(case=i,config=c,source=expected,source_error=error,differences=[]);records.append(record);(accepted if expected is not None else rejected).append(record)
 with tempfile.TemporaryDirectory(prefix='fsklearn-svm-iterations-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt';inp.write_text(str(len(accepted))+'\n'+''.join(encode(r['config']) for r in accepted))
  p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
  if p.returncode:
   completed=len(out.read_text().splitlines())//10 if out.exists() else 0
   a.report.with_name(a.report.stem+'_batch_failure.json').write_text(json.dumps(dict(completed=completed,case=accepted[completed],stdout=p.stdout,stderr=p.stderr),indent=2)+'\n')
  assert p.returncode==0,(p.stdout,p.stderr);lines=out.read_text().splitlines();assert len(lines)==10*len(accepted)
  for i,r in enumerate(accepted):
   block=lines[10*i:10*i+10];ident,k,ns,nd,nb,ni,ncol=map(int,block[0].split());assert ident==i+1
   native={};shapes=[(k,),(ns,),(nd,ns),(nb,),(ni,),(7,),(7,ncol),(7,max(1,k)),(4,)]
   for key,line,shape in zip(['classes','support','dual','intercept','iterations','prediction','decision','probability','meta'],block[1:],shapes):native[key]=np.fromstring(line,sep=' ').reshape(shape,order='F')
   native['support']-=1;r['native']={key:value.tolist() for key,value in native.items()}
   for key,wanted in r['source'].items():
    exact=key in ['classes','support','iterations','meta'] or key=='prediction' and r['config']['family'] not in [2,3]
    if not(np.array_equal(native[key],wanted) if exact else np.asarray(native[key]).shape==np.asarray(wanted).shape and np.allclose(native[key],wanted,rtol=3e-6,atol=3e-6,equal_nan=True)):r['differences'].append(key)
  for r in rejected:
   inp.write_text('1\n'+encode(r['config']));p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
   r.update(native_returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
   if not(p.returncode and 'fscikit-learn:' in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])):r['differences'].append('rejection')
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 a.report.write_text(json.dumps(dict(configurations=len(records),accepted=len(accepted),rejected=len(rejected),failures=failures,records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),rtol=3e-6,atol=3e-6),indent=2)+'\n')
 print('SVM iteration controls',len(records),'cases;',len(accepted),'accepted;',len(rejected),'rejected; failures',failures,flush=True);raise SystemExit(bool(failures))


if __name__=='__main__':main()
