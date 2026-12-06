"""Persistent SVC/NuSVC class weights, Source edge behavior and fitted metadata."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.sparse as sp,sklearn
from sklearn.svm import SVC,NuSVC


def arrays(c):
 rng=np.random.RandomState(43);pattern=[11,-7,-7] if c['k']==2 else [11,-7,-7,-7,4,19]
 labels=np.resize(np.array(pattern),36);classes=np.unique(labels)
 centers=rng.normal(size=(c['k'],3));x=rng.normal(scale=.5,size=(36,3))+centers[np.searchsorted(classes,labels)]
 x[::3,2]=0;query=rng.normal(size=(7,3));target=np.sin(x[:,0])+x[:,1]*.3;weights=1+np.arange(36)%2/10;weights[0]=0
 if c['storage']==2:
  gram=kernel(0)(x,x);qgram=kernel(0)(query,x);x,query=gram,qgram
 return x,labels,target,weights,query


def kernel(kind):
 def matrix(a,b):
  if sp.issparse(a):a=a.toarray()
  if sp.issparse(b):b=b.toarray()
  if kind in [0,2]:
   gram=np.exp(-.4*np.sum((a[:,None,:]-b[None,:,:])**2,axis=2))
   if kind==2:gram=gram+.01*(a.sum(axis=1)[:,None]-b.sum(axis=1)[None,:])
   return gram
  return (.2*np.sum(a[:,None,:]*b[None,:,:],axis=2)+.7)**2
 return matrix


def mapping(c,classes):
 mode=c['cw_mode']
 if mode==0:return None
 if mode==1:return 'balanced'
 values=np.array([1+.3*(i+1) for i in range(len(classes))])
 if mode==3:return {classes[0]:2.3}
 if mode==4:return dict(zip([*classes,99],[*values,17.]))
 if mode==5:return {99:2.}
 if mode==6:values[:]=0
 if mode==7:values[:]=1;values[0]=0
 if mode==8:values[:]=-1
 if mode==9:values[:]=1;values[0]=-1
 if mode==10:values[:]=1;values[0]=np.nan
 if mode==11:values[:]=1;values[0]=np.inf
 if mode==12:return {}
 if mode==13:return {classes[0]:2.,99:3.}
 if mode==14:values[:]=np.nan
 if mode==15:values[:]=np.inf
 if mode==16:values[:]=1;values[0]=np.nan;values[1]=np.inf
 return dict(zip(classes,values))


def encode(c):
 x,y,target,w,query=arrays(c);keys=['family','limit','storage','weighted','shrinking','probability','k','shape','kind','cw_mode']
 return f'{len(x)} {x.shape[1]} {len(query)} '+' '.join(str(c[k]) for k in keys)+'\n'+''.join(' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in [x,y,target,w,query])


def oracle(c):
 x,y,target,w,query=arrays(c);xx=sp.csr_matrix(x) if c['storage'] in [1,4] else x;qq=sp.csr_matrix(query) if c['storage'] in [1,4] else query
 options=dict(kernel='precomputed' if c['storage']==2 else kernel(0) if c['storage']>=3 else 'rbf',gamma=.4,class_weight=mapping(c,np.unique(y)),tol=1e-6,max_iter=c['limit'],shrinking=bool(c['shrinking']),
              probability=bool(c['probability']),random_state=17,decision_function_shape='ovo' if c['shape'] else 'ovr')
 model=SVC(C=1.3,**options) if c['family']==0 else NuSVC(nu=.2,**options)
 model.fit(xx,y,**(dict(sample_weight=w) if c['weighted'] else {}))
 pred=model.predict(qq);decision=model.decision_function(qq).reshape(7,-1)
 prob=model.predict_proba(qq) if c['probability'] else np.zeros((7,c['k']))
 logprob=model.predict_log_proba(qq) if c['probability'] else prob
 if c['storage']>=2:assert model._gamma==0 and model.support_vectors_.shape==(0,0)
 dual=model.dual_coef_.toarray() if sp.issparse(model.dual_coef_) else model.dual_coef_
 return dict(classes=model.classes_.tolist(),support=model.support_.tolist(),dual=dual.tolist(),
             intercept=model.intercept_.tolist(),iterations=np.atleast_1d(model.n_iter_).tolist(),prediction=pred.tolist(),
             decision=decision.tolist(),probability=prob.tolist(),log_probability=logprob.tolist(),
             probA=model.probA_.tolist(),probB=model.probB_.tolist(),class_weight=model.class_weight_.tolist(),
             meta=[model._gamma,x.shape[1],model.fit_status_,int(model.fit_status_==0),model.score(qq,y[:7],sample_weight=np.arange(1,8))])


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();root=Path(__file__).resolve().parents[1]
 import sklearn.svm._base,sklearn.svm._classes,sklearn.svm._libsvm
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 files=[Path(__file__),a.executable,root/'app/reference_svm_class_weight_driver.f90',
        root/'src/sklearn_svm.f90',root/'src/sklearn_nu_classification.f90',root/'src/sklearn_class_weight.f90',
        *[Path(m.__file__) for m in [sklearn.svm._base,sklearn.svm._classes,sklearn.svm._libsvm]]]
 frozen={str(p.resolve()):sha(p) for p in files};records=[]
 accepted=[];rejected=[]
 for family,storage,weighted,shrinking,k,probability,cw_mode in itertools.product(range(2),range(5),range(2),range(2),[2,4],range(2),range(17)):
  if cw_mode in [5,13] and (weighted!=0 or shrinking!=1 or probability!=0):continue
  for limit in ([0,1,20] if family==0 and cw_mode in [7,9,10,11,14,15,16] else [-1,0,20]):
   if cw_mode in [5,13] and limit!=20:continue
   c=dict(family=family,storage=storage,weighted=weighted,shrinking=shrinking,k=k,probability=probability,kind=0,limit=limit,shape=shrinking,cw_mode=cw_mode)
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');error=None
    try:expected=oracle(c)
    except ValueError as e:expected=None;error=type(e).__name__+': '+str(e)
   record=dict(config=c,source=expected,source_error=error,differences=[]);records.append(record)
   (accepted if expected is not None else rejected).append(record)
 a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(dict(records=records,inputs_sha256=frozen),indent=2)+'\n')
 with tempfile.TemporaryDirectory(prefix='fsklearn-svm-class-weight-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt';inp.write_text(str(len(accepted))+'\n'+''.join(encode(r['config']) for r in accepted))
  p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
  if p.returncode:
   completed=len(out.read_text().splitlines())//14 if out.exists() else 0
   a.report.with_name(a.report.stem+'_batch_failure.json').write_text(json.dumps(dict(completed=completed,record=accepted[completed],stdout=p.stdout,stderr=p.stderr),indent=2)+'\n')
  assert p.returncode==0,(p.stdout,p.stderr);lines=out.read_text().splitlines();assert len(lines)==14*len(accepted)
  for i,r in enumerate(accepted):
   block=lines[14*i:14*i+14];ident,k,ns,nd,nb,ni,ncol=map(int,block[0].split());assert ident==i+1
   ncal=nb if r['config']['probability'] else 0
   shapes=[(k,),(ns,),(nd,ns),(nb,),(ni,),(7,),(7,ncol),(7,k),(7,k),(ncal,),(ncal,),(k,),(5,)]
   keys=['classes','support','dual','intercept','iterations','prediction','decision','probability','log_probability','probA','probB','class_weight','meta']
   native={key:np.fromstring(line,sep=' ').reshape(shape,order='F') for key,line,shape in zip(keys,block[1:],shapes)}
   native['support']-=1;r['native']={key:value.tolist() for key,value in native.items()}
   for key,wanted in r['source'].items():
    exact=key in ['classes','support','iterations','prediction']
    if key=='meta':passed=np.array_equal(native[key][:4],wanted[:4]) and np.isclose(native[key][4],wanted[4],atol=3e-6,rtol=3e-6)
    else:
     tolerance=3e-8 if key in ['probability','log_probability','probA','probB'] else 3e-6
     passed=np.array_equal(native[key],wanted) if exact else np.asarray(native[key]).shape==np.asarray(wanted).shape and np.allclose(native[key],wanted,rtol=tolerance,atol=tolerance,equal_nan=True)
    if not passed:r['differences'].append(key)
  for r in rejected:
   inp.write_text('1\n'+encode(r['config']));p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
   r.update(native_returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
   if not(p.returncode and 'fscikit-learn:' in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])):r['differences'].append('rejection')
 assert frozen=={p:sha(p) for p in frozen};failures=[i for i,r in enumerate(records) if r['differences']]
 a.report.write_text(json.dumps(dict(configurations=len(records),accepted=len(accepted),rejected=len(rejected),failures=failures,records=records,inputs_sha256=frozen,
       versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),rtol=3e-6,atol=3e-6,probability_rtol=3e-8,probability_atol=3e-8),indent=2)+'\n')
 print('SVM class weights:',len(records),'configurations;',len(accepted),'accepted;',len(rejected),'rejected; failures',failures,flush=True);raise SystemExit(bool(failures))


if __name__=='__main__':main()
