"""CalibratedClassifierCV storage/fold/score contracts against sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.sparse as sp,sklearn
from sklearn.svm import SVC,NuSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB,BernoulliNB,ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.calibration import CalibratedClassifierCV


def fixtures():
 for k,family,method,ensemble,prefit,weighted,storage in itertools.product([2,3,4],range(7),range(2),range(2),range(2),range(2),range(3)):
  yield dict(k=k,family=family,method=method,ensemble=ensemble,prefit=prefit,weighted=weighted,storage=storage,pairwise=0,shape=(method+weighted)%2 if family<2 else 0,trained=(method+ensemble)%2)
 for k,family,method,ensemble,prefit,weighted,storage in itertools.product([2,4],[0,1,6],range(2),range(2),range(2),range(2),range(2)):
  yield dict(k=k,family=family,method=method,ensemble=ensemble,prefit=prefit,weighted=weighted,storage=storage,pairwise=1,shape=0,trained=(method+ensemble)%2)


def arrays(c):
 rng=np.random.RandomState(43);y=np.resize(np.array([11,-7,4,19])[:c['k']],48)
 x=np.abs(rng.normal(size=(48,4)));x[:,0]+=np.searchsorted(np.sort(np.unique(y)),y);x[::3,3]=0
 q=np.abs(rng.normal(size=(7,4)));truth=np.resize(np.sort(np.unique(y)),7);w=1+(np.arange(48)%2)/10;w[0]=0;qw=np.arange(1,8,dtype=float)
 if c['pairwise']:
  if c['family']==6:
   train=np.sqrt(np.sum((x[:,None,:]-x[None,:,:])**2,axis=2));query=np.sqrt(np.sum((q[:,None,:]-x[None,:,:])**2,axis=2))
  else:train=x@x.T;query=q@x.T
  x,q=train,query
 return x,y,q,w,truth,qw


def stored(x,kind):
 if kind==0:return x.copy()
 s=sp.csr_matrix(x)
 if kind==1:return s
 data=[];indices=[];indptr=[0]
 for row in range(s.shape[0]):
  for j in range(s.indptr[row+1]-1,s.indptr[row]-1,-1):
   data.extend([.25*s.data[j],.75*s.data[j]]);indices.extend([s.indices[j]]*2)
  data.append(0.);indices.append(s.shape[1]-1);indptr.append(len(data))
 return sp.csr_matrix((data,indices,indptr),shape=s.shape)


def estimator(c):
 options=dict(kernel='precomputed' if c['pairwise'] else 'rbf',gamma=.4,tol=1e-6,random_state=17,max_iter=10000,decision_function_shape='ovo' if c['shape'] else 'ovr')
 return [lambda:SVC(C=1.3,**options),lambda:NuSVC(nu=.1,**options),lambda:LogisticRegression(C=.7,solver='newton-cg',max_iter=1000,tol=1e-10,warm_start=True),MultinomialNB,BernoulliNB,ComplementNB,lambda:KNeighborsClassifier(n_neighbors=3,weights='distance',algorithm='brute',metric='precomputed' if c['pairwise'] else 'minkowski')][c['family']]()


def oracle(c):
 x,y,q,w,truth,qw=arrays(c);x=stored(x,c['storage']);q=stored(q,c['storage']);base=estimator(c)
 fit_weight=dict(sample_weight=w) if c['weighted'] and c['family']!=6 else {}
 fitted=bool(c['prefit'] or c['trained'])
 response=lambda:base.decision_function(q) if hasattr(base,'decision_function') else base.predict_proba(q)
 if fitted:base.fit(x,y,**fit_weight);before=response().copy()
 model=CalibratedClassifierCV(base,cv='prefit' if c['prefit'] else 3,method='isotonic' if c['method'] else 'sigmoid',ensemble=bool(c['ensemble'])).fit(x,y,**(dict(sample_weight=w) if c['weighted'] else {}))
 result=dict(classes=model.classes_.tolist(),prediction=model.predict(q).tolist(),proba=model.predict_proba(q).tolist(),score=float(model.score(q,truth,sample_weight=qw)),pairs=len(model.calibrated_classifiers_),maps=len(model.calibrated_classifiers_[0].calibrators),prototype_unchanged=not hasattr(base,'classes_') if not fitted else np.array_equal(before.view(np.uint64),response().view(np.uint64)))
 return result


def encode(c):
 x,y,q,w,truth,qw=arrays(c)
 keys=['family','method','ensemble','prefit','weighted','trained','storage','pairwise','shape']
 return f'{len(x)} {x.shape[1]} {len(q)} '+' '.join(str(c[k]) for k in keys)+'\n'+''.join(' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in [x,y,w,q,truth,qw])


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 import sklearn.calibration,sklearn.model_selection._validation,sklearn.utils.metaestimators,sklearn.utils._response
 import sklearn.naive_bayes,sklearn.svm._base,sklearn.svm._libsvm,sklearn.linear_model._logistic,sklearn.neighbors._classification
 import sklearn._loss.loss,sklearn._loss._loss,scipy.optimize._lbfgsb,scipy.optimize._lbfgsb_py,numpy._core._multiarray_umath
 modules=[sklearn.calibration,sklearn.model_selection._validation,sklearn.utils.metaestimators,sklearn.utils._response,sklearn.naive_bayes,sklearn.svm._base,sklearn.svm._libsvm,sklearn.linear_model._logistic,sklearn.neighbors._classification,sklearn._loss.loss,sklearn._loss._loss,scipy.optimize._lbfgsb,scipy.optimize._lbfgsb_py,numpy._core._multiarray_umath]
 files=[Path(__file__),a.executable,root/'src/sklearn_calibrated_classifier.f90',root/'app/reference_calibration_csr_driver.f90',*[Path(m.__file__) for m in modules]]
 frozen={str(p.resolve()):sha(p) for p in files};records=[];accepted=[];rejected=[]
 for number,c in enumerate(fixtures()):
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');error=None
   try:expected=oracle(c)
   except (ValueError,TypeError,AttributeError) as e:error=type(e).__name__+': '+str(e);expected=None
  record=dict(case=number,config=c,source=expected,source_error=error,differences=[]);records.append(record);(accepted if error is None else rejected).append(record)
 with tempfile.TemporaryDirectory(prefix='fsklearn-calibration-csr-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt';inp.write_text(str(len(accepted))+'\n'+''.join(encode(r['config']) for r in accepted))
  p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
  if p.returncode:
   complete=len(out.read_text().splitlines())//5 if out.exists() else 0
   a.report.with_name(a.report.stem+'_batch_failure.json').write_text(json.dumps(dict(completed=complete,case=accepted[complete],stdout=p.stdout,stderr=p.stderr),indent=2)+'\n')
  assert p.returncode==0,(p.stdout,p.stderr)
  lines=out.read_text().splitlines();assert len(lines)==5*len(accepted)
  for i,r in enumerate(accepted):
   block=lines[5*i:5*i+5];ident,unchanged,k,pairs,maps=map(int,block[0].split());assert ident==i+1
   native=dict(classes=np.fromstring(block[1],sep=' ').tolist(),prediction=np.fromstring(block[2],sep=' ').tolist(),proba=np.fromstring(block[3],sep=' ').reshape((7,k),order='F').tolist(),score=float(block[4]),pairs=pairs,maps=maps,prototype_unchanged=unchanged==1);r['native']=native
   for key,wanted in r['source'].items():
    exact=key!='proba'
    if not(np.array_equal(native[key],wanted) if exact else np.allclose(native[key],wanted,rtol=3e-6,atol=3e-6,equal_nan=True)):r['differences'].append(key)
  for r in rejected:
   inp.write_text('1\n'+encode(r['config']));p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
   r.update(native_returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
   if not(p.returncode and 'fscikit-learn:' in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])):r['differences'].append('rejection')
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 certificates=[]
 for r in accepted:
  if not r['differences'] or not set(r['differences'])<={'prediction','score'}:continue
  source=np.asarray(r['source']['proba']);native=np.asarray(r['native']['proba'])
  if not(np.isfinite(source).all() and np.isfinite(native).all()):continue
  rows=np.flatnonzero(np.asarray(r['source']['prediction'])!=r['native']['prediction'])
  bound=8*np.finfo(float).eps
  error=float(np.max(np.abs(native-source)))
  source_margin=float(np.max(np.sort(source[rows],axis=1)[:,-1]-np.sort(source[rows],axis=1)[:,-2]))
  native_margin=float(np.max(np.sort(native[rows],axis=1)[:,-1]-np.sort(native[rows],axis=1)[:,-2]))
  x,y,q,w,truth,qw=arrays(r['config'])
  score=float(np.sum(qw*(np.asarray(r['native']['prediction'])==truth))/np.sum(qw))
  if max(error,source_margin,native_margin)<=bound and r['native']['score']==score:
   certificates.append(dict(case=r['case'],changed_rows=rows.tolist(),probability_error=error,source_margin=source_margin,native_margin=native_margin,bound=bound,weighted_score_matches_native_labels=True))
 # Certificates explain finite arithmetic sensitivity; exact-label failures remain failures.
 a.report.write_text(json.dumps(dict(configurations=len(records),accepted=len(accepted),rejected=len(rejected),failures=failures,strict_parity=not failures,label_gap_certificates=certificates,records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),rtol=3e-6,atol=3e-6),indent=2)+'\n')
 print('CSR calibration:',len(records),'cases;',len(accepted),'accepted;',len(rejected),'rejected; failures',failures,flush=True);raise SystemExit(bool(failures))


if __name__=='__main__':main()
