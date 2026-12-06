"""Kernel-classifier composition against sklearn 1.6.1 public wrappers."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.sparse as sp,sklearn
from sklearn.svm import SVC,NuSVC
from sklearn.ensemble import VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.multiclass import OneVsRestClassifier,OneVsOneClassifier,OutputCodeClassifier
from sklearn.model_selection import GridSearchCV

def fixtures():
 for k,family,kind,weighted,trained in itertools.product([2,3,4],range(2),[0,1],range(2),range(2)):
  yield dict(k=k,family=family,kind=kind,weighted=weighted,trained=trained,method=0,ensemble=1,prefit=0,shape=0,probability=1,sparse=0)
 for k,family,weighted,method,ensemble,prefit,shape,probability in itertools.product([2,3,4],range(2),range(2),range(2),range(2),range(2),range(2),range(2)):
  yield dict(k=k,family=family,kind=2,weighted=weighted,trained=(method+shape)%2,method=method,ensemble=ensemble,prefit=prefit,shape=shape,probability=probability,sparse=0)
 for k,family,kind,weighted,sparse,probability in itertools.product([2,3,4],range(2),[3,4,5],range(2),range(2),range(2)):
  yield dict(k=k,family=family,kind=kind,weighted=weighted,trained=1,method=0,ensemble=1,prefit=0,shape=0,probability=probability,sparse=sparse)
 for k,family,weighted,trained in itertools.product([2,3,4],range(2),range(2),range(2)):
  yield dict(k=k,family=family,kind=6,weighted=weighted,trained=trained,method=0,ensemble=1,prefit=0,shape=0,probability=1,sparse=0)

def arrays(c):
 rng=np.random.RandomState(43);y=np.resize(np.array([11,-7,4,19])[:c['k']],48);centers=rng.normal(size=(c['k'],3))
 x=rng.normal(scale=.7,size=(48,3))+centers[np.searchsorted(np.sort(np.unique(y)),y)];q=rng.normal(size=(7,3));w=1+(np.arange(48)%2)/10
 w[0]=0
 return x,y,q,w

def base(c,second=False):
 options=dict(kernel='rbf',gamma='scale' if c['kind']==6 else .4,probability=bool(c['probability']),random_state=29 if second else 17,tol=1e-6,max_iter=10000,decision_function_shape='ovo' if c['shape'] else 'ovr',break_ties=bool(c['kind']==2 and c['shape']))
 return NuSVC(nu=.1 if second else .15,**options) if c['family']==0 else SVC(C=.7 if second else 1.3,**options)

def oracle(c):
 x,y,q,w=arrays(c);prototype=base(c);weights=dict(sample_weight=w) if c['weighted'] else {};fitted=bool(c['trained'] or c['prefit'])
 if fitted:prototype.fit(x,y,**weights)
 if fitted:before=prototype.predict_proba(q) if c['probability'] else prototype.decision_function(q)
 p=np.zeros((len(q),c['k']));kind=c['kind']
 if kind in [0,1]:
  model=VotingClassifier([('a',prototype),('b',base(c,True))],voting='soft' if kind else 'hard',weights=[1.,2.]).fit(x,y,**weights);aux=model.transform(q).ravel(order='F')
  if kind:p=model.predict_proba(q)
 elif kind==2:
  model=CalibratedClassifierCV(prototype,method='isotonic' if c['method'] else 'sigmoid',ensemble=bool(c['ensemble']),cv='prefit' if c['prefit'] else 3).fit(x,y,**weights)
  p=model.predict_proba(q);aux=np.array([len(model.calibrated_classifiers_),len(model.calibrated_classifiers_[0].calibrators)])
 elif kind in [3,4,5]:
  xx=sp.csr_matrix(x) if c['sparse'] else x;qq=sp.csr_matrix(q) if c['sparse'] else q
  if c['weighted']:
   with sklearn.config_context(enable_metadata_routing=True):
    prototype.set_fit_request(sample_weight=True)
    model=[OneVsRestClassifier,OneVsOneClassifier,OutputCodeClassifier][kind-3](prototype,**(dict(code_size=1.5,random_state=7) if kind==5 else {})).fit(xx,y,sample_weight=w)
  else:model=[OneVsRestClassifier,OneVsOneClassifier,OutputCodeClassifier][kind-3](prototype,**(dict(code_size=1.5,random_state=7) if kind==5 else {})).fit(xx,y)
  if kind==3 and c['probability']:p=model.predict_proba(qq)
  aux=model.code_book_.ravel(order='F') if kind==5 else model.decision_function(qq).reshape(len(q),-1).ravel(order='F')
  prediction=model.predict(qq)
 elif kind==6:
  grid=dict(gamma=['auto','scale'],nu=[.1,.25]) if c['family']==0 else dict(C=[.7,1.3],gamma=['auto','scale'])
  model=GridSearchCV(prototype,grid,cv=3,scoring='accuracy').fit(x,y,**weights);p=model.predict_proba(q)
  aux=np.r_[model.best_index_,model.best_score_,model.cv_results_['mean_test_score'],model.cv_results_['std_test_score'],model.cv_results_['rank_test_score']]
 if kind not in [3,4,5]:prediction=model.predict(q)
 unchanged=not hasattr(prototype,'classes_') if not fitted else np.array_equal(before,prototype.predict_proba(q) if c['probability'] else prototype.decision_function(q))
 return dict(classes=model.classes_.tolist(),prediction=prediction.tolist(),proba=p.tolist(),aux=aux.tolist(),prototype_unchanged=unchanged)

def encode(c):
 x,y,q,w=arrays(c);keys=['k','kind','family','weighted','method','ensemble','prefit','shape','probability','trained','sparse']
 return f'{len(x)} {len(q)} '+' '.join(str(c[k]) for k in keys)+'\n'+''.join(' '.join(format(v,'.17g') for v in arr.ravel(order='F'))+'\n' for arr in [x,y,w,q])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 import sklearn.calibration as calibration
 import sklearn.multiclass as multiclass
 import sklearn.ensemble._voting as voting
 import sklearn.model_selection._search as search
 import sklearn.svm._base as svm
 import sklearn.svm._libsvm as backend
 files=[Path(__file__),a.executable,root/'app/reference_nusvc_composition_driver.f90',*[root/'src'/(n+'.f90') for n in ['sklearn_isotonic','sklearn_nu_classification','sklearn_base_dispatch','sklearn_search_adapters','sklearn_calibrated_classifier','sklearn_multiclass','sklearn_voting']],*[Path(m.__file__) for m in [calibration,multiclass,voting,search,svm,backend]]]
 frozen={str(p.resolve()):sha(p) for p in files};records=[];accepted=[];rejected=[]
 for number,c in enumerate(fixtures()):
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');error=None
   try:expected=oracle(c)
   except (ValueError,TypeError,AttributeError) as e:error=type(e).__name__+': '+str(e);expected=None
  record=dict(case=number,config=c,source=expected,source_error=error,differences=[]);records.append(record);(accepted if error is None else rejected).append(record)
 with tempfile.TemporaryDirectory(prefix='fsklearn-nusvc-composition-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt';inp.write_text(str(len(accepted))+'\n'+''.join(encode(r['config']) for r in accepted))
  p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
  if p.returncode:
   completed=len(out.read_text().splitlines())//5 if out.exists() else 0
   a.report.with_name(a.report.stem+'_batch_failure.json').write_text(json.dumps(dict(completed=completed,case=accepted[completed],stdout=p.stdout,stderr=p.stderr),indent=2)+'\n')
  assert p.returncode==0,(p.stdout,p.stderr);lines=out.read_text().splitlines();assert len(lines)==5*len(accepted)
  for i,record in enumerate(accepted):
   block=lines[5*i:5*i+5];ident,unchanged,naux=map(int,block[0].split());assert ident==i+1;k=record['config']['k'];native={}
   for name,line,shape in zip(['classes','prediction','proba','aux'],block[1:],[(k,),(7,),(7,k),(naux,)]):native[name]=np.fromstring(line,sep=' ').reshape(shape,order='F').tolist()
   native['prototype_unchanged']=unchanged==1;record['native']=native
   for name,wanted in record['source'].items():
    exact=name in ['classes','prediction','prototype_unchanged'];tol=3e-6 if record['config']['kind']==2 else 3e-8
    if not(np.array_equal(native[name],wanted) if exact else np.allclose(native[name],wanted,rtol=tol,atol=tol)):record['differences'].append(name)
  for record in rejected:
   inp.write_text('1\n'+encode(record['config']));p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);record.update(native_returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
   if not(p.returncode and 'fscikit-learn:' in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])):record['differences'].append('rejection')
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 result=dict(configurations=len(records),accepted=len(accepted),rejected=len(rejected),failures=failures,records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),calibration_tolerance=3e-6,other_tolerance=3e-8)
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print('Kernel classifier composition',len(records),'cases; failures',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
