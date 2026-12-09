"""Mixture Pipeline/FrozenEstimator likelihood and training-code contracts."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.base import is_classifier,is_regressor
from sklearn.mixture import GaussianMixture,BayesianGaussianMixture
from sklearn.preprocessing import StandardScaler,FunctionTransformer
from sklearn.decomposition import NMF
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
COVS=['full','tied','diag','spherical']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def arrays(c):
 rng=np.random.RandomState(1450+c['seed']);x=rng.uniform(.05,2.,size=(48,3));q=rng.uniform(.05,2.,size=(5,3))
 for a in [x,q]:a[:,2]+=.8*a[:,0]
 return x,q

def build(c,x):
 kind,mode=c['kind'],c['mode'];cov=COVS[c['cov']]
 density=(GaussianMixture if kind==0 else BayesianGaussianMixture)(n_components=2,max_iter=4,random_state=c['seed'],covariance_type=cov,reg_covar=1.e-3)
 scale=lambda:StandardScaler(with_mean=False)
 if mode in [1,5,8,9]:
  inner=build(dict(c,mode=0 if mode in [1,9]else 4 if mode==5 else 6),x)[0]
  if mode>=8:
   inner.fit(.7*x+.4);return Pipeline([('inner',FrozenEstimator(inner))]),inner,.7*x+.4
  return Pipeline([('inner',inner)]),None,None
 if mode in [0,7]:prefix=scale()
 elif mode==2:prefix=FeatureUnion([('scaled',scale()),('raw','passthrough')])
 elif mode==3:prefix=ColumnTransformer([('scaled',scale(),[2,0])],remainder='passthrough')
 elif mode==4:prefix=NMF(n_components=2,solver='cd',max_iter=1,tol=0,init='random',random_state=c['seed'])
 elif mode==6:prefix=FunctionTransformer(lambda z:z.toarray()if issparse(z)else z,validate=True,accept_sparse=True)
 if mode==7:
  probe=scale().fit_transform(.7*x+.4);density.fit(probe)
  return Pipeline([('features',prefix),('density',FrozenEstimator(density))]),density,probe
 return Pipeline([('features',prefix),('density',density)]),None,None

def fixtures():
 for kind,mode,cov,storage,target,operation in itertools.product(range(2),range(10),range(4),range(2),range(5),range(2)):
  yield dict(kind=kind,mode=mode,cov=cov,seed=7*((kind+mode+cov+target)%2),storage=storage,target=target,operation=operation)

def request(c):
 return ' '.join(str(c[k]+1)if k=='cov'else str(c[k]) for k in ['kind','mode','cov','seed','storage','target','operation'])+'\n'+''.join(' '.join(format(v,'.17g')for v in a.ravel(order='F'))+'\n'for a in arrays(c))

def source(c):
 raw,q=arrays(c);x=csr_matrix(raw)if c['storage']else raw;q=csr_matrix(q)if c['storage']else q
 expected={};stage='fit';y=None if c['target']==0 else np.ones((48,2)if c['target']>=3 else 48,dtype=int if c['target']in[2,4]else float)
 with warnings.catch_warnings(record=True)as notes:
  warnings.simplefilter('always')
  model,reference,probe=build(c,raw);before=reference.score(probe)if reference is not None else None
  try:
   train=model.fit_predict(x,y)if c['operation']else (model.fit(x,y)and np.empty(0,dtype=int))
   if reference is not None:assert reference.score(probe)==before
   expected['metadata']=[model.n_features_in_,int(is_classifier(model))+2*int(is_regressor(model)),int(hasattr(model,'classes_'))]+[int(hasattr(model,m))for m in ['fit_predict','transform','predict','predict_proba','score_samples','inverse_transform','decision_function','predict_log_proba']]
   expected['training']=train.tolist();stage='query'
   expected['labels']=model.predict(q).tolist();expected['probability']=model.predict_proba(q).ravel(order='F').tolist();expected['samples']=model.score_samples(q).tolist()
   expected['score']=[model.score(q,None if c['target']==0 else np.zeros((1,2)if c['target']>=3 else 1))]
   expected['train_query']=model.predict(x).tolist()
  except (ValueError,TypeError,AttributeError)as error:
   expected['error']=dict(stage=stage,kind=type(error).__name__,message=str(error))
 expected['warnings']=len(notes)
 return expected

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();assert sklearn.__version__=='1.6.1'
 cases=list(fixtures());requests=[request(c)for c in cases];expected=[]
 for i,c in enumerate(cases):
  expected.append(source(c))
  if (i+1)%400==0:print('Source Pipeline cases',i+1,flush=True)
 good=[i for i,e in enumerate(expected)if 'error'not in e];bad=[i for i,e in enumerate(expected)if 'error'in e]
 results={};output_hash=hashlib.sha256()
 for start in range(0,len(good),16):
  batch=good[start:start+16]
  with tempfile.TemporaryFile(mode='w+',encoding='utf-8')as output:
   p=subprocess.run([args.executable],input=''.join(requests[i]for i in batch),text=True,stdout=output,stderr=subprocess.PIPE);output.seek(0);text=output.read()
  assert p.returncode==0,(batch,p.stderr,text[-2000:]);lines=text.splitlines();assert len(lines)==8*len(batch)
  for j,index in enumerate(batch):results[index]=(0,lines[8*j:8*j+8],p.stderr)
 for index in bad:
  p=subprocess.run([args.executable],input=requests[index],text=True,capture_output=True);results[index]=(p.returncode,p.stdout.splitlines(),p.stderr)
 records=[]
 for i,(c,want)in enumerate(zip(cases,expected)):
  code,lines,stderr=results[i];output_hash.update(('\n'.join(lines)+'\n').encode());actual={};diff=[]
  if 'error'in want:
   assert code!=0 and 'SIGFPE'not in stderr and 'Fortran runtime error'not in stderr,(i,c,lines,stderr)
   if want['error']['stage']=='fit':
    message='no fit_predict'if c['operation']and c['mode']>=7 else'requires dense input'
    assert any(message in line for line in lines),(i,c,want,lines,stderr)
   else:
    assert lines[0]=='FIT' and any('requires dense input'in line for line in lines[3:]),(i,c,lines)
    actual={k:np.fromstring(lines[j],sep=' ').tolist()for j,k in [(1,'metadata'),(2,'training')]}
  else:
   assert code==0 and lines[0]=='FIT'
   actual={k:np.fromstring(lines[j],sep=' ').tolist()for j,k in enumerate(['metadata','training','labels','probability','samples','score','train_query'],1)}
  for field,values in actual.items():
   if field in ['metadata','training','labels','train_query']:
    if values!=want[field]:diff.append(field)
   elif len(values)!=len(want[field])or not np.allclose(values,want[field],atol=3e-7,rtol=3e-7):diff.append(field)
  records.append(dict(case=c,native=actual,source=want,differences=diff,matching_rejection='error'in want))
 failures=[i for i,r in enumerate(records)if r['differences']]
 witnesses=sum(cases[i]['operation']==1 and expected[i]['training']!=expected[i]['train_query']for i in good)
 assert witnesses>0,'NMF fixtures must distinguish fit_predict from predict(X)'
 report=dict(cases=len(cases),successful_cases=len(good),matching_rejections=len(bad),training_code_witnesses=witnesses,failures=failures,records=records,input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest(),native_output_sha256=output_hash.hexdigest(),executable_sha256=sha(args.executable),validator_sha256=sha(__file__))
 args.report.write_text(json.dumps(report,indent=2)+'\n');print('Pipeline mixtures:',len(cases),'cases;',len(bad),'matching rejections;',len(failures),'strict failures;',witnesses,'training-code witnesses');return bool(failures)
if __name__=='__main__':raise SystemExit(main())
