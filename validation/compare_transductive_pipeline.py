"""Training-only clustering Pipeline contracts against installed sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.base import is_classifier,is_regressor
from sklearn.cluster import DBSCAN,OPTICS,HDBSCAN,AgglomerativeClustering,SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import NMF
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.utils.validation import check_is_fitted
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import euclidean_distances,rbf_kernel
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
METHODS=['fit_predict','predict','transform','score','predict_proba','score_samples','decision_function','inverse_transform']

def fixtures():
 for values in itertools.product(range(1,6),range(8),range(2),range(3),range(2),range(2),[0,7]):
  yield dict(zip(['kind','mode','storage','target','operation','weighted','seed'],values),precomputed=0)
 for values in itertools.product(range(1,6),[0,4],range(2),range(3),range(2),range(2),[0,7]):
  yield dict(zip(['kind','mode','storage','target','operation','weighted','seed'],values),precomputed=1)

def arrays(c):
 r=np.random.RandomState(997+c['seed']);x=r.uniform(.02,.25,size=(36,3))
 x+=np.repeat(np.arange(3),12)[:,None]*np.array([3.,2.,4.]);w=np.linspace(.2,2,36);w[::7]=0
 if c['precomputed']:x=rbf_kernel(x)if c['kind']==5 else euclidean_distances(x)
 return x,w

def feature_prototype(c):
 variant=(c['mode']+c['seed'])%2;kind=c['kind']
 if kind==1:return DBSCAN(eps=.5,min_samples=3,metric='manhattan' if variant else 'euclidean')
 if kind==2:return OPTICS(min_samples=3,cluster_method='xi' if variant else 'dbscan',eps=None if variant else .5)
 if kind==3:return HDBSCAN(min_samples=3,min_cluster_size=3,cluster_selection_method='leaf' if variant else 'eom')
 if kind==4:return AgglomerativeClustering(n_clusters=3,linkage='average' if variant else 'ward')
 return SpectralClustering(n_clusters=3,n_init=1,random_state=c['seed'],eigen_solver='arpack',assign_labels=['kmeans','cluster_qr','discretize'][(c['mode']+c['seed'])%3])

def prototype(c):
 model=feature_prototype(c)
 if c['precomputed']:
  if c['kind']==5:model.set_params(affinity='precomputed')
  elif c['kind']==4:model.set_params(metric='precomputed',linkage='average')
  else:model.set_params(metric='precomputed')
 return model

def build(c,x):
 mode=c['mode'];tail=prototype(c);scale=StandardScaler(with_mean=False)
 if mode in [2,5]:
  inner=Pipeline([('features',scale),('cluster',tail)])
  if mode==2:return Pipeline([('inner',inner)])
  inner.fit(x);return Pipeline([('inner',FrozenEstimator(inner))])
 if mode==4:tail.fit(x);tail=FrozenEstimator(tail)
 if mode in [0,4]:return Pipeline([('cluster',tail)])
 if mode==1:prefix=scale
 elif mode==3:prefix=NMF(n_components=2,solver='cd',init='random',random_state=c['seed'],max_iter=1,tol=0)
 elif mode==6:prefix=FeatureUnion([('scale',scale),('raw','passthrough')])
 else:prefix=ColumnTransformer([('scale',scale,[0,1])],remainder='passthrough')
 return Pipeline([('features',prefix),('cluster',tail)])

def labels(model):
 if isinstance(model,Pipeline):return labels(model.steps[-1][1])
 if isinstance(model,FrozenEstimator):return labels(model.estimator)
 return model.labels_.tolist()

def source(c):
 raw,w=arrays(c);x=csr_matrix(raw)if c['storage'] else raw;stage='setup'
 with warnings.catch_warnings(record=True)as notes:
  warnings.simplefilter('always')
  try:
   model=build(c,x);before=labels(model)if c['mode']in[4,5]else None;stage='fit'
   path='inner__cluster__'if c['mode']==2 else 'inner__'if c['mode']==5 else 'cluster__'
   y=None if c['target']==0 else np.ones(2)if c['target']==1 else np.ones((2,2),dtype=int)
   params={path+'sample_weight':w}if c['weighted']else{}
   if c['operation']==0:model.fit(x,y,**params);response=[]
   else:response=model.fit_predict(x,y,**params).tolist()
   trained=labels(model)
   if before is not None:assert before==trained
   check_is_fitted(model)
   result=dict(metadata=[model.n_features_in_,int(is_classifier(model))+2*int(is_regressor(model)),int(hasattr(model,'classes_')),1]+[int(hasattr(model,m))for m in METHODS],labels=trained,response=response)
  except (ValueError,TypeError,AttributeError)as error:result=dict(error=dict(stage=stage,kind=type(error).__name__,message=str(error)))
 result['warnings']=len(notes);return result

def request(c):
 return ' '.join(str(c[k])for k in ['kind','mode','storage','target','operation','weighted','seed','precomputed'])+'\n'+''.join(' '.join(format(v,'.17g')for v in a.ravel(order='F'))+'\n'for a in arrays(c))

def known_gap(c):
 return not c['precomputed'] and c['kind']==3 and c['storage']==1 and c['mode']in[0,1,2,4,5,6]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();assert sklearn.__version__=='1.6.1'
 cases=list(fixtures());expected=[];requests=[request(c)for c in cases]
 for i,c in enumerate(cases):
  expected.append(source(c))
  if(i+1)%400==0:print('Source transductive Pipeline',i+1,flush=True)
 results={};output_hash=hashlib.sha256()
 batched=[i for i,c in enumerate(cases)if 'error'not in expected[i]and not known_gap(c)]
 batch_set=set(batched);singles=[i for i in range(len(cases))if i not in batch_set]
 for start in range(0,len(batched),16):
  batch=batched[start:start+16]
  with tempfile.TemporaryFile(mode='w+',encoding='utf-8')as output:
   p=subprocess.run([args.executable],input=''.join(requests[i]for i in batch),text=True,stdout=output,stderr=subprocess.PIPE);output.seek(0);text=output.read()
  assert p.returncode==0,(batch,p.stderr,text[-1500:]);lines=text.splitlines();assert len(lines)==6*len(batch),(batch,len(lines),text[-1500:])
  for j,i in enumerate(batch):results[i]=(0,lines[6*j:6*j+6],p.stderr)
 for i in singles:
  p=subprocess.run([args.executable],input=requests[i],text=True,capture_output=True);results[i]=(p.returncode,p.stdout.splitlines(),p.stderr)
 records=[];paired=0;accepted=0
 for i,(c,want)in enumerate(zip(cases,expected)):
  code,lines,stderr=results[i];output_hash.update(('\n'.join(lines)+'\n').encode());actual={};diff=[]
  if code:
   assert 'SIGFPE'not in stderr and 'Fortran runtime error'not in stderr,(i,lines,stderr)
   assert any('fscikit-learn:'in line for line in lines),(i,lines,stderr)
   actual['error']=dict(stage='fit'if 'FIT'in lines else 'setup')
   if 'error'not in want:diff.append('native_rejection')
   elif actual['error']['stage']!=want['error']['stage']:diff.append('error_stage')
   else:paired+=1
  else:
   assert lines[:2]==['BEGIN','FIT']and len(lines)==6,(i,lines)
   actual={key:np.fromstring(lines[j],sep=' ').astype(int).tolist()for j,key in enumerate(['metadata','labels','response','direct'],2)}
   assert actual['labels']==actual['direct'],(i,c,'Pipeline/direct mismatch')
   if 'error'in want:diff.append('source_rejection')
   else:
    accepted+=1
    for key in ['metadata','labels','response']:
     if actual[key]!=want[key]:diff.append(key)
  row=dict(case=c,native=actual,source=want,differences=diff)
  if known_gap(c):row['existing_native_limit']='HDBSCAN CSR feature fitting requires precomputed distances'
  if code==0 and 'error'not in want:row['partition_equal']=adjusted_rand_score(actual['labels'],want['labels'])==1 and np.array_equal(np.asarray(actual['labels'])<0,np.asarray(want['labels'])<0)
  records.append(row)
 failures=[i for i,row in enumerate(records)if row['differences']]
 result=dict(cases=len(cases),accepted=accepted,matching_rejections=paired,failures=failures,records=records,sklearn=sklearn.__version__,input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest(),direct_native_comparisons=accepted,native_output_sha256=output_hash.hexdigest(),executable_sha256=sha(args.executable),validator_sha256=sha(__file__))
 args.report.write_text(json.dumps(result,indent=2)+'\n');print('Transductive Pipeline:',len(cases),'cases;',accepted,'accepted;',paired,'paired rejections;',len(failures),'strict failures',flush=True);return bool(failures)
if __name__=='__main__':raise SystemExit(main())
