"""Mixture Pipeline/FrozenEstimator likelihood and training-code contracts."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.base import is_classifier,is_regressor
from sklearn.cluster import KMeans,MiniBatchKMeans,BisectingKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import NMF
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def arrays(c):
 r=np.random.RandomState(1450+c['seed']);x=r.uniform(.05,2,size=(48,3));q=r.uniform(.05,2,size=(5,3))
 x[:,2]+=.8*x[:,0];q[:,2]+=.8*q[:,0];w=np.linspace(.2,2,48);w[::7]=0
 return x,q,w,np.linspace(.5,1.5,5)

def cluster(c):
 options=dict(n_clusters=2,n_init=1,random_state=c['seed'])
 if c['kind']==0:return KMeans(**options,max_iter=4)
 if c['kind']==1:return MiniBatchKMeans(**options,max_iter=2,batch_size=8,init_size=7,max_no_improvement=None,reassignment_ratio=0.)
 return BisectingKMeans(**options,max_iter=4)

def build(c,x):
 mode=c['mode'];tail=cluster(c)
 if mode in [1,7]:
  inner=build(dict(c,mode=0),x)[0]
  if mode==1:return Pipeline([('inner',inner)]),None
  inner.fit(x);return Pipeline([('inner',FrozenEstimator(inner))]),inner
 if mode==4:return Pipeline([('cluster',tail)]),None
 if mode==6:
  tail.fit(x);return Pipeline([('cluster',FrozenEstimator(tail))]),tail
 if mode==0:prefix=StandardScaler(with_mean=False)
 elif mode==2:prefix=FeatureUnion([('distance',cluster(c)),('raw','passthrough')])
 elif mode==3:prefix=ColumnTransformer([('distance',cluster(c),[0,1])],remainder='passthrough')
 elif mode==5:prefix=NMF(n_components=2,solver='cd',max_iter=1,tol=0,init='random',random_state=c['seed'])
 return Pipeline([('features',prefix),('cluster',tail)]),None

def fixtures():
 for values in itertools.product(range(3),range(8),range(2),[0,1,4],range(3),range(2),[0,7]):
  yield dict(zip(['kind','mode','storage','target','operation','weighted','seed'],values))

def request(c):
 return ' '.join(str(c[k]) for k in ['kind','mode','seed','storage','target','operation','weighted'])+'\n'+''.join(
  ' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in arrays(c))

def source(c):
 raw,q,w,qw=arrays(c);x=csr_matrix(raw) if c['storage'] else raw;q=csr_matrix(q) if c['storage'] else q
 result={};y=None if c['target']==0 else np.ones((48,2),dtype=int) if c['target']==4 else np.ones(48)
 path='inner__cluster__' if c['mode']==1 else 'inner__' if c['mode']==7 else 'cluster__'
 fit_params={path+'sample_weight':w} if c['weighted'] else {}
 with warnings.catch_warnings(record=True) as notes:
  warnings.simplefilter('always');model,reference=build(c,x)
  before=reference.score(q,sample_weight=qw) if reference is not None else None
  try:
   train=[];extra=[]
   if c['operation']==0:model.fit(x,y,**fit_params)
   elif c['operation']==1:train=model.fit_predict(x,y,**fit_params).tolist()
   else:extra=model.fit_transform(x,y,**fit_params).ravel(order='F').tolist()
   if reference is not None:assert reference.score(q,sample_weight=qw)==before
   result['metadata']=[model.n_features_in_,int(is_classifier(model))+2*int(is_regressor(model)),int(hasattr(model,'classes_'))]+[int(hasattr(model,m)) for m in ['fit_predict','transform','predict','predict_proba','score_samples','inverse_transform','decision_function','predict_log_proba']]
   result.update(training=train,labels=model.predict(q).tolist(),distances=model.transform(q).ravel(order='F').tolist(),
    score=[model.score(q,sample_weight=qw)],train_query=model.predict(x).tolist(),extra=extra,names=model.get_feature_names_out().tolist())
  except (ValueError,TypeError,AttributeError) as error:result['error']=dict(stage='fit',kind=type(error).__name__)
 result['warnings']=len(notes);return result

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
  assert p.returncode==0,(batch,p.stderr,text[-2000:]);lines=text.splitlines();assert len(lines)==10*len(batch)
  for j,index in enumerate(batch):results[index]=(0,lines[10*j:10*j+10],p.stderr)
 for index in bad:
  p=subprocess.run([args.executable],input=requests[index],text=True,capture_output=True);results[index]=(p.returncode,p.stdout.splitlines(),p.stderr)
 records=[]
 for i,(c,want)in enumerate(zip(cases,expected)):
  code,lines,stderr=results[i];output_hash.update(('\n'.join(lines)+'\n').encode());actual={};diff=[]
  if 'error'in want:
   assert code!=0 and 'SIGFPE' not in stderr and 'Fortran runtime error' not in stderr,(i,c,lines,stderr)
   assert any('no fit_predict' in line for line in lines),(i,c,want,lines,stderr)
  else:
   assert code==0 and lines[0]=='FIT'
   actual={k:np.fromstring(lines[j],sep=' ').tolist() for j,k in enumerate(['metadata','training','labels','distances','score','train_query','extra'],1)}
   actual['names']=lines[8:10]
  for field,values in actual.items():
   if field in ['metadata','training','labels','train_query','names']:
    if values!=want[field]:diff.append(field)
   elif len(values)!=len(want[field])or not np.allclose(values,want[field],atol=3e-7,rtol=3e-7):diff.append(field)
  records.append(dict(case=c,native=actual,source=want,differences=diff,matching_rejection='error'in want))
 failures=[i for i,r in enumerate(records)if r['differences']]
 witnesses=sum(cases[i]['operation']==1 and expected[i]['training']!=expected[i]['train_query']for i in good)
 assert witnesses>0,'NMF fixtures must distinguish fit_predict from predict(X)'
 report=dict(cases=len(cases),successful_cases=len(good),matching_rejections=len(bad),training_code_witnesses=witnesses,failures=failures,records=records,input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest(),native_output_sha256=output_hash.hexdigest(),executable_sha256=sha(args.executable),validator_sha256=sha(__file__))
 args.report.write_text(json.dumps(report,indent=2)+'\n');print('Pipeline KMeans:',len(cases),'cases;',len(bad),'matching rejections;',len(failures),'strict failures;',witnesses,'training-code witnesses');return bool(failures)
if __name__=='__main__':raise SystemExit(main())
