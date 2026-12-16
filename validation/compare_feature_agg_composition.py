"""Dense FeatureAgglomeration transformer graphs against actual sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix
from sklearn.cluster import FeatureAgglomeration
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def range_pool(a,axis=1):return np.ptp(a,axis=axis)
def connect(a):
 n=len(a);return csr_matrix((np.ones(n-1),(np.arange(n-1),np.arange(1,n))),shape=(n,n))
def score(model,a,y=None):return -float(model.n_clusters_)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();assert sklearn.__version__=='1.6.1'
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n) for n in ['sklearn.cluster._agglomerative','sklearn.cluster._feature_agglomeration','sklearn.base','sklearn.pipeline','sklearn.compose._column_transformer','sklearn.model_selection._search','sklearn.model_selection._split','sklearn.linear_model._ridge','scipy.cluster.hierarchy']]}
 cases=[];payload=[];expected=[];rng=np.random.RandomState(1915)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for n,p,m in [(17,6,4),(29,8,5)]:
   x=rng.normal(size=(n,p));q=rng.normal(size=(m,p));y=x[:,0]*1.7-x[:,2]*.4+rng.normal(size=n)*.01
   for family,pool,conn,linkage in itertools.product(range(7),range(3),range(2),['ward','single','average','complete']):
    for random in ([0,1] if family>=5 else [0]):
     agg=FeatureAgglomeration(n_clusters=2,linkage=linkage,pooling_func=[np.mean,np.max,range_pool][pool],connectivity=connect if conn else None,compute_distances=True)
     pipe=Pipeline([('scale',StandardScaler()),('agg',agg)])
     names=[];inverse=[];means=[];ranks=[];params=[]
     if family in [0,4]:
      if family==4:pipe=Pipeline([('nested',pipe)])
      train=pipe.fit_transform(x);query=pipe.transform(q);inverse=pipe.inverse_transform(query);names=pipe.get_feature_names_out().tolist()
     elif family==1:
      pipe=Pipeline([('agg',agg),('reg',Ridge(alpha=.4))]);pipe.fit(x,y);train=pipe.predict(x)[:,None];query=pipe.predict(q)[:,None]
     elif family==2:
      pipe=ColumnTransformer([('agg',agg,[0,2,3])],remainder='passthrough');train=pipe.fit_transform(x);query=pipe.transform(q);names=pipe.get_feature_names_out().tolist()
     elif family==3:
      pipe=FeatureUnion([('agg',agg),('identity','passthrough')],transformer_weights={'agg':.75,'identity':1.25});train=pipe.fit_transform(x);query=pipe.transform(q);names=pipe.get_feature_names_out().tolist()
     else:
      prefix='' if family==5 else 'agg__'
      estimator=agg if family==5 else Pipeline([('agg',agg),('reg',Ridge(alpha=.4))])
      grid={prefix+'n_clusters':[1,2,3],prefix+'pooling_func':[agg.pooling_func,range_pool]}
      kw=dict(estimator=estimator,cv=3,scoring=score if family==5 else 'neg_mean_squared_error',return_train_score=True)
      search=RandomizedSearchCV(param_distributions=grid,n_iter=4,random_state=42,**kw) if random else GridSearchCV(param_grid=grid,**kw)
      search.fit(x,None if family==5 else y)
      if family==5:train=search.transform(x);query=search.transform(q);inverse=search.inverse_transform(query)
      else:train=search.predict(x)[:,None];query=search.predict(q)[:,None]
      means=search.cv_results_['mean_test_score'];ranks=search.cv_results_['rank_test_score'];params=np.array([[v[prefix+'n_clusters'],int(v[prefix+'pooling_func'] is range_pool)] for v in search.cv_results_['params']]).ravel();meta=[search.best_index_,search.best_score_,train.shape[1]]
     if family<5:meta=[train.shape[1]]
     expected.append([np.asarray(train).ravel().tolist(),np.asarray(query).ravel().tolist(),np.asarray(inverse).ravel().tolist(),names,np.asarray(means).tolist(),np.asarray(ranks).tolist(),np.asarray(params).tolist(),meta])
     cases.append(dict(n=n,p=p,m=m,family=family,pool=pool,connectivity=conn,linkage=linkage,randomized=random))
     payload.append(f'{n} {p} {m} {family} {pool} {conn} {random} {linkage}\n'+'\n'.join(' '.join(format(v,'.17g')for v in row) for row in np.vstack([x,q]))+'\n'+' '.join(format(v,'.17g')for v in y)+'\n')
     if len(cases)%64==0:print('Prepared transformer graph cases',len(cases),flush=True)
 run=subprocess.run([str(args.executable)],input=''.join(payload),capture_output=True,text=True);lines=run.stdout.splitlines();failures=[]
 for i,(case,wants)in enumerate(zip(cases,expected)):
  chunk=lines[i*8:i*8+8]
  if len(chunk)!=8:failures.append(dict(index=i,case=case,field='framing'));continue
  for field,(line,want) in enumerate(zip(chunk,wants)):
   actual=line.split() if field==3 else np.fromstring(line,sep=' ')
   try:
    if field==3:assert actual==want
    elif field in [5,6]:np.testing.assert_array_equal(actual,want)
    else:np.testing.assert_allclose(actual,want,rtol=3e-9,atol=3e-9)
   except AssertionError:failures.append(dict(index=i,case=case,field=field,actual=actual if field==3 else actual.tolist(),expected=want))
 assert all(sha(p)==h for p,h in sources.items())
 report=dict(status='passed' if not run.returncode and not failures and len(lines)==8*len(cases) else 'failed',configurations=len(cases),groups=8*len(cases),native_returncode=run.returncode,failures=failures,source_sha256=sources,inputs={str(Path(__file__)):sha(__file__),str(args.executable):sha(args.executable)},input_sha256=hashlib.sha256(''.join(payload).encode()).hexdigest(),stderr=run.stderr,cases=cases)
 args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items()if k not in ['cases','inputs','source_sha256','failures','stderr']},flush=True);assert report['status']=='passed',failures[:3]
if __name__=='__main__':main()
