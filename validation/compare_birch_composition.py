"""Raw BIRCH dense/CSR transformer and predictor graphs against sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.cluster import Birch
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def score(model,a,y=None):return -float(len(model.subcluster_centers_))
def dense(a):return a.toarray() if issparse(a) else np.asarray(a)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();assert sklearn.__version__=='1.6.1'
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n) for n in ['sklearn.cluster._birch','sklearn.cluster._agglomerative','sklearn.base','sklearn.pipeline','sklearn.compose._column_transformer','sklearn.model_selection._search','sklearn.model_selection._split','sklearn.linear_model._ridge','sklearn.metrics.pairwise','numpy._core._multiarray_umath']]}
 cases=[];payload=[];expected=[];rng=np.random.RandomState(3115)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for n,p,m in [(17,5,4),(29,6,5)]:
   x=rng.normal(size=(n,p));q=rng.normal(size=(m,p));x[rng.rand(n,p)<.35]=0;q[rng.rand(m,p)<.35]=0
   y=x[:,0]*1.7-x[:,2]*.4+rng.normal(size=n)*.01
   configs=list(itertools.product(range(5),[0,1],[0,1],[0,3,50],[.3,.8],[2,4],[0]))
   configs+=list(itertools.product([5,6],[0],[0,1],[0],[.5],[2,4],[0,1]))
   for family,sparse,compute,k,threshold,branch,random in configs:
    agg=Birch(n_clusters=k or None,threshold=threshold,branching_factor=branch,compute_labels=bool(compute))
    pipe=Pipeline([('scale',StandardScaler(with_mean=False)),('birch',agg)])
    a=csr_matrix(x) if sparse else x;b=csr_matrix(q) if sparse else q
    names=[];prediction=[];means=[];ranks=[];params=[];sparse_out=0
    if family in [0,4]:
     if family==4:pipe=Pipeline([('nested',pipe)])
     train=pipe.fit_transform(a);query=pipe.transform(b);names=pipe.get_feature_names_out().tolist();sparse_out=int(issparse(train))
     if compute:prediction=pipe.fit_predict(a).tolist()
     prediction=prediction+pipe.predict(a).tolist()+pipe.predict(b).tolist()
    elif family==1:
     pipe=Pipeline([('birch',agg),('reg',Ridge(alpha=.4))]);pipe.fit(a,y);train=pipe.predict(a)[:,None];query=pipe.predict(b)[:,None]
    elif family==2:
     pipe=ColumnTransformer([('birch',agg,[0,2,3])],remainder='passthrough',sparse_threshold=0);train=pipe.fit_transform(a);query=pipe.transform(b);names=pipe.get_feature_names_out().tolist();sparse_out=int(issparse(train))
    elif family==3:
     pipe=FeatureUnion([('birch',agg),('identity','passthrough')],transformer_weights={'birch':.75,'identity':1.25});train=pipe.fit_transform(a);query=pipe.transform(b);names=pipe.get_feature_names_out().tolist();sparse_out=int(issparse(train))
    else:
     prefix='' if family==5 else 'birch__';estimator=agg if family==5 else Pipeline([('birch',agg),('reg',Ridge(alpha=.4))])
     grid={prefix+'n_clusters':[None,2],prefix+'threshold':[.2,.7]}
     kw=dict(estimator=estimator,cv=3,scoring=score if family==5 else 'neg_mean_squared_error')
     search=RandomizedSearchCV(param_distributions=grid,n_iter=3,random_state=42,**kw) if random else GridSearchCV(param_grid=grid,**kw)
     search.fit(x,None if family==5 else y)
     if family==5:train=search.transform(x);query=search.transform(q);prediction=search.predict(x).tolist()+search.predict(q).tolist()
     else:train=search.predict(x)[:,None];query=search.predict(q)[:,None]
     means=search.cv_results_['mean_test_score'];ranks=search.cv_results_['rank_test_score'];params=np.array([[v[prefix+'n_clusters'] or 0,v[prefix+'threshold']] for v in search.cv_results_['params']]).ravel();meta=[search.best_index_,search.best_score_,train.shape[1]]
    if family<5:meta=[train.shape[1],sparse_out]
    expected.append([dense(train).ravel().tolist(),dense(query).ravel().tolist(),prediction,names,np.asarray(means).tolist(),np.asarray(ranks).tolist(),np.asarray(params).tolist(),meta])
    cases.append(dict(n=n,p=p,m=m,family=family,sparse=sparse,compute_labels=compute,n_clusters=k,threshold=threshold,branching_factor=branch,randomized=random))
    payload.append(f'{n} {p} {m} {family} {sparse} {compute} {random} {k} {threshold} {branch}\n'+'\n'.join(' '.join(format(v,'.17g')for v in row) for row in np.vstack([x,q]))+'\n'+' '.join(format(v,'.17g')for v in y)+'\n')
    if len(cases)%64==0:print('Prepared BIRCH graph cases',len(cases),flush=True)
 run=subprocess.run([str(args.executable)],input=''.join(payload),capture_output=True,text=True);lines=run.stdout.splitlines();failures=[]
 for i,(case,wants)in enumerate(zip(cases,expected)):
  chunk=lines[i*8:i*8+8]
  if len(chunk)!=8:failures.append(dict(index=i,case=case,field='framing'));continue
  for field,(line,want) in enumerate(zip(chunk,wants)):
   actual=line.split() if field==3 else np.fromstring(line,sep=' ')
   try:
    if field==3:assert actual==want
    elif field in [2,5]:np.testing.assert_array_equal(actual,want)
    else:np.testing.assert_allclose(actual,want,rtol=3e-10,atol=2e-7 if field in [0,1] and case['family'] not in [1,6] else 3e-8)
   except AssertionError:failures.append(dict(index=i,case=case,field=field,actual=actual if field==3 else actual.tolist(),expected=want))
 assert all(sha(p)==h for p,h in sources.items())
 report=dict(status='passed' if not run.returncode and not failures and len(lines)==8*len(cases) else 'failed',configurations=len(cases),groups=8*len(cases),native_returncode=run.returncode,failures=failures,source_sha256=sources,inputs={str(Path(__file__)):sha(__file__),str(args.executable):sha(args.executable)},input_sha256=hashlib.sha256(''.join(payload).encode()).hexdigest(),stderr=run.stderr,cases=cases)
 args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items()if k not in ['cases','inputs','source_sha256','failures','stderr']},flush=True);assert report['status']=='passed',failures[:2]
if __name__=='__main__':main()
