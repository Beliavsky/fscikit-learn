"""Joint-target Bagging native fixture oracle, pinned sklearn 1.6.1."""
from pathlib import Path
import hashlib,io,itertools,json,os,warnings
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.tree import DecisionTreeRegressor,ExtraTreeRegressor
from sklearn.linear_model import Ridge,LinearRegression,ElasticNet
from sklearn.dummy import DummyRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import BaggingRegressor
from sklearn.ensemble._bagging import _generate_bagging_indices
OUT=Path(__file__).resolve().parents[1]/'validation/results/target_pipeline'
def leaf(code):
 return [DecisionTreeRegressor(),DecisionTreeRegressor(max_depth=3),ExtraTreeRegressor(max_depth=3),
 Ridge(alpha=.7,solver='lsqr',tol=1e-12),LinearRegression(),ElasticNet(alpha=.03,l1_ratio=.4,tol=1e-10,max_iter=10000,warm_start=True),
 KNeighborsRegressor(n_neighbors=1,algorithm='brute'),DummyRegressor(),KernelRidge(alpha=.7),
 MLPRegressor(hidden_layer_sizes=(3,),solver='sgd',learning_rate_init=.01,max_iter=3,tol=0,warm_start=True)][code]
def oracle():
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 specs=[(code,storage,3,weighted,sampling,warm,0) for code,storage,weighted,sampling,warm in itertools.product(range(10),range(3),range(2),range(3),range(2))]
 specs += [(code,storage,1,weighted,0,0,0) for code,storage,weighted in itertools.product(range(10),range(3),range(2))]
 specs += [(code,storage,3,0,0,0,1) for code,storage in itertools.product(range(10),range(3))]
 accepted=[];rejected=[];notes=set()
 for number,(code,storage,outputs,weighted,sampling,warm,oob) in enumerate(specs,1):
  rng=np.random.RandomState(31117);x=rng.normal(size=(24,4));x[rng.uniform(size=x.shape)<.2]=0
  y=np.column_stack([2*x[:,0]-.3*x[:,1]+.05*rng.normal(size=24),.2*x[:,1]+.4*x[:,2],-.4*x[:,0]+.7*x[:,3]])[:,:outputs]
  w=(1+np.arange(24)%3).astype(float);w[::5]=0;q=rng.normal(size=(7,4));q[0]=0
  features=[x,csr_matrix(x),csc_matrix(x)][storage]
  params=[dict(max_samples=.65,max_features=.75),dict(max_samples=13,max_features=4,bootstrap_features=True),dict(max_samples=20,max_features=3,bootstrap=False)][sampling]
  model=BaggingRegressor(estimator=leaf(code),n_estimators=4,random_state=17,warm_start=bool(warm),oob_score=bool(oob),**params)
  error=None;response=io.StringIO()
  def emit(a,stream=response):stream.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  def check(a):response.write(str(np.size(a))+'\n');emit(a)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   try:
    if warm:model.n_estimators=2;model.fit(features,y,**({'sample_weight':w} if weighted else {}));model.n_estimators=4
    model.fit(features,y,**({'sample_weight':w} if weighted else {}))
   except (ValueError,TypeError,AttributeError) as e:error=str(e)
   if error is None:
    check(model.predict(q));check(model.predict(csr_matrix(q)))
    truth=y[:7,0] if outputs==1 else y[:7]
    check([model.score(q,truth,sample_weight=w[:7]),model.score(csr_matrix(q),truth,sample_weight=w[:7])])
    if outputs==1:check(model.predict(q))
    check([model.n_features_in_,outputs,len(model.estimators_),model._max_samples,model._max_features])
    seeds=np.random.RandomState(17).randint(2147483647,size=4);check(seeds)
    for index,seed in enumerate(seeds):
     cols,rows=_generate_bagging_indices(int(seed),model.bootstrap_features,model.bootstrap,4,24,model._max_features,model._max_samples)
     assert np.array_equal(cols,model.estimators_features_[index]);check(cols+1);check(rows+1)
    model.n_estimators=2;check(model.predict(q))
   notes.update(type(v.message).__name__+': '+str(v.message) for v in caught)
  entry=io.StringIO();entry.write(' '.join(map(str,[code,storage,outputs,weighted,sampling,warm,oob,int(error is None)]))+'\n')
  for a in [x,y,w,q]:emit(a,entry)
  if error is None:entry.write(response.getvalue());accepted.append(entry.getvalue())
  else:
   p=OUT/f'joint_rejected_{number}.txt';p.write_text('1\n'+entry.getvalue());rejected.append(dict(case=number,path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),message=error))
  if number%100==0:print('joint Bagging Source',number,'/',len(specs),flush=True)
 (OUT/'joint_reference.txt').write_text(str(len(accepted))+'\n'+''.join(accepted))
 result=dict(configurations=len(specs),accepted=len(accepted),rejected=rejected,warnings=sorted(notes),warm_history_adapter='Full native sample histories are compared with all member seeds; sklearn exposes only newly generated seeds after warm fitting.')
 (OUT/'joint_summary.json').write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':
 OUT.mkdir(exist_ok=True);s=oracle();print('joint oracle complete',s['configurations'],s['accepted'],len(s['rejected']))
