"""Raw sklearn KernelDensity constructor controls in direct/nested searches."""
import os,itertools
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from sklearn.neighbors import KernelDensity
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
import neighbor_parameter_reference as parameters
ROOT=parameters.ROOT


def callback1(x,y):return np.sqrt(np.sum((x-y)**2))+.125*np.sum(np.abs(x-y))
def callback2(x,y):return np.sqrt(np.sum((x-y)**2))+.25*np.sum(np.abs(x-y))


def fixtures():
 for weighted,family,flavor,which,algorithm in itertools.product(range(2),range(2),range(2),range(8),['auto','kd_tree','ball_tree']):
  yield dict(weighted=weighted,family=family,flavor=flavor,metric=which,algorithm=algorithm,n=24,p=2 if which==7 else 3,m=6)


def data(c):
 rng=np.random.RandomState(42);x=rng.normal(size=(c['n'],c['p']));q=rng.normal(size=(c['m'],c['p']));x[1]=x[0]
 weights=1.+.1*np.arange(len(x));weights[::5]=0
 return x,q,weights


def values(which,p):
 result=[]
 for v in [1,2]:
  variance=1.+.25*np.arange(1,p+1)*v;weights=.5+.25*np.arange(1,p+1)*v;precision=np.diag(1/variance)
  if p>1:precision[0,1]=precision[1,0]=.02
  result.append([['euclidean','canberra'][v-1],dict(p=float(v+1),w=weights),dict(V=variance),dict(VI=precision),
   dict(func=callback1 if v==1 else callback2),None if v==1 else dict(V=variance),['euclidean','manhattan'][v-1],['haversine','canberra'][v-1]][which])
 return result


def signature(value,p):
 if value is None:return 0.
 if isinstance(value,str):return {'canberra':1.,'manhattan':1.,'scott':-1.,'silverman':-2.}.get(value,0.)
 if isinstance(value,dict):
  if 'func' in value:return value['func'](np.zeros(p),np.ones(p))
  return sum(float(np.asarray(v).sum()) for v in value.values())
 return float(value)


def source(c,x,q,weights):
 which=c['metric'];metric=['euclidean','minkowski','seuclidean','mahalanobis','pyfunc','seuclidean','euclidean','haversine'][which]
 axis='metric' if which in [0,6,7] else 'metric_params';model=KernelDensity(metric=metric,algorithm=c['algorithm']);prefix=''
 if c['family']:model=Pipeline([('predictor',Pipeline([('model',model)]))]);prefix='predictor__model__'
 grid={prefix+'bandwidth':['scott','silverman'] if which==6 else [.5,1.1],prefix+'leaf_size':[2,5],
  prefix+axis:values(which,x.shape[1]),prefix+'breadth_first':[False,True],prefix+'algorithm':[c['algorithm']]}
 cfg=dict(estimator=model,param_grid=grid,cv=3,return_train_score=True,error_score='raise',n_jobs=1)
 if not c['flavor']:search=GridSearchCV(**cfg)
 else:cfg['param_distributions']=cfg.pop('param_grid');search=RandomizedSearchCV(**cfg,n_iter=7,random_state=42)
 search.fit(x,**({prefix+'sample_weight':weights} if c['weighted'] else {}));results=search.cv_results_;best=search.best_estimator_
 if c['family']:best=best.named_steps['predictor'].named_steps['model']
 _,_,nodes,_=best.tree_.get_arrays();method=1 if type(best.tree_).__name__.startswith('KDTree') else 2
 descriptors=np.array([[signature(p[prefix+'bandwidth'],x.shape[1]),p[prefix+'leaf_size'],signature(p[prefix+axis],x.shape[1]),float(p[prefix+'breadth_first'])] for p in results['params']])
 return [np.array([len(descriptors),search.n_splits_,search.best_index_+1,method,len(nodes)]),descriptors.ravel(),
  results['mean_test_score'],results['std_test_score'],results['rank_test_score'],results['mean_train_score'],results['std_train_score'],
  np.column_stack([results['split'+str(i)+'_test_score'] for i in range(3)]).ravel(),
  np.column_stack([results['split'+str(i)+'_train_score'] for i in range(3)]).ravel(),np.array([search.best_score_]),
  search.score_samples(q),np.array([best.bandwidth_,search.score(q)])]


def request(c,x,q,weights):
 header=[c['weighted'],c['family'],c['flavor'],c['metric'],len(x),x.shape[1],len(q),c['algorithm']]
 return ' '.join(map(str,header))+'\n'+'\n'.join(' '.join(map(str,row)) for row in [*x,*q,weights])+'\n'
