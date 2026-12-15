"""Raw sklearn KNN backend, query, prediction and probability contracts."""
import os,itertools
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor
from sklearn.metrics import DistanceMetric
import neighbor_parameter_reference as parameters
from neighbor_graph_composition_reference import stored
ROOT=parameters.ROOT
METRICS=[('euclidean','none'),('manhattan','none'),('chebyshev','none'),('minkowski','p3'),
 ('minkowski','weighted'),('minkowski','p_half'),('seuclidean','variance'),('mahalanobis','precision'),
 ('euclidean','object_none'),('manhattan','object_none'),('seuclidean','object_variance'),
 ('mahalanobis','object_precision'),('cosine','none'),('haversine','none'),('nan_euclidean','none'),
 ('precomputed','none'),('p','none'),('infinity','none'),('precomputed','object_override')]


def fixtures():
 for i,(task,outputs,(metric,variant),algorithm,storage,query,weights,seed) in enumerate(itertools.product(
  range(2),[1,2],METRICS,['auto','brute','kd_tree','ball_tree'],[0,1],range(3),['uniform','distance'],[0,42])):
  yield dict(task=task,outputs=outputs,metric=metric,variant=variant,algorithm=algorithm,storage=storage,
   query=query,weights=weights,seed=seed,n=[5,9,18][(i//8)%3],p=2 if metric=='haversine' else 4,m=3,
   k=[1,2,4][(i//3)%3],leaf=2 if i%3 else 4,power=3. if metric=='p' else 2.)


def data(c):
 rng=np.random.RandomState(c['seed']);x=rng.normal(size=(c['n'],c['p']));q=rng.normal(size=(c['m'],c['p']))
 if c['seed']==42:x=(x>0).astype(float);q=(q>0).astype(float)
 x[1]=x[0];x[2]=0;q[0]=x[0]
 if c['metric']=='nan_euclidean':x[0,0]=np.nan;q[0,0]=np.nan
 if c['metric']=='precomputed':q=np.abs(q[:,None,:]-x[None,:,:]).sum(axis=2);x=np.abs(x[:,None,:]-x[None,:,:]).sum(axis=2)
 i=np.arange(c['n']);yr=np.column_stack([np.sin(i+1)+.1*i,np.cos(i+2)-.2*i])[:,:c['outputs']]
 yc=np.column_stack([np.array([2,5,9])[i%3],np.array([8,3,1])[(i//2)%3]])[:,:c['outputs']]
 return x,q,yr,yc


def source(c,x,q,yr,yc):
 variant=c['variant'];object_metric=variant.startswith('object_');features=x.shape[1]
 which='none' if variant=='object_override' else variant[7:] if object_metric else variant
 # Values deliberately match the native fixture factory (the retained helper
 # uses a different weight/off-diagonal fixture).
 v=1.+.25*np.arange(1,features+1);params=parameters.parameters(which,features)
 if which=='weighted':params=dict(p=3.,w=1.+.25*np.arange(1,features+1))
 if which=='precision':
  vi=np.diag(1/v)
  if features>1:vi[0,1]=vi[1,0]=.02
  params=dict(VI=vi)
 metric=DistanceMetric.get_metric('euclidean' if variant=='object_override' else c['metric'],**params) if object_metric else c['metric']
 cls=KNeighborsClassifier if c['task']==0 else KNeighborsRegressor
 model=cls(n_neighbors=c['k'],algorithm=c['algorithm'],leaf_size=c['leaf'],metric=metric,
  metric_params=None if object_metric else params,p=c['power'],weights=c['weights'],n_jobs=1)
 train=stored(x,c['metric']) if c['storage'] else x
 query=None if c['query']==2 else stored(q,c['metric']) if c['query']==1 else q
 target=yc if c['task']==0 else yr
 model.fit(train,target[:,0] if c['outputs']==1 else target)
 distances,indices=model.kneighbors(query);prediction=np.asarray(model.predict(query)).reshape(-1,c['outputs'])
 sizes=np.array([],int);classes=np.array([],int);probability=np.array([])
 if c['task']==0:
  probs=model.predict_proba(query)
  if c['outputs']==1:probs=[probs];labels=[model.classes_]
  else:labels=model.classes_
  sizes=np.array([len(v) for v in labels]);classes=np.concatenate(labels);probability=np.concatenate([v.ravel() for v in probs])
 method=['brute','kd_tree','ball_tree'].index(model._fit_method)
 return [np.array([method,x.shape[1],len(x),len(prediction),c['outputs'],c['k'],(model.metric_params or {}).get('p',0.)]),distances.ravel(),
  indices.ravel()+1,prediction.ravel(),sizes,classes,probability]


def request(c,x,q,yr,yc):
 head=[c['task'],c['outputs'],len(x),x.shape[1],len(q),c['storage'],c['query'],c['k'],c['leaf'],
  c['power'],c['metric'],c['variant'],c['algorithm'],c['weights']]
 return ' '.join(map(str,head))+'\n'+'\n'.join(' '.join(map(str,row)) for row in [*x,*q,*yr,*yc])+'\n'
