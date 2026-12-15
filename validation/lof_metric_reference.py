"""Raw sklearn LOF fitted state, neighbor methods and novelty contracts."""
import os,itertools
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import DistanceMetric
import knn_algorithm_reference as knn
parameters=knn.parameters;stored=knn.stored;ROOT=knn.ROOT


def fixtures():
 for i,((metric,variant),algorithm,storage,query,novelty,seed,contamination) in enumerate(itertools.product(
  knn.METRICS,['auto','brute','kd_tree','ball_tree'],range(2),range(3),[False,True],[0,42],[-1.,.2,.5])):
  n=[5,9,18][(i//7)%3]
  yield dict(metric=metric,variant=variant,algorithm=algorithm,storage=storage,query=query,novelty=novelty,
   seed=seed,contamination=contamination,n=n,p=2 if metric=='haversine' else [4,17][(i//11)%2],m=3,outputs=1,
   k=[1,3,n+4][(i//3)%3],probe=0 if i%2 else -1,leaf=2 if i%3 else 4,power=3. if metric=='p' else 2.)


def data(c):return knn.data(c)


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
 model=LocalOutlierFactor(n_neighbors=c['k'],algorithm=c['algorithm'],leaf_size=c['leaf'],metric=metric,
  metric_params=None if object_metric else params,p=c['power'],novelty=c['novelty'],
  contamination='auto' if c['contamination']==-1 else c['contamination'],n_jobs=1)
 train=stored(x,c['metric']) if c['storage'] else x
 query=None if c['query']==2 else stored(q,c['metric']) if c['query']==1 else q
 if c['novelty']:model.fit(train);training_labels=model.predict()
 else:training_labels=model.fit_predict(train)
 probe=model.n_neighbors_ if c['probe']<0 else None
 distances,indices=model.kneighbors(query,n_neighbors=probe)
 graph=model.kneighbors_graph(query,n_neighbors=probe,mode='distance');parameters.check_source_graph(graph)
 scores=decision=prediction=implicit=np.array([])
 if c['novelty']:
  test=train if query is None else query
  scores=model.score_samples(test);decision=model.decision_function(test);prediction=model.predict(test);implicit=model.predict()
 method=['brute','kd_tree','ball_tree'].index(model._fit_method)
 return [np.array([method,len(x),x.shape[1],model.n_neighbors_,c['k'] if probe is None else probe,len(distances)]),
  np.array([model.offset_]),model.negative_outlier_factor_,model._lrd,model._distances_fit_X_.ravel(),training_labels,
  distances.ravel(),indices.ravel()+1,graph.indptr+1,graph.indices+1,graph.data,scores,decision,prediction,implicit]


def request(c,x,q,yr,yc):
 head=[len(x),x.shape[1],len(q),c['storage'],c['query'],c['k'],c['probe'],c['leaf'],int(c['novelty']),
  c['power'],c['contamination'],c['metric'],c['variant'],c['algorithm']]
 return ' '.join(map(str,head))+'\n'+'\n'.join(' '.join(map(str,row)) for row in [*x,*q])+'\n'
