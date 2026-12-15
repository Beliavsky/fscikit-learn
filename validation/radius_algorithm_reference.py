"""Raw sklearn radius backend, CSR graph, prediction and probability contracts."""
import os,itertools
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from sklearn.neighbors import RadiusNeighborsClassifier,RadiusNeighborsRegressor
from sklearn.metrics import DistanceMetric
import knn_algorithm_reference as knn
parameters=knn.parameters;stored=knn.stored;ROOT=knn.ROOT


def fixtures():
 for i,c in enumerate(knn.fixtures()):
  c=dict(c,radius=[0.,.75,3.][i%3],outlier=i%3)
  yield c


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
 cls=RadiusNeighborsClassifier if c['task']==0 else RadiusNeighborsRegressor
 extra={}
 if c['task']==0:extra['outlier_label']=[None,'most_frequent',5 if c['outputs']==1 else [5,3]][c['outlier']]
 model=cls(radius=c['radius'],algorithm=c['algorithm'],leaf_size=c['leaf'],metric=metric,
  metric_params=None if object_metric else params,p=c['power'],weights=c['weights'],n_jobs=1,**extra)
 train=stored(x,c['metric']) if c['storage'] else x
 query=None if c['query']==2 else stored(q,c['metric']) if c['query']==1 else q
 target=yc if c['task']==0 else yr
 model.fit(train,target[:,0] if c['outputs']==1 else target)
 graph=model.radius_neighbors_graph(query,mode='distance',sort_results=True)
 parameters.check_source_graph(graph)
 prediction=np.asarray(model.predict(query)).reshape(-1,c['outputs'])
 sizes=np.array([],int);classes=np.array([],int);probability=np.array([])
 if c['task']==0:
  probs=model.predict_proba(query)
  if c['outputs']==1:probs=[probs];labels=[model.classes_]
  else:labels=model.classes_
  sizes=np.array([len(v) for v in labels]);classes=np.concatenate(labels);probability=np.concatenate([v.ravel() for v in probs])
 method=['brute','kd_tree','ball_tree'].index(model._fit_method)
 return [np.array([method,x.shape[1],len(x),len(prediction),c['outputs'],c['leaf'],(model.metric_params or {}).get('p',0.)]),
  graph.indptr+1,graph.indices+1,graph.data,prediction.ravel(),sizes,classes,probability]


def request(c,x,q,yr,yc):
 head=[c['task'],c['outputs'],len(x),x.shape[1],len(q),c['storage'],c['query'],c['outlier'],c['leaf'],
  c['power'],c['radius'],c['metric'],c['variant'],c['algorithm'],c['weights']]
 return ' '.join(map(str,head))+'\n'+'\n'.join(' '.join(map(str,row)) for row in [*x,*q,*yr,*yc])+'\n'
