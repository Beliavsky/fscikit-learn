"""Raw sklearn 1.6.1 graph composition reference; distinct owned query operands."""
from pathlib import Path
import os,itertools
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy.sparse as sp
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.metrics import DistanceMetric
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsTransformer,RadiusNeighborsTransformer,KNeighborsClassifier
from sklearn.model_selection import cross_val_predict
import neighbor_parameter_reference as parameters
ROOT=parameters.ROOT
METRICS=[('euclidean','none'),('manhattan','none'),('minkowski','weighted'),('minkowski','p_half'),
 ('seuclidean','variance'),('mahalanobis','precision'),('mahalanobis','none'),('precomputed','none'),('nan_euclidean','none')]

def fixtures(smoke=False):
 index=0
 for family,(metric,variant),kind,algorithm,storage,query_storage,mode in itertools.product(range(6),METRICS,range(2),
  ['auto','brute','kd_tree','ball_tree'],[0,1],[0,1],['distance','connectivity']):
  ops=[0] if family==5 else [0,2] if family in [1,4] else [0,1,2]
  thresholds=[0.,.3,1.] if family==2 else [.3]
  for op,threshold in itertools.product(ops,thresholds):
   c=dict(family=family,metric=metric,variant=variant,kind=kind,algorithm=algorithm,storage=storage,
    query_storage=query_storage,mode=mode,op=op,threshold=threshold,n=12,p=4,m=3,k=1+index%3,
    radius=[0.,.9,2.,1000.,float('inf')][(index//2)%5],power=2.,leaf=2,clf_k=2,
    weights='uniform' if (index//3)%2 else 'distance',seed=42 if (index//5)%2 else 0)
   if not smoke or index%83==0:yield c
   index+=1


 # Object kernels and a deliberately shadowed precomputed public name test
 # typed precedence, clone preservation and pairwise input tags.
 for family,kind,algorithm,storage,query_storage,(metric,variant) in itertools.product(range(6),range(2),
  ['auto','brute','kd_tree','ball_tree'],[0,1],[0,1],
  [('euclidean','object_none'),('minkowski','object_weighted'),('seuclidean','object_variance'),
   ('mahalanobis','object_precision'),('precomputed','object_euclidean_override')]):
  c=dict(family=family,metric=metric,variant=variant,kind=kind,algorithm=algorithm,storage=storage,
   query_storage=query_storage,mode='distance',op=0,threshold=1.,n=12,p=4,m=3,k=2,radius=4.,
   power=2.,leaf=2,clf_k=2,weights='distance',seed=42 if index%2 else 0)
  if not smoke or index%83==0:yield c
  index+=1

def matrices(c):
 rng=np.random.RandomState(c['seed']);x=rng.normal(size=(c['n'],c['p']));q=rng.normal(size=(c['m'],c['p']))
 if c['seed']==42:x=(x>0).astype(float);q=(q>0).astype(float)
 x[1]=x[0];x[2]=0;q[0]=x[0]
 if c['metric']=='nan_euclidean':x[0,0]=np.nan;q[0,0]=np.nan
 if c['metric']=='precomputed':
  x=np.abs(x[:,None,:]-x[None,:,:]).sum(axis=2);q=np.abs(rng.normal(size=(c['m'],len(x))))
 return x,q

def stored(x,metric):
 if metric=='precomputed':return sp.csr_matrix((x.ravel(),np.tile(np.arange(x.shape[1]),len(x)),np.arange(len(x)+1)*x.shape[1]),shape=x.shape)
 return sp.csr_matrix(x)

def source(c,x,q):
 p=x.shape[1] if c['family']!=2 or c['metric']=='precomputed' else 2
 variant=c['variant'];object_metric=variant.startswith('object_')
 kernel_name='euclidean' if variant=='object_euclidean_override' else c['metric']
 params=parameters.parameters('none' if variant=='object_euclidean_override' else variant[7:] if object_metric else variant,p)
 metric=DistanceMetric.get_metric(kernel_name,**params) if object_metric else c['metric']
 cfg=dict(metric=metric,metric_params=None if object_metric else params,algorithm=c['algorithm'],
  p=c['power'],leaf_size=c['leaf'],mode=c['mode'],n_jobs=1)
 graph=KNeighborsTransformer(n_neighbors=c['k'],**cfg) if c['kind']==0 else RadiusNeighborsTransformer(radius=c['radius'],**cfg)
 classifier=KNeighborsClassifier(n_neighbors=c['clf_k'],metric='precomputed',weights=c['weights'],n_jobs=1)
 if c['family']==2:
  selected=list(range(x.shape[1])) if c['metric']=='precomputed' else [0,2]
  model=ColumnTransformer([('graph',graph,selected)],sparse_threshold=c['threshold'],n_jobs=1)
 elif c['family']==3:model=FeatureUnion([('graph',graph),('raw','passthrough')],n_jobs=1)
 elif c['family']==0:model=Pipeline([('graph',graph)])
 elif c['family']==4:model=Pipeline([('graph',Pipeline([('graph',graph)])),('classifier',classifier)])
 else:model=Pipeline([('graph',graph),('classifier',classifier)])
 train=stored(x,c['metric']) if c['storage'] else x
 # Native composition owns query storage. Equal-valued training queries here
 # are explicitly distinct operands; fit_transform below retains Source identity.
 query=train.copy() if c['op']==2 else stored(q,c['metric']) if c['query_storage'] else q.copy()
 target=np.resize(np.array([2,5,9]),len(x))
 if c['family']==5:
  prediction=cross_val_predict(model,train,target,cv=3)
  return dict(values=[np.array([len(x),1]),prediction.ravel()],integer=[0,1],names=None)
 if c['family'] in [1,4]:
  model.fit(train,target);prediction=model.predict(query);probability=model.predict_proba(query)
  truth=target if c['op']==2 else np.resize(np.array([2,5,9]),len(q))
  return dict(values=[np.array(probability.shape),prediction,model.classes_,probability.ravel(),np.array([model.score(query,truth)])],integer=[0,1,2],names=None)
 if c['op']==1:z=model.fit_transform(train)
 else:model.fit(train);z=model.transform(query)
 names=model.get_feature_names_out().tolist()
 if sp.issparse(z):
  z=z.tocsr();parameters.check_source_graph(z)
  values=[np.array([1,*z.shape,z.nnz]),z.indptr+1,z.indices+1,z.data]
 else:values=[np.array([0,*z.shape,z.size]),np.array([],int),np.array([],int),z.ravel()]
 return dict(values=values,integer=[0,1,2],names=names)

def request(c,x,q):
 head=[c['family'],c['kind'],len(x),x.shape[1],len(q),c['storage'],c['query_storage'],c['op'],c['k'],
  c['radius'],c['power'],c['metric'],c['algorithm'],c['leaf'],c['variant'],c['mode'],c['clf_k'],c['weights'],c['threshold']]
 return ' '.join(map(str,head))+'\n'+'\n'.join(' '.join(map(str,row)) for row in [*x,*q])+'\n'


def owned_column_boundary(c,x):
 """Separate ownership-contract probe; never replaces the raw Source result."""
 if not (c['family']==2 and c['op']==1 and c['storage']==0):return None
 nan_boundary=c['metric']=='nan_euclidean' and c['kind']==1 and c['radius']==0
 maha_boundary=c['metric']=='mahalanobis' and c['variant']=='none' and c['algorithm']=='brute'
 if not (nan_boundary or maha_boundary):return None
 selected=np.ascontiguousarray(x[:,[0,2]])
 cfg=dict(metric=c['metric'],algorithm=c['algorithm'],mode=c['mode'],leaf_size=c['leaf'],n_jobs=1)
 graph=KNeighborsTransformer(n_neighbors=c['k'],**cfg) if c['kind']==0 else RadiusNeighborsTransformer(radius=c['radius'],**cfg)
 z=graph.fit_transform(selected)
 parameters.check_source_graph(z)
 if z.nnz/z.shape[0]/z.shape[1] < c['threshold']:
  values=[np.array([1,*z.shape,z.nnz]),z.indptr+1,z.indices+1,z.data]
 else:values=[np.array([0,*z.shape,z.shape[0]*z.shape[1]]),np.array([],int),np.array([],int),z.toarray().ravel()]
 names=['graph__'+name for name in graph.get_feature_names_out()]
 return dict(values=values,integer=[0,1,2],names=names)
