"""Exercise new metrics through the unchanged fitted-query reference harness."""
import itertools
import numpy as np
import compare_supervised_neighbor_queries as harness
from compare_supervised_neighbor_metrics import METRICS

def fixtures():
 index=0
 for model,metric in itertools.product(range(4),METRICS):
  families=[0,1,2] if model<2 else [3,4]
  for query_storage,implicit,family,seed,sort,radius in itertools.product([0,1],[0,1],families,[0,42],[0] if model<2 else [0,1],[.8] if model<2 else [0.,.8,3.]):
   yield dict(model=model,family=family,n=9,p=2 if metric=='haversine' else 4,m=3,storage=0,query_storage=query_storage,implicit=implicit,fit_k=2,query_k=-1 if index%2==0 else 3,fit_radius=radius,query_radius=radius/2,metric=metric,power=2.,sort=sort,mode='distance' if index%3 else 'connectivity',mutate=(index//2)%2,outputs=1+(index//4)%2,seed=seed)
   index+=1
  for seed in [0,42]:
   yield dict(model=model,family=0 if model<2 else 3,n=9,p=2 if metric=='haversine' else 4,m=3,storage=1,query_storage=1,implicit=0,fit_k=2,query_k=2,fit_radius=1.,query_radius=1.,metric=metric,power=2.,sort=0,mode='distance',mutate=0,outputs=1,seed=seed)

def case_data(c):
 rng=np.random.RandomState(c['seed']);x=rng.normal(size=(c['n'],c['p']));q=rng.normal(size=(c['m'],c['p']))
 if c['metric']=='haversine':x=rng.uniform(-1,1,x.shape);q=rng.uniform(-1,1,q.shape)
 if c['seed']==42:x=(x>0).astype(float);q=(q>0).astype(float)
 x[1]=x[0];x[2]=0;q[0]=x[0]
 return x,q

if __name__=='__main__':
 harness.fixtures=fixtures;harness.case_data=case_data;harness.main()
