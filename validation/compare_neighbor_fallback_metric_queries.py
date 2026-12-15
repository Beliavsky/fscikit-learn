"""Exercise new metrics through the unchanged fitted-query reference harness."""
import itertools,os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
import numpy as np
import compare_supervised_neighbor_queries as harness
from compare_neighbor_fallback_metrics import METRICS

def fixtures():
 index=0
 for model,metric,scenario in itertools.product(range(4),METRICS,['signed','constant','missing','all_missing']):
  families=[0,1,2] if model<2 else [3,4]
  for query_storage,implicit,family,seed,sort,radius in itertools.product([0,1],[0,1],families,[0,42],[0] if model<2 else [0,1],[.8] if model<2 else [0.,.8,3.]):
   yield dict(model=model,scenario=scenario,family=family,n=9,p=2 if metric=='haversine' else 4,m=3,storage=0,query_storage=query_storage,implicit=implicit,fit_k=2,query_k=-1 if index%2==0 else 3,fit_radius=radius,query_radius=radius/2,metric=metric,power=2.,sort=sort,mode='distance' if index%3 else 'connectivity',mutate=(index//2)%2,outputs=1+(index//4)%2,seed=seed)
   index+=1
  for seed in [0,42]:
   yield dict(model=model,scenario=scenario,family=0 if model<2 else 3,n=9,p=2 if metric=='haversine' else 4,m=3,storage=1,query_storage=1,implicit=0,fit_k=2,query_k=2,fit_radius=1.,query_radius=1.,metric=metric,power=2.,sort=0,mode='distance',mutate=0,outputs=1,seed=seed)

def case_data(c):
 rng=np.random.RandomState(c['seed']);x=rng.normal(size=(c['n'],c['p']));q=rng.normal(size=(c['m'],c['p']))
 if c['metric']=='haversine':x=rng.uniform(-1,1,x.shape);q=rng.uniform(-1,1,q.shape)
 if c['seed']==42:x=(x>0).astype(float);q=(q>0).astype(float)
 x[1]=x[0];x[2]=0;q[0]=x[0]
 if c['scenario']=='constant':x[:3]=2.;q[1]=-1.
 if c['scenario']=='missing':
  x[0,0]=np.nan;x[1,-1]=np.nan;q[0]=x[0];q[1,1]=np.nan
 if c['scenario']=='all_missing':x[0]=np.nan;q[1]=np.nan
 return x,q

def main():
 from pathlib import Path
 import argparse,json,scipy
 import scipy.spatial.distance as distance
 import scipy.spatial._distance_pybind as pybind
 import scipy.spatial._distance_wrap as wrap
 parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--report',type=Path,required=True)
 args,_=parser.parse_known_args()
 paths=[Path(__file__),*[Path(mod.__file__) for mod in [distance,pybind,wrap]],harness.ROOT/'src/sklearn_neighbor_query.f90',harness.ROOT/'src/sklearn_pairwise_chunks.f90']
 frozen={str(path.resolve()):harness.sha(path) for path in paths}
 harness.fixtures=fixtures;harness.case_data=case_data
 try:
  harness.main()
 finally:
  assert all(harness.sha(path)==digest for path,digest in frozen.items())
  if args.report.is_file():
   report=json.loads(args.report.read_text());report['inputs'].update(frozen)
   report.update(numpy=np.__version__,scipy=scipy.__version__)
   args.report.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
