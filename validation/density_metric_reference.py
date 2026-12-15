"""Raw sklearn KernelDensity metric/parameter, tree and score contracts."""
import os,itertools
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from sklearn.neighbors import KernelDensity
import neighbor_parameter_reference as parameters
ROOT=parameters.ROOT
METRICS=[('euclidean','none'),('l2','none'),('manhattan','none'),('cityblock','none'),('l1','none'),
 ('chebyshev','none'),('infinity','none'),('minkowski','p3'),('p','p3'),('minkowski','weighted'),
 ('minkowski','p_half'),('minkowski','p_nan'),('seuclidean','variance'),('seuclidean','variance_zero'),
 ('seuclidean','none'),('mahalanobis','precision'),('mahalanobis','covariance'),('mahalanobis','none'),
 ('hamming','none'),('canberra','none'),('braycurtis','none'),('jaccard','none'),('dice','none'),
 ('rogerstanimoto','none'),('russellrao','none'),('sokalmichener','none'),('sokalsneath','none'),
 ('haversine','none'),('pyfunc','callback'),('cosine','none'),('minkowski','p_negative_inf')]
KERNELS=['gaussian','tophat','epanechnikov','exponential','linear','cosine']


def callback(x,y):return np.sqrt(np.sum((x-y)**2))+.125*np.sum(np.abs(x-y))


def fixtures():
 for i,((metric,variant),kernel,algorithm,breadth,approx,weighted,seed) in enumerate(itertools.product(
  METRICS,KERNELS,['auto','kd_tree','ball_tree'],[False,True],[False,True],range(3),[0,42])):
  yield dict(metric=metric,variant=variant,kernel=kernel,algorithm=algorithm,breadth=breadth,weighted=weighted,seed=seed,
   n=[11,33][(i//7)%2],p=2 if metric=='haversine' else 4,m=5,leaf=2 if i%3 else 5,width=.65,
   atol=1e-5 if approx else 0.,rtol=1e-3 if approx else 0.)


def data(c):
 rng=np.random.RandomState(c['seed']);x=rng.normal(size=(c['n'],c['p']));q=rng.normal(size=(c['m'],c['p']))
 if c['seed']==42:x=(x>0).astype(float);q=(q>0).astype(float)
 x[1]=x[0];x[2]=0;q[0]=x[0];q[-1]=2
 weights=1.+.1*np.arange(len(x));weights[::5]=0
 if c['weighted']==2:weights[:]=0
 return x,q,weights


def metric_params(c,p):
 v=1.+.25*np.arange(1,p+1);which=c['variant']
 if which=='callback':return dict(func=callback)
 if which=='weighted':return dict(p=3.,w=v)
 if which=='variance_zero':v[0]=0;return dict(V=v)
 if which=='p_nan':return dict(p=np.nan)
 if which=='p_negative_inf':return dict(p=-np.inf)
 if which=='precision':
  vi=np.diag(1/v)
  if p>1:vi[0,1]=vi[1,0]=.02
  return dict(VI=vi)
 return parameters.parameters(which,p)


def source(c,x,q,weights):
 model=KernelDensity(metric=c['metric'],metric_params=metric_params(c,x.shape[1]),kernel=c['kernel'],
  algorithm=c['algorithm'],bandwidth=c['width'],leaf_size=c['leaf'],breadth_first=c['breadth'],atol=c['atol'],rtol=c['rtol'])
 model.fit(x,sample_weight=weights if c['weighted'] else None)
 training=model.score_samples(x);scores=model.score_samples(q);total=np.array([model.score(x),model.score(q)])
 _,order,nodes,raw_bounds=model.tree_.get_arrays();bounds=np.zeros((2,len(nodes),x.shape[1]));bounds[:len(raw_bounds)]=raw_bounds
 raw=weights if c['weighted'] else np.ones(len(x));masses=np.array([sum(raw[order[v['idx_start']:v['idx_end']]]) for v in nodes])
 spans=np.column_stack([nodes['idx_start']+1,nodes['idx_end'],nodes['is_leaf']])
 draws=model.sample(5,random_state=42) if c['kernel'] in ['gaussian','tophat'] else np.empty((0,x.shape[1]))
 model.metric='invalid';model.metric_params={'p':-1};model.bandwidth=-1;after=model.score_samples(q)
 return [np.array([1 if type(model.tree_).__name__.startswith('KDTree') else 2,len(x),x.shape[1],len(nodes),len(q)]),
  np.array([model.bandwidth_,model.tree_.sum_weight]),training,scores,total,order+1,spans.ravel(),bounds.ravel(),nodes['radius'],masses,draws.ravel(),after]


def request(c,x,q,weights):
 header=[len(x),x.shape[1],len(q),c['leaf'],c['weighted'],int(c['breadth']),c['width'],c['atol'],c['rtol'],c['metric'],c['variant'],c['kernel'],c['algorithm']]
 return ' '.join(map(str,header))+'\n'+'\n'.join(' '.join(map(str,row)) for row in [*x,*q,weights])+'\n'
