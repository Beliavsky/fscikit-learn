"""Raw sklearn named-parameter fixtures; no numerical reference substitutions."""
from pathlib import Path
import os,hashlib,importlib,re
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
CASES={'minkowski':['none','weights','weighted','weighted_half','p1','p2','p3','p_half','p_zero','p_nan'],
 'seuclidean':['none','variance','variance_wrong','variance_zero'],
 'mahalanobis':['none','precision','covariance','covariance_precision','precision_wrong']}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

class UnsafeSourceGraph(RuntimeError):
 """Source emitted invalid CSR indices; do not call its unsafe dense scatter."""
 def __init__(self, graph):
  self.details=dict(shape=list(graph.shape),indptr=graph.indptr.tolist(),
   indices=graph.indices.tolist(),data=graph.data.tolist(),dense_conversion_attempted=False)
  super().__init__('Source neighbor graph contains out-of-range column indices; dense conversion skipped')

def check_source_graph(graph):
 if np.any(graph.indices<0) or np.any(graph.indices>=graph.shape[1]):
  raise UnsafeSourceGraph(graph)

def checked_dense_graph(graph):
 check_source_graph(graph)
 return graph.toarray()
def parameters(which,features):
 v=1.+.25*np.arange(1,features+1);w=.25+.5*np.arange(1,features+1);vi=np.diag(1/v)
 if features>1:vi[0,1]=vi[1,0]=.05
 if which=='none':return {}
 if which=='weights':return dict(w=w)
 if which=='weighted':return dict(p=3.,w=w)
 if which=='weighted_half':return dict(p=.5,w=w)
 if which in ['p1','p2','p3','p_half','p_zero','p_nan']:
  return dict(p={'p1':1.,'p2':2.,'p3':3.,'p_half':.5,'p_zero':0.,'p_nan':np.nan}[which])
 if which=='variance':return dict(V=v)
 if which=='variance_wrong':return dict(V=np.r_[v,1.])
 if which=='variance_zero':return dict(V=np.zeros(features))
 if which=='precision':return dict(VI=vi)
 if which=='precision_wrong':return dict(VI=np.ones((features+1,features+1)))
 if which=='covariance':return dict(V=np.diag(v))
 if which=='covariance_precision':return dict(V=np.diag(v),VI=vi)
 raise ValueError(which)
def error_text(error):return re.sub(r'0x[0-9a-fA-F]+','0xADDRESS',type(error).__name__+': '+str(error))
def reference_inputs():
 modules=['sklearn.neighbors._base','sklearn.neighbors._classification','sklearn.neighbors._regression',
  'sklearn.neighbors._kd_tree','sklearn.neighbors._ball_tree','sklearn.metrics.pairwise','sklearn.metrics._dist_metrics',
  'sklearn.metrics._pairwise_distances_reduction._datasets_pair','sklearn.metrics._pairwise_distances_reduction._argkmin',
  'sklearn.metrics._pairwise_distances_reduction._radius_neighbors',
  'sklearn.metrics._pairwise_distances_reduction._argkmin_classmode',
  'sklearn.metrics._pairwise_distances_reduction._radius_neighbors_classmode',
  'scipy.spatial.distance','scipy.spatial._distance_pybind','scipy.spatial._distance_wrap',
  'scipy.stats._stats_py','numpy.linalg._linalg','numpy.linalg._umath_linalg','numpy._core._multiarray_umath']
 paths=[Path(importlib.import_module(name).__file__) for name in modules]
 paths+=list((Path(np.__file__).parent.parent/'numpy.libs').glob('*openblas*.dll'))
 return paths
