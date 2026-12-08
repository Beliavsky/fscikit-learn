"""Pinned sklearn 1.6.1 Johnson-Lindenstrauss array and 64-bit references."""
from pathlib import Path
import io,json,itertools,warnings
import numpy as np
import sklearn,scipy
from sklearn.random_projection import johnson_lindenstrauss_min_dim
OUT=Path(__file__).resolve().parents[1]/'validation/results/jl_arrays'
def oracle():
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 OUT.mkdir(exist_ok=True);entries=[]
 for kind,mode,seed in itertools.product(range(3),range(4),[13,71]):
  rng=np.random.RandomState(seed)
  if kind==0:n=rng.randint(1,2**31-1,size=24).astype(np.int32);n[:4]=[1,2,100,2**31-1]
  elif kind==1:
   n=rng.randint(1,10**15,size=24,dtype=np.int64);n[:4]=[1,2,2**31,2**63-1]
  else:n=np.exp(rng.uniform(-700,700,size=24));n[:4]=[.1,.5,1.,2.5]
  eps=np.resize([.1,.5,.9,1e-6,1e-4,np.nextafter(1.,0.)],24)
  if mode==0:eps[:]=.1
  if mode==1:eps[:]=.5
  if mode==3:n[:]=n[3]
  kwargs={} if mode==0 else dict(eps=eps[0] if mode==1 else eps.reshape((4,6),order='F'))
  argument=n[0] if mode==3 else n.reshape((4,6),order='F')
  expected=johnson_lindenstrauss_min_dim(argument,**kwargs).ravel(order='F')
  s=io.StringIO();s.write(f'{kind} {mode}\n')
  for a in [n,eps,expected]:s.write(' '.join(str(v) for v in a)+'\n')
  entries.append(s.getvalue())
 guards=[]
 for mode,n,eps in [('zero_n',0,.1),('negative_n',-1,.1),('zero_eps',10,0.),('one_eps',10,1.),('negative_eps',10,-.1)]:
  try:johnson_lindenstrauss_min_dim(np.array([2,n]),eps=np.array([.5,eps]))
  except ValueError as e:guards.append(dict(mode=mode,message=str(e)))
  else:raise AssertionError(mode)
 (OUT/'reference.txt').write_text(str(len(entries))+'\n'+''.join(entries))
 result=dict(configurations=len(entries),accepted=len(entries),rejected=[],guards=guards,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
 (OUT/'source_summary.json').write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':print(oracle()['accepted'],'JL array configurations')
