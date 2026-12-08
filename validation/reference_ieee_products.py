"""NumPy real64 products at exponent/rounding boundaries (original test code)."""
from pathlib import Path
import hashlib,itertools,json
import numpy as np

def oracle(out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 rng=np.random.RandomState(6241);huge=np.finfo(float).max;tiny=np.finfo(float).tiny;small=np.nextafter(0.,1.)
 special=[0.,-0.,small,-small,tiny,-tiny,1.,-1.,2.,-2.,np.sqrt(huge),-np.sqrt(huge),huge,-huge,np.inf,-np.inf,np.nan]
 pairs=list(itertools.product(special,repeat=2))
 a=np.ldexp(rng.uniform(.5,1,size=2000),rng.randint(1,1025,size=2000))
 with np.errstate(all='ignore'):
  for v in a:
   edge=huge/v
   if not np.isfinite(edge):edge=huge
   near=[edge,np.nextafter(edge,0.),np.nextafter(np.nextafter(edge,0.),0.),np.nextafter(edge,np.inf),np.nextafter(np.nextafter(edge,np.inf),np.inf)]
   for z in near:
    for s,t in itertools.product([1.,-1.],repeat=2):pairs.extend([(s*v,t*z),(t*z,s*v)])
  for _ in range(20000):
   left=np.ldexp(rng.uniform(.5,1),rng.randint(-1073,1025));right=np.ldexp(rng.uniform(.5,1),rng.randint(-1073,1025));pairs.append((left*rng.choice([-1,1]),right*rng.choice([-1,1])))
  with (out/'reference.txt').open('w') as f:
   f.write(str(len(pairs))+'\n')
   for left,right in pairs:f.write(' '.join(format(v,'.17g') for v in [left,right,np.multiply(np.float64(left),np.float64(right))])+'\n')
 from numpy._core import _multiarray_umath
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 result=dict(cases=len(pairs),numpy=np.__version__,binary=str(Path(_multiarray_umath.__file__).resolve()),binary_sha256=sha(_multiarray_umath.__file__),reference_sha256=sha(out/'reference.txt'))
 (out/'source_summary.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
 print(oracle(Path(__file__).resolve().parents[1]/'validation/results/adaboost_r2_states/products'))
