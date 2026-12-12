"""Source pinv cutoff, economy factors, model inverse maps and cache transitions."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy,scipy.sparse as sp
from scipy.linalg import pinv
import sklearn
from sklearn.random_projection import GaussianRandomProjection,SparseRandomProjection
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
vector=lambda a:' '.join(format(v,'.17g') for v in np.asarray(a).ravel(order='F'))+'\n'

def fixtures():
 for seed in [0,42]:
  rng=np.random.RandomState(seed)
  for m,n in [(1,1),(1,7),(7,1),(2,2),(3,7),(7,3),(5,5),(9,17),(17,9)]:
   base=rng.normal(size=(m,n))
   for pattern in ['normal','zero','dependent','diagonal_cutoff_low','diagonal_cutoff_equal','diagonal_cutoff_high']:
    a=base.copy()
    if pattern=='zero':a[:]=0
    if pattern=='dependent':
     if m>1:a[-1]=a[0]
     elif n>1:a[:,-1]=a[:,0]
    if pattern.startswith('diagonal'):
     a[:]=0
     for i in range(min(m,n)):a[i,i]=1/(i+1)
     if min(m,n)>1:a[min(m,n)-1,min(m,n)-1]=max(m,n)*np.finfo(float).eps*{'low':.5,'equal':1.,'high':2.}[pattern.rsplit('_',1)[1]]
    for scale in [1e-150,1.,1e150]:yield dict(seed=seed,m=m,n=n,pattern=pattern,scale=scale),a*scale
 for scale in [1e-310,1e-300,1e300]:
  for shape in [(1,1),(2,2),(2,3),(3,2)]:
   a=np.zeros(shape);np.fill_diagonal(a,scale)
   yield dict(seed=0,m=shape[0],n=shape[1],pattern='extreme_diagonal',scale=scale),a

def missing_cache():
 model=GaussianRandomProjection(compute_inverse_components=True)
 model.components_=np.eye(2);model.n_components_=2;model.n_features_in_=2
 return model.inverse_transform(np.eye(2))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True)
 args=ap.parse_args();out=args.results_dir;out.mkdir(parents=True,exist_ok=True)
 assert sklearn.__version__=='1.6.1' and scipy.__version__=='1.15.3'
 paths={inspect.getsourcefile(o) for o in [pinv,GaussianRandomProjection,SparseRandomProjection]}
 report=dict(status='running',sklearn=sklearn.__version__,scipy=scipy.__version__,source_hashes={p:sha(p) for p in paths},cases=[],failures=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 number=0
 for fixture,a in fixtures():
  m,n=a.shape;z=np.sin(np.arange(3*m).reshape(3,m)+.2)
  for kind,storage,cache in itertools.product([0,1],[0,1],[0,1,2]):
   number+=1;label=f'case_{number:05}';path=out/(label+'_input.txt');path.write_text(vector([m,n,3,kind,storage,cache])+vector(a)+vector(z))
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always');expected_inverse,rank=pinv(a,return_rank=True,check_finite=False)
    model=(SparseRandomProjection if kind else GaussianRandomProjection)(n_components=m,compute_inverse_components=cache!=0)
    model.components_=sp.csr_matrix(a) if kind and storage else a.copy();model.n_components_=m;model.n_features_in_=n
    if cache:model.inverse_components_=expected_inverse.copy()
    if cache==2:model.compute_inverse_components=False;model.components_*=2
    latent=sp.csr_matrix(z) if kind==0 and storage else z
    expected_back=model.inverse_transform(latent)
   expected=np.concatenate([expected_inverse.ravel(order='F'),expected_back.ravel(order='F')]);np.savetxt(out/(label+'_source.txt'),expected)
   proc=subprocess.run([str(args.executable.resolve()),str(path.resolve())],text=True,capture_output=True);(out/(label+'_actual.txt')).write_text(proc.stdout+proc.stderr)
   current=dict(case=number,**fixture,kind=kind,storage=storage,cache=cache,source_rank=int(rank),input_sha256=sha(path),source_warnings=[str(w.message) for w in caught]);report['cases'].append(current)
   if proc.returncode:report['failures'].append(dict(case=number,reason='native failure'));save();continue
   actual=np.fromstring(proc.stdout,sep=' ')
   if actual.shape!=expected.shape:report['failures'].append(dict(case=number,reason='output shape'));save();continue
   finite=np.isfinite(expected)&np.isfinite(actual);current['max_scaled_difference']=float(np.max(abs(actual[finite]-expected[finite])/np.maximum(1,abs(expected[finite])),initial=0))
   if not np.allclose(actual,expected,rtol=2e-10,atol=2e-11,equal_nan=True):report['failures'].append(dict(case=number,reason='numeric mismatch',difference=current['max_scaled_difference']))
   if number%25==0:save()
 report['source_guards']=[]
 for name,action in [('nonfinite',lambda:pinv(np.array([[np.nan]]),check_finite=False)),('cache_unfitted',lambda:missing_cache())]:
  try:action()
  except (ValueError,AttributeError) as error:report['source_guards'].append(dict(case=name,exception=type(error).__name__))
  else:raise AssertionError('Source accepted '+name)
 report['status']='failed' if report['failures'] else 'passed';save();print(f"{report['status']}: {number} projection inverse configurations, {len(report['failures'])} differences",flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
