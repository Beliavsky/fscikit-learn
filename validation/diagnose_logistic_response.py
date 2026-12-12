"""Compare loss/gradient arithmetic at actual sklearn L-BFGS trial points."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn,scipy
from sklearn.linear_model import LogisticRegression,_logistic
from sklearn.linear_model._linear_loss import LinearModelLoss
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path);ap.add_argument('--defaults',action='store_true');args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 out=args.results_dir;out.mkdir(exist_ok=True,parents=True)
 c,tol,max_iter=(1.,1e-4,100) if args.defaults else (.8,1e-12,500)
 sources={inspect.getsourcefile(c) for c in [LogisticRegression,LinearModelLoss]}
 report=dict(status='running',sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__,constructor_defaults=args.defaults,source_hashes={p:sha(p) for p in sources},executable_sha256=sha(args.executable),cases=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 for index,(seed,p,variant,phase) in enumerate(itertools.product([0,7,42],[3,5],range(3),[0,2,3]),1):
  rng=np.random.RandomState(seed+131);x=rng.normal(0,.4,(17,p));query=rng.normal(0,.5,(7,p))
  if variant==2:x[:,1]=x[:,0]*.7+.03*rng.normal(size=17)
  if phase==2:x=x+1
  elif phase==3:x=x*.7+2
  y=np.arange(17)%2;trials=[];original=_logistic.optimize.minimize
  def traced(fun,w0,*a,**kw):
   def capture(w,*params):
    value,gradient=fun(w,*params);trials.append((w.copy(),float(value),gradient.copy(),x@w[:-1]+w[-1]));return value,gradient
   return original(capture,w0,*a,**kw)
  _logistic.optimize.minimize=traced
  try:
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always');model=(LogisticRegression() if args.defaults else LogisticRegression(C=c,tol=tol,max_iter=max_iter)).fit(x,y)
    expected=[model.coef_.ravel(),model.intercept_,model.decision_function(query),model.predict_proba(query).ravel(order='F'),model.predict_log_proba(query*1000).ravel(order='F')]
  finally:_logistic.optimize.minimize=original
  prefix=out/f'case_{index:04}';input_path=Path(str(prefix)+'_input.txt')
  lines=[f'17 {p} 7 {len(trials)} {c} {tol} {max_iter}']
  lines+=[' '.join(format(v,'.17g') for v in row) for row in x]
  lines+=[' '.join(format(v,'.17g') for v in row) for row in query]
  lines+=[' '.join(map(str,y))]+[' '.join(format(v,'.17g') for v in t[0]) for t in trials];input_path.write_text('\n'.join(lines)+'\n')
  source_points=np.array([np.r_[t[1],t[2],t[3]] for t in trials]);np.savetxt(str(prefix)+'_source_points.txt',source_points)
  expected=np.r_[model.n_iter_[0],*expected];np.savetxt(str(prefix)+'_source_model.txt',expected)
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],capture_output=True,text=True,timeout=60)
  Path(str(prefix)+'_actual.txt').write_text(proc.stdout+proc.stderr);assert proc.returncode==0,(index,proc.stdout[-500:])
  solver=next(line.split()[1] for line in proc.stdout.splitlines() if line.startswith('#solver '))
  actual=np.fromstring(' '.join(line for line in proc.stdout.splitlines() if not line.startswith('#')),sep=' ');width=1+p+1+17;stop=len(trials)*width
  points=actual[:stop].reshape(len(trials),width);actual_model=actual[stop:]
  assert actual_model.shape==expected.shape
  item=dict(case=index,native_solver=solver,fit_matches=bool(np.allclose(actual_model,expected,rtol=2e-9,atol=2e-10,equal_nan=True)),seed=seed,features=p,variant=variant,phase=phase,trials=len(trials),source_iterations=int(model.n_iter_[0]),native_iterations=int(actual_model[0]),warnings=[str(w.message) for w in caught])
  for field,left,right in [('loss',points[:,0],source_points[:,0]),('gradient',points[:,1:p+2],source_points[:,1:p+2]),('raw',points[:,p+2:],source_points[:,p+2:]),('coefficients',actual_model[1:p+2],expected[1:p+2]),('responses',actual_model[p+2:],expected[p+2:])]:
   finite=np.isfinite(left)&np.isfinite(right);item[field]=dict(exact=int(np.count_nonzero(left==right)),size=left.size,max_difference=float(np.max(abs(left[finite]-right[finite]),initial=0)))
  report['cases'].append(item)
  if index%10==0:save()
 assert all(sha(p)==h for p,h in report['source_hashes'].items()) and sha(args.executable)==report['executable_sha256']
 report['status']='diagnosed';save();print('Diagnosed',len(report['cases']),'binary logistic fits',flush=True)
if __name__=='__main__':main()
