"""Strict fixed-coefficient public LogisticRegression/CV log-probability tests."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression,LogisticRegressionCV
from sklearn.frozen import FrozenEstimator
from sklearn.exceptions import NotFittedError
from scipy.sparse import csr_matrix
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 out=args.results_dir;out.mkdir(exist_ok=True,parents=True)
 sources={inspect.getsourcefile(c) for c in [LogisticRegression,LogisticRegressionCV,FrozenEstimator]}
 report=dict(status='running',sklearn=sklearn.__version__,source_hashes={p:sha(p) for p in sources},executable_sha256=sha(args.executable),cases=[],failures=[],source_rejections=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 for cls in [LogisticRegression,LogisticRegressionCV]:
  try:cls().predict_log_proba(np.zeros((1,1)))
  except NotFittedError:report['source_rejections'].append(cls.__name__)
  else:raise AssertionError('Source accepted unfitted log probabilities')
 configs=[cfg for cfg in itertools.product(range(2),[2,3,5],[1,5,35],range(3),range(2),range(2)) if not(cfg[4]==1 and cfg[3]==2)]
 for index,(which,k,p,mode,liblinear,extreme) in enumerate(configs,1):
  rng=np.random.RandomState(113+p+k);coef=rng.normal(0,.4,(1 if k==2 else k,p));intercept=rng.normal(0,.2,len(coef));query=rng.normal(0,.5,(9,p));query[abs(query)<.2]=0
  if extreme:query*=1000
  cls=LogisticRegression if which==0 else LogisticRegressionCV
  model=cls(solver='liblinear' if liblinear else 'lbfgs',multi_class=['auto','ovr','multinomial'][mode]);model.classes_=np.array([-5,3,17,25,80])[:k];model.coef_=coef;model.intercept_=intercept;model.n_features_in_=p
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always');parts=[model.predict_log_proba(query),model.predict_log_proba(csr_matrix(query)),FrozenEstimator(model).predict_log_proba(query)]
  expected=np.concatenate([a.ravel(order='F') for a in parts]);prefix=out/f'case_{index:04}';input_path=Path(str(prefix)+'_input.txt')
  lines=[' '.join(map(str,[which,k,p,len(query),mode,liblinear]))]+[' '.join(format(v,'.17g') for v in row) for row in coef]+[' '.join(format(v,'.17g') for v in intercept)]+[' '.join(format(v,'.17g') for v in row) for row in query]
  input_path.write_text('\n'.join(lines)+'\n');np.savetxt(str(prefix)+'_source.txt',expected)
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],text=True,capture_output=True,timeout=60);Path(str(prefix)+'_actual.txt').write_text(proc.stdout+proc.stderr)
  actual=np.fromstring(proc.stdout,sep=' ');case=dict(case=index,configuration=[which,k,p,mode,liblinear,extreme],warnings=[str(w.message) for w in caught]);report['cases'].append(case)
  if proc.returncode or actual.shape!=expected.shape:report['failures'].append(dict(case=index,reason='native failure or shape',returncode=proc.returncode,expected_size=len(expected),actual_size=len(actual)))
  else:
   finite=np.isfinite(expected)&np.isfinite(actual);case['max_difference']=float(np.max(abs(actual[finite]-expected[finite]),initial=0));case['nonfinite_count']=int(np.count_nonzero(~np.isfinite(expected)))
   if not np.allclose(actual,expected,rtol=2e-12,atol=2e-12,equal_nan=True):report['failures'].append(dict(case=index,reason='numeric mismatch',difference=case['max_difference']))
  if index%10==0:save()
 assert all(sha(p)==h for p,h in report['source_hashes'].items()) and sha(args.executable)==report['executable_sha256']
 report['status']='failed' if report['failures'] else 'passed';save();print(report['status'],len(configs),'log-probability cases',len(report['failures']),'differences',flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
