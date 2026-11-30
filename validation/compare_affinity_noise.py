"""Relative-only comparison of subnormal-scale AP perturbations against sklearn."""
import argparse,hashlib,json,subprocess,warnings,os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='2')
from pathlib import Path
import numpy as np,sklearn
from sklearn.cluster import AffinityPropagation
import sklearn.cluster._affinity_propagation as source

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--exe',required=True,type=Path);ap.add_argument('--report',required=True,type=Path)
 a=ap.parse_args();root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 paths=[a.exe,Path(__file__),Path(source.__file__),root/'src/sklearn_cluster.f90',root/'src/sklearn_legacy_rng.f90']
 frozen={str(p.resolve()):sha(p) for p in paths};cases=[];lines=[]
 for seed in [0,7,42,2026,2147483647]:
  for n in [2,3,7,17,32,65]:
   x=np.zeros((n,n));preference=np.linspace(-.1,.2,n)
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');model=AffinityPropagation(affinity='precomputed',preference=preference,random_state=seed,max_iter=1,convergence_iter=5).fit(x.copy())
   cases.append(((seed,n),model));lines.append(f'1 {n} {n} 1 2 {n} .5 1 5 {seed}')
   lines += [' '.join(map(str,row)) for row in np.vstack([x,x[:1]])]
   lines.append(' '.join(map(str,preference)))
 payload='\n'.join(lines)+'\n';p=subprocess.run([str(a.exe.resolve())],input=payload,text=True,capture_output=True,timeout=60)
 assert p.returncode==0,(p.stdout[-2000:],p.stderr)
 rows=iter(p.stdout.splitlines());noise_values=0;maximum=0.
 for label,model in cases:
  n=label[1];header=np.fromstring(next(rows),sep=' ',dtype=int)
  np.testing.assert_array_equal(header,[n,model.n_iter_,0,len(model.cluster_centers_indices_)])
  np.testing.assert_array_equal(np.fromstring(next(rows),sep=' ',dtype=int)-1,model.cluster_centers_indices_)
  np.testing.assert_array_equal(np.fromstring(next(rows),sep=' ',dtype=int),model.labels_)
  actual=np.array([np.fromstring(next(rows),sep=' ') for _ in range(n)])
  mask=~np.eye(n,dtype=bool);want=model.affinity_matrix_[mask];got=actual[mask]
  assert np.all(np.abs(want)<1e-303) and np.all(want!=0)
  np.testing.assert_allclose(got,want,rtol=3e-15,atol=0,err_msg=str(label))
  maximum=max(maximum,float(np.max(np.abs((got-want)/want))));noise_values+=len(want)
 assert next(rows,None) is None
 assert all(sha(p)==v for p,v in frozen.items())
 report=dict(verification_complete=True,sklearn=sklearn.__version__,cases=len(cases),noise_values=noise_values,max_relative_error=maximum,rtol=3e-15,atol=0,inputs_sha256=frozen,input_sha256=hashlib.sha256(payload.encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))
if __name__=='__main__':main()
