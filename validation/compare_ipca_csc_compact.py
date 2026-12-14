"""Existing raw CSC reference grid, without per-case request/response artifacts."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.decomposition import IncrementalPCA
import compare_incremental_csc as ref
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args();records=[];digest=hashlib.sha256();accepted=rejected=0
 for number,c in enumerate(ref.fixtures()):
  n,p=c['n'],c['p'];rng=np.random.RandomState(814+n+p);data=rng.normal(size=(n,p))*np.linspace(1,3,p)+np.linspace(0,2,p);q=rng.normal(size=(5,p))+np.linspace(0,2,p);data[abs(data)<.2]=0;q[abs(q)<.2]=0
  x=ref.storage(data,c['variant']);m=IncrementalPCA(n_components=c['k'] or None,batch_size=c['b'],whiten=bool(c['w']));error=None
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');m.fit(data);z=m.fit_transform(x);t=m.transform([q,csr_matrix(q),csc_matrix(q)][c['qformat']]);back=m.inverse_transform([t,csr_matrix(t),csc_matrix(t)][c['iformat']])
   arrays=[m.components_,m.mean_,m.var_,m.singular_values_,m.explained_variance_,m.explained_variance_ratio_,[m.noise_variance_],[m.n_samples_seen_,m.n_features_in_,m.n_components_,m.batch_size_],z,t,back];want=np.concatenate([np.asarray(v).ravel(order='F') for v in arrays])
  except (ValueError,TypeError) as e:error=str(e)
  header=[n,p,5,c['k'],c['b'],c['w'],c['variant'],c['qformat'],c['iformat']];payload=' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g') for v in mat.ravel(order='F'))+'\n' for mat in [data,q]);digest.update(payload.encode())
  proc=subprocess.run([str(a.executable)],input=payload,text=True,capture_output=True);detail=dict(index=number,config=c,source_error=error,returncode=proc.returncode,passed=False)
  if error:
   rejected+=1;output=proc.stdout+proc.stderr;detail['passed']=proc.returncode!=0 and 'IncrementalPCA sparse input must be finite' in output and not any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  else:
   accepted+=1;got=np.fromstring(proc.stdout,sep=' ') if proc.returncode==0 else np.empty(0)
   if got.shape==want.shape:
    finite=np.isfinite(got)&np.isfinite(want);detail['max_scaled_error']=float(np.max(abs(got[finite]-want[finite])/(1+abs(want[finite])),initial=0));detail['passed']=bool(np.allclose(got,want,rtol=3.e-8,atol=3.e-8,equal_nan=True))
   else:detail['diagnostic']=(proc.stdout+proc.stderr)[-1000:]
  if not detail['passed']:records.append(detail)
 report=dict(configurations=number+1,accepted=accepted,rejected=rejected,strict_parity=not records,failures=records,validator_sha256=sha(__file__),reference_validator_sha256=sha(ref.__file__),executable_sha256=sha(a.executable),input_sha256=digest.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='failures'},indent=2))
if __name__=='__main__':main()
