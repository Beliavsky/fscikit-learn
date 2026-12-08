"""IncrementalPCA generative covariance/precision against sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np,scipy,sklearn
from sklearn.decomposition import IncrementalPCA
OUT=Path(__file__).resolve().parents[1]/'validation/results/incremental_probability'

def fixtures():
 for p in [1,3,6]:
  for k,w,noise,variance in itertools.product(range(p+1),[0,1],[0.,.2,-.2,np.nan,np.inf],['regular','zero','equal','nan']):
   components=np.eye(p)[:k].copy();values=np.linspace(3.,1.,k)
   if variance=='zero':values[:]=0
   if variance=='equal':values[:]=noise
   if variance=='nan' and k:values[-1]=np.nan
   for method in [0,1]:yield dict(p=p,k=k,w=w,noise=noise,components=components,variance=values,method=method,kind='fixed')
 # Rotated bases exercise off-diagonal inverses without changing estimator state.
 for seed,p,k,w,noise in itertools.product([7,77],[3,6],[1,3],[0,1],[0.,.2,-.2]):
  rng=np.random.RandomState(seed);q=np.linalg.qr(rng.normal(size=(p,p)))[0]
  for method in [0,1]:yield dict(p=p,k=k,w=w,noise=noise,components=q[:k],variance=np.linspace(3.,1.,k),method=method,kind='rotated')

def encode(c):
 return f"{c['p']} {c['k']} {c['w']} {c['method']} {c['noise']:.17g}\n"+''.join(' '.join(format(float(v),'.17g')for v in a.ravel(order='F'))+'\n'for a in [c['components'],c['variance']])

def oracle():
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 OUT.mkdir(exist_ok=True);records=[]
 for number,c in enumerate(fixtures()):
  model=IncrementalPCA(whiten=bool(c['w']));model.components_=c['components'].copy();model.explained_variance_=c['variance'].copy();model.noise_variance_=c['noise'];model.n_components_=c['k']
  error=None;value=None
  with warnings.catch_warnings(),np.errstate(all='ignore'):
   warnings.simplefilter('ignore')
   try:value=(model.get_covariance()if c['method']==0 else model.get_precision())
   except (ValueError,np.linalg.LinAlgError)as exc:error=type(exc).__name__+': '+str(exc)
  records.append(dict(case=number,config={k:v for k,v in c.items()if k not in ['components','variance']},input=encode(c),source=None if value is None else value.tolist(),source_error=error,differences=[]))
 accepted=[r for r in records if r['source_error']is None];rejected=[r for r in records if r['source_error']is not None]
 (OUT/'reference.txt').write_text(str(len(accepted))+'\n'+''.join(r['input']for r in accepted))
 (OUT/'source_summary.json').write_text(json.dumps(dict(configurations=len(records),accepted=len(accepted),rejected=len(rejected)),indent=2)+'\n')
 (OUT/'oracle.json').write_text(json.dumps(records,indent=2)+'\n');return records

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();records=oracle();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 files=[Path(__file__),args.executable,Path(__file__).resolve().parents[1]/'src/sklearn_incremental_pca.f90',Path(sklearn.__file__).parent/'decomposition/_base.py'];frozen={str(p.resolve()):sha(p)for p in files}
 accepted=[r for r in records if r['source_error']is None]
 with tempfile.TemporaryDirectory(prefix='fsklearn-ipca-probability-inputs-')as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt';inp.write_bytes((OUT/'reference.txt').read_bytes());p=subprocess.run([str(args.executable),str(inp),str(out)],capture_output=True,text=True)
  assert p.returncode==0,(p.stdout,p.stderr);lines=iter(out.read_text().splitlines())
  for i,r in enumerate(accepted):
   ident,n=map(int,next(lines).split());assert ident==i+1;actual=np.fromstring(next(lines),sep=' ').reshape((n,n),order='F');expected=np.array(r['source']);r['native']=actual.tolist()
   if not np.array_equal(np.isnan(actual),np.isnan(expected))or not np.array_equal(np.isposinf(actual),np.isposinf(expected))or not np.array_equal(np.isneginf(actual),np.isneginf(expected)):r['differences'].append('nonfinite_masks')
   finite=np.isfinite(expected)
   if not np.allclose(actual[finite],expected[finite],rtol=2e-11,atol=2e-11):r['differences'].append('values')
  for r in records:
   if r['source_error']is None:continue
   inp.write_text('1\n'+r['input']);p=subprocess.run([str(args.executable),str(inp),str(out)],capture_output=True,text=True);r.update(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
   if p.returncode!=1 or 'fscikit-learn:'not in p.stdout or any(x in p.stderr for x in ['SIGFPE','SIGSEGV','Fortran runtime error']):r['differences'].append('rejection')
  guards=[]
  for method in ['covariance','precision']:
   p=subprocess.run([str(args.executable),'unfitted_'+method],capture_output=True,text=True);assert p.returncode==1 and 'fscikit-learn:'in p.stdout;guards.append(method)
 assert frozen=={p:sha(p)for p in frozen};failures=[r['case']for r in records if r['differences']]
 args.report.write_text(json.dumps(dict(configurations=len(records),accepted=len(accepted),rejected=len(records)-len(accepted),failures=failures,guards=guards,inputs_sha256=frozen,records=records),indent=2)+'\n');print('Incremental probability:',len(records),'cases;',len(accepted),'accepted;',len(records)-len(accepted),'rejected; failures',failures);raise SystemExit(bool(failures))

if __name__=='__main__':main()
