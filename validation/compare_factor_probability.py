"""FactorAnalysis covariance, precision, posterior means and likelihoods."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np,scipy,sklearn
from sklearn.decomposition import FactorAnalysis
OUT=Path(__file__).resolve().parents[1]/'validation/results/factor_probability'

def fixtures():
 for p in [1,3,6]:
  for k in sorted({0,1,p}):
   for ctor,kind,noise_kind,method in itertools.product(sorted({-1,0,k,p}),['canonical','dense'],['positive','signed','zero','one_zero','nan','inf','negative_inf'],range(5)):
    rng=np.random.RandomState(72+p+k);comp=np.eye(p)[:k]if kind=='canonical'else rng.normal(size=(k,p))*.2;noise=np.linspace(.5,1.5,p)
    if noise_kind=='signed':noise[::2]*=-1
    if noise_kind=='zero':noise[:]=0
    if noise_kind=='one_zero':noise[0]=0
    if noise_kind=='nan':noise[0]=np.nan
    if noise_kind=='inf':noise[0]=np.inf
    if noise_kind=='negative_inf':noise[0]=-np.inf
    yield dict(p=p,k=k,ctor=ctor,kind=kind,noise_kind=noise_kind,method=method,components=comp,noise=noise,mean=np.linspace(-.3,.3,p),x=rng.normal(size=(3,p)))

def encode(c):
 return f"{c['p']} {c['k']} {c['ctor']} {c['method']}\n"+''.join(' '.join(format(float(v),'.17g')for v in a.ravel(order='F'))+'\n'for a in [c['components'],c['noise'],c['mean'],c['x']])

def oracle():
 assert(sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 OUT.mkdir(exist_ok=True);records=[]
 for index,c in enumerate(fixtures()):
  m=FactorAnalysis(n_components=None if c['ctor']==-1 else c['ctor']);m.components_=c['components'].copy();m.noise_variance_=c['noise'].copy();m.mean_=c['mean'].copy();m.n_features_in_=c['p'];error=None;value=None
  with warnings.catch_warnings(),np.errstate(all='ignore'):
   warnings.simplefilter('ignore')
   try:
    if c['method']==0:value=m.get_covariance()
    if c['method']==1:value=m.get_precision()
    if c['method']==2:value=m.transform(c['x'])
    if c['method']==3:value=m.score_samples(c['x'])[:,None]
    if c['method']==4:value=np.array([[m.score(c['x'])]])
   except(ValueError,np.linalg.LinAlgError)as exc:error=type(exc).__name__+': '+str(exc)
  records.append(dict(case=index,config={k:v for k,v in c.items()if k not in ['components','noise','mean','x']},input=encode(c),source=None if value is None else value.tolist(),source_shape=None if value is None else list(value.shape),source_error=error,differences=[]))
 accepted=[r for r in records if r['source_error']is None];summary=dict(configurations=len(records),accepted=len(accepted),rejected=len(records)-len(accepted))
 (OUT/'reference.txt').write_text(str(len(accepted))+'\n'+''.join(r['input']for r in accepted));(OUT/'source_summary.json').write_text(json.dumps(summary,indent=2)+'\n');(OUT/'oracle.json').write_text(json.dumps(records,indent=2)+'\n');return records

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();records=oracle();accepted=[r for r in records if r['source_error']is None];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();root=Path(__file__).resolve().parents[1]
 files=[Path(__file__),args.executable,root/'src/sklearn_factor_analysis.f90',root/'src/sklearn_probability_linalg.f90',Path(sklearn.__file__).parent/'decomposition/_factor_analysis.py'];frozen={str(p.resolve()):sha(p)for p in files}
 with tempfile.TemporaryDirectory(prefix='fsklearn-factor-probability-inputs-')as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt';inp.write_bytes((OUT/'reference.txt').read_bytes());proc=subprocess.run([str(args.executable),str(inp),str(out)],capture_output=True,text=True);assert proc.returncode==0,(proc.stdout,proc.stderr);lines=iter(out.read_text().splitlines())
  for i,r in enumerate(accepted):
   ident,n,p=map(int,next(lines).split());assert ident==i+1;actual=np.fromstring(next(lines),sep=' ').reshape((n,p),order='F');expected=np.array(r['source']).reshape(r['source_shape']);r['native']=actual.tolist()
   if not np.array_equal(np.isnan(actual),np.isnan(expected))or not np.array_equal(np.isposinf(actual),np.isposinf(expected))or not np.array_equal(np.isneginf(actual),np.isneginf(expected)):r['differences'].append('nonfinite_masks')
   mask=np.isfinite(expected)
   if not np.allclose(actual[mask],expected[mask],rtol=2e-10,atol=2e-10):r['differences'].append('values')
  for r in records:
   if r['source_error']is None:continue
   inp.write_text('1\n'+r['input']);proc=subprocess.run([str(args.executable),str(inp),str(out)],capture_output=True,text=True);r.update(returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr)
   if proc.returncode!=1 or 'fscikit-learn:'not in proc.stdout or any(v in proc.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error']):r['differences'].append('rejection')
 guards=[]
 for method in range(5):
  m=FactorAnalysis();error=None
  try:
   if method==0:m.get_covariance()
   if method==1:m.get_precision()
   if method==2:m.transform(np.zeros((1,1)))
   if method==3:m.score_samples(np.zeros((1,1)))
   if method==4:m.score(np.zeros((1,1)))
  except(ValueError,AttributeError)as exc:error=type(exc).__name__+': '+str(exc)
  p=subprocess.run([str(args.executable),'unfitted',str(method)],capture_output=True,text=True);assert error is not None and p.returncode==1 and 'FactorAnalysis is not fitted'in p.stdout;guards.append(dict(method=method,source_error=error,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p)for p in frozen};failures=[r['case']for r in records if r['differences']];args.report.write_text(json.dumps(dict(configurations=len(records),accepted=len(accepted),rejected=len(records)-len(accepted),failures=failures,guards=guards,records=records,inputs_sha256=frozen),indent=2)+'\n');print('Factor probability:',len(records),'cases;',len(accepted),'accepted;',len(records)-len(accepted),'rejected; failures',failures);raise SystemExit(bool(failures))

if __name__=='__main__':main()
