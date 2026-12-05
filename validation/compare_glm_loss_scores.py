"""Actual fitted GLM score: raw predictors, fitted losses and null constants."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.sparse as sp,sklearn
from sklearn.linear_model import TweedieRegressor,PoissonRegressor,GammaRegressor

def fixtures():
 powers=[-3.,-2.,-.5,0.,.5,1.,1.5,2.,3.,np.nextafter(1.,2.),1-1e-8,1+1e-8,np.nextafter(2.,1.),2-1e-8,2+1e-8]
 for power,link,format,scenario in itertools.product(powers,['identity','log'],range(4),['ordinary','signed_y','negative_y','zero_y','constant_y','negative_raw','overflow_raw']):
  yield dict(n=17,family=0,power=power,link=link,format=format,rank=int(format%2),weights=1,mutate=0,scenario=scenario)
 for family,format,weights,rank in itertools.product([0,1,2],range(4),[0,2],range(2)):
  yield dict(n=17,family=family,power=1.5,link='log',format=format,rank=rank,weights=weights,mutate=1,scenario='ordinary')
 for n,power,format,scenario in itertools.product([1,131,8193],[-2.,0.,1.,1.5,2.,3.],range(4),['signed_weights','zero_sum','zero_weight','scalar_negative','weight_nan','scalar_nan','scalar_inf','scalar_zero','weight_inf','weight_length']):
  yield dict(n=n,family=0,power=power,link='log',format=format,rank=0,weights=2 if scenario.startswith('scalar') else 1,mutate=0,scenario=scenario)

def arrays(c):
 n=c['n'];y=np.resize([.5,1.,2.,3.,4.],n);raw=np.resize([.1,.3,.5,1.,1.5],n);w=1+np.arange(n)%3;w=w.astype(float)
 if c['scenario']=='signed_y':y=np.resize([-2.,0.,1.,3.],n)
 if c['scenario']=='negative_y':y=-y
 if c['scenario']=='zero_y':y[:]=0
 if c['scenario']=='constant_y':y[:]=2
 if c['scenario']=='negative_raw':raw=-raw
 if c['scenario']=='overflow_raw':raw=np.resize([1000.,-1000.,0.],n)
 if c['scenario']=='signed_weights':w=np.resize([-1.,2.,3.],n)
 if c['scenario']=='zero_sum':w[:]=0
 if c['scenario']=='zero_weight':w[::2]=0
 if c['scenario']=='scalar_negative':w[:]=-2
 if c['scenario'] in ['weight_nan','scalar_nan']:w[0]=np.nan
 if c['scenario'] in ['weight_inf','scalar_inf']:w[0]=np.inf
 if c['scenario']=='scalar_zero':w[:]=0
 if c['scenario']=='weight_length':w=w[:-1]
 return np.column_stack([raw,np.zeros(n)]),y,w

def matrix(x,format):
 if format==0:return x
 if format==1:return sp.csr_matrix(x)
 if format==2:return sp.csc_matrix(x)
 data=[];indices=[];ptr=[0]
 for j in range(2):
  for i in reversed(range(len(x))):data.extend([.25*x[i,j],.75*x[i,j]]);indices.extend([i,i])
  data.append(0.);indices.append(0);ptr.append(len(data))
 return sp.csc_matrix((data,indices,ptr),shape=x.shape)

def oracle(c):
 x,y,w=arrays(c);options=dict(max_iter=2)
 if c['family']==0:options.update(power=c['power'],link=c['link'])
 model=[TweedieRegressor,PoissonRegressor,GammaRegressor][c['family']](**options)
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore');model.fit(np.zeros((4,2)),np.full(4,1.3));model.coef_=np.array([1.,0.]);model.intercept_=0.
  if c['mutate'] and c['family']==0:model.set_params(power=3.5,link='identity')
  return float(model.score(matrix(x,c['format']),y,sample_weight=None if c['weights']==0 else w if c['weights']==1 else w[0]))

def encode(c):
 x,y,w=arrays(c)
 return ' '.join(str(c[k]) for k in ['n','family','power','link','format','rank','weights'])+' '+str(len(w))+' '+str(c['mutate'])+'\n'+' '.join(format(v,'.17g') for v in x.ravel(order='F'))+'\n'+' '.join(format(v,'.17g') for v in y)+'\n'+' '.join(format(v,'.17g') for v in w)+'\n'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.linear_model._glm.glm as source
 import sklearn._loss.loss as losses
 import sklearn._loss._loss as kernel
 import sklearn._loss.link as links
 import numpy._core._multiarray_umath as numpy_kernel
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(Path(p).resolve()):sha(p) for p in [__file__,a.executable,source.__file__,losses.__file__,kernel.__file__,links.__file__,numpy_kernel.__file__,sp._sparsetools.__file__]}
 records=[];accepted=[];rejected=[]
 for number,c in enumerate(fixtures()):
  error=None
  try:value=oracle(c)
  except (ValueError,ZeroDivisionError,TypeError,AttributeError) as e:error=type(e).__name__+': '+str(e);value=None
  record=dict(case=number,config=c,source=value,source_error=error,differences=[]);records.append(record)
  (accepted if error is None else rejected).append(record)
 with tempfile.TemporaryDirectory(prefix='fsklearn-glm-loss-scores-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt';inp.write_text(str(len(accepted))+'\n'+''.join(encode(r['config']) for r in accepted))
  p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
  if p.returncode:
   completed=len(out.read_text().splitlines()) if out.exists() else 0
   a.report.with_name(a.report.stem+'_batch_failure.json').write_text(json.dumps(dict(completed=completed,case=accepted[completed],stdout=p.stdout,stderr=p.stderr),indent=2)+'\n')
  assert p.returncode==0,(p.stdout,p.stderr);lines=out.read_text().splitlines();assert len(lines)==len(accepted)
  for i,(record,line) in enumerate(zip(accepted,lines),1):
   ident,ieee,rng,value=line.split();assert int(ident)==i;native=float(value);record.update(native=native,ieee_preserved=ieee=='1',rng_preserved=rng=='1')
   if ieee!='1' or rng!='1':record['differences'].append('state')
   if not np.isclose(native,record['source'],rtol=3e-8,atol=3e-8,equal_nan=True):record['differences'].append('score')
  for record in rejected:
   inp.write_text('1\n'+encode(record['config']));p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
   record.update(native_returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
   if not(p.returncode and 'fscikit-learn:' in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])):record['differences'].append('rejection')
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 result=dict(configurations=len(records),accepted=len(accepted),rejected=len(rejected),failures=failures,records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),rtol=3e-8,atol=3e-8)
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print('GLM loss scores',len(records),'configurations; failures',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
