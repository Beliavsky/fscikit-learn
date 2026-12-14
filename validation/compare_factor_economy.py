"""Raw FactorAnalysis economy-SVD fits, including wide/rank-deficient cases."""
from pathlib import Path
import argparse,itertools,json,os,subprocess,warnings
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import FactorAnalysis
from sklearn.exceptions import ConvergenceWarning
import sklearn

def fixtures(memory=False):
 if memory:
  for solver,rotation in itertools.product(range(2),[0,1]):
   yield dict(n=8,p=32768,k=2,solver=solver,rotation=rotation,limit=3,seed=0,power=3,noise=0,kind='regular',tol=0.)
  return
 for (n,p),which,solver,rotation,limit,kind in itertools.product([(8,31),(31,8),(5,127),(127,5)],range(5),range(2),range(3),[1,5],['regular','rank_deficient']):
  yield dict(n=n,p=p,k=[-1,0,1,3,p+2][which],solver=solver,rotation=rotation,limit=limit,seed=0 if kind=='regular' else 7,power=3 if kind=='regular' else 0,noise=int(kind!='regular'),kind=kind,tol=0.)

def arrays(c):
 rng=np.random.RandomState(173+c['n']+c['p']);n,p=c['n'],c['p']
 x=rng.normal(size=(n,3))@rng.normal(size=(3,p))+.4*rng.normal(size=(n,p))
 q=rng.normal(size=(3,p))*.4
 if c['kind']=='rank_deficient':x=np.arange(n)[:,None]*np.linspace(.03,.3,p)[None,:]+np.linspace(-.2,.5,p)
 return x,q,np.linspace(.5,1.5,p)

def encode(c,x,q,noise):
 head=[c[k] for k in ['n','p','k','solver','rotation','limit','seed','power','noise','tol']]
 return ' '.join(map(str,head))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in a.ravel(order='F')) for a in [x,q,*([noise] if c['noise'] else [])])+'\n'

def source(c,x,q,noise):
 m=FactorAnalysis(n_components=None if c['k']==-1 else c['k'],svd_method=['lapack','randomized'][c['solver']],rotation=[None,'varimax','quartimax'][c['rotation']],max_iter=c['limit'],random_state=c['seed'],iterated_power=c['power'],tol=c['tol'],noise_variance_init=noise.copy() if c['noise'] else None)
 with warnings.catch_warnings(record=True) as notes:
  warnings.simplefilter('always');m.fit(x);z=m.transform(q)
 return dict(meta=[m.n_iter_,int(not any(issubclass(v.category,ConvergenceWarning) for v in notes)),len(m.components_)],components=m.components_,mean=m.mean_,noise=m.noise_variance_,history=m.loglike_,query=z)

def differences(a,b,c):
 fields=[];maximum=0.
 if not np.array_equal(a['meta'],b['meta']):fields.append('meta')
 for name in ['mean','noise','history']:
  aa=np.asarray(a[name]);bb=np.asarray(b[name])
  if aa.shape!=bb.shape or not np.allclose(aa,bb,rtol=3.e-6,atol=3.e-6,equal_nan=True):fields.append(name)
  if aa.shape==bb.shape:
   mask=np.isfinite(aa)&np.isfinite(bb)
   if mask.any():maximum=max(maximum,float(np.max(abs(aa[mask]-bb[mask]))))
 count=int(a['meta'][2]);target=np.asarray(b['components'])
 if count!=len(target):fields.extend(['components','query']);return fields,maximum
 if count:
  comp=a['components'].reshape((count,c['p']),order='F');inner=comp@target.T
  cost=np.sum(comp**2,axis=1)[:,None]+np.sum(target**2,axis=1)[None,:]-2*abs(inner)
  _,perm=linear_sum_assignment(cost);sign=np.where(np.sum(comp*target[perm],axis=1)<0,-1.,1.)
  wanted=target[perm]*sign[:,None];query=np.asarray(b['query'])[:,perm]*sign
  if not np.allclose(comp,wanted,rtol=3.e-6,atol=3.e-6,equal_nan=True):fields.append('components')
  if not np.allclose(a['query'].reshape((3,count),order='F'),query,rtol=3.e-6,atol=3.e-6,equal_nan=True):fields.append('query')
 return fields,maximum

def run(executable,destination,memory=False,record_only=False):
 assert sklearn.__version__=='1.6.1'
 destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
 report=dict(status='running',configurations=0,groups=0,failures=[],records=[],maximum_absolute_error=0.)
 def save():destination.write_text(json.dumps(report,indent=2)+'\n')
 save()
 for number,c in enumerate(fixtures(memory)):
  x,q,noise=arrays(c);prefix=destination.parent/(destination.stem+'_case_'+str(number));inp=prefix.with_suffix('.in');out=prefix.with_suffix('.out')
  inp.write_text(encode(c,x,q,noise));expected=source(c,x,q,noise)
  prefix.with_suffix('.expected.json').write_text(json.dumps({k:np.asarray(v).tolist() for k,v in expected.items()}))
  p=subprocess.run([str(executable),str(inp),str(out)],capture_output=True,text=True);prefix.with_suffix('.stderr').write_text(p.stdout+p.stderr)
  fields=[];maximum=0.
  if p.returncode:fields=['native_rejection']
  else:
   actual={name:np.array(values,dtype=float) for name,*values in [line.split() for line in out.read_text().splitlines()]}
   fields,maximum=differences(actual,expected,c)
  report['records'].append(dict(case=number,config=c,differences=fields,returncode=p.returncode))
  if fields:report['failures'].append(dict(case=number,config=c,fields=fields))
  report['configurations']+=1;report['groups']+=6;report['maximum_absolute_error']=max(report['maximum_absolute_error'],maximum);save()
 report['status']='passed' if not report['failures'] else 'source_differences';save()
 print(json.dumps({k:v for k,v in report.items() if k not in ['records','failures']}),flush=True)
 if not record_only:assert not report['failures'],report['failures'][:3]

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--memory',action='store_true');ap.add_argument('--record-only',action='store_true');a=ap.parse_args();run(a.executable,a.report,a.memory,a.record_only)
