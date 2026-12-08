"""FactorAnalysis variance of centered data at large offsets."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
from collections import Counter
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np,sklearn,scipy
from sklearn.decomposition import FactorAnalysis
from sklearn.exceptions import ConvergenceWarning
from scipy.optimize import linear_sum_assignment

def fixtures():
 for n,p in [(3,2),(7,3)]:
  for offset,k,solver,rotation,limit in itertools.product([1e12,1e16],[0,1,p],[0,1],[0,1,2],[1,4]):
   x=np.array([[0.,0.],[2.,6.],[4.,2.]])if n==3 else np.sin(np.arange(n*p).reshape(n,p)*1.7)*5
   x=x+offset;q=x[:3].copy()
   yield dict(n=n,p=p,k=k,solver=solver,rotation=rotation,limit=limit,kind=str(offset),x=x,q=q)

def main():
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();records=[];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();root=Path(__file__).resolve().parents[1]
 files=[Path(__file__),args.executable,root/'src/sklearn_factor_analysis.f90',root/'app/reference_factor_counts_driver.f90',Path(sklearn.__file__).parent/'decomposition/_factor_analysis.py'];frozen={str(p.resolve()):sha(p)for p in files}
 with tempfile.TemporaryDirectory(prefix='fsklearn-factor-counts-inputs-')as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   model=FactorAnalysis(n_components=None if c['k']==-1 else c['k'],svd_method='randomized'if c['solver']else'lapack',rotation=[None,'varimax','quartimax'][c['rotation']],max_iter=c['limit'],tol=0,random_state=0,iterated_power=3)
   with warnings.catch_warnings(record=True)as notes:
    warnings.simplefilter('always');model.fit(c['x'])
   inp.write_text(' '.join(str(c[k])for k in ['n','p','k','solver','rotation','limit'])+'\n'+''.join(' '.join(format(v,'.17g')for v in a.ravel(order='F'))+'\n'for a in [c['x'],c['q']]))
   proc=subprocess.run([str(args.executable),str(inp),str(out)],capture_output=True,text=True);differences=[];native={};expected=dict(components=model.components_.tolist(),mean=model.mean_.tolist(),noise=model.noise_variance_.tolist(),history=list(model.loglike_),covariance=model.get_covariance().tolist(),transform=model.transform(c['q']).tolist(),count=len(model.components_),iterations=model.n_iter_,converged=not any(issubclass(v.category,ConvergenceWarning)for v in notes))
   if proc.returncode:differences.append('native_rejection')
   else:
    rows=iter(out.read_text().splitlines());count,it,converged=map(int,next(rows).split());components=np.fromstring(next(rows),sep=' ').reshape((count,c['p']),order='F');native=dict(components=components.tolist(),mean=np.fromstring(next(rows),sep=' ').tolist(),noise=np.fromstring(next(rows),sep=' ').tolist(),history=np.fromstring(next(rows),sep=' ').tolist(),covariance=np.fromstring(next(rows),sep=' ').reshape((c['p'],c['p']),order='F').tolist(),transform=np.fromstring(next(rows),sep=' ').reshape((3,count),order='F').tolist(),count=count,iterations=it,converged=bool(converged))
    if count!=expected['count']:differences.append('count')
    if it!=expected['iterations']or bool(converged)!=expected['converged']:differences.append('stopping')
    for key in ['mean','noise','history','covariance']:
     if np.shape(native[key])!=np.shape(expected[key])or not np.allclose(native[key],expected[key],rtol=3e-6,atol=3e-6,equal_nan=True):differences.append(key)
    if count==expected['count']and count:
     target=np.array(expected['components']);cost=np.sum(components**2,axis=1)[:,None]+np.sum(target**2,axis=1)[None,:]-2*abs(components@target.T);rr,cc=linear_sum_assignment(cost);sign=np.where(np.sum(components*target[cc],axis=1)<0,-1.,1.)
     if not np.allclose(components,target[cc]*sign[:,None],rtol=3e-6,atol=3e-6):differences.append('components')
     if not np.allclose(native['transform'],np.array(expected['transform'])[:,cc]*sign,rtol=3e-6,atol=3e-6):differences.append('transform')
   records.append(dict(case=number,config={k:v for k,v in c.items()if k not in ['x','q']},native=native,source=expected,differences=differences,returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr))
 assert frozen=={p:sha(p)for p in frozen};failures=[r['case']for r in records if r['differences']];fields=dict(Counter(key for r in records for key in r['differences']));args.report.write_text(json.dumps(dict(configurations=len(records),failures=failures,field_failures=fields,records=records,inputs_sha256=frozen),indent=2)+'\n');print('Factor variance:',len(records),'cases;',len(failures),'strict failures',fields,failures[:30]);raise SystemExit(bool(failures))

if __name__=='__main__':main()
