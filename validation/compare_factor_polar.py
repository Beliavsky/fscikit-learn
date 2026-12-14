"""Direct sklearn _ortho_rotation and retained polar diagnostics."""
from pathlib import Path
import argparse,itertools,json,os,subprocess
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from sklearn.decomposition._factor_analysis import _ortho_rotation
import sklearn

def fixtures():
 for shape,kind,method,limit in itertools.product([(1,1),(7,1),(7,3),(3,7),(12,5)],['regular','zero','duplicate','tiny','large'],['varimax','quartimax'],[0,1,100]):
  p,k=shape;rng=np.random.RandomState(137+p+k);x=rng.normal(size=(p,k))
  if kind=='zero':x[:]=0
  if kind=='duplicate' and k>1:x[:,1:]=x[:,:1]
  if kind=='tiny':x*=1.e-5
  if kind=='large':x*=1.e3
  yield dict(p=p,k=k,kind=kind,method=method,limit=limit,tol=1.e-6,x=x)

def source(x,method,limit,tol):
 rotation=np.eye(x.shape[1]);previous=0.;converged=False;iterations=0
 for i in range(limit):
  rotated=np.dot(x,rotation);tmp=rotated*((rotated**2).sum(axis=0)/len(x)) if method=='varimax' else 0
  u,s,vt=np.linalg.svd(np.dot(x.T,rotated**3-tmp));rotation=np.dot(u,vt);current=np.sum(s);iterations=i+1
  if previous!=0 and current<previous*(1+tol):converged=True;break
  previous=current
 return np.dot(x,rotation).T,rotation,iterations,converged

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();assert sklearn.__version__=='1.6.1'
 r=dict(status='running',configurations=0,strict_failures=[],certificates=[],failures=[],records=[])
 def save():a.report.write_text(json.dumps(r,indent=2)+'\n')
 save()
 for number,c in enumerate(fixtures()):
  x=c['x'];p,k=x.shape;prefix=a.report.parent/(a.report.stem+'_case_'+str(number));inp=prefix.with_suffix('.in');out=prefix.with_suffix('.out')
  inp.write_text(f"{p} {k} {int(c['method']=='quartimax')} {c['limit']} {c['tol']}\n"+' '.join(format(v,'.17g') for v in x.ravel(order='F'))+'\n')
  wanted=_ortho_rotation(x,method=c['method'],max_iter=c['limit'],tol=c['tol']);expected,rotation,it,converged=source(x,c['method'],c['limit'],c['tol'])
  assert np.array_equal(wanted,expected),(number,c)
  prefix.with_suffix('.expected.json').write_text(json.dumps(dict(components=wanted.tolist(),rotation=rotation.tolist(),iterations=it,converged=converged)))
  proc=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True);prefix.with_suffix('.stderr').write_text(proc.stdout+proc.stderr);fields=[]
  if proc.returncode:fields=['native_rejection']
  else:
   rows=out.read_text().splitlines();ni,nc=map(int,rows[0].split());native=np.fromstring(rows[1],sep=' ').reshape((k,p),order='F');nr=np.fromstring(rows[2],sep=' ').reshape((k,k),order='F')
   if not np.allclose(native,wanted,rtol=3.e-8,atol=3.e-8):fields.append('components')
   if not np.allclose(nr,rotation,rtol=3.e-8,atol=3.e-8):fields.append('rotation')
   if ni!=it or bool(nc)!=converged:fields.append('metadata')
   if not np.allclose(nr.T@nr,np.eye(k),rtol=3.e-10,atol=3.e-10):fields.append('orthogonality')
   if not np.allclose(native.T@native,x@x.T,rtol=3.e-10,atol=3.e-10):fields.append('covariance')
  certificate=None
  if fields==['rotation']:
   rank=int(np.linalg.matrix_rank(x));bound=3.e-8*max(1.,float(np.max(abs(x))))
   action_error=float(np.max(abs(x@(nr-rotation))))
   source_orthogonality=float(np.max(abs(rotation.T@rotation-np.eye(k))))
   if rank<k and action_error<=bound and source_orthogonality<=3.e-10:
    certificate=dict(case=number,rank=rank,factors=k,action_error=action_error,action_bound=bound,source_orthogonality=source_orthogonality,primary_components_match=True,metadata_match=True)
  record=dict(case=number,config={k:v for k,v in c.items() if k!='x'},fields=fields,returncode=proc.returncode)
  r['records'].append(record)
  if fields:
   r['strict_failures'].append(record)
   if certificate:r['certificates'].append(certificate)
   else:r['failures'].append(record)
  r['configurations']+=1;save()
 r['status']=('validated_with_nullspace_rotation_certificates' if r['certificates'] else 'passed') if not r['failures'] else 'source_differences';save();print(r['status'],r['configurations'],len(r['failures']),flush=True)
 raise SystemExit(bool(r['failures']))
if __name__=='__main__':main()
