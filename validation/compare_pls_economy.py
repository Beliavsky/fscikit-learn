"""Raw unmodified Source PLSSVD weights and paired projections, including null axes."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from sklearn.cross_decomposition import PLSSVD
import sklearn,sklearn.cross_decomposition._pls as source
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
FIELDS=['metadata','x_mean','y_mean','x_std','y_std','x_weights','y_weights','fit_x','fit_y','query_x','query_y']
def fixtures():
 for seed in [0,7,42]:
  for n,p,q in [(17,3,5),(9,5,3),(8,3,17),(8,17,3),(4,4,4),(129,1,1),(2,3,5)]:
   rng=np.random.RandomState(seed+n+p+q);base_x=rng.normal(size=(n,p));base_y=rng.normal(size=(n,q));base_qx=rng.normal(size=(3,p));base_qy=rng.normal(size=(3,q))
   for kind in ['regular','zero_x','zero_y','duplicate_x','duplicate_y','scaled_y','offset']:
    x=base_x.copy();y=base_y.copy();qx=base_qx.copy();qy=base_qy.copy()
    if kind=='zero_x':x[:]=0
    if kind=='zero_y':y[:]=0
    if kind=='duplicate_x' and p>1:x[:,-1]=x[:,0];qx[:,-1]=qx[:,0]
    if kind=='duplicate_y' and q>1:y[:,-1]=y[:,0];qy[:,-1]=qy[:,0]
    if kind=='scaled_y':y[:,-1]*=1.e-17;qy[:,-1]*=1.e-17
    if kind=='offset':x+=1.e8;y+=1.e8;qx+=1.e8;qy+=1.e8
    for k in sorted({1,min(n,p,q)}):
     for scale in [False,True]:
      for rank_y in ([1,2] if q==1 else [2]):
       yield dict(seed=seed,n=n,p=p,q=q,kind=kind,k=k,scale=scale,rank_y=rank_y,x=x,y=y,qx=qx,qy=qy)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args();cases=[]
 for c in fixtures():
  x,y,qx,qy=c['x'],c['y'],c['qx'],c['qy'];truth=y[:,0] if c['rank_y']==1 else y;query_y=qy[:,0] if c['rank_y']==1 else qy
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');model=PLSSVD(n_components=c['k'],scale=c['scale']);fx,fy=model.fit_transform(x,truth);zx,zy=model.transform(qx,query_y)
  expected=dict(metadata=[c['p'],c['q'],c['rank_y']],x_mean=model._x_mean,y_mean=model._y_mean,x_std=model._x_std,y_std=model._y_std,x_weights=model.x_weights_,y_weights=model.y_weights_,fit_x=fx,fit_y=fy,query_x=zx,query_y=zy)
  payload=f"{c['n']} {c['p']} {c['q']} 3 {c['k']} {int(c['scale'])} {c['rank_y']}\n"+'\n'.join(' '.join(map(str,v.ravel(order='F'))) for v in [x,y,qx,qy])+'\n'
  label={k:v for k,v in c.items() if k not in ['x','y','qx','qy']};cases.append((payload,label,expected))
 groups=0;differences=[];errors={};completed=0
 while completed<len(cases):
  chunk=cases[completed:completed+32];proc=subprocess.run([str(a.executable)],input=''.join(c[0] for c in chunk),text=True,capture_output=True);rows=proc.stdout.splitlines();count=len(rows)//12
  for j,(_,label,expected) in enumerate(chunk[:count]):
   lines=rows[12*j:12*(j+1)];assert lines[0]==f'CASE {j+1}'
   for field,line in zip(FIELDS,lines[1:]):
    actual=np.fromstring(line,sep=' ');want=np.asarray(expected[field]).ravel(order='F');groups+=1
    passed=actual.shape==want.shape and (np.array_equal(actual,want) if field=='metadata' else np.allclose(actual,want,atol=5.e-8,rtol=5.e-8,equal_nan=True))
    error=float(np.max(abs(actual-want)/(1+abs(want)),initial=0)) if actual.shape==want.shape else None
    if error is not None:errors[field]=max(errors.get(field,0),error)
    if not passed:differences.append(dict(case=label,field=field,max_scaled_error=error))
  completed+=count
  if proc.returncode:differences.append(dict(case=cases[completed][1],field='native rejected Source fit/response',diagnostic=(proc.stdout+proc.stderr)[-1000:]));completed+=1
  else:assert count==len(chunk)
 report=dict(configurations=len(cases),groups=groups,strict_parity=not differences,difference_groups=len(differences),differences=differences,max_scaled_errors=errors,sklearn=sklearn.__version__,numpy=np.__version__,source_sha256=sha(source.__file__),validator_sha256=sha(__file__),executable_sha256=sha(a.executable),input_sha256=hashlib.sha256(''.join(c[0] for c in cases).encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='differences'},indent=2))
if __name__=='__main__':main()
