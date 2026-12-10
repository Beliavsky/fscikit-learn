"""RidgeClassifier solver controls versus sklearn 1.6.1 (original MIT harness)."""
from pathlib import Path
import json,hashlib,subprocess,sys,os,warnings,collections
import numpy as np
from sklearn.linear_model import RidgeClassifier
from scipy.sparse import csr_matrix,csc_matrix
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
exe=args.executable.resolve();out=args.report.parent;out.mkdir(parents=True,exist_ok=True);executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest()
rng=np.random.RandomState(321);cases=[];expected=[];rejected=[]
def frame(c):
 x,y,w=c['x'],c['y'],c['w'];n,p=x.shape
 return f"{n} {p} {y.shape[1]} {c['storage']} {int(c['intercept'])} {int(c['balanced'])} {int(c['positive'])} 2000 11 .7 1e-9\n"+c['solver']+'\n'+''.join(' '.join(f'{v:.17g}' for v in a)+'\n' for a in [x.ravel(),y.ravel(),w])
for n,p in [(18,3),(9,12)]:
 x=rng.randn(n,p);x[rng.rand(n,p)<.65]=0
 tasks=[np.resize([-3,9],n)[:,None],np.resize([-4,7,21],n)[:,None],rng.randint(0,2,(n,3))]
 for y in tasks:
  for storage in [0,1,2]:
   for solver,positive in [(s,False) for s in ['auto','svd','cholesky','sparse_cg','lsqr','sag','saga']]+[('lbfgs',True),('auto',True)]:
    for intercept in [False,True]:
     for weighted in [False,True]:
      for balanced in [False,True]:
       c=dict(x=x,y=y,w=.25+rng.rand(n) if weighted else np.ones(n),storage=storage,solver=solver,positive=positive,intercept=intercept,balanced=balanced)
       xx=x if storage==0 else csr_matrix(x) if storage==1 else csc_matrix(x)
       target=y[:,0] if y.shape[1]==1 else y
       try:
        with warnings.catch_warnings(record=True) as caught:
         warnings.simplefilter('always');m=RidgeClassifier(alpha=.7,solver=solver,fit_intercept=intercept,class_weight='balanced' if balanced else None,positive=positive,max_iter=2000,tol=1e-9,random_state=11).fit(xx,target,sample_weight=c['w'])
         prediction=np.asarray(m.predict(xx)).reshape(n,-1)
        heads=np.asarray(m.coef_).reshape(-1,p).shape[0]
        e=dict(solver=m.solver_,classes=m.classes_.tolist(),heads=heads,n_iter=np.full(heads,-1).tolist() if m.n_iter_ is None else np.asarray(m.n_iter_).tolist(),coef=np.asarray(m.coef_).reshape(heads,p).tolist(),intercept=np.broadcast_to(m.intercept_,(heads,)).tolist(),decision=np.asarray(m.decision_function(xx)).reshape(n,heads).tolist(),prediction=prediction.tolist(),warnings=[str(w.message) for w in caught])
       except (ValueError,TypeError,IndexError) as exc:
        rejected.append(dict(frame=frame(c),source_error=str(exc),solver=solver,storage=storage));continue
       cases.append(c);expected.append(e)
folder=out/(args.report.stem+'_data');folder.mkdir(exist_ok=True);inp=folder/'input.txt';output=folder/'output.txt';inp.write_text(''.join(map(frame,cases)));(folder/'source.json').write_text(json.dumps(expected,indent=2)+'\n')
env=dict(os.environ,PATH='C:/Programs/Octave-11.1.0/mingw64/bin'+os.pathsep+os.environ['PATH'])
with inp.open() as stdin,output.open('w') as stdout:subprocess.run([exe],stdin=stdin,stdout=stdout,env=env,check=True)
tokens=iter(output.read_text().split());failures=[];groups=0;maximum={}
for index,(c,e) in enumerate(zip(cases,expected)):
 n,p=c['x'].shape;q=c['y'].shape[1];solver=next(tokens);nc,heads=int(next(tokens)),int(next(tokens))
 take=lambda count:np.array([float(next(tokens)) for _ in range(count)])
 classes=take(nc);niter=take(heads);coef=take(heads*p).reshape((heads,p),order='F');intercept=take(heads);decision=take(n*heads).reshape((n,heads),order='F');prediction=take(n*q).reshape((n,q),order='F')
 if solver!=e['solver']:failures.append(dict(case=index,solver=c['solver'],storage=c['storage'],field='solver',actual=solver,expected=e['solver']))
 for field,a,w,exact in [('classes',classes,e['classes'],True),('n_iter',niter,e['n_iter'],True),('coef',coef,e['coef'],False),('intercept',intercept,e['intercept'],False),('decision',decision,e['decision'],False),('prediction',prediction,e['prediction'],True)]:
  groups+=1;same=np.array_equal(a,w,equal_nan=True) if exact else np.allclose(a,w,rtol=3e-8,atol=3e-8,equal_nan=True)
  if not exact:maximum[field]=max(maximum.get(field,0),float(np.max(np.abs(a-np.asarray(w)))))
  if not same:failures.append(dict(case=index,solver=c['solver'],storage=c['storage'],intercept=c['intercept'],balanced=c['balanced'],field=field,actual=np.asarray(a).tolist(),expected=np.asarray(w).tolist()))
assert next(tokens,None) is None
for record in rejected:
 native=subprocess.run([exe],input=record['frame'],text=True,capture_output=True,env=env)
 record.update(returncode=native.returncode,stdout=native.stdout,stderr=native.stderr)
 if native.returncode==0:failures.append(dict(field='rejection',solver=record['solver'],storage=record['storage']))
(folder/'rejections.json').write_text(json.dumps(rejected,indent=2)+'\n')
report=dict(cases=len(cases),groups=groups,matching_rejections=len(rejected),failures=failures,max_absolute_error=maximum,executable_sha256=executable_sha256,artifacts={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [inp,output,folder/'source.json',folder/'rejections.json']})
args.report.write_text(json.dumps(report,indent=2)+'\n')
print(len(cases),'accepted fits;',groups,'groups;',len(rejected),'matching rejections;',len(failures),'strict differing fields',flush=True)
print('Differences by solver/field',dict(collections.Counter((f['solver'],f['field']) for f in failures)),flush=True)
if failures:raise SystemExit(1)
