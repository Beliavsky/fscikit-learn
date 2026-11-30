"""Actual sklearn raw Pipeline multioutput regression fits/predictions/scores."""
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='2')
from pathlib import Path
import numpy as np,sklearn
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from compare_matrix_validation import estimator

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--exe',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 paths=[a.exe,Path(__file__),Path(__file__).with_name('compare_matrix_validation.py')];frozen={str(p.resolve()):sha(p) for p in paths}
 rng=np.random.default_rng(92411);total=0;cases=[];errors=[];lines=[];warns=0
 def case(kind,q=2,prefix=1,rank=2,weighted=False,score_weighted=False,refit=False,warm=False,constant=False,cv=False):
  nonlocal total,warns
  total+=1;n=30;p=3;nq=7;x=rng.normal(size=(n,p));query=rng.normal(size=(nq,p))
  coef=rng.normal(size=(p,q));y=x@coef+rng.normal(0,.05,(n,q));truth=query@coef
  if constant:y[:]=2;truth[:]=2
  weights=rng.uniform(.1,2,n) if weighted else None;sw=rng.uniform(.1,2,nq) if score_weighted else None
  if weighted:weights[:2]=0
  if score_weighted:sw[:2]=0
  target=y[:,0] if rank==1 else y
  base=estimator(kind,p,1,warm)
  if prefix==0:model=Pipeline([('model',base)]);path='model__sample_weight'
  elif prefix==1:model=Pipeline([('scale',StandardScaler()),('model',base)]);path='model__sample_weight'
  elif prefix==2:model=Pipeline([('scale',StandardScaler()),('pca',PCA(n_components=2,svd_solver='full')),('model',base)]);path='model__sample_weight'
  else:model=Pipeline([('skip','passthrough'),('nested',Pipeline([('scale',StandardScaler()),('model',base)]))]);path='nested__model__sample_weight'
  data=[f'{kind} {n} {p} {q} {nq} {prefix} {rank} {int(weighted)} {int(score_weighted)} {int(refit)} {int(warm)} {int(cv)}']
  data += [' '.join(map(str,row)) for arr in [x,y,query,truth] for row in arr]
  if weighted:data.append(' '.join(map(str,weights)))
  if score_weighted:data.append(' '.join(map(str,sw)))
  context=(total,kind,q,prefix,rank,weighted,score_weighted,refit,warm,constant,cv)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   try:
    params={} if weights is None else {path:weights}
    first=y[:,0] if refit==2 else y if refit==3 else target
    model.fit(x,first,**params)
    if refit:model.fit(x+np.arange(1,p+1)/10,target+.1,**params)
    prediction=cross_val_predict(model,x,target,cv=3) if cv else model.predict(query);score=model.score(query,truth[:,0] if rank==1 else truth,sample_weight=sw)
   except (ValueError,TypeError) as e:errors.append((context,data,str(e)));warns+=len(caught);return
  warns+=len(caught);cases.append((context,prediction,score));lines.extend(data)
 kinds=[6,7,8,9,10,11,16,17,18,19,20,21,25,27,29,31]
 for kind in kinds:
  for q in [1,2,3]:
   for prefix in [0,1,2,3]:case(kind,q,prefix)
  case(kind,weighted=True);case(kind,score_weighted=True);case(kind,constant=True);case(kind,refit=True,warm=True)
  case(kind,q=1,rank=1);case(kind,q=1,rank=1,refit=True)
  case(kind,q=1,rank=2,refit=2);case(kind,q=1,rank=1,refit=3)
 for kind in [6,7,9,31]:case(kind,q=1,rank=1,warm=True,cv=True)
 payload='\n'.join(lines)+'\n';p=subprocess.run([str(a.exe.resolve())],input=payload,text=True,capture_output=True,timeout=240)
 assert p.returncode==0,(p.stdout[-3000:],p.stderr)
 rows=iter(p.stdout.splitlines());values=0;maximum=0.;by_model={}
 for context,want,score in cases:
  header=np.fromstring(next(rows),sep=' ',dtype=int);nq,width,features,rank,kind=header
  assert (features,rank,kind)==(3,context[4],2),context
  got=np.array([np.fromstring(next(rows),sep=' ') for _ in range(nq)])
  expected=np.asarray(want).reshape(nq,-1)
  np.testing.assert_allclose(got,expected,rtol=3e-8,atol=3e-10,equal_nan=True,err_msg=str(context))
  value=float(next(rows));np.testing.assert_allclose(value,score,rtol=3e-8,atol=3e-10,equal_nan=True,err_msg=str(context))
  finite=np.isfinite(got)&np.isfinite(expected)
  maximum=max(maximum,float(np.max(np.abs(got[finite]-expected[finite]),initial=0)))
  if np.isfinite(value) and np.isfinite(score):maximum=max(maximum,abs(value-score))
  values+=got.size+1;by_model[context[1]]=by_model.get(context[1],0)+1
 assert next(rows,None) is None
 for context,data,error in errors:
  p=subprocess.run([str(a.exe.resolve())],input='\n'.join(data)+'\n',capture_output=True,text=True,timeout=30)
  assert p.returncode!=0 and 'fscikit-learn:' in p.stdout and 'Fortran runtime error' not in p.stderr,(context,error,p.stdout,p.stderr)
 assert all(sha(p)==v for p,v in frozen.items())
 report=dict(verification_complete=True,sklearn=sklearn.__version__,cases=total,accepted=len(cases),source_rejections=len(errors),values_checked=values,max_absolute_error=maximum,warning_count=warns,accepted_by_model=by_model,inputs_sha256=frozen,input_sha256=hashlib.sha256(payload.encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))
if __name__=='__main__':main()
