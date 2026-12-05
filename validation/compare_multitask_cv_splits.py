"""Pinned sklearn checks for explicit joint multi-task validation paths."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import scipy,sklearn
from sklearn.linear_model import MultiTaskElasticNetCV,MultiTaskLassoCV
import compare_coordinate_cv_splits as split_helpers

def fixtures():
 for kind,scenario,targets,intercept,selection,grid in itertools.product(range(2),['single','unequal','repeated','overlap','group','time'],[1,3],range(2),range(2),range(2)):
  yield dict(kind=kind,scenario=scenario,targets=targets,intercept=intercept,selection=selection,grid=grid,seed=17,maxiter=2000,tol=1e-7,eps=.01)
 for kind,scenario in itertools.product(range(2),['bad_train','bad_test','empty_train','empty_test','empty_list']):
  yield dict(kind=kind,scenario=scenario,targets=3,intercept=1,selection=0,grid=0,seed=17,maxiter=2000,tol=1e-7,eps=.01)

def inputs(c):
 rng=np.random.RandomState(71);x=rng.normal(size=(18,5));coef=rng.normal(size=(5,c['targets']));coef[3:]=0
 y=x@coef+np.arange(c['targets'])+.02*rng.normal(size=(18,c['targets']))
 if c['scenario']=='empty_list':folds=[]
 elif c['scenario']=='empty_test':folds=[(np.arange(12),np.array([],dtype=int))]
 else:folds=split_helpers.split_indices(c)
 return np.asfortranarray(x),np.asfortranarray(y),np.array([.2,.01,.05]),np.array([.3,.8]),folds

def oracle(c,x,y,alphas,ratios,folds):
 kw=dict(cv=folds,max_iter=c['maxiter'],tol=c['tol'],n_alphas=5,eps=c['eps'],random_state=c['seed'],fit_intercept=bool(c['intercept']),selection='random' if c['selection'] else 'cyclic',alphas=None if c['grid'] else alphas)
 model=MultiTaskElasticNetCV(l1_ratio=ratios,**kw) if c['kind']==0 else MultiTaskLassoCV(**kw)
 recorded=[];original=type(model).path
 def observe(*args,**kwargs):
  kwargs.pop('return_n_iter',None);result=original(*args,return_n_iter=True,**kwargs)
  recorded.append((np.array(result[3],copy=True),np.array(result[2],copy=True)));return result[:3]
 model.path=observe
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore');model.fit(x,y)
 nr=1 if c['kind'] else len(ratios);nf=len(folds);a=np.asarray(model.alphas_)
 if a.ndim==1:a=np.tile(a,(nr,1))
 na=a.shape[1];mse=np.asarray(model.mse_path_).reshape(nr,na,nf);ri=0 if c['kind'] else int(np.flatnonzero(ratios==model.l1_ratio_)[0])
 result=dict(coefficients=model.coef_.ravel(order='F'),intercept=np.broadcast_to(model.intercept_,(y.shape[1],)),dual_gap=[model.dual_gap_],iterations=[model.n_iter_],choice=[model.alpha_,1. if c['kind'] else model.l1_ratio_,float(mse[ri].mean(axis=1).min())],alphas=a.ravel(),mse=mse.transpose(0,2,1).ravel(),fold_iterations=np.asarray([v[0] for v in recorded]).reshape(nr,nf,na).ravel(),fold_gaps=np.asarray([v[1] for v in recorded]).reshape(nr,nf,na).ravel(),fold_labels=np.arange(nf),fold_sizes=[len(test) for _,test in folds],prediction=model.predict(x).ravel(order='F'),metadata=[x.shape[1],y.shape[1],nf],input=x.ravel(order='F'),target=y.ravel(order='F'),preserved=[1])
 for f,(train,test) in enumerate(folds,1):result['train'+str(f)]=train+1;result['test'+str(f)]=test+1
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.linear_model._coordinate_descent as source
 import sklearn.linear_model._base as base
 import sklearn.linear_model._cd_fast as kernel
 import sklearn.model_selection._split as split_source
 import numpy._core._multiarray_umath as numpy_kernel
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 frozen={str(Path(p).resolve()):sha(p) for p in [__file__,a.executable,split_helpers.__file__,*[m.__file__ for m in [source,base,kernel,split_source,numpy_kernel]]]}
 records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-multitask-cv-splits-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   x,y,alphas,ratios,folds=inputs(c);saved=(x.copy(),y.copy(),[(tr.copy(),te.copy()) for tr,te in folds]);state=np.random.get_state();error=None
   try:expected=oracle(c,x,y,alphas,ratios,folds)
   except (ValueError,TypeError,IndexError,ZeroDivisionError,UnboundLocalError) as e:error=type(e).__name__+': '+str(e)
   assert np.array_equal(x,saved[0]) and np.array_equal(y,saved[1])
   assert all(np.array_equal(tr,oldtr) and np.array_equal(te,oldte) for (tr,te),(oldtr,oldte) in zip(folds,saved[2]))
   assert all(np.array_equal(v,z) for v,z in zip(state,np.random.get_state()))
   lines=[' '.join(map(str,[c['kind'],x.shape[0],x.shape[1],y.shape[1],len(folds),c['grid'],c['intercept'],c['selection'],c['seed'],c['maxiter'],c['tol'],c['eps']])),str(len(alphas)),' '.join(map(str,alphas)),str(len(ratios)),' '.join(map(str,ratios)),' '.join(format(v,'.17g') for v in x.ravel(order='F')),' '.join(format(v,'.17g') for v in y.ravel(order='F'))]
   for train,test in folds:lines.extend([str(len(train)),' '.join(map(str,train+1)),str(len(test)),' '.join(map(str,test+1))])
   inp.write_text('\n'.join(lines)+'\n');p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[];numeric={}
   if (error is not None)!=bool(p.returncode):differences.append('rejection')
   if error is not None and p.returncode and ('fscikit-learn:' not in p.stdout or 'SIGFPE' in p.stderr):differences.append('guard diagnostic')
   if error is None and not p.returncode:
    actual={};lines=iter(out.read_text().splitlines())
    for line in lines:
     key,count=line.split();actual[key]=np.fromstring(next(lines),sep=' ');assert len(actual[key])==int(count)
    assert actual.keys()==expected.keys()
    for key,wanted in expected.items():
     groups+=1;wanted=np.asarray(wanted).ravel();value=actual[key]
     if key in ['coefficients','intercept','dual_gap','choice','alphas','mse','fold_gaps','prediction']:
      if not np.array_equal(value,wanted,equal_nan=True):
       finite=np.isfinite(value)&np.isfinite(wanted);numeric[key]=float(np.max(abs(value[finite]-wanted[finite])/(1+abs(wanted[finite])))) if finite.any() else 0.
      if not np.allclose(value,wanted,rtol=3e-8,atol=3e-9,equal_nan=True):differences.append(key)
     elif not np.array_equal(value,wanted,equal_nan=True):differences.append(key)
   records.append(dict(case=number,config=c,source_error=error,differences=differences,numeric_differences=numeric,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 result=dict(configurations=len(records),comparison_groups=groups,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),failures=failures,records=records,inputs_sha256=frozen,solver_tolerance=dict(rtol=3e-8,atol=3e-9),versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__))
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print('Multi-task CV splits:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
