"""Search over mixture Pipeline and frozen Pipeline graphs, sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from scipy.stats import rankdata
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV,HalvingGridSearchCV,HalvingRandomSearchCV
from compare_mixture_pipeline import arrays,build,sha

def fixtures():
 for kind,mode,cov,family,target,seed in itertools.product(range(2),[0,5,8],range(4),range(4),range(3),[0,7]):
  yield dict(kind=kind,mode=mode,cov=cov,family=family,target=target,seed=seed)

def request(c):
 return ' '.join(str(c[k]+1)if k=='cov'else str(c[k])for k in ['kind','mode','cov','seed','family','target'])+'\n'+''.join(' '.join(format(v,'.17g')for v in a.ravel(order='F'))+'\n'for a in arrays(c))

def source(c):
 x,q=arrays(c)
 with warnings.catch_warnings(record=True)as notes:
  warnings.simplefilter('always');model,reference,probe=build(c,x)
  before=reference.score(probe)if reference is not None else None
  prefix='inner__density__'if c['mode']==5 else'density__'
  grid={}if c['mode']==8 else{prefix+'n_components':[1,2],prefix+'reg_covar':[1.e-3,.05]}
  common=dict(cv=3,return_train_score=True,error_score='raise')
  if c['family']==0:search=GridSearchCV(model,grid,**common)
  elif c['family']==1:search=RandomizedSearchCV(model,grid,n_iter=3,random_state=c['seed'],**common)
  elif c['family']==2:search=HalvingGridSearchCV(model,grid,factor=2,min_resources=16,max_resources=48,random_state=c['seed'],**common)
  else:search=HalvingRandomSearchCV(model,grid,n_candidates=1 if c['mode']==8 else 4,factor=2,min_resources=16,max_resources=48,random_state=c['seed'],**common)
  search.fit(x,None if c['target']==0 else np.ones(48,dtype=int if c['target']==2 else float))
  value=search.score(q,None if c['target']==0 else np.zeros(1))
  if reference is not None:assert reference.score(probe)==before
 r=search.cv_results_;flat=lambda v:np.asarray(v).ravel(order='F').tolist()
 return dict(metadata=[len(r['params']),int(search.best_index_)+1,float(search.best_score_),float(value)],split_test=flat(np.column_stack([r[f'split{i}_test_score']for i in range(3)])),split_train=flat(np.column_stack([r[f'split{i}_train_score']for i in range(3)])),mean=flat(r['mean_test_score']),std=flat(r['std_test_score']),ranks=flat(r['rank_test_score']),labels=flat(search.predict(q)),probability=flat(search.predict_proba(q)),samples=flat(search.score_samples(q)),iterations=int(search.n_iterations_)if c['family']>=2 else 0,resources=search.n_resources_ if c['family']>=2 else [],candidates=search.n_candidates_ if c['family']>=2 else [],warnings=len(notes))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 cases=list(fixtures());requests=[request(c)for c in cases];expected=[]
 for i,c in enumerate(cases):
  expected.append(source(c))
  if(i+1)%100==0:print('Source Pipeline search',i+1,flush=True)
 records=[];output_hash=hashlib.sha256()
 for start in range(0,len(cases),16):
  with tempfile.TemporaryFile(mode='w+',encoding='utf-8')as output:
   p=subprocess.run([args.executable],input=''.join(requests[start:start+16]),text=True,stdout=output,stderr=subprocess.PIPE);output.seek(0);text=output.read()
  assert p.returncode==0,(start,p.stderr,text[-2000:]);output_hash.update(text.encode());rows=iter(text.splitlines())
  for i in range(start,min(start+16,len(cases))):
   want=expected[i];actual=dict(metadata=np.fromstring(next(rows),sep=' ').tolist())
   for k in ['split_test','split_train','mean','std','ranks','labels','probability','samples']:actual[k]=np.fromstring(next(rows),sep=' ').tolist()
   actual['iterations']=int(next(rows));actual['resources']=list(map(int,next(rows).split()));actual['candidates']=list(map(int,next(rows).split()));diff=[]
   for k in ['split_test','split_train','mean','std','probability','samples']:
    if len(actual[k])!=len(want[k])or not np.allclose(actual[k],want[k],atol=3e-7,rtol=3e-7):diff.append(k)
   for k in ['ranks','labels','iterations','resources','candidates']:
    if actual[k]!=want[k]:diff.append(k)
   a,b=actual['metadata'],want['metadata']
   if a[:2]!=b[:2]:diff.append('selection')
   if not np.allclose(a[2:],b[2:],atol=3e-7,rtol=3e-7):diff.append('score')
   assert rankdata(-np.asarray(actual['mean']),method='min').tolist()==actual['ranks']
   first=0 if not actual['candidates']else int(a[0])-actual['candidates'][-1]
   assert int(a[1])==first+int(np.argmax(actual['mean'][first:]))+1
   records.append(dict(case=cases[i],native=actual,source=want,differences=diff,native_rank_replay=True))
  assert next(rows,None)is None
 failures=[i for i,r in enumerate(records)if r['differences']]
 report=dict(cases=len(cases),candidate_fold_and_refit_calls=sum(3*int(r['native']['metadata'][0])+1 for r in records),failures=failures,records=records,input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest(),native_output_sha256=output_hash.hexdigest(),executable_sha256=sha(args.executable),validator_sha256=sha(__file__))
 args.report.write_text(json.dumps(report,indent=2)+'\n');print('Pipeline mixture search:',len(cases),'cases;',len(failures),'strict failures');return bool(failures)
if __name__=='__main__':raise SystemExit(main())
