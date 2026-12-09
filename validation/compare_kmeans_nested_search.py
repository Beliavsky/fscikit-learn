"""KMeans-family weighted and target-free model search against pinned sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from scipy.stats import rankdata
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV,HalvingGridSearchCV,HalvingRandomSearchCV
from compare_kmeans_pipeline import arrays,build

FIELDS=['split_test','split_train','mean','std','ranks','labels','distances']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for values in itertools.product(range(3),range(4),[0,1,2,3,5],range(3),range(2),range(2)):
  c=dict(zip(['kind','family','mode','target','weighted','trained'],values));c['seed']=7*((c['kind']+c['family']+c['mode']+c['target'])%2)
  yield c

def request(c):
 return ' '.join(str(c[k]) for k in ['kind','family','mode','target','weighted','trained','seed'])+'\n'+''.join(
  ' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in arrays(c))

def source(c):
 x,q,w,qw=arrays(c);model,_=build(c,x)
 with warnings.catch_warnings(record=True) as notes:
  warnings.simplefilter('always')
  if c['trained']:model.fit(x)
  before=model.score(q) if c['trained'] else None
  path='inner__cluster__' if c['mode']==1 else 'cluster__'
  grid={path+'max_iter':[2,4],path+'n_init':[1,2]};common=dict(cv=3,return_train_score=True,error_score='raise')
  if c['family']==0:search=GridSearchCV(model,grid,**common)
  elif c['family']==1:search=RandomizedSearchCV(model,grid,n_iter=3,random_state=c['seed'],**common)
  elif c['family']==2:search=HalvingGridSearchCV(model,grid,factor=2,min_resources=12,max_resources=48,random_state=c['seed'],**common)
  else:search=HalvingRandomSearchCV(model,grid,n_candidates=4,factor=2,min_resources=12,max_resources=48,random_state=c['seed'],**common)
  y=None if c['target']==0 else np.ones(48,dtype=float if c['target']==1 else int)
  search.fit(x,y,**({path+'sample_weight':w} if c['weighted'] else {}));score=search.score(q)
  if before is not None:assert model.score(q)==before
 r=search.cv_results_;flat=lambda a:np.asarray(a).ravel(order='F').tolist()
 return dict(metadata=[len(r['params']),int(search.best_index_)+1,float(search.best_score_),float(score)],
  split_test=flat(np.column_stack([r[f'split{i}_test_score'] for i in range(3)])),split_train=flat(np.column_stack([r[f'split{i}_train_score'] for i in range(3)])),
  mean=flat(r['mean_test_score']),std=flat(r['std_test_score']),ranks=flat(r['rank_test_score']),labels=flat(search.predict(q)),distances=flat(search.transform(q)),
  iterations=int(search.n_iterations_) if c['family']>=2 else 0,resources=search.n_resources_ if c['family']>=2 else [],
  candidates=search.n_candidates_ if c['family']>=2 else [],warnings=len(notes))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 cases=list(fixtures());requests=[request(c)for c in cases];expected=[]
 for i,c in enumerate(cases):
  expected.append(source(c))
  if (i+1)%100==0:print('Source nested clustering search',i+1,flush=True);records=[];output_hash=hashlib.sha256()
 for start in range(0,len(cases),16):
  with tempfile.TemporaryFile(mode='w+',encoding='utf-8')as output:
   proc=subprocess.run([args.executable],input=''.join(requests[start:start+16]),text=True,stdout=output,stderr=subprocess.PIPE)
   output.seek(0);text=output.read()
  assert proc.returncode==0,(start,proc.stderr,text[-1000:]);output_hash.update(text.encode());rows=iter(text.splitlines())
  for index in range(start,min(start+16,len(cases))):
   want=expected[index];actual=dict(metadata=np.fromstring(next(rows),sep=' ').tolist())
   for field in FIELDS:actual[field]=np.fromstring(next(rows),sep=' ').tolist()
   actual['iterations']=int(next(rows));actual['resources']=list(map(int,next(rows).split()));actual['candidates']=list(map(int,next(rows).split()))
   diff=[]
   for field in ['split_test','split_train','mean','std','distances']:
    if len(actual[field])!=len(want[field])or not np.allclose(actual[field],want[field],atol=3e-7,rtol=3e-7):diff.append(field)
   for field in ['ranks','labels','iterations','resources','candidates']:
    if actual[field]!=want[field]:diff.append(field)
   a,b=actual['metadata'],want['metadata']
   if any(a[i]!=b[i]for i in [0,1]):diff.append('selection')
   if not np.allclose([a[i]for i in [2,3]],[b[i]for i in [2,3]],atol=3e-7,rtol=3e-7):diff.append('score')
   assert rankdata(-np.asarray(actual['mean']),method='min').tolist()==actual['ranks']
   begin=0 if not actual['candidates']else int(a[0])-actual['candidates'][-1]
   assert int(a[1])==begin+int(np.argmax(actual['mean'][begin:]))+1
   records.append(dict(case=cases[index],native=actual,source=want,differences=diff,native_ranking_replay=True))
  assert next(rows,None)is None
 failures=[i for i,r in enumerate(records)if r['differences']]
 result=dict(cases=len(records),failures=failures,records=records,sklearn=sklearn.__version__,input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest(),native_output_sha256=output_hash.hexdigest(),executable_sha256=sha(args.executable),validator_sha256=sha(__file__))
 args.report.write_text(json.dumps(result,indent=2)+'\n');print('Nested clustering search:',len(records),'cases;',len(failures),'strict failures');return bool(failures)
if __name__=='__main__':raise SystemExit(main())
