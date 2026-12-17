"""All four forest estimators, 24 fit forms and caller streams versus sklearn."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings
import numpy as np
import sklearn
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,RandomForestRegressor,ExtraTreesRegressor
from sklearn_tree_runtime import tree_runtime_provenance
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for index,(kind,q,seed,boot,weighted,setting) in enumerate(itertools.product(range(4),[1,2],[0,42,2**32-1],[0,1],[0,1],[0,1])):
  n=31 if weighted else 17;p=3 if kind<2 else 4;g=np.random.RandomState(911+n+q+kind)
  x=g.normal(size=(n,p));x[g.uniform(size=x.shape)<.2]=0;w=g.uniform(.2,2,n) if weighted else np.ones(n);w[0]=0 if weighted else 1
  if kind<2:
   y=np.column_stack([np.arange(n)%3] if q==1 else [np.arange(n)%2,(np.arange(n)//3)%2])
  else:y=abs(g.normal(size=(n,q)))+.5+np.arange(q)*.2
  query=x[:7]+.137
  selected=[[1,1,1,1,1,1],[1,2,0,1,2,1],[0,1,2,2,0,1]][index%3]
  yield dict(kind=kind,q=q,seed=seed,boot=boot,weighted=weighted,setting=setting,n=n,p=p,cache=(index//2)%2,selected=selected,start=(index//3)%3),x,y,w,query

def steps(c):return [(nt,warm,(i+c['start'])%3,c['selected'][i]) for i,(nt,warm) in enumerate([(2,0),(4,1),(4,1),(7,1),(3,0),(5,1)])]

def reference(c,x,y,w,query):
 r=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
 if c['cache']:r.normal()
 cls=[RandomForestClassifier,ExtraTreesClassifier,RandomForestRegressor,ExtraTreesRegressor][c['kind']];classification=c['kind']<2
 params=dict(max_depth=4,bootstrap=bool(c['boot']),oob_score=bool(c['boot']))
 if c['setting']:
  params.update(min_samples_leaf=2,max_features=.7)
  params['criterion']='entropy' if classification else 'poisson'
  if classification:params['class_weight']='balanced_subsample'
  if c['boot']:params['max_samples']=.7
 m=cls(**params);designs=[x,csr_matrix(x),csc_matrix(x)];target=y[:,0] if c['q']==1 else y;expected={}
 for step,(nt,warm,storage,selected) in enumerate(steps(c),1):
  m.set_params(n_estimators=nt,warm_start=bool(warm),random_state=[7,r,other][selected])
  with warnings.catch_warnings():warnings.simplefilter('ignore');m.fit(designs[storage],target,sample_weight=w if c['weighted'] else None)
  def emit(key,a):expected[f'{step}_'+key]=np.asarray(a,dtype=float).ravel()
  emit('meta',[m.n_features_in_,m.n_outputs_,len(m.estimators_)]);emit('prediction',m.predict(query));emit('apply',m.apply(query)+1)
  samples=np.array(m.estimators_samples_);emit('samples',samples.T+1);emit('importance',m.feature_importances_);emit('seeds',[e.random_state for e in m.estimators_])
  if classification:
   classes=[m.classes_] if c['q']==1 else m.classes_;emit('classes_width',[len(v) for v in classes])
   for k,v in enumerate(classes,1):emit('classes'+str(k),v)
   prob=m.predict_proba(query);prob=[prob] if c['q']==1 else prob
   for k,v in enumerate(prob,1):emit('proba'+str(k),v)
  if c['boot']:
   emit('oob_score',[m.oob_score_]);counts=np.zeros(c['n'],int)
   for row in samples:counts+=np.bincount(row,minlength=c['n'])==0
   emit('oob_counts',counts)
   if classification:
    for k in range(c['q']):emit('oob'+str(k+1),m.oob_decision_function_ if c['q']==1 else m.oob_decision_function_[:,:,k])
   else:emit('oob',m.oob_prediction_)
  for k,e in enumerate(m.estimators_,1):
   t=e.tree_;leaf=t.children_left<0;values=dict(meta=[t.node_count,e.get_depth(),e.get_n_leaves()],threshold=np.where(leaf,0,t.threshold),feature=np.where(leaf,0,t.feature+1),left=t.children_left+1,right=t.children_right+1,count=t.n_node_samples,mass=t.weighted_n_node_samples,impurity=t.impurity,importance=e.feature_importances_)
   if classification:
    widths=np.atleast_1d(e.n_classes_);values['values']=np.concatenate([t.value[:,j,:widths[j]] for j in range(c['q'])],axis=1)
   else:values['values']=t.value[:,:,0]
   for name,value in values.items():emit(f'tree{k}_'+name,value)
  for j in range(1,4):
   emit('tail'+str(j),[r.normal(),r.uniform(),float(r.randint(0,2**32,dtype=np.uint32))]);emit('other'+str(j),[other.normal(),other.uniform(),float(other.randint(0,2**32,dtype=np.uint32))])
 return expected

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args();records=[];groups=rng_values=0;maximum={};forms={};binary=sha(a.executable);ih=hashlib.sha256();oh=hashlib.sha256()
 for index,(c,x,y,w,query) in enumerate(fixtures()):
  text=' '.join(map(str,[c['n'],c['p'],c['q'],c['kind'],c['boot'],c['setting'],c['weighted'],c['seed'],c['cache'],6]))+'\n'
  text+=''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.column_stack([x,y,w]));text+=''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in query)
  text+=''.join(' '.join(map(str,step))+'\n' for step in steps(c));ih.update(text.encode());inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
  run=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True);assert run.returncode==0,(index,c,run.stdout,run.stderr)
  actual={key:np.asarray(values,dtype=float) for key,*values in map(str.split,out.read_text().splitlines())};oh.update(out.read_bytes());expected=reference(c,x,y,w,query);diff=[]
  if actual.keys()!=expected.keys():diff.append('fields')
  for key in actual.keys()&expected.keys():
   got=actual[key];want=expected[key];field=key.split('_',1)[1];groups+=1
   rng=field.startswith(('tail','other'))
   exact=rng or field in ['meta','classes_width','apply','samples','seeds','oob_counts'] or field.startswith('classes') or field.endswith(('_meta','_feature','_left','_right','_count')) or (field=='prediction' and c['kind']<2)
   if rng:rng_values+=got.size
   if got.shape!=want.shape or not np.allclose(got,want,rtol=0 if exact else 3e-10,atol=0 if exact else 3e-12,equal_nan=True):diff.append(key)
   if got.shape==want.shape:
    finite=np.isfinite(got)&np.isfinite(want);name=field.split('_',1)[-1] if field.startswith('tree') else field;maximum[name]=max(maximum.get(name,0),float(np.max(abs(got[finite]-want[finite]),initial=0)))
  for _,_,storage,_ in steps(c):
   name=f"{c['kind']}_{c['q']}_{storage}";forms[name]=forms.get(name,0)+1
  record=dict(index=index,config=c,differences=sorted(diff))
  if diff:record['failed_fields']={k:dict(source=expected[k].tolist(),native=actual[k].tolist()) for k in diff if k in actual and k in expected}
  records.append(record)
  if index%12==0:print(index+1,'forest stream workflows checked',flush=True)
 assert sha(a.executable)==binary and len(forms)==24
 root=Path(sklearn.__file__).parent;paths=[root/p for p in ['ensemble/_forest.py','ensemble/_base.py','tree/_classes.py','tree/_splitter.pyx','tree/_partitioner.pyx','tree/_criterion.pyx']]
 result=dict(status='failed' if any(r['differences'] for r in records) else 'passed',workflows=len(records),fits=6*len(records),groups=groups,rng_values=rng_values,forms=forms,records=records,failures=[r['index'] for r in records if r['differences']],max_absolute_errors=maximum,sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),source_sha256={str(p):sha(p) for p in paths},native_sha256=binary,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest())
 a.report.write_text(json.dumps(result,indent=2)+'\n');print(result['status'],len(records),'workflows',len(result['failures']),'differences',flush=True);assert not result['failures'],result['failures'][:10]
if __name__=='__main__':main()
