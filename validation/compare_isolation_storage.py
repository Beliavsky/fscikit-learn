"""IsolationForest raw CSR/CSC fitting, queries and shared streams."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings
from collections import Counter
import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn_tree_runtime import tree_runtime_provenance
from compare_embedding_storage import matrix_input
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for index,(profile,schedule,setting,boot,weighted,seed) in enumerate(itertools.product(range(7),range(5),range(3),range(2),range(2),[0,2**32-1])):
  n,p=(301,6) if index%48==0 else (31,4)
  data=np.random.RandomState(51+n+p);x=data.normal(size=(n,p));x[data.uniform(size=x.shape)<.6]=0
  if profile==5:
   x[0,0]=np.nan;x[1,-1]=np.inf;x[2,0]=-np.inf;x[3,1]=1e40
  q=np.vstack([x[:5]+.137,np.zeros((1,p)),np.full((1,p),8.)]);w=np.ones(n)
  if weighted:w=data.uniform(.2,2,n);w[:2]=0
  ms=7 if setting==2 else 0;mf=1 if setting==2 else 0;msf=.55 if setting==1 else 0.;mff=.5 if setting==1 else 0.;cont=[-1.,.2,.5][setting]
  selected=[[1,1,1,1,1,1],[1,2,0,1,2,1]][(index//4)%2]
  yield dict(n=n,p=p,profile=profile,schedule=schedule,seed=seed,boot=boot,setting=setting,weighted=weighted,cache=(index//2)%2,ms=ms,mf=mf,msf=msf,mff=mff,contamination=cont,selected=selected),x,w,q


def layouts(c):
 return [[1,2,0,1,2,0],[2,1,2,0,1,2],[1]*6,[2]*6,[0]*6][c['schedule']]


def prepare(c,x,w,q):
 lines=[f"{c['n']} {c['p']} {len(q)} {c['boot']} 6 {c['seed']} {c['cache']}",f"{c['ms']} {c['mf']} {c['msf']} {c['mff']} {c['contamination']}", ' '.join(format(v,'.17g') for v in w)]
 matrices=[]
 for step,(nt,warm) in enumerate([(3,0),(5,1),(5,1),(8,1),(4,0),(6,1)]):
  storage=layouts(c)[step];qs=(step+c['schedule'])%3
  design,raw,train_lines=matrix_input(x,storage,c['profile'])
  query,qr,query_lines=matrix_input(q,qs,c['profile'])
  matrices.append((design,query,raw,qr))
  lines += [f"{nt} {warm} {c['selected'][step]} {(step+1)%2} {storage} {qs}"]+train_lines+query_lines
 return matrices,'\n'.join(lines)+'\n'


def reference(c,x,w,q,matrices):
 r=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
 if c['cache']:r.normal()
 m=IsolationForest(max_samples=c['ms'] or c['msf'] or 'auto',max_features=c['mf'] or c['mff'] or 1.,bootstrap=bool(c['boot']),contamination='auto' if c['contamination']==-1 else c['contamination'])
 expected={};bags=[]
 for step,(nt,warm) in enumerate([(3,0),(5,1),(5,1),(8,1),(4,0),(6,1)],1):
  design,query,raw,query_raw=matrices[step-1]
  old=len(m.estimators_) if warm else 0
  m.set_params(n_estimators=nt,warm_start=bool(warm),random_state=[7,r,other][c['selected'][step-1]])
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   if step%2:labels=m.fit_predict(design,sample_weight=w)
   else:m.fit(design,sample_weight=w)
  if not warm:bags=[v.copy() for v in m.estimators_samples_]
  elif nt>old:bags.extend(v.copy() for v in m.estimators_samples_)
  def emit(name,a):expected[f'{step}_'+name]=np.asarray(a,dtype=float).ravel()
  if step%2:emit('fit_predict',labels)
  emit('scores',m.score_samples(query));emit('decision',m.decision_function(query));emit('predict',m.predict(query));emit('train',m.score_samples(design))
  for key,value in raw.items():emit('input_'+key,value)
  for key,value in query_raw.items():emit('input_query_'+key,value)
  emit('meta',[m.offset_,len(m.estimators_),m.max_samples_,m._max_features,m.n_features_in_])
  for k,(tree,features,indices) in enumerate(zip(m.estimators_,m.estimators_features_,bags),1):
   t=tree.tree_;leaf=t.children_left<0;empty=t.n_node_samples==0
   values=dict(features=features+1,samples=indices+1,meta=[tree.random_state,tree.get_depth(),tree.get_n_leaves()],threshold=np.where(leaf,0,t.threshold),feature=np.where(leaf,0,t.feature+1),count=t.n_node_samples,value=np.where(empty,0,t.value[:,0,0]),impurity=np.where(empty,0,t.impurity),importance=np.nan_to_num(tree.feature_importances_),left=t.children_left+1,right=t.children_right+1,mass=t.weighted_n_node_samples,missing=t.missing_go_to_left)
   for key,value in values.items():emit(f'tree{k}_'+key,value)
  for j in range(1,4):
   emit('tail'+str(j),[r.normal(),r.uniform(),float(r.randint(0,2**32,dtype=np.uint32))]);emit('other'+str(j),[other.normal(),other.uniform(),float(other.randint(0,2**32,dtype=np.uint32))])
 return expected

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args();records=[];groups=0;maxerr={};rng_values=0;warning_counts=Counter();binary=sha(a.executable);inputs=hashlib.sha256();outputs=hashlib.sha256()
 for number,(c,x,w,q) in enumerate(fixtures()):
  matrices,text=prepare(c,x,w,q)
  inputs.update(text.encode());inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
  run=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True)
  if run.returncode:
   records.append(dict(index=number,config=c,differences=['native_failed'],returncode=run.returncode,stdout=run.stdout,stderr=run.stderr));continue
  actual={key:np.asarray(values,dtype=float) for key,*values in map(str.split,out.read_text().splitlines())};outputs.update(out.read_bytes());diff=[]
  with warnings.catch_warnings(record=True) as observed:
   warnings.simplefilter('always');expected=reference(c,x,w,q,matrices)
  messages=Counter((v.category.__name__+': '+str(v.message)) for v in observed);warning_counts.update(messages)
  if actual.keys()!=expected.keys():diff.append('fields')
  for key in actual.keys()&expected.keys():
   got=actual[key];want=expected[key];field=key.split('_',1)[1];groups+=1
   exact=field.startswith(('tail','other','input')) or field in ['predict','fit_predict'] or field.endswith(('_features','_samples','_meta','_feature','_count','_left','_right','_missing'))
   if field.startswith(('tail','other')):rng_values+=got.size
   if got.shape!=want.shape or not np.allclose(got,want,atol=0 if exact else 3e-10,rtol=0 if exact else 3e-10,equal_nan=True):diff.append(key)
   if got.shape==want.shape:
    finite=np.isfinite(got)&np.isfinite(want);suffix=field.split('_',1)[-1] if field.startswith('tree') else field;maxerr[suffix]=max(maxerr.get(suffix,0),float(np.max(abs(got[finite]-want[finite]),initial=0)))
  record=dict(index=number,config=c,differences=sorted(diff),source_warnings=dict(messages))
  if diff:record['failed_fields']={k:dict(source=expected[k].tolist(),native=actual[k].tolist()) for k in diff if k in actual and k in expected}
  records.append(record)
  if number%48==0:print(number+1,'IsolationForest storage workflows checked',flush=True)
 assert len(records)==840
 assert sha(a.executable)==binary
 root=Path(sklearn.__file__).parent;paths=[root/p for p in ['ensemble/_iforest.py','ensemble/_bagging.py','tree/_classes.py','tree/_splitter.pyx','tree/_partitioner.pyx','tree/_criterion.pyx']]
 result=dict(status='failed' if any(r['differences'] for r in records) else 'passed',workflows=len(records),fits=6*len(records),source_warnings=dict(warning_counts),groups=groups,rng_values=rng_values,failures=[r['index'] for r in records if r['differences']],records=records,max_absolute_errors=maxerr,sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),source_sha256={str(p):sha(p) for p in paths},native_sha256=binary,validator_sha256=sha(__file__),input_sha256=inputs.hexdigest(),output_sha256=outputs.hexdigest())
 a.report.write_text(json.dumps(result,indent=2)+'\n');print(result['status'],len(records),'workflows',len(result['failures']),'differences',flush=True);assert not result['failures'],result['failures'][:10]
if __name__=='__main__':main()
