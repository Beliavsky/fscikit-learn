"""Actual sklearn Bagging stream, sampling, member and response parity."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings
import numpy as np
import sklearn
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.ensemble import BaggingClassifier,BaggingRegressor
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor,ExtraTreeClassifier,ExtraTreeRegressor
from sklearn_tree_runtime import tree_runtime_provenance
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 index=0
 for role,boot,bootf,weighted,basekind,profile,seed in itertools.product(range(4),[0,1],[0,1],[0,1],[0,1],[0,1],[0,42,2**32-1]):
  if profile and (not boot or role==3):continue
  n=31 if weighted else 23;p=5 if weighted else 4;q=2 if role==3 else 1;g=np.random.RandomState(934+n+role)
  x=g.normal(size=(n,p));x[g.uniform(size=x.shape)<.2]=0;y=np.resize([-7,9,42],n).reshape(n,1) if role==0 else g.normal(size=(n,q))+.2*np.arange(q)
  w=g.uniform(.2,2,n) if weighted else np.ones(n);w[0]=0 if weighted else 1
  selected=[[1,1,1,1,1,1],[1,2,0,1,2,1],[0,1,2,2,0,1]][index%3]
  c=dict(role=role,boot=boot,bootf=bootf,weighted=weighted,basekind=basekind,profile=profile,seed=seed,n=n,p=p,q=q,cache=(index//2)%2,selected=selected,start=(index//3)%3);index+=1
  yield c,x,y,w,x[:7]+.137

def steps(c):return [(nt,0 if c['profile'] else warm,(i+c['start'])%3,c['selected'][i]) for i,(nt,warm) in enumerate([(2,0),(4,1),(4,1),(7,1),(3,0),(5,1)])]

def reference(c,x,y,w,query):
 r=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
 if c['cache']:r.normal()
 classifier=c['role']==0
 base=([DecisionTreeClassifier,ExtraTreeClassifier] if classifier else [DecisionTreeRegressor,ExtraTreeRegressor])[c['basekind']](max_depth=3,random_state=37)
 m=(BaggingClassifier if classifier else BaggingRegressor)(estimator=base,bootstrap=bool(c['boot']),bootstrap_features=bool(c['bootf']),max_samples=.65,max_features=.75,oob_score=bool(c['profile']))
 design=[x,csr_matrix(x),csc_matrix(x)];target=y[:,0] if c['role'] in [0,1] else y;result={};seeds=[];bags=[]
 for step,(nt,warm,storage,selected) in enumerate(steps(c),1):
  old=len(m.estimators_) if warm else 0;m.set_params(n_estimators=nt,warm_start=bool(warm),random_state=[7,r,other][selected])
  with warnings.catch_warnings():warnings.simplefilter('ignore');m.fit(design[storage],target,sample_weight=w if c['weighted'] else None)
  if not warm:seeds=list(m._seeds);bags=[v.copy() for v in m.estimators_samples_]
  elif nt>old:seeds.extend(m._seeds);bags.extend(v.copy() for v in m.estimators_samples_)
  def emit(key,a):result[f'{step}_'+key]=np.asarray(a,dtype=float).ravel()
  emit('meta',[nt,m.n_features_in_,m._max_samples,m._max_features,c['q']]);emit('seeds',seeds);emit('prediction',m.predict(query))
  if classifier:emit('classes',m.classes_);emit('proba',m.predict_proba(query))
  if c['profile']:emit('oob',m.oob_decision_function_ if classifier else m.oob_prediction_);emit('oob_score',[m.oob_score_])
  for i,(e,f,sample) in enumerate(zip(m.estimators_,m.estimators_features_,bags),1):
   t=e.tree_;leaf=t.children_left<0
   fields=dict(features=f+1,samples=sample+1,meta=[e.random_state,t.node_count,e.get_depth(),e.get_n_leaves(),e.n_outputs_],threshold=np.where(leaf,0,t.threshold),feature=np.where(leaf,0,t.feature+1),left=t.children_left+1,right=t.children_right+1,count=t.n_node_samples,mass=t.weighted_n_node_samples,impurity=t.impurity,importance=e.feature_importances_,values=t.value[:,0,:] if classifier else t.value[:,:,0])
   for key,value in fields.items():emit(f'member{i}_'+key,value)
  for j in range(1,4):
   emit('tail'+str(j),[r.normal(),r.uniform(),float(r.randint(0,2**32,dtype=np.uint32))]);emit('other'+str(j),[other.normal(),other.uniform(),float(other.randint(0,2**32,dtype=np.uint32))])
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args();digest=sha(a.executable);records=[];groups=rng_values=0;maximum={};forms={};ih=hashlib.sha256();oh=hashlib.sha256()
 for index,(c,x,y,w,query) in enumerate(fixtures()):
  header=[c[k] for k in ['n','p','q','role','boot','bootf','weighted','basekind','profile','seed','cache']]+[6]
  text=' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.column_stack([x,y,w]))+''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in query)+''.join(' '.join(map(str,v))+'\n' for v in steps(c));ih.update(text.encode())
  inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
  run=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True);assert run.returncode==0,(index,c,run.stdout,run.stderr)
  got={key:np.asarray(values,dtype=float) for key,*values in map(str.split,out.read_text().splitlines())};oh.update(out.read_bytes());want=reference(c,x,y,w,query);diff=[]
  if got.keys()!=want.keys():diff.append('fields')
  for key in got.keys()&want.keys():
   actual=got[key];expected=want[key];field=key.split('_',1)[1];groups+=1;rng=field.startswith(('tail','other'))
   exact=rng or field in ['meta','seeds','classes'] or field.endswith(('_features','_samples','_meta','_feature','_left','_right','_count')) or field=='prediction' and c['role']==0
   if rng:rng_values+=actual.size
   if actual.shape!=expected.shape or not np.allclose(actual,expected,rtol=0 if exact else 3e-10,atol=0 if exact else 3e-12,equal_nan=True):diff.append(key)
   if actual.shape==expected.shape:
    finite=np.isfinite(actual)&np.isfinite(expected);name=field.split('_',1)[-1] if field.startswith('member') else field;maximum[name]=max(maximum.get(name,0),float(np.max(abs(actual[finite]-expected[finite]),initial=0)))
  for _,_,storage,_ in steps(c):
   name=f"{c['role']}_{storage}";forms[name]=forms.get(name,0)+1
  record=dict(index=index,config=c,differences=sorted(diff))
  if diff:record['failed_fields']={k:dict(source=want[k].tolist(),native=got[k].tolist()) for k in diff if k in got and k in want}
  records.append(record)
  if index%24==0:print(index+1,'bagging stream workflows checked',flush=True)
 assert sha(a.executable)==digest and len(forms)==12
 root=Path(sklearn.__file__).parent;paths=[root/p for p in ['ensemble/_bagging.py','ensemble/_base.py','tree/_classes.py','utils/_random.pyx']]
 report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',workflows=len(records),fits=6*len(records),groups=groups,rng_values=rng_values,forms=forms,records=records,failures=[r['index'] for r in records if r['differences']],max_absolute_errors=maximum,sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),native_sha256=digest,validator_sha256=sha(__file__),source_sha256={str(p):sha(p) for p in paths},input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'workflows',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]
if __name__=='__main__':main()
