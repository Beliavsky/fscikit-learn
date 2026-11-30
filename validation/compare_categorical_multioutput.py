"""CategoricalNB independent outputs, streaming clones and classifier-chain contracts."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from sklearn.multioutput import MultiOutputClassifier,ClassifierChain
from sklearn.naive_bayes import CategoricalNB


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--from-case',type=int,default=1);a=ap.parse_args()
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.exe,Path(__file__)]}
 rng=np.random.default_rng(306283);cases=accepted=rejected=warning_cases=values=undefined=0;maximum=0.;by_op={};by_q={}
 def case(op=0,q=3,warm=False,weighted=False,config=0,cmode=0,response=0,variant=0):
  nonlocal cases,accepted,rejected,warning_cases,values,undefined,maximum
  cases+=1;n=36;p=3;x=rng.integers(0,2,(n,p)).astype(float);query=rng.integers(0,2,(7,p)).astype(float)
  x[n//3:2*n//3]=rng.integers(0,5,(n//3,p));x[0]=1;x[n//3]=4
  x+=rng.uniform(.05,.95,x.shape);query+=rng.uniform(.05,.95,query.shape)
  zero=np.trunc(x)==0;x[zero]=-rng.uniform(.05,.95,np.sum(zero));zero=np.trunc(query)==0;query[zero]=-rng.uniform(.05,.95,np.sum(zero))
  y=rng.integers(0,2,(n,q))
  for j in range(q):
   for i in range(3):y[i*12:i*12+6,j]=np.arange(6)%2
  if variant==1:
   for j in range(q):y[:,j]=np.resize(np.arange(j%3+1),n)
  if variant==2:y[:]=0
  if variant==3:y=10*y-3
  if variant==4:x[0,0]=np.nan
  if variant==5:query[0,0]=9.2
  if variant==6:x[:]=-.3;query[:]=-.8
  if variant==8:
   x[:]=-.3;query[:]=-.8;y[:]=1
   for j in range(q):y[j*4:j*4+4,j]=0
  w=rng.uniform(.1,2.,n) if weighted else None
  if variant==7 and w is not None:w[::3]*=-1
  options=dict(alpha=.4,min_categories=5)
  if config==1:options['class_prior']=[.3,.7]
  if config==2:options['fit_prior']=False
  if config in [3,4]:options.update(alpha=0,force_alpha=config==3)
  if config==5:options['min_categories']=np.arange(p)+3
  if config==6:options['class_prior']=[0.,0.]
  if config==7:options['alpha']=1e-12
  if config==8:options['min_categories']=None
  base=CategoricalNB(**options);classes=[np.unique(y[:,j]) for j in range(q)]
  if cmode==5:classes=[np.array([-10]) for j in range(q)]
  if cmode==6:classes=[np.array([-10,20,30]) for j in range(q)]
  expected=[];error=None;ctx=(cases,op,q,warm,weighted,config,cmode,response,variant)
  def add(v,name,exact=False):expected.append((np.asarray(v).ravel('F').copy(),name,exact))
  def state(child):
   add([child.n_features_in_,len(child.classes_)],'metadata',True);add(child.classes_,'classes',True);add(child.n_categories_,'categories',True)
   add(child.class_count_,'class counts');add(child.class_log_prior_,'class log priors');add([v.shape[1] for v in child.category_count_],'table widths',True)
   for counts,logs in zip(child.category_count_,child.feature_log_prob_):add(counts,'category counts');add(logs,'feature log probabilities')
  def snapshot(width):
   add([model.n_features_in_,len(model.estimators_),int(hasattr(model,'classes_'))],'wrapper metadata',True)
   if hasattr(model,'classes_'):
    for labels in model.classes_:add(labels,'wrapper classes',True)
   add(model.predict(query),'predictions',True);add(model.score(x,y[:,:width]),'score')
   for child,prob in zip(model.estimators_,model.predict_proba(query)):add(child.classes_,'probability classes',True);add(prob,'probabilities')
   for child in model.estimators_:state(child)
  with warnings.catch_warnings(record=True) as caught,sklearn.config_context(enable_metadata_routing=op>=10 and weighted):
   warnings.simplefilter('always')
   try:
    if op>=10 and weighted:base.set_fit_request(sample_weight=True)
    if warm:base.fit(x,y[:,0])
    kw={} if w is None else dict(sample_weight=w)
    if op>=10:
     method='decision_function' if op==11 else 'predict_proba' if op in [12,15] else ['decision_function','predict_proba','predict'] if op==13 else 'predict_log_proba' if op in [18,19] else 'predict'
     model=ClassifierChain(base,cv=3 if op in [14,15,19] else None,chain_method=method,random_state=42,order='random' if op==16 else np.arange(q)[::-1] if op==17 else None).fit(x,y,**kw)
     add([model.n_features_in_,len(model.estimators_)],'chain metadata',True);add(model.order_,'chain order',True)
     for labels in model.classes_:add(labels,'chain classes',True)
     add(model.predict(query),'chain predictions',True);add(model.score(x,y),'chain score');add(model.predict_proba(query),'chain probabilities')
     if response==1:add(model.decision_function(query),'chain decisions')
     for child in model.estimators_:state(child)
    else:
     model=MultiOutputClassifier(base)
     if op in [0,2,4]:
      model.fit(x,y,**kw);snapshot(q)
      if op==4:model.fit(x,y,**kw);snapshot(q)
     if op in [1,2,3,5,6]:
      for i in range(3):
       width=q-1 if (op==5 and i>0) or (op==6 and i==0) else q
       sl=slice(i*12,(i+1)*12);chunk=x[sl]
       if response==2 and i>0:chunk=chunk[:,:p-1]
       params={} if w is None else dict(sample_weight=w[sl])
       if cmode!=1:params['classes']=[v+100 if cmode==2 or (cmode==3 and i>0) else v for v in classes][:(q-1 if cmode==4 else q)]
       model.partial_fit(chunk,y[sl,:width],**params);snapshot(width)
      if op==3:model.fit(x,y,**kw);snapshot(q)
    add([int(hasattr(base,'classes_'))],'prototype fitted',True)
    if warm:state(base)
    add(y,'input labels',True);add(x,'input features',True)
   except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError) as exc:error=exc
  if cases<a.from_case:return
  warning_cases+=bool(caught)
  bits=lambda v:' '.join(map(str,np.asarray(v,dtype=np.float64).view(np.int64)))
  lines=[f'{op} {int(warm)} {int(weighted)} {config} {cmode} {response} {n} {p} {q}']+[bits(v) for v in x]+[bits(v) for v in query]+[' '.join(map(str,y[:,j])) for j in range(q)]
  if w is not None:lines.append(bits(w))
  run=subprocess.run([str(a.exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=120)
  if error is not None:
   assert run.returncode!=0 and 'fscikit-learn:' in run.stdout,(ctx,str(error),run.stdout,run.stderr)
   rejected+=1
  else:
   assert run.returncode==0,(ctx,run.stdout,run.stderr)
   actual=np.fromstring(run.stdout,sep=' ');offset=0
   for target,name,exact in expected:
    v=actual[offset:offset+target.size];offset+=target.size;assert v.shape==target.shape,(ctx,name,v.shape,target.shape)
    assert np.allclose(v,target,rtol=0 if exact else 3e-10,atol=0 if exact else 3e-10,equal_nan=True),(ctx,name,v,target)
    finite=np.isfinite(v)&np.isfinite(target)
    if finite.any():maximum=max(maximum,float(np.max(np.abs(v[finite]-target[finite]))))
    values+=target.size;undefined+=int(np.sum(~np.isfinite(target)))
   assert offset==actual.size,(ctx,offset,actual.size)
   accepted+=1;by_op[op]=by_op.get(op,0)+1;by_q[q]=by_q.get(q,0)+1
  print('Categorical multioutput case:',ctx,'PASS',flush=True)
 for q in [1,2,3]:
  for op in range(7):
   for warm in [False,True]:
    for weighted in [False,True]:case(op,q,warm,weighted)
 for config in range(1,9):
  for op in [0,1,2,3]:case(op,warm=True,weighted=True,config=config)
 for variant in range(1,9):
  for op in [0,1,2]:case(op,variant=variant,weighted=variant==7)
 for cmode in range(1,7):
  for op in [1,2]:case(op,cmode=cmode)
 case(1,response=2)
 for op in range(10,20):
  for q in [1,2,3]:
   for warm in [False,True]:
    for weighted in [False,True]:case(op,q,warm,weighted)
 for config in range(1,9):
  for op in [10,12,14,15,18,19]:case(op,config=config)
 for variant in range(1,9):
  for op in [10,12,14,18]:case(op,variant=variant,weighted=variant==7)
 for op in [10,12,14]:case(op,response=1)
 for op in [18,19]:
  for warm in [False,True]:case(op,warm=warm,weighted=True,variant=8)
 assert all(sha(p)==digest for p,digest in frozen.items())
 report=dict(verification_complete=True,sklearn=sklearn.__version__,from_case=a.from_case,cases=cases-a.from_case+1,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values,undefined_values_checked=undefined,max_absolute_error=maximum,accepted_by_operation=by_op,accepted_by_outputs=by_q,inputs_sha256=frozen,tolerance=dict(rtol=3e-10,atol=3e-10))
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
