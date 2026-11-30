"""Differential MultiOutputClassifier/Regressor online base lifecycle audit."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='2')
import numpy as np
import sklearn
from sklearn.multioutput import MultiOutputClassifier,MultiOutputRegressor,ClassifierChain,RegressorChain
from sklearn.linear_model import Perceptron,PassiveAggressiveClassifier,PassiveAggressiveRegressor
from sklearn.naive_bayes import MultinomialNB,BernoulliNB,ComplementNB


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--from-case',type=int,default=1);a=ap.parse_args()
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.exe,Path(__file__)]}
 rng=np.random.default_rng(306280);cases=accepted=rejected=warning_cases=values=0;maximum=0.;by_task={};by_op={};by_q={}
 def case(task,q=3,op=0,warm=False,weighted=False,cmode=0,response=0,early=False,shuffle=False,variant=0,config='default'):
  nonlocal cases,accepted,rejected,warning_cases,values,maximum
  cases+=1;n=36;p=5;x=rng.normal(size=(n,p));query=rng.normal(size=(7,p))
  if task<3:x=np.abs(x)+.05;query=np.abs(query)+.05
  y=rng.integers(0,2,size=(n,q)) if task<5 else x@rng.normal(size=(p,q))+rng.normal(0,.08,(n,q))
  if task<5:
   for chunk in range(3):
    for j in range(q):y[chunk*12:chunk*12+6,j]=np.arange(6)%2
   if variant==1:
    for j in range(q):y[:,j]=np.resize(np.arange(j%3+1),(n,))
   if variant==2:y[:]=0
   if variant==3:y=3*y+2
   if variant==8:y=np.resize(np.array([-2,3,9]),(n,q))
  if variant==7:x[:,0]=x[:,1];x[:,4]=0
  if variant==9:x[:]=np.nan
  w=rng.uniform(.1,2.,n) if weighted else None
  if variant==12 and w is not None:w[0]=np.nan
  common=dict(max_iter=4,tol=None,shuffle=shuffle,warm_start=warm,random_state=42,early_stopping=early)
  prior=[.2,.3,.5] if variant==8 else [.3,.7]
  nb=dict(alpha=np.arange(1,p+1)/10 if config=='vector_alpha' else .4,fit_prior=config!='no_prior',class_prior=prior if config=='prior' else None)
  if task==0:base=MultinomialNB(**nb)
  elif task==1:base=BernoulliNB(**nb,binarize=None if config=='alternate' else .35)
  elif task==2:base=ComplementNB(**nb,norm=config=='alternate')
  elif task==3:base=Perceptron(**common,eta0=.1,penalty='l1' if config=='alternate' else 'l2',alpha=.01,class_weight='balanced' if config=='balanced' else None)
  elif task==4:base=PassiveAggressiveClassifier(**common,C=.7,loss='squared_hinge' if config=='alternate' else 'hinge',average=3 if config=='average' else False,class_weight='balanced' if config=='balanced' else None)
  else:base=PassiveAggressiveRegressor(**common,C=.7,loss='squared_epsilon_insensitive' if config=='alternate' else 'epsilon_insensitive',average=3 if config=='average' else False)
  classes=[np.unique(y[:,j]) for j in range(q)]
  expected=[];error=None;ctx=(cases,task,q,op,warm,weighted,cmode,response,early,shuffle,variant,config)
  def add(v,name,exact=False):expected.append((np.asarray(v).ravel('F').copy(),name,exact))
  def state(child):
   if task<3:
    add(child.classes_,'NB classes',True);add(child.class_count_,'NB counts');add(child.feature_count_,'NB feature counts')
    add(child.feature_log_prob_,'NB feature log probabilities');add(child.class_log_prior_,'NB class log priors')
   else:
    add([child.n_iter_,child.t_],'linear metadata',True)
    if task<5:add(child.classes_,'linear classes',True)
    add(child.coef_,'linear coefficients');add(child.intercept_,'linear intercept')
  def snapshot(width):
   add([model.n_features_in_,len(model.estimators_)]+([int(hasattr(model,'classes_'))] if task<5 else []),'wrapper metadata',True)
   if task<5 and hasattr(model,'classes_'):
    for labels in model.classes_:add(labels,'wrapper classes',True)
   add(model.predict(query),'predictions',task<5);add(model.score(x,y[:,:width]),'score')
   if task<3 or (response==1 and task<5):
    prob=model.predict_proba(query)
    for child,probability in zip(model.estimators_,prob):add(child.classes_,'probability classes',True);add(probability,'probability')
   for child in model.estimators_:state(child)
  with warnings.catch_warnings(record=True) as caught, sklearn.config_context(enable_metadata_routing=op>=10 and task<5 and weighted):
   warnings.simplefilter('always')
   try:
    if op>=10 and task<5 and weighted:base.set_fit_request(sample_weight=True)
    if warm:base.fit(x,y[:,0])
    if op>=10:
     kwargs=dict(cv=3 if op in [14,15] else None,order='random' if op==16 else None,random_state=42)
     if task<5:kwargs['chain_method']='decision_function' if op in [11,15] else 'predict_proba' if op==12 else ['predict_proba','decision_function','predict'] if op==13 else 'predict'
     model=(ClassifierChain if task<5 else RegressorChain)(base,**kwargs)
     model.fit(x,y,**({} if w is None else dict(sample_weight=w)))
     add([model.n_features_in_,len(model.estimators_)],'chain metadata',True);add(model.order_,'chain order',True)
     if task<5:
      for labels in model.classes_:add(labels,'chain classes',True)
     add(model.predict(query),'chain predictions',task<5);add(model.score(x,y),'chain score')
     if task<5 and op in [11,15]:add(model.decision_function(query),'chain decisions')
     if task<3 or (task<5 and response==1):add(model.predict_proba(query),'chain probabilities')
     for child in model.estimators_:state(child)
    else:
     model=(MultiOutputClassifier if task<5 else MultiOutputRegressor)(base)
    kw={} if w is None else dict(sample_weight=w)
    if op in [0,2,4]:
     model.fit(x,y,**kw);snapshot(q)
     if op==4:model.fit(x,y,**kw);snapshot(q)
    if op in [1,2,3,5,6]:
     for i in range(3):
      width=q-1 if (op==5 and i>0) or (op==6 and i==0) else q
      sl=slice(i*12,(i+1)*12);chunk=x[sl]
      if response==2 and i>0:chunk=chunk[:,:p-1]
      kw={} if w is None else dict(sample_weight=w[sl])
      if task<5 and cmode!=1:
       declared=[v+100 if cmode==2 or (cmode==3 and i>0) else v for v in classes]
       kw['classes']=declared[:-1] if cmode==4 else declared
      model.partial_fit(chunk,y[sl,:width],**kw);snapshot(width)
     if op==3:model.fit(x,y,**({} if w is None else dict(sample_weight=w)));snapshot(q)
    if warm:state(base)
   except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError) as exc:error=exc
  if cases<a.from_case:return
  warning_cases+=bool(caught)
  bits=lambda v:' '.join(map(str,np.asarray(v,dtype=np.float64).view(np.int64)))
  lines=[f'{task} {op} {int(warm)} {int(weighted)} {cmode} {response} {int(early)} {int(shuffle)} {variant} {n} {p} {q}',config]+[bits(row) for row in x]+[bits(row) for row in query]+[bits(y[:,j]) for j in range(q)]
  if w is not None:lines.append(bits(w))
  native=subprocess.run([str(a.exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=120)
  if error is not None:
   assert native.returncode!=0 and 'fscikit-learn:' in native.stdout,(ctx,str(error),native.stdout,native.stderr)
   rejected+=1
  else:
   assert native.returncode==0,(ctx,native.stdout,native.stderr)
   actual=np.fromstring(native.stdout,sep=' ');offset=0
   for target,name,exact in expected:
    v=actual[offset:offset+target.size];offset+=target.size
    assert v.shape==target.shape,(ctx,name,v.shape,target.shape)
    assert np.allclose(v,target,rtol=0 if exact else 2e-8,atol=0 if exact else 2e-10,equal_nan=True),(ctx,name,v,target)
    finite=np.isfinite(v)&np.isfinite(target)
    if finite.any():maximum=max(maximum,float(np.max(np.abs(v[finite]-target[finite]))))
    values+=target.size
   assert offset==actual.size,(ctx,offset,actual.size)
   accepted+=1;by_task[task]=by_task.get(task,0)+1;by_op[op]=by_op.get(op,0)+1;by_q[q]=by_q.get(q,0)+1
  print('Incremental multioutput case:',ctx,'PASS',flush=True)
 for task in range(6):
  for q in [1,2,3]:
   for op in range(5):
    for warm in [False,True]:
     for weighted in [False,True]:case(task,q,op,warm,weighted)
  for q in [2,3]:
   for op in [5,6]:
    for warm in [False,True]:case(task,q,op,warm)
  for config in (['vector_alpha','prior','no_prior','alternate'] if task<3 else ['alternate','average','balanced']):
   for op in [0,1,2,3]:case(task,op=op,warm=True,config=config)
  for variant in [1,2,3,7,8,9]:
   for op in [0,1,2]:case(task,op=op,variant=variant)
  for cmode in [1,2,3,4]:case(task,op=1,cmode=cmode)
  for response in [1,2]:case(task,op=1,response=response)
  if task>=3:
   case(task,op=1,early=True);case(task,op=1,shuffle=True)
  case(task,op=1,weighted=True,variant=12)
  for op in range(10,17):
   for warm in [False,True]:
    for weighted in [False,True]:case(task,op=op,warm=warm,weighted=weighted)
  for config in (['prior','no_prior','alternate'] if task<3 else ['alternate','average','balanced']):
   for op in [10,13,14]:case(task,op=op,warm=True,config=config)
  for op in [10,13,14]:
   for variant in [1,2,3,8]:case(task,op=op,variant=variant)
  case(task,op=10,response=1)

 assert all(sha(p)==digest for p,digest in frozen.items())
 report=dict(verification_complete=True,sklearn=sklearn.__version__,from_case=a.from_case,cases=cases-a.from_case+1,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values,max_absolute_error=maximum,accepted_by_task=by_task,accepted_by_operation=by_op,accepted_by_q=by_q,inputs_sha256=frozen,tolerance=dict(rtol=2e-8,atol=2e-10))
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
