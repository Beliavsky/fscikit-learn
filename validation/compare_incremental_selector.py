"""SelectFromModel streaming discrete NB, Perceptron and passive aggressive bases."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='2')
import numpy as np
import sklearn
from sklearn.feature_selection import SelectFromModel
from sklearn.feature_selection._base import _get_feature_importances
from sklearn.linear_model import Perceptron,PassiveAggressiveClassifier,PassiveAggressiveRegressor
from sklearn.naive_bayes import MultinomialNB,BernoulliNB,ComplementNB


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--from-case',type=int,default=1);a=ap.parse_args()
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.exe,Path(__file__)]}
 rng=np.random.default_rng(306279);cases=accepted=rejected=warning_cases=values=0;maximum=0.;by_task={};by_op={};by_form={}
 def case(task,form=3,dtype=0,op=0,solver='sgd',warm=False,weighted=False,getter=1,cap=-1,cmode=0,early=False,shuffle=False,variant=0,order=1,threshold='auto'):
  nonlocal cases,accepted,rejected,warning_cases,values,maximum
  cases+=1;n=36;p=5;q=3 if form==3 else 1;x=rng.normal(size=(n,p));query=rng.normal(size=(7,p))
  if task<3:x=np.abs(x)+.05;query=np.abs(query)+.05
  y=rng.integers(0,2,size=(n,q)) if task<5 else x@rng.normal(size=(p,q))+rng.normal(0,.08,(n,q))
  if task<5:
   for chunk in range(3):
    for j in range(q):y[chunk*12:chunk*12+6,j]=np.arange(6)%2
  if variant==1:y[:]=0
  if variant==2:y[:,0]=0;y[0,0]=1
  if variant==3:y=3*y+2
  if variant==4:y=np.asarray(y,dtype=float)+.2
  if variant==5:y=np.asarray(y,dtype=float);y[0,0]=np.nan
  if variant==6:y=np.repeat(y[:,:1],q,axis=1)
  if variant==7:x[:,0]=x[:,1];x[:,4]=0
  if variant==8 and task<5:y=np.resize(np.array([-2,3,9]),(n,q))
  if variant==13:y=2*y
  if variant==14:y=2*y-1
  y=y.astype(int) if dtype==1 else y.astype(float)
  w=rng.uniform(.1,2.,n) if weighted else None
  if variant==12 and w is not None:w[0]=np.nan
  if variant==9:x[:]=np.nan
  config=solver
  common=dict(max_iter=4,tol=None,shuffle=shuffle,warm_start=warm,random_state=42,early_stopping=early)
  prior=[.2,.3,.5] if variant==8 else [.3,.7]
  nb=dict(alpha=np.arange(1,p+1)/10 if config=='vector_alpha' else .4,fit_prior=config!='no_prior',class_prior=prior if config=='prior' else None)
  if task==0:base=MultinomialNB(**nb)
  elif task==1:base=BernoulliNB(**nb,binarize=None if config=='alternate' else .35)
  elif task==2:base=ComplementNB(**nb,norm=config=='alternate')
  elif task==3:base=Perceptron(**common,eta0=.1,penalty='l1' if config=='alternate' else 'l2',alpha=.01,class_weight='balanced' if config=='balanced' else None)
  elif task==4:base=PassiveAggressiveClassifier(**common,C=.7,loss='squared_hinge' if config=='alternate' else 'hinge',average=3 if config=='average' else False,class_weight='balanced' if config=='balanced' else None)
  else:base=PassiveAggressiveRegressor(**common,C=.7,loss='squared_epsilon_insensitive' if config=='alternate' else 'epsilon_insensitive',average=3 if config=='average' else False)
  target=y[:,0] if form==0 else y
  classes=np.arange(q) if form==3 else np.unique(y[:,0])
  expected=[];error=None;ctx=(cases,task,form,dtype,op,solver,warm,weighted,getter,cap,cmode,early,shuffle,variant,order,threshold);cap_calls=0
  def add(v,name,exact=False):expected.append((np.asarray(v).ravel('F').copy(),name,exact))
  def state(child):
   if task<3:
    add(child.classes_,'NB classes',True);add(child.class_count_,'NB counts');add(child.feature_count_,'NB feature counts')
    add(child.feature_log_prob_,'NB feature log probabilities');add(child.class_log_prior_,'NB class log priors')
   else:
    add([child.n_iter_,child.t_],'linear metadata',True)
    if task<5:add(child.classes_,'linear classes',True)
    add(child.coef_,'linear coefficients');add(child.intercept_,'linear intercept')
  def importance(child):
   raw=child.feature_log_prob_ if task<3 else np.atleast_2d(child.coef_)
   return raw if getter==1 else np.sum(np.abs(raw),axis=0)
  def feature_cap(data):
   nonlocal cap_calls
   cap_calls+=1;return data.shape[1]//2
  def snapshot():
   add(model.get_support(indices=True),'support indices',True)
   add(_get_feature_importances(model.estimator_,model.importance_getter,transform_func='norm',norm_order=order),'importances')
   add(model.threshold_,'threshold');add(model.transform(query),'selected features');state(model.estimator_)

  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   try:
    if warm or op>=5:base.fit(np.zeros_like(x) if variant==9 else x,y[:,0] if op>=5 else target)
    model=SelectFromModel(base,prefit=op>=5,importance_getter='auto' if getter==2 else importance,norm_order=order,max_features=feature_cap if cap==-2 else None if cap==-1 else cap,threshold=None if threshold=='auto' else .1 if threshold=='value' else threshold)
    kw={} if w is None else dict(sample_weight=w)
    if op in [0,1,3,5]:
     if op==1:add(model.fit_transform(x,target,**kw),'fit_transform')
     else:model.fit(x,target,**kw)
     snapshot()
    if op in [2,3,4,6]:
     for i in range(3):
      sl=slice(i*12,(i+1)*12);chunk=x[sl]
      if variant==10 and i>0:chunk=chunk[:,:p-1]
      if variant==11 and i>0:chunk=chunk[:0]
      kw={} if w is None else dict(sample_weight=w[sl])
      if cmode!=1 and (task<5 or cmode==4):kw['classes']=classes+100 if cmode==2 or (cmode==3 and i>0) else classes
      model.partial_fit(chunk,target[sl],**kw);snapshot()
     if op==4:
      model.fit(x,target,**({} if w is None else dict(sample_weight=w)));snapshot()
    add([cap_calls],'cap callback count',True)
    if warm or op>=5:state(base)
   except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError) as exc:error=exc
  if cases<a.from_case:return
  warning_cases+=bool(caught)
  bits=lambda v:' '.join(map(str,np.asarray(v,dtype=np.float64).view(np.int64)))
  lines=[f'{task} {form} {dtype} {op} {int(warm)} {int(weighted)} {getter} {cap} {cmode} {int(early)} {int(shuffle)} {variant} {n} {p} {q}',f'{solver} {threshold}',bits([order,.1])]+[bits(row) for row in x]+[bits(row) for row in query]+[bits(y[:,j]) for j in range(q)]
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
   accepted+=1;by_task[task]=by_task.get(task,0)+1;by_op[op]=by_op.get(op,0)+1;by_form[form]=by_form.get(form,0)+1
  print('Incremental selector case:',ctx,'PASS',flush=True)
 for task in range(6):
  for form in [0,1,3]:
   for dtype in [0,1]:
    for op in range(7):
     for warm in [False,True]:case(task,form,dtype,op,solver='default',warm=warm)
  for config in (['vector_alpha','prior','no_prior','alternate'] if task<3 else ['alternate','average','balanced']):
   for op in [0,2,3,4,6]:case(task,form=0,op=op,solver=config,warm=True)
  for op in range(7):
   case(task,form=0,op=op,solver='default',weighted=True)
   case(task,form=1,op=op,solver='default',getter=2)
   case(task,form=0,op=op,solver='default',cap=-2)
  for order in [2,-1,-2,np.inf,-np.inf]:case(task,form=0,op=2,solver='default',order=order,threshold='median',cap=3)
  for variant in [1,2,3,4,5,7,8,9,10,11,12]:
   case(task,form=0,op=2,solver='default',variant=variant)
   case(task,form=3,op=6,solver='default',variant=variant,weighted=True,cmode=2)
  for cmode in [1,2,3,4]:case(task,form=0,op=2,solver='default',cmode=cmode)
  if task>=3:
   case(task,form=0,op=2,solver='default',early=True)
   case(task,form=0,op=2,solver='default',shuffle=True)
 assert all(sha(p)==digest for p,digest in frozen.items())
 report=dict(verification_complete=True,sklearn=sklearn.__version__,from_case=a.from_case,cases=cases-a.from_case+1,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values,max_absolute_error=maximum,accepted_by_task=by_task,accepted_by_operation=by_op,accepted_by_form=by_form,inputs_sha256=frozen,tolerance=dict(rtol=2e-8,atol=2e-10))
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
