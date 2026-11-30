"""Actual sklearn 1.6.1 MLP meta-estimators, clone state and sampling."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='2')
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.neural_network import MLPClassifier,MLPRegressor
from sklearn.ensemble import VotingClassifier,VotingRegressor,BaggingClassifier,BaggingRegressor,StackingClassifier,StackingRegressor
from sklearn.multioutput import MultiOutputClassifier,MultiOutputRegressor,ClassifierChain,RegressorChain
from sklearn.model_selection import check_cv
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import FixedThresholdClassifier,TunedThresholdClassifierCV
from sklearn.feature_selection import SelectFromModel


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--from-case',type=int,default=1);a=ap.parse_args()
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.exe,Path(__file__)]}
 rng=np.random.default_rng(306277);cases=accepted=rejected=warning_cases=values=0;maximum=0.;by_family={};by_task={}
 def case(family,task,option=0,variant=0,warm=False,weighted=False,solver='sgd'):
  nonlocal cases,accepted,rejected,warning_cases,values,maximum
  cases+=1;n=30;p=3;q=3 if family in [3,4] or (family==5 and option==1) else 1;x=rng.normal(size=(n,p))
  y=rng.integers(0,3 if variant==1 and family!=0 and family!=1 else 2,size=(n,q)) if task==0 else x@rng.normal(size=(p,q))+rng.normal(0,.08,(n,q))
  if task==0:
   for j in range(q):y[:6,j]=np.arange(6)% (3 if variant==1 and family not in [0,1] else 2)
   if variant==3:y=3*y+2
   if variant==4:y[:,0]=0
   if variant==5:y[:,0]=0;y[0,0]=1
  kwargs=dict(hidden_layer_sizes=(3,),activation='tanh',solver=solver,random_state=42,max_iter=4,batch_size=7,shuffle=False,alpha=.01,learning_rate_init=.02,tol=1e-8,n_iter_no_change=100,momentum=.4,warm_start=warm)
  prototype=(MLPClassifier if task==0 else MLPRegressor)(**kwargs);w=rng.uniform(.1,2.,n) if weighted else None
  expected=[];error=None;ctx=(cases,family,task,option,variant,warm,weighted,solver)
  def add(value,name,exact=False):expected.append((np.asarray(value).ravel('F'),name,exact))
  def state(model):
   add([model.random_state,model.n_iter_,model.t_],'MLP integer state',True)
   if hasattr(model,'loss_curve_'):add(model.loss_curve_,'MLP loss history')
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   try:
    if warm or (family==2 and option==2) or (family==6 and option==1) or (family==7 and option==2):prototype.fit(x,y[:,0])
    prototype2=clone(prototype)
    if family==2 and option==2:
     # The native second prefit model is an owned copy of the first fit.
     import copy
     prototype2=copy.deepcopy(prototype)
    prototype2.alpha=.2
    bases=[('first',prototype),('second',prototype2)]
    kw={} if w is None else dict(sample_weight=w)
    if family==0:
     if option==2:bases[1]=('second','drop')
     ctor=VotingClassifier if task==0 else VotingRegressor
     model=ctor(bases,weights=[.3,.7] if variant==1 else None,**(dict(voting='hard' if option==0 else 'soft') if task==0 else {}))
     model.fit(x,y[:,0],**kw);add(model.predict(x),'prediction',task==0);add(model.score(x,y[:,0]),'score')
     if task==0 and option!=0:add(model.predict_proba(x),'probability')
     add(model.transform(x),'transform',task==0 and option==0)
     for child in model.estimators_:state(child)
    elif family==1:
     ctor=BaggingClassifier if task==0 else BaggingRegressor
     model=ctor(prototype,n_estimators=3,random_state=51,max_samples=21,max_features=2,bootstrap=variant!=1,bootstrap_features=variant==2,oob_score=option==1,warm_start=option==2)
     model.fit(x,y[:,0],**kw)
     if option==2:model.n_estimators=5;model.fit(x,y[:,0],**kw)
     add(model.predict(x),'prediction',task==0);add(model.score(x,y[:,0]),'score')
     if task==0:add(model.predict_proba(x),'probability')
     if option==1:
      add(model.oob_decision_function_ if task==0 else model.oob_prediction_,'OOB response');add(model.oob_score_,'OOB score')
     # Warm-start exposes only the new _seeds; concatenate seeded member states
     # via a fresh RNG to audit all native persisted member seeds.
     add(np.random.RandomState(51).randint(np.iinfo(np.int32).max,size=model.n_estimators),'member seeds',True)
     from sklearn.ensemble._bagging import _generate_bagging_indices
     all_seeds=np.random.RandomState(51).randint(np.iinfo(np.int32).max,size=model.n_estimators)
     for i,child in enumerate(model.estimators_):
      features,samples=_generate_bagging_indices(all_seeds[i],model.bootstrap_features,model.bootstrap,p,n,2,21)
      add(features,'feature indices',True);add(samples,'sample indices',True);state(child)
    elif family==2:
     ctor=StackingClassifier if task==0 else StackingRegressor
     final=prototype if option==3 else LogisticRegression(solver='newton-cg',tol=1e-11,max_iter=500) if task==0 else None
     model=ctor(bases,final_estimator=final,cv='prefit' if option==2 else 3,passthrough=option==1,**(dict(stack_method='predict' if option==4 else 'decision_function' if option==5 else 'auto') if task==0 else {}))
     model.fit(x,y[:,0],**kw);add(model.predict(x),'prediction',task==0);add(model.score(x,y[:,0]),'score')
     if task==0:add(model.predict_proba(x),'probability')
     add(model.transform(x),'transform')
     for child in model.estimators_:state(child)
     if option!=2:
      target=LabelEncoder().fit_transform(y[:,0]) if task==0 else y[:,0]
      folds=list(check_cv(3,target,classifier=task==0).split(x,target))
      for _,base in bases:
       for train,test in folds:
        child=clone(base).fit(x[train],target[train]);state(child)
     if option==3:state(model.final_estimator_)
    elif family==3:
     model=(MultiOutputClassifier if task==0 else MultiOutputRegressor)(prototype)
     classes=[np.array([0,1,2] if variant==1 else [0,1]) for _ in range(q)]
     if option==1:
      model.partial_fit(x[:15],y[:15],**(dict(classes=classes) if task==0 else {}),**kw)
      model.partial_fit(x[15:],y[15:],**(dict(classes=classes) if task==0 else {}))
     else:
      model.fit(x,y,**kw)
      if option==2:model.fit(x,y,**kw)
      if option==3:model.partial_fit(x,y,**(dict(classes=classes) if task==0 else {}))
     add(model.predict(x),'prediction',task==0);add(model.score(x,y),'score')
     prob=model.predict_proba(x) if task==0 else None
     for j,child in enumerate(model.estimators_):
      if task==0:add(prob[j],'probability')
      state(child)
    elif family==4:
     ctor=ClassifierChain if task==0 else RegressorChain
     model=ctor(prototype,cv=3 if option==1 else None,order=list(range(q-1,-1,-1)) if option==2 else 'random' if option==3 else None,random_state=51,**(dict(chain_method={4:'predict_proba',5:'predict_log_proba',6:'decision_function'}.get(option,'predict')) if task==0 else {}))
     model.fit(x,y,**kw);add(model.predict(x),'prediction',task==0);add(model.score(x,y),'score')
     if task==0:add(model.predict_proba(x),'probability')
     add(model.order_,'chain order',True)
     for child in model.estimators_:state(child)
    elif family==5:
     model=TransformedTargetRegressor(regressor=prototype,transformer=StandardScaler() if option!=2 else None)
     observed=y[:,0] if q==1 else y
     model.fit(x,observed,**kw);add(model.predict(x),'prediction');add(model.score(x,observed),'score');state(model.regressor_)
    elif family==6:
     if option==4:
      model=TunedThresholdClassifierCV(prototype,cv=3,thresholds=9,store_cv_results=True)
     else:
      model=FixedThresholdClassifier(prototype,threshold=.4 if option==2 else 'auto',response_method='decision_function' if option==3 else 'auto')
     if option!=1:model.fit(x,y[:,0],**kw)
     add(model.predict(x),'prediction',True);add(model.score(x,y[:,0]),'score');add(model.predict_proba(x),'probability')
     if option==4:
      add(model.best_threshold_,'best threshold');add(model.best_score_,'best score')
      add(model.cv_results_['thresholds'],'threshold grid');add(model.cv_results_['scores'],'threshold scores')
     state(getattr(model,'estimator_',prototype))
    else:
     getter='auto' if option==0 else lambda m:np.sum(np.abs(m.coefs_[0]),axis=1)
     model=SelectFromModel(prototype,prefit=option==2,importance_getter=getter)
     model.fit(x,y[:,0],**kw);add(model.get_support(indices=True),'feature indices',True)
     add(model.transform(x),'selected features');add(model.threshold_,'importance threshold');state(model.estimator_)
   except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError) as exc:error=exc
  if cases<a.from_case:return
  warning_cases+=bool(caught)
  bits=lambda v:' '.join(map(str,np.asarray(v,dtype=np.float64).view(np.int64)))
  lines=[f'{family} {task} {n} {p} {q} {int(warm)} {int(weighted)} {option} {variant}',solver]+[bits(row) for row in x]+[bits(y[:,j]) for j in range(q)]
  if w is not None:lines.append(bits(w))
  native=subprocess.run([str(a.exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=120)
  if error is not None:
   assert native.returncode!=0 and 'fscikit-learn:' in native.stdout,(ctx,str(error),native.stdout,native.stderr)
   rejected+=1
  else:
   assert native.returncode==0,(ctx,native.stdout,native.stderr)
   actual=np.fromstring(native.stdout,sep=' ');offset=0
   for target,name,exact in expected:
    value=actual[offset:offset+target.size];offset+=target.size
    assert value.shape==target.shape,(ctx,name,value.shape,target.shape)
    assert np.allclose(value,target,rtol=0 if exact else 2e-8,atol=0 if exact else 2e-10,equal_nan=True),(ctx,name,value,target)
    finite=np.isfinite(value)&np.isfinite(target)
    if finite.any():maximum=max(maximum,float(np.max(np.abs(value[finite]-target[finite]))))
    values+=target.size
   assert offset==actual.size,(ctx,offset,actual.size)
   accepted+=1;by_family[family]=by_family.get(family,0)+1;by_task[task]=by_task.get(task,0)+1
  print('MLP meta case:',ctx,'PASS',flush=True)
 for family,options in [(0,range(3)),(1,range(3)),(2,range(6)),(3,range(4)),(4,range(7)),(5,range(3)),(6,range(5)),(7,range(3))]:
  for task in ([1] if family==5 else [0] if family==6 else [0,1]):
   for option in options:
    if task==1 and ((family==2 and option>=4) or (family==4 and option>=4)):continue
    for solver in ['sgd','adam','lbfgs']:
     case(family,task,option,solver=solver);case(family,task,option,solver=solver,warm=True)
    case(family,task,option,weighted=True)
   for variant in [1,2,3,4,5]:case(family,task,variant=variant)
 assert all(sha(p)==digest for p,digest in frozen.items())
 report=dict(verification_complete=True,sklearn=sklearn.__version__,from_case=a.from_case,cases=cases-a.from_case+1,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values,max_absolute_error=maximum,accepted_by_family=by_family,accepted_by_task=by_task,inputs_sha256=frozen,tolerance=dict(rtol=2e-8,atol=2e-10))
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
