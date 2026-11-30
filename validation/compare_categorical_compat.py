"""CategoricalNB dtype conversion, indicator rows and native meta-estimator adapters."""
import argparse,copy,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from sklearn.naive_bayes import CategoricalNB
from sklearn.ensemble import VotingClassifier,BaggingClassifier,StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import FixedThresholdClassifier,TunedThresholdClassifierCV
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.feature_selection._base import _get_feature_importances
from sklearn.metrics import make_scorer,balanced_accuracy_score
from compare_self_training_bases import certify


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--from-case',type=int,default=1);a=ap.parse_args()
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.exe,Path(__file__),Path(__file__).with_name('compare_self_training_bases.py')]}
 rng=np.random.default_rng(306282);cases=accepted=rejected=warning_cases=values=undefined=0;maximum=0.;families={};operations={};certificates=[]
 def case(family,op=0,warm=False,weighted=False,config=0,cmode=0,variant=0,nclass=2,p=3):
  nonlocal cases,accepted,rejected,warning_cases,values,undefined,maximum
  cases+=1;n=36;x=rng.integers(0,2,size=(n,p)).astype(float);x[n//3:2*n//3]=rng.integers(0,5,size=(n//3,p))
  x[0,:]=1;x[n//3,:]=4;query=rng.integers(0,2,size=(7,p)).astype(float)
  y=np.resize(np.array([-3,7,11])[:nclass],n);classes=np.unique(y)
  if cmode==1:classes=np.array([-3,7]);y=np.resize(np.array([-3,7,11]),n)
  if cmode==2:classes=np.array([-10,20])
  if cmode==3:classes=np.array([-10])
  if cmode==4:classes=np.array([-10,20,30])
  if cmode==5:classes=None
  if variant in [0,2,5,6,7]:
   x+=rng.uniform(.05,.95,x.shape);query+=rng.uniform(.05,.95,query.shape)
   zero=np.trunc(x)==0;x[zero]=-rng.uniform(.05,.95,np.sum(zero))
   zero=np.trunc(query)==0;query[zero]=-rng.uniform(.05,.95,np.sum(zero))
  if variant==2:x[0,0]=-1.1
  if variant==3:x[0,0]=np.nan
  if variant==4:query[0,0]=9.2
  if variant==5:x[:]=-.3;query[:]=-.8
  if variant==6:y[:]=7;classes=np.array([7])
  if family==6:y[6:]=-1;classes=np.unique(y[y!=-1])
  w=rng.uniform(.2,2.,n) if weighted else None
  if variant==7 and w is not None:w[::3]*=-1
  k=len(classes) if classes is not None else len(np.unique(y))
  options=dict(alpha=.4,min_categories=5)
  if config==1:options['class_prior']=[.3,.7] if k==2 else np.full(k,1/k)
  if config==2:options['fit_prior']=False
  if config in [3,4]:options.update(alpha=0,force_alpha=config==3)
  if config==5:options['min_categories']=np.arange(p)+3
  if config==6:options['class_prior']=np.zeros(k)
  if config==7:options['alpha']=1e-12
  if config==8:options['min_categories']=None
  prototype=CategoricalNB(**options);second=CategoricalNB(**dict(options,alpha=1.1))
  expected=[];error=None;ctx=(cases,family,op,warm,weighted,config,cmode,variant,nclass,p)
  def add(v,name,exact=False):expected.append((np.asarray(v).ravel('F').copy(),name,exact))
  def state(model):
   add([model.n_features_in_,len(model.classes_)],'metadata',True);add(model.classes_,'classes',True);add(model.n_categories_,'categories',True)
   add(model.class_count_,'class counts');add(model.class_log_prior_,'class log priors');add([v.shape[1] for v in model.category_count_],'table widths',True)
   for counts,logp in zip(model.category_count_,model.feature_log_prob_):add(counts,'category counts');add(logp,'feature log probabilities')
  def stage(model):
   state(model);add(model.predict_joint_log_proba(query),'joint likelihood');add(model.predict_log_proba(query),'log probabilities')
   add(model.predict_proba(query),'probabilities');add(model.predict(query),'predictions',True);add(model.score(query,np.full(7,model.classes_[0])),'score')
  def importance(model):return np.stack([v@np.arange(v.shape[1],dtype=float) for v in model.category_count_],axis=1)
  with warnings.catch_warnings(record=True) as caught,sklearn.config_context(enable_metadata_routing=family in [4,5] and weighted):
   warnings.simplefilter('always')
   try:
    if warm or (family in [4,7] and op in [1,3]):prototype.fit(x[y!=-1] if family==6 else x,y[y!=-1] if family==6 else y)
    kw={} if w is None else dict(sample_weight=w)
    if family==0:
     model=copy.deepcopy(prototype)
     if op in [0,2,4]:
      model.fit(x,y,**kw);stage(model)
      if op==4:model.fit(x,y,**kw);stage(model)
     if op in [1,2,3]:
      for i in range(3):
       sl=slice(i*n//3,(i+1)*n//3);params={} if w is None else dict(sample_weight=w[sl])
       if classes is not None:params['classes']=classes+100 if cmode==6 and i>0 else classes
       model.partial_fit(x[sl],y[sl],**params);stage(model)
      if op==3:model.fit(x,y,**kw);stage(model)
    elif family==1:
     model=VotingClassifier([('first',prototype),('second',second)],voting='soft' if op==1 else 'hard',weights=[.3,.7]).fit(x,y,**kw)
     add(model.classes_,'classes',True);add(model.predict(query),'predictions',True);add(model.score(query,np.full(7,model.classes_[0])),'score')
     if op==1:add(model.predict_proba(query),'probabilities')
     add(model.transform(query),'voting transform')
     for child in model.estimators_:state(child)
    elif family==2:
     model=BaggingClassifier(prototype,n_estimators=3,random_state=42,max_samples=n*3//4,max_features=p-1,bootstrap_features=op==1).fit(x,y,**kw)
     add(model.classes_,'classes',True);add(model.predict(query),'predictions',True);add(model.predict_proba(query),'probabilities');add(model._seeds,'seeds',True)
     for child,features,samples in zip(model.estimators_,model.estimators_features_,model.estimators_samples_):
      add(features,'features',True);add(samples,'samples',True);state(child)
    elif family==3:
     final=LogisticRegression(C=.8,tol=1e-10,max_iter=500,solver='newton-cg')
     model=StackingClassifier([('first',prototype),('second',second)],final_estimator=final,cv=3,passthrough=op==1).fit(x,y,**kw)
     add(model.classes_,'classes',True);add(model.predict(query),'predictions',True);add(model.predict_proba(query),'probabilities');add(model.transform(query),'stacking transform')
     for child in model.estimators_:state(child)
    elif family==4:
     if weighted:prototype.set_fit_request(sample_weight=True)
     model=FixedThresholdClassifier(prototype,threshold=.6)
     if op==0:model.fit(x,y,**kw)
     add(model.classes_,'classes',True);add(model.predict(query),'predictions',True);add(model.predict_proba(query),'probabilities');state(prototype if op==1 else model.estimator_)
    elif family==5:
     score='balanced_accuracy'
     if weighted:
      prototype.set_fit_request(sample_weight=True);score=make_scorer(balanced_accuracy_score).set_score_request(sample_weight=True)
     model=TunedThresholdClassifierCV(prototype,cv=3,thresholds=5,store_cv_results=True,scoring=score).fit(x,y,**kw)
     add(model.classes_,'classes',True);add(model.predict(query),'predictions',True);add(model.predict_proba(query),'probabilities')
     add([model.best_threshold_,model.best_score_],'threshold selection');add(model.cv_results_['thresholds'],'threshold grid');add(model.cv_results_['scores'],'threshold scores');state(model.estimator_)
    elif family==6:
     model=SelfTrainingClassifier(prototype,max_iter=3,criterion='k_best' if op==1 else 'threshold',k_best=3,threshold=.75).fit(x,y,**kw)
    else:
     model=SelectFromModel(prototype,prefit=op in [1,3],importance_getter=importance)
     if op<=1:model.fit(x,y,**kw)
     else:
      for i in range(3):
       sl=slice(i*n//3,(i+1)*n//3);params={} if w is None else dict(sample_weight=w[sl])
       if classes is not None:params['classes']=classes
       model.partial_fit(x[sl],y[sl],**params)
     add(model.get_support(indices=True),'support',True);add(_get_feature_importances(model.estimator_,importance,transform_func='norm',norm_order=1),'importances')
     add(model.threshold_,'threshold');add(model.transform(query),'selected features');state(model.estimator_)
   except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError) as exc:error=exc
  if cases<a.from_case:return
  bits=lambda v:' '.join(map(str,np.asarray(v,dtype=np.float64).view(np.int64)))
  lines=[f'{family} {op} {int(warm)} {int(weighted)} {config} {n} {p} {0 if classes is None else len(classes)} {cmode}']
  if classes is not None:lines.append(' '.join(map(str,classes)))
  lines+=[' '.join(map(str,y))]+[bits(v) for v in x]+[bits(v) for v in query]
  if w is not None:lines.append(bits(w))
  run=subprocess.run([str(a.exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=120)
  warning_cases+=bool(caught)
  if error is None and family==6 and run.returncode!=0:
   try:
    with warnings.catch_warnings():
     warnings.simplefilter('ignore');model.predict(query);model.predict_proba(query);model.predict_log_proba(query)
   except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError) as exc:error=exc
  if error is None and family==6 and run.returncode==0:
   actual=np.fromstring(run.stdout,sep=' ');count=len(model.classes_);trans=actual[1+count:1+count+n].astype(int);history=actual[1+count+n:1+count+2*n].astype(int)
   if not np.array_equal(history,model.labeled_iter_) or not np.array_equal(trans,model.transduction_):
    assert op==1
    reason='all_labeled' if np.all(history!=-1) else 'max_iter' if actual[0]==3 else 'no_change'
    with warnings.catch_warnings():warnings.simplefilter('ignore');child,ties=certify(prototype,x,y,history,trans,int(actual[0]),reason,3,3)
    assert ties>0;certificates.append(dict(case=cases,warm=warm,cutoffs=ties))
    model=copy.copy(model);model.estimator_=child;model.classes_=child.classes_;model.transduction_=trans;model.labeled_iter_=history;model.n_iter_=int(actual[0])
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');add([model.n_iter_],'iterations',True);add(model.classes_,'classes',True);add(model.transduction_,'transduction',True);add(model.labeled_iter_,'history',True)
    add(model.predict(query),'predictions',True);add(model.predict_proba(query),'probabilities');add(model.predict_log_proba(query),'log probabilities');state(model.estimator_)
  if error is None:
   add([int(hasattr(prototype,'classes_'))],'prototype fitted',True)
   if hasattr(prototype,'classes_'):state(prototype)
   add(y,'input labels',True);add(x,'input features',True)
   assert run.returncode==0,(ctx,run.stdout,run.stderr)
   actual=np.fromstring(run.stdout,sep=' ');offset=0
   for target,name,exact in expected:
    v=actual[offset:offset+target.size];offset+=target.size;assert v.shape==target.shape,(ctx,name,v.shape,target.shape)
    assert np.allclose(v,target,rtol=0 if exact else 2e-7,atol=0 if exact else 2e-8,equal_nan=True),(ctx,name,v,target)
    finite=np.isfinite(v)&np.isfinite(target)
    if finite.any():maximum=max(maximum,float(np.max(np.abs(v[finite]-target[finite]))))
    values+=target.size;undefined+=int(np.sum(~np.isfinite(target)))
   assert offset==actual.size,(ctx,offset,actual.size)
   accepted+=1;families[family]=families.get(family,0)+1;operations[op]=operations.get(op,0)+1
  else:
   assert run.returncode!=0 and 'fscikit-learn:' in run.stdout,(ctx,str(error),run.stdout,run.stderr)
   rejected+=1
  print('Categorical compatibility case:',ctx,'PASS',flush=True)
 for op in range(5):
  for cmode in range(7):
   for config in [0,2,3,4,8]:
    for weighted in [False,True]:case(0,op,weighted=weighted,config=config,cmode=cmode)
 for config in [1,5,6,7]:
  for op in [0,1,2,3]:
   for warm in [False,True]:case(0,op,warm=warm,weighted=True,config=config)
 for variant in range(1,8):
  for op in [0,1]:case(0,op,variant=variant,weighted=variant==7)
 for family in range(1,8):
  for op in (range(4) if family==7 else range(2) if family!=5 else [0]):
   for warm in [False,True]:
    for weighted in [False,True]:case(family,op,warm,weighted)
  for config in range(1,9):case(family,op=1 if family in [1,6] else 0,config=config)
  for variant in [2,3,4,6]:case(family,op=1 if family==1 else 0,variant=variant)
  case(family,nclass=3)
 assert all(sha(p)==digest for p,digest in frozen.items())
 report=dict(verification_complete=True,sklearn=sklearn.__version__,from_case=a.from_case,cases=cases-a.from_case+1,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values,undefined_values_checked=undefined,max_absolute_error=maximum,accepted_by_family=families,accepted_by_operation=operations,self_training_cutoff_certificates=certificates,inputs_sha256=frozen,tolerance=dict(rtol=2e-7,atol=2e-8))
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['inputs_sha256','self_training_cutoff_certificates']}))


if __name__=='__main__':main()
