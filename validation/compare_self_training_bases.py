"""Self-training classifier dispatch, clone boundaries, warm histories and IEEE states."""
import argparse,copy,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.naive_bayes import MultinomialNB,BernoulliNB,ComplementNB,GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import SGDClassifier,Perceptron,PassiveAggressiveClassifier,RidgeClassifier,LogisticRegression
from sklearn.tree import DecisionTreeClassifier,ExtraTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier,GradientBoostingClassifier,AdaBoostClassifier
from sklearn.svm import SVC,LinearSVC
from sklearn.neighbors import KNeighborsClassifier


def certify(base,x,y,history,transduction,iterations,reason,cap,k):
 model=clone(base);current=y.copy();ties=0;selected=np.array([],dtype=int)
 assert np.array_equal(history[y!=-1],np.zeros(np.sum(y!=-1),dtype=int))
 assert np.all((history[y==-1]==-1)|((history[y==-1]>0)&(history[y==-1]<=iterations)))
 assert cap==-1 or iterations<=cap
 for iteration in range(1,iterations+1):
  labeled=(history>=0)&(history<iteration);query=np.flatnonzero(~labeled);assert len(query)>0
  model.fit(x[labeled],current[labeled]);prob=model.predict_proba(x[query]);confidence=np.max(prob,axis=1)
  predicted=model.classes_[np.argmax(prob,axis=1)];selected=np.flatnonzero(history[query]==iteration)
  assert len(selected)==min(k,len(query))
  remaining=np.setdiff1d(np.arange(len(query)),selected)
  if len(remaining):
   rank=np.where(np.isnan(confidence),-np.inf,confidence)
   low=float(np.min(rank[selected]));high=float(np.max(rank[remaining]));assert low>=high,(low,high)
   ties+=int(low==high)
  current[query[selected]]=predicted[selected]
 assert np.array_equal(current,transduction)
 expected='no_change' if iterations>0 and not len(selected) else ''
 if iterations==cap:expected='max_iter'
 if np.all(history!=-1):expected='all_labeled'
 assert reason==expected,(reason,expected)
 labeled=history!=-1;model.fit(x[labeled],current[labeled])
 return model,ties


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--from-case',type=int,default=1);a=ap.parse_args()
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.exe,Path(__file__)]}
 rng=np.random.default_rng(306281);cases=accepted=rejected=warning_cases=values=undefined=0;maximum=0.;by_task={};by_criterion={};certificates=[];centered=0
 def case(task,criterion=0,cap=3,warm=False,response=4,variant=0,nclass=2,threshold=.8,k=2,n=36):
  nonlocal cases,accepted,rejected,warning_cases,values,undefined,maximum,centered
  cases+=1;p=3
  if variant==2:nclass=1
  truth=np.arange(n)%nclass;centers=rng.normal(0,.3,(nclass,p));centers[:,0]=np.arange(nclass)*3+1
  x=centers[truth]+rng.normal(0,.35,(n,p));query=centers[np.arange(7)%nclass]+rng.normal(0,.4,(7,p))
  if task<3:x=np.abs(x)+.1;query=np.abs(query)+.1
  labels=np.array([-7,0,4])[:nclass] if variant==8 else np.array([2,5,9])[:nclass]
  y=labels[truth];y[nclass*3:]=-1
  if variant==1:y=labels[truth]
  if variant==4:y[:]=-1
  if variant==5:x[:]=0;query[:]=0
  if variant==6:x[-1,0]=np.nan
  if variant==7:query[0,0]=np.nan
  if variant==9:x[:,1]=x[:,0];query[:,1]=query[:,0]
  if task==0:base=MultinomialNB(alpha=.4)
  elif task==1:base=BernoulliNB(alpha=.4,binarize=.35)
  elif task==2:base=ComplementNB(alpha=.4,norm=True)
  elif task==3:base=MLPClassifier(hidden_layer_sizes=(3,),activation='tanh',solver='sgd',max_iter=3,batch_size=7,random_state=42,shuffle=False,warm_start=warm,alpha=.01,learning_rate_init=.02,momentum=.4,tol=1e-8,n_iter_no_change=100)
  elif task in [4,5,20]:base=SGDClassifier(loss='hinge' if task==20 else 'modified_huber' if task==5 else 'log_loss',max_iter=3,tol=None,shuffle=False,warm_start=warm,random_state=42,learning_rate='constant',eta0=.1,alpha=.01)
  elif task==6:base=DecisionTreeClassifier(max_depth=2,min_samples_leaf=2,random_state=42)
  elif task==7:base=ExtraTreeClassifier(max_depth=2,min_samples_leaf=2,random_state=42)
  elif task==8:base=DummyClassifier()
  elif task==9:base=HistGradientBoostingClassifier(max_iter=3,max_leaf_nodes=5,min_samples_leaf=2,random_state=42,warm_start=warm,early_stopping=False)
  elif task==10:base=GradientBoostingClassifier(n_estimators=3,max_depth=2,random_state=42,warm_start=warm)
  elif task==11:base=AdaBoostClassifier(n_estimators=3,learning_rate=.4,random_state=42)
  elif task==12:base=Perceptron(max_iter=3,tol=None,shuffle=False,warm_start=warm,random_state=42)
  elif task==13:base=PassiveAggressiveClassifier(max_iter=3,tol=None,shuffle=False,warm_start=warm,random_state=42)
  elif task==14:base=RidgeClassifier()
  elif task==15:base=LinearSVC(dual=False,tol=1e-8,random_state=42)
  elif task==16:base=SVC(tol=1e-4,max_iter=10000)
  elif task==17:base=LogisticRegression(C=.8,tol=1e-10,max_iter=500,solver='newton-cg')
  elif task==18:base=GaussianNB()
  else:base=KNeighborsClassifier(n_neighbors=3)
  ctx=(cases,task,criterion,cap,warm,response,variant,nclass,threshold,k);expected=[];error=None
  def add(v,name,exact=False):expected.append((np.asarray(v).ravel('F').copy(),name,exact,np.asarray(v).shape))
  def state(child):
   if task==3:add([child.n_iter_,child.t_],'MLP counters',True);add(child.loss_curve_,'MLP loss history')
   if task in [4,5,20]:add([child.n_iter_,child.t_],'SGD counters',True);add(child.coef_,'SGD coefficients');add(child.intercept_,'SGD intercept')
   if task==9:add([child.n_iter_],'histogram iterations',True)
   if task==10:add([child.n_estimators_],'boosting iterations',True)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   try:
    if warm:base.fit(x[y!=-1],y[y!=-1])
    reference=SelfTrainingClassifier(base,threshold=threshold,criterion='k_best' if criterion==1 else 'threshold' if criterion==0 else 'unknown',k_best=k,max_iter=None if cap==-1 else cap).fit(x,y)
   except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError) as exc:error=exc
  if cases<a.from_case:return
  bits=lambda v:' '.join(map(str,np.asarray(v,dtype=np.float64).view(np.int64)))
  lines=[f'{task} {int(warm)} {criterion} {response} {cap} {k} {n} {p}',bits([threshold]),' '.join(map(str,y))]+[bits(row) for row in x]+[bits(row) for row in query]
  run=subprocess.run([str(a.exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=120)
  if error is None and run.returncode==0:
   actual=np.fromstring(run.stdout,sep=' ');count=len(reference.classes_);native_hist=actual[3+count+n:3+count+2*n].astype(int);native_trans=actual[3+count:3+count+n].astype(int)
   reason={1:'no_change',2:'max_iter',3:'all_labeled'}[int(actual[1])]
   same=np.array_equal(native_hist,reference.labeled_iter_) and np.array_equal(native_trans,reference.transduction_)
   if not same:
    assert criterion==1,(ctx,native_hist,reference.labeled_iter_)
    with warnings.catch_warnings():
     warnings.simplefilter('ignore');model,ties=certify(base,x,y,native_hist,native_trans,int(actual[0]),reason,cap,k)
    assert ties>0
    certificates.append(dict(case=cases,task=task,warm=warm,cutoffs=ties,oracle='source_tied_cutoff_certificate'))
    reference=copy.copy(reference);reference.estimator_=model;reference.classes_=model.classes_;reference.transduction_=native_trans;reference.labeled_iter_=native_hist;reference.n_iter_=int(actual[0]);reference.termination_condition_=reason
   try:
    add([reference.n_iter_,{'no_change':1,'max_iter':2,'all_labeled':3}[reference.termination_condition_],reference.n_features_in_],'metadata',True)
    add(reference.classes_,'classes',True);add(reference.transduction_,'transduction',True);add(reference.labeled_iter_,'history',True)
    add(reference.predict(query),'predictions',True);add(reference.score(query,np.full(7,reference.classes_[0])),'score')
    for method,requested in [('predict_proba',response==1),('predict_log_proba',response==2),('decision_function',response==3)]:
     if requested or (response==4 and hasattr(base,method)):add(getattr(reference,method)(query),method)
    state(reference.estimator_);add([int(hasattr(base,'classes_'))],'prototype fitted',True)
    if warm:add(base.predict(query),'prototype prediction',True);state(base)
    add(y,'input labels',True);add(x,'input features',True)
   except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError) as exc:error=exc
  elif error is None:
   # Resolve a source delegated-method failure before diagnosing native rejection.
   try:
    reference.predict(query);reference.score(query,np.full(7,reference.classes_[0]))
    for method,requested in [('predict_proba',response==1),('predict_log_proba',response==2),('decision_function',response==3)]:
     if requested or (response==4 and hasattr(base,method)):getattr(reference,method)(query)
   except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError) as exc:error=exc
  warning_cases+=bool(caught)
  if error is not None:
   assert run.returncode!=0 and 'fscikit-learn:' in run.stdout,(ctx,str(error),run.stdout,run.stderr)
   rejected+=1
  else:
   assert run.returncode==0,(ctx,run.stdout,run.stderr)
   offset=0
   for target,name,exact,shape in expected:
    v=actual[offset:offset+target.size];offset+=target.size
    assert v.shape==target.shape,(ctx,name,v.shape,target.shape)
    if name=='decision_function' and task==17 and len(shape)==2 and shape[1]>2:
     v=v.reshape(shape,order='F');target=target.reshape(shape,order='F');v=v-v.mean(axis=1,keepdims=True);target=target-target.mean(axis=1,keepdims=True);centered+=1
    assert np.allclose(v,target,rtol=0 if exact else 2e-7,atol=0 if exact else 2e-7,equal_nan=True),(ctx,name,v,target)
    finite=np.isfinite(v)&np.isfinite(target)
    if finite.any():maximum=max(maximum,float(np.max(np.abs(v[finite]-target[finite]))))
    values+=target.size;undefined+=int(np.sum(~np.isfinite(target)))
   assert offset==actual.size,(ctx,offset,actual.size)
   accepted+=1;by_task[task]=by_task.get(task,0)+1;by_criterion[criterion]=by_criterion.get(criterion,0)+1
  print('Self-training base case:',ctx,'PASS',flush=True)
 for task in range(21):
  for criterion in [0,1]:
   for cap in [0,1,3]:
    for warm in [False,True]:case(task,criterion,cap,warm)
  for warm in [False,True]:
   case(task,cap=-1,warm=warm);case(task,criterion=1,cap=-1,k=100,warm=warm)
   case(task,variant=1,warm=warm)
  for response in [1,2,3]:case(task,cap=0,response=response)
  for variant in [2,4,5,8,9]:case(task,variant=variant)
  for criterion in [0,1]:
   for warm in [False,True]:case(task,criterion,2,warm,nclass=3)
  for threshold in [-.1,1.,np.nan]:case(task,threshold=threshold)
  case(task,k=0);case(task,cap=-2);case(task,criterion=2)
 for task in [9,18]:
  for cap in [0,3]:case(task,cap=cap,variant=6)
 case(9,variant=7)
 for task in [5,6,8,9]:case(task,criterion=1,cap=3,warm=True,k=3,n=64)
 assert all(sha(p)==digest for p,digest in frozen.items())
 report=dict(verification_complete=True,sklearn=sklearn.__version__,from_case=a.from_case,cases=cases-a.from_case+1,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,values_checked=values,undefined_values_checked=undefined,max_absolute_error=maximum,accepted_by_task=by_task,accepted_by_criterion=by_criterion,tied_cutoff_certificates=certificates,centered_decisions=centered,inputs_sha256=frozen,tolerance=dict(rtol=2e-7,atol=2e-7))
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['inputs_sha256','tied_cutoff_certificates']}))


if __name__=='__main__':main()
