"""Independent and chained Bagging heads versus pinned sklearn 1.6.1."""
from pathlib import Path
import hashlib,io,itertools,json,os,shutil,subprocess,sys,tempfile,warnings
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('LOKY_MAX_CPU_COUNT','2')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.ensemble import BaggingClassifier,BaggingRegressor,GradientBoostingClassifier,GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.linear_model import Ridge,ElasticNet,Perceptron
from sklearn.naive_bayes import MultinomialNB
from sklearn.dummy import DummyClassifier,DummyRegressor
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor
from sklearn.multioutput import MultiOutputRegressor,MultiOutputClassifier,RegressorChain,ClassifierChain
from sklearn.ensemble._bagging import _generate_bagging_indices
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/bagging_multioutput'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def base_model(classifier,code):
 if classifier:return [DecisionTreeClassifier(max_depth=2),MultinomialNB(alpha=.7),Perceptron(max_iter=7,tol=None),DummyClassifier(),KNeighborsClassifier(n_neighbors=1,algorithm='brute'),GradientBoostingClassifier(n_estimators=3,max_depth=2,learning_rate=.13)][code]
 return [DecisionTreeRegressor(max_depth=2),Ridge(alpha=.7,solver='lsqr',tol=1e-12),ElasticNet(alpha=.03,l1_ratio=.4,max_iter=10000,tol=1e-10,warm_start=True),DummyRegressor(),KNeighborsRegressor(n_neighbors=1,algorithm='brute'),GradientBoostingRegressor(n_estimators=3,max_depth=2,learning_rate=.13)][code]

def oracle(path):
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 specs=[]
 for kind,variants in [(1,[0]),(2,[0,1])]:
  for code,storage,weighted,seed,sampling,prefit,variant in itertools.product(range(6),range(2),range(2),[3,17],range(2),range(2),variants):
   specs.append((kind,code,storage,weighted,seed,sampling,prefit,0,0,0,variant))
 for code,storage,cv,order,weighted,prefit in itertools.product(range(6),range(2),[0,3],range(3),range(2),range(2)):
  specs.append((3,code,storage,weighted,17 if order==2 else 3,(weighted+order)%2,prefit,order,cv,0,0))
 for code,storage,method,cv,order in itertools.product(range(6),range(2),range(5),[0,3],range(3)):
  specs.append((4,code,storage,(method+cv+order)%2,17 if order==2 else 3,(method+order)%2,order%2,order,cv,method,0))
 accepted=[];fit_rejected=[];query_rejected=[];notes=set();methods={};head_count=0
 for number,(kind,code,storage,weighted,seed,sampling,prefit,ordering,cv,method,variant) in enumerate(specs,1):
  classifier=kind%2==0;rng=np.random.RandomState(seed+29117)
  x=rng.uniform(.1,2.,size=(24,4));x[rng.uniform(size=x.shape)<.15]=0
  y=np.column_stack([2*x[:,0]-x[:,1]+.1*rng.normal(size=24),.4*x[:,1]+x[:,2]+.2*rng.normal(size=24),x[:,0]+x[:,3]+.1*rng.normal(size=24)])
  labels=np.column_stack([(np.arange(24)%2)*7-7,(np.arange(24)%3)*7-7,(np.arange(24)//3%2)*7+5])
  if variant:labels[:,2]=11
  if kind==4:labels=np.column_stack([np.arange(24)%2,(np.arange(24)%3==0).astype(int),(np.arange(24)//3%2)])
  w=(1+np.arange(24)%3).astype(float);w[::5]=0
  q=rng.uniform(0,2,size=(7,4));q[0]=0
  if classifier and code==1:q[-1]=np.arange(1.,5.)*1e5
  features=csr_matrix(x) if storage else x;query=csr_matrix(q)
  params=dict(n_estimators=4,random_state=seed,warm_start=bool(prefit))
  params.update(dict(max_samples=.6,max_features=.75) if sampling==0 else dict(max_samples=13,max_features=4,bootstrap_features=True))
  bag=(BaggingClassifier if classifier else BaggingRegressor)(estimator=base_model(classifier,code),**params)
  routed=kind==4 and bool(weighted)
  if routed:
   with sklearn.config_context(enable_metadata_routing=True):
    bag.set_fit_request(sample_weight=True)
    if hasattr(bag.estimator,'set_fit_request'):bag.estimator.set_fit_request(sample_weight=True)
  fit_error=None;query_error=None;decision=0;response=io.StringIO()
  def emit(a,stream=response):stream.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  def check(a):response.write(str(np.size(a))+'\n');emit(a)
  with warnings.catch_warnings(record=True) as caught,np.errstate(all='ignore'),sklearn.config_context(enable_metadata_routing=routed):
   warnings.simplefilter('always')
   try:
    if prefit:
     bag.n_estimators=2;bag.fit(2*x,np.roll(labels[:,0],-1) if classifier else y[:,0]+50);bag.n_estimators=4
    order=None if ordering==0 else [2,0,1] if ordering==1 else 'random'
    if kind==1:model=MultiOutputRegressor(bag)
    elif kind==2:model=MultiOutputClassifier(bag)
    elif kind==3:model=RegressorChain(bag,order=order,cv=cv or None,random_state=17)
    else:model=ClassifierChain(bag,order=order,cv=cv or None,random_state=17,chain_method=['predict','predict_proba','predict_log_proba','decision_function',['decision_function','predict_log_proba','predict_proba','predict']][method])
    model.fit(features,labels if classifier else y,**({'sample_weight':w} if weighted else {}))
   except (ValueError,AttributeError,TypeError) as e:fit_error=str(e)
   if fit_error is None:
    try:
     check(model.predict(q));check(model.predict(query))
     if kind==2:
      probs=model.predict_proba(q)
      for child,prob in zip(model.estimators_,probs):check(child.classes_);check(prob)
      for prob in model.predict_proba(query):check(prob)
     elif kind==4:
      check(model.predict_proba(q));check(model.predict_proba(query));decision=int(hasattr(model,'decision_function'))
      if decision:check(model.decision_function(q));check(model.decision_function(query))
     target=labels[:7] if classifier else y[:7]
     score_kw={} if kind==2 else {'sample_weight':w[:7]}
     check([model.score(q,target,**score_kw),model.score(query,target,**score_kw)])
     if kind>=3:
      check(np.asarray(model.order_)+1)
      if kind==4:
       response.write(model.chain_method_+'\n');methods[model.chain_method_]=methods.get(model.chain_method_,0)+1
     for child in model.estimators_:
      if classifier:check(child.classes_)
      count=len(child.estimators_);width=child.n_features_in_;check([width,count]);seeds=np.random.RandomState(seed).randint(2147483647,size=count);check(seeds)
      for b in range(count):
       cols,rows=_generate_bagging_indices(int(seeds[b]),child.bootstrap_features,child.bootstrap,width,24,child._max_features,child._max_samples)
       assert np.array_equal(cols,child.estimators_features_[b]);check(cols+1);check(rows+1)
     head_count+=len(model.estimators_)
    except (ValueError,AttributeError,TypeError) as e:query_error=str(e)
   notes.update(type(v.message).__name__+': '+str(v.message) for v in caught)
  status=0 if fit_error else 2 if query_error else 1
  entry=io.StringIO();entry.write(' '.join(map(str,[kind,code,storage,weighted,seed,sampling,prefit,ordering,cv,method,status,decision]))+'\n')
  for data in [x,y,labels,w,q]:emit(data,entry)
  if status!=0:entry.write(response.getvalue())
  if status!=1:
   target=OUT/f'rejected_{number}.txt';target.write_text('1\n'+entry.getvalue());record=dict(case=number,path=str(target),sha256=sha(target),message=fit_error or query_error)
   (fit_rejected if fit_error else query_rejected).append(record)
  else:accepted.append(entry.getvalue())
  if number%200==0:print('Bagging multioutput Source',number,'/',len(specs),flush=True)
 path.write_text(str(len(accepted))+'\n'+''.join(accepted))
 result=dict(configurations=len(specs),accepted=len(accepted),accepted_heads=head_count,fit_rejected=fit_rejected,query_rejected=query_rejected,selected_chain_methods=methods,warnings=sorted(notes),weighted_classifier_chain_adapter='Explicit native weights compared with sklearn requested-fit metadata routing enabled at Bagging and leaf levels; disabled routing rejects these fit parameters.')
 (OUT/'source_summary.json').write_text(json.dumps(result,indent=2)+'\n');return result

def main():
 OUT.mkdir(exist_ok=True);summary=oracle(OUT/'reference.txt');profiles(summary)

def profiles(summary):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-bagging-multioutput-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_bagging_multioutput','test_multioutput','test_incremental_multioutput','test_sparse_multioutput','test_regressor_chain','test_classifier_chain','test_sparse_chains','test_multioutput_boosting','test_multioutput_bases','test_bagging_composition']
 tests += ['test_bayes_neighbors','test_discrete_stream','test_discrete_multiclass','test_discrete_calibration','test_categorical_nb','test_categorical_compat','test_categorical_multioutput','test_categorical_scores','test_categorical_signed','test_categorical_multiclass']
 modules=['sklearn_nb_normalization','sklearn_categorical_nb','sklearn_naive_bayes','sklearn_multioutput']
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,OUT/'reference.txt',ROOT/'validation/results/bagging_composition/reference.txt',ROOT/'validation/results/sparse_adaboost/reference.txt',OUT/'source_summary.json',*[Path(v['path']) for v in summary['fit_rejected']+summary['query_rejected']]]
 sources += [ROOT/p for p in subprocess.run(['git','ls-files','vendor'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()]
 frozen={str(p.resolve()):sha(p) for p in sources}
 official=[Path(sklearn.__file__).parent/p for p in ['ensemble/_weight_boosting.py','tree/_tree.pyx','tree/_classes.py','tree/_partitioner.pyx','tree/_splitter.pyx','tree/_criterion.pyx','ensemble/_bagging.py','ensemble/_base.py','multioutput.py','multiclass.py','pipeline.py','naive_bayes.py','linear_model/_stochastic_gradient.py','neural_network/_multilayer_perceptron.py','svm/src/libsvm/svm.cpp','svm/_libsvm.pyx','svm/_libsvm_sparse.pyx']]
 official += [Path(scipy.__file__).parent/'special/_logsumexp.py']
 result=dict(status='running',workspace=str(work),inputs=frozen,official={str(p):sha(p) for p in official},versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),cases=summary,commands=[],binaries={},profiles={})
 report=OUT/'report.json'
 def save():report.write_text(json.dumps(result,indent=2)+'\n')
 def run(cmd,**kwargs):
  cmd=list(map(str,cmd));result['commands'].append(cmd);save();return subprocess.run(cmd,env=env,stdin=subprocess.DEVNULL,**kwargs)
 def compact(p):
  before=sha(p);subprocess.run(['compact.exe','/C','/I','/Q',str(p)],capture_output=True,check=True);assert sha(p)==before
 def record(p):
  compact(p);result['binaries'][str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size);save()
 consumer=work/'consumer';(consumer/'app').mkdir(parents=True,exist_ok=True)
 (consumer/'app/main.f90').write_text((ROOT/'test/test_bagging_multioutput.f90').read_text().replace('program test_bagging_multioutput','program test_bagging_multioutput\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="bagging-multioutput-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'bagging multioutput native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True);archives=list((consumer/'build').rglob('libbagging-multioutput-consumer.a'));assert len(archives)==1
 result['artifacts']={}
 for p,name in [(archives[0],'dependency.a'),*[(p,p.name) for p in (consumer/'build').rglob('*.mod')],(shim,'windows_locale_copy.o')]:
  target=deps/name;shutil.copy2(p,target);compact(p);compact(target);result['artifacts'][str(target)]=sha(target)
 for p in (consumer/'build').rglob('*.exe'):record(p)
 print('fresh fpm package PASS',flush=True)
 for name in ['checked','optimized']:
  folder=work/name;folder.mkdir(exist_ok=True);r=dict(status='running',tests=[],guards=[],interfaces={});result['profiles'][name]=r;save()
  flags=['-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-I'+str(folder),'-I'+str(deps),'-J'+str(folder)]
  checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow'];objects=[]
  with (OUT/(name+'.log')).open('w') as log:
   for module in modules:
    obj=folder/(module+'.o');run([fc,*flags,*(['-O3'] if name=='optimized' else checked),'-c',ROOT/'src'/(module+'.f90'),'-o',obj],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert sha(folder/(module+'.mod'))==sha(deps/(module+'.mod')),module;r['interfaces'][module]=sha(folder/(module+'.mod'));objects.append(obj)
   for test in tests:
    exe=folder/(test+'.exe');run([fc,*flags,*checked,ROOT/'test'/(test+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True);record(exe)
    commands=[[exe]]
    if test=='test_bagging_multioutput':commands += [[exe,OUT/'reference.txt'],[exe,'memory']]
    if test=='test_bagging_composition':commands += [[exe,ROOT/'validation/results/bagging_composition/reference.txt']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
    if test=='test_bagging_multioutput':
     for mode,message in [('partial_reg','Bagging base has no partial_fit'),('partial_clf','Bagging base has no partial_fit'),('unavailable_decision','lacks requested response method')]:
      p=run([exe,mode],capture_output=True,text=True);r['guards'].append(dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode and message in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
   exe=folder/'test_bagging_multioutput.exe'
   for rejected in summary['fit_rejected']+summary['query_rejected']:
    p=run([exe,rejected['path']],capture_output=True,text=True)
    r['guards'].append(dict(mode='Source rejection '+str(rejected['case']),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
    assert p.returncode and any(message in p.stdout for message in ['no native weighted fit','at least two classes','retain at least two classes','training split is missing classes','lacks requested response method','nonnegative data','must be finite','NaN or infinity','nonfinite','contains infinity','contain infinity']) and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  r['status']='complete';save();print(name,'PASS',flush=True)
 assert frozen=={p:sha(p) for p in frozen},'frozen inputs changed'
 result['status']='complete';save();print('Bagging multioutput final PASS',flush=True)




if __name__=='__main__':main()
