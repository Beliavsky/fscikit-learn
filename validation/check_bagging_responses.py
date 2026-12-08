"""Bagging response aggregation versus the pinned local sklearn 1.6.1 source."""
from pathlib import Path
import copy,hashlib,io,itertools,json,os,subprocess,sys,tempfile,warnings,shutil
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('LOKY_MAX_CPU_COUNT','2')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.ensemble import BaggingClassifier,BaggingRegressor,AdaBoostClassifier,GradientBoostingClassifier,HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier,ExtraTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier,DummyRegressor
from sklearn.naive_bayes import GaussianNB,MultinomialNB,BernoulliNB,ComplementNB,CategoricalNB
from sklearn.linear_model import LogisticRegression,Perceptron,SGDClassifier,RidgeClassifier,PassiveAggressiveClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC,NuSVC,LinearSVC
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/bagging_responses'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def base_model(code,setting):
 if code==-1:return DummyRegressor()
 return [DecisionTreeClassifier(max_depth=2),ExtraTreeClassifier(max_depth=2),
  AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),n_estimators=3,learning_rate=.7),
  GradientBoostingClassifier(n_estimators=3,max_depth=2,learning_rate=.13),KNeighborsClassifier(n_neighbors=1,algorithm='brute'),
  DummyClassifier(),Perceptron(max_iter=7,tol=None),MultinomialNB(alpha=.7),GaussianNB(var_smoothing=0 if setting==5 else 1e-9),
  BernoulliNB(alpha=.7),ComplementNB(alpha=.7),CategoricalNB(alpha=.7),
  LogisticRegression(C=.7,solver='newton-cg',tol=1e-10,max_iter=500),
  SGDClassifier(loss='log_loss',max_iter=7,tol=None,learning_rate='constant',eta0=.03,alpha=.001),
  SGDClassifier(loss='modified_huber',max_iter=7,tol=None,learning_rate='constant',eta0=.03,alpha=.001),
  LinearSVC(dual=False,tol=1e-9,max_iter=10000),SVC(probability=True),NuSVC(probability=True,nu=.3),
  HistGradientBoostingClassifier(max_iter=3,max_depth=2,min_samples_leaf=3,max_bins=16,early_stopping=False),RidgeClassifier(alpha=.7),
  MLPClassifier(hidden_layer_sizes=(3,),max_iter=7,tol=0,solver='adam'),SVC(probability=False),
  SGDClassifier(loss='hinge',max_iter=7,tol=None,learning_rate='constant',eta0=.03,alpha=.001),
  PassiveAggressiveClassifier(max_iter=7,tol=None)][code]

def oracle(path):
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 specs=[]
 for code,classes,seed,weighted,setting in itertools.product(range(24),[2,3],[3,17],range(2),[0,1,2,3]):
  for storage in ([3] if code in [8,11,18,19] else [3,0]):specs.append((code,classes,seed,weighted,setting,storage,7))
 # Raw duplicate/CSC adapters, tiny bootstrap class subsets and query partitions.
 for code,storage in itertools.product([0,2,5,7,9,10,12,13,14,15,16,20,21,22,23],[1,2]):specs.append((code,3,3,0,1,storage,7))
 for code,classes,seed in itertools.product([0,1,2,4,5,7,9,10],[2,3],[3,17]):specs.append((code,classes,seed,0,4,0,7))
 for code in [-1,0,4,5,7,8,12,13,14,16,18,20,21]:specs.append((code,2,3,0,6,3,7))
 specs.append((8,2,3,0,5,3,7))
 for storage,seed in itertools.product([3,0],[3,17]):specs.append((2,1,seed,0,0,storage,7))
 for storage,seed,nq in itertools.product([3,0],[3,17],[1,3,7]):specs.append((2,3,seed,0,7,storage,nq))
 # AdaBoost one-class members return matrices; binary members return vectors.
 # Keep both successful NumPy broadcasts and Source shape failures explicit.
 for seed,nq in itertools.product(range(10),[1,3,7]):specs.append((2,3,seed,0,4,0,nq))
 accepted=[];rejected=[];query_rejected=[];snapshots=0;notes=set();underflow=0
 for number,(code,classes,seed,weighted,setting,storage,nq) in enumerate(specs,1):
  rng=np.random.RandomState(seed+7103);x=rng.uniform(.1,2.,size=(24,5));x[rng.uniform(size=x.shape)<.15]=0
  labels=(np.arange(24)%classes)*7-7;x[:,0]=np.arange(24)%classes+.2+.1*rng.uniform(size=24)
  q=rng.uniform(0,2,size=(nq,5));q[0]=0
  if code in [7,8,10]:q[-1]=np.arange(1.,6.)*1e6
  if code==11:x=np.floor(x);q=np.floor(q)
  if setting==5:x[:]=1;q[:]=1
  y=2+x[:,0]-.7*x[:,1];w=(1+np.arange(24)%3).astype(float);w[::5]=0
  raw=csr_matrix(x)
  if storage==2:
   ptr=[0];idx=[];data=[]
   for i in range(24):
    for j in range(raw.indptr[i+1]-1,raw.indptr[i]-1,-1):idx.extend([raw.indices[j]]*2);data.extend([raw.data[j]/2]*2)
    idx.append(0);data.append(0.);ptr.append(len(idx))
   raw=csr_matrix((np.array(data),np.array(idx,dtype=np.int32),np.array(ptr,dtype=np.int32)),shape=x.shape)
  features=x if storage==3 else (raw.tocsc() if storage==1 else raw)
  params=dict(n_estimators=4,random_state=seed)
  if setting==1:params.update(bootstrap_features=True,max_features=5,max_samples=16)
  elif setting==2:params.update(bootstrap=False,max_features=3,max_samples=13)
  elif setting==3:params.update(warm_start=True,max_features=2,max_samples=16)
  elif setting==4:params.update(max_features=3,max_samples=3)
  model=(BaggingRegressor if code==-1 else BaggingClassifier)(estimator=base_model(code,setting),**params)
  stages=[(2,2),(4,4)] if setting==3 else ([(4,2),(4,4),(4,7)] if setting==6 else [(4,4)])
  payloads=[];fit_error=None;query_error=None;status=0
  with warnings.catch_warnings(record=True) as caught,np.errstate(all='ignore'):
   warnings.simplefilter('always')
   for count,query_count in stages:
    model.n_estimators=count
    try:model.fit(features,y if code==-1 else labels,sample_weight=w if weighted else None)
    except ValueError as e:fit_error=str(e);break
    if setting==7:
     # Explicitly altered fitted-state fixtures, not ordinary Bagging fits.
     for child,columns,target in zip(model.estimators_[:2],model.estimators_features_[:2],[np.zeros(24,dtype=int),np.arange(24)%3%2]):
      child.fit(features[:,columns],target)
    model.n_estimators=query_count
    stream=io.StringIO();stream.write(f'{count} {query_count}\n')
    def emit(a):stream.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
    def check(a):
     a=np.asarray(a);a=a[:,None] if a.ndim==1 else a
     stream.write(f'{a.shape[0]} {a.shape[1]}\n');emit(a)
    if code==-1:
     check(model.predict(q));check(model.predict(csr_matrix(q)))
    else:
     proba=model.predict_proba(q);logs=model.predict_log_proba(q)
     underflow+=int(np.count_nonzero((proba==0)&np.isfinite(logs)))
     # Compare both native query storage routes to the matching Source route
     # when supported; dense-only Source bases use an explicit query adapter.
     sparse_queries=code not in [8,11,18,19] and not (storage==3 and code in [16,17,21])
     check(proba);check(model.predict_proba(csr_matrix(q)) if sparse_queries else proba)
     check(logs);check(model.predict_log_proba(csr_matrix(q)) if sparse_queries else logs)
     status=int(hasattr(model,'decision_function'))
     if status:
      try:decision=model.decision_function(q)
      except ValueError as e:query_error=str(e);status=2
      else:check(decision);check(model.decision_function(csr_matrix(q)) if sparse_queries else decision)
    payloads.append(stream.getvalue())
    if query_error:break
   notes.update(type(v.message).__name__+': '+str(v.message) for v in caught)
  header=io.StringIO()
  completed=len(payloads);used_stages=completed+int(fit_error is not None)
  header.write(f'{code} {storage} {setting} {seed} {weighted} {int(fit_error is None)} {used_stages} {status} {nq}\n')
  def emit_header(a):header.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  for a in [x,labels,y,w,q]:emit_header(a)
  header.write(str(raw.nnz)+'\n')
  for a in [raw.indptr+1,raw.indices+1,raw.data]:emit_header(a)
  entry=header.getvalue()+''.join(payloads)
  if fit_error:
   assert any(t in fit_error for t in ['sample_weight','class','random','nu','not finite']),fit_error
   count,query_count=stages[completed];entry+=f'{count} {query_count}\n'
  if fit_error or query_error:
   target=OUT/f'rejected_{number}.txt';target.write_text('1\n'+entry)
   record=dict(case=number,path=str(target),sha256=sha(target),message=fit_error or query_error)
   (rejected if fit_error else query_rejected).append(record)
  else:accepted.append(entry);snapshots+=completed
  if number%300==0:print('Bagging response source oracle',number,'/',len(specs),flush=True)
 path.write_text(str(len(accepted))+'\n'+''.join(accepted))
 summary=dict(configurations=len(specs),accepted=len(accepted),snapshots=snapshots,rejected=rejected,query_rejected=query_rejected,warnings=sorted(notes),finite_log_zero_probability_values=underflow,
  manually_altered_configurations=12,dense_only_query_adapter_codes=[8,11,18,19],dense_fitted_svm_query_adapter_codes=[16,17,21],binary_decision_adapter='Source vectors are native n_rows x 1 matrices; Source matrix broadcasts retain their dimensions.')
 (OUT/'source_summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary

def main():
 OUT.mkdir(exist_ok=True);summary=oracle(OUT/'reference.txt');profiles(summary)

def profiles(summary):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-bagging-responses-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_bagging_responses','test_sparse_bagging','test_bagging','test_bagging_boosting','test_column_mixed','test_union_mixed','test_pipeline_mixed','test_sparse_adaboost']
 tests += ['test_svm','test_svc_weighted','test_svc_sparse','test_svc_probability','test_svc_precomputed','test_nusvc','test_nusvc_sparse','test_nusvc_probability','test_nusvc_precomputed','test_dense_svm_gamma','test_sparse_svm_gamma','test_callable_svm','test_svm_class_weight','test_svm_iteration_controls']
 tests=[n for n in tests if (ROOT/'test'/(n+'.f90')).exists()]
 modules=['sklearn_blas_reduction','sklearn_libsvm_sparse','sklearn_kernel_dispatch','sklearn_nu_classification','sklearn_svm','sklearn_base_dispatch','sklearn_sparse_leaf_dispatch','sklearn_bagging']
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',ROOT/'validation/fixtures/nusvc_wide_compact_rounding.json',fc,fpm,shim,OUT/'reference.txt',ROOT/'validation/results/sparse_bagging/reference.txt',ROOT/'validation/results/sparse_adaboost/reference.txt',OUT/'source_summary.json',*[Path(v['path']) for v in summary['rejected']+summary['query_rejected']]]
 sources += [ROOT/p for p in subprocess.run(['git','ls-files','vendor'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()]
 frozen={str(p.resolve()):sha(p) for p in sources}
 official=[Path(sklearn.__file__).parent/p for p in ['ensemble/_weight_boosting.py','tree/_tree.pyx','tree/_classes.py','tree/_partitioner.pyx','tree/_splitter.pyx','tree/_criterion.pyx','ensemble/_bagging.py','ensemble/_base.py','multioutput.py','multiclass.py','pipeline.py','naive_bayes.py','linear_model/_stochastic_gradient.py','neural_network/_multilayer_perceptron.py','svm/src/libsvm/svm.cpp','svm/_libsvm.pyx','svm/_libsvm_sparse.pyx']]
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
 (consumer/'app/main.f90').write_text((ROOT/'test/test_bagging_responses.f90').read_text().replace('program test_bagging_responses','program test_bagging_responses\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="bagging-responses-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'bagging responses native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True);archives=list((consumer/'build').rglob('libbagging-responses-consumer.a'));assert len(archives)==1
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
    if test=='test_bagging_responses':commands += [[exe,OUT/'reference.txt'],[exe,'memory']]
    if test=='test_sparse_bagging':commands += [[exe,ROOT/'validation/results/sparse_bagging/reference.txt']]
    if test=='test_sparse_adaboost':commands += [[exe,ROOT/'validation/results/sparse_adaboost/reference.txt']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
    if test=='test_bagging_responses':
     for mode,message in [('width','feature count mismatch'),('unfitted','not fitted'),('no_decision','has no decision_function'),('bad_count','n_estimators must be positive')]:
      p=run([exe,mode],capture_output=True,text=True);r['guards'].append(dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode and message in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
   exe=folder/'test_bagging_responses.exe'
   for rejected in summary['rejected']+summary['query_rejected']:
    p=run([exe,rejected['path']],capture_output=True,text=True)
    r['guards'].append(dict(mode='Source rejection '+str(rejected['case']),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
    assert p.returncode and any(message in p.stdout for message in ['no better than random','no native weighted fit','at least two classes','retain at least two classes','training split is missing classes','OOB probability class shape mismatch','member decision shape mismatch','nu is infeasible','coefficients or intercepts are not finite','NuSVC nonfinite coefficients','NuSVC nonfinite margin normalization','NuSVC zero margin normalization','NuSVC unbounded margin normalization']) and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  r['status']='complete';save();print(name,'PASS',flush=True)
 assert frozen=={p:sha(p) for p in frozen},'frozen inputs changed'
 result['status']='complete';save();print('Bagging responses final PASS',flush=True)


if __name__=='__main__':main()
