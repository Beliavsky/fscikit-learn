"""Bagging constructor, pipeline, target and search contracts versus sklearn 1.6.1."""
from pathlib import Path
import copy,hashlib,io,itertools,json,os,shutil,subprocess,sys,tempfile,warnings
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('LOKY_MAX_CPU_COUNT','2')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.ensemble import BaggingClassifier,BaggingRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import MaxAbsScaler,StandardScaler,FunctionTransformer
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble._bagging import _generate_bagging_indices
from check_sparse_bagging import base_model
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/bagging_composition'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def get_bag(model):
 while isinstance(model,(Pipeline,TransformedTargetRegressor)):
  model=model.steps[-1][1] if isinstance(model,Pipeline) else model.regressor_
 return model

def workflow(bag,wrapper):
 if wrapper in [3,4]:bag=TransformedTargetRegressor(regressor=bag,transformer=StandardScaler())
 if wrapper in [3,5]:return bag
 encode=FunctionTransformer(csr_matrix,accept_sparse=True,feature_names_out='one-to-one')
 if wrapper==2:return Pipeline([('inner',Pipeline([('encode',encode),('scale',MaxAbsScaler())])),('bag',bag)])
 steps=[('scale',MaxAbsScaler()),('bag',bag)]
 if wrapper in [1,4]:steps.insert(0,('encode',encode))
 return Pipeline(steps)

def fit_kwargs(model,weighted,w):
 return {('bag__sample_weight' if isinstance(model,Pipeline) else 'sample_weight'):w} if weighted else {}

def oracle(path):
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 specs=[]
 for kind,codes,wrappers,classes in [(1,range(10),range(6),[1]),(2,range(8),[0,1,2,5],[2,3])]:
  specs += [(kind,code,wrap,storage,weighted,3,sampling,prefit,k) for code,wrap,storage,weighted,sampling,prefit,k in itertools.product(codes,wrappers,[0,1],[0,1],[0,1],[0,1],classes)]
 for kind,code,wrap,storage in itertools.product([1,2],[0,1,5],[0,1,2],[2,3]):specs.append((kind,code,wrap,storage,1,17,2,0,3 if kind==2 else 1))
 for wrap,classes in itertools.product([0,1,2,5],[2,3]):specs.append((2,7,wrap,1,0,17,2,1,classes))
 # Search always receives dense X; mixed Pipeline prefixes produce CSR inside folds.
 for kind,wrap,weighted,prefit in itertools.product([3,4],[0,1,5],[0,1],[0,1]):specs.append((kind,0,wrap,0,weighted,17,0,prefit,3 if kind==4 else 1))
 for wrap,weighted in itertools.product([3,4],[0,1]):specs.append((3,0,wrap,0,weighted,17,1,1,1))
 for kind,wrap,prefit in itertools.product([3,4],[1,5],[0,1]):specs.append((kind,0,wrap,0,1,17,2,prefit,3 if kind==4 else 1))
 accepted=[];rejected=[];notes=set();searches=0;logs_underflow=0
 for number,(kind,code,wrap,storage,weighted,seed,sampling,prefit,k) in enumerate(specs,1):
  classifier=kind%2==0
  rng=np.random.RandomState(seed+8911);x=rng.uniform(.1,2.,size=(24,5));x[rng.uniform(size=x.shape)<.15]=0
  labels=(np.arange(24)%k)*7-7
  if classifier:x[:,0]=np.arange(24)%k+.2+.1*rng.uniform(size=24)
  y=2+.3*x[:,0]-.7*x[:,1]+2*x[:,4]+.2*rng.normal(size=24)
  q=rng.uniform(0,2,size=(7,5));q[0]=0
  if classifier and code==7:q[-1]=np.arange(1.,6.)*1e6
  w=(1+np.arange(24)%3).astype(float);w[::5]=0
  options=dict(n_estimators=4,random_state=seed,warm_start=bool(prefit))
  if sampling==0:options.update(max_samples=.75,max_features=.6)
  else:options.update(max_samples=13,max_features=5,bootstrap_features=True)
  if sampling==2:options.update(bootstrap=False,max_features=3,bootstrap_features=False)
  bag=(BaggingClassifier if classifier else BaggingRegressor)(estimator=base_model(2 if classifier else 1,code),**options)
  error=None;response=io.StringIO();decision=0
  def emit(a,stream=response):stream.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  def check(a):response.write(str(np.size(a))+'\n');emit(a)
  with warnings.catch_warnings(record=True) as caught,np.errstate(all='ignore'):
   warnings.simplefilter('always')
   try:
    if prefit:
     bag.n_estimators=2;bag.fit(2*x,np.roll(labels,-1) if classifier else y+50,**({'sample_weight':w} if weighted else {}));bag.n_estimators=4
    model=workflow(copy.deepcopy(bag),wrap)
    target=labels if classifier else y
    if storage>=2 and wrap not in [3,5]:target=target[:,None]
    features=csr_matrix(x) if storage%2 else x
    if kind>=3:
     prefix='' if wrap==5 else ('regressor__' if wrap==3 else 'bag__regressor__' if wrap==4 else 'bag__')
     candidates={prefix+'estimator__max_depth':[1,2],prefix+'n_estimators':[2,4]}
     if sampling==2:candidates={prefix+'max_features':[2,.6],prefix+'max_samples':[12,.6]}
     grid=GridSearchCV(model,candidates,cv=3,scoring='neg_log_loss' if classifier else 'neg_mean_squared_error',return_train_score=True,error_score='raise')
     grid.fit(x,target,**fit_kwargs(model,weighted,w));model=grid.best_estimator_;searches+=1
     check([grid.best_index_+1,grid.best_score_])
     for field in ['mean_test_score','std_test_score','mean_train_score','rank_test_score']:check(grid.cv_results_[field])
    else:model.fit(features,target,**fit_kwargs(model,weighted,w))
    query=csr_matrix(q)
    if classifier:
     check(model.predict(q));check(model.predict(query));check(model.predict_proba(q));check(model.predict_proba(query))
     log=model.predict_log_proba(q);logs_underflow+=int(np.count_nonzero(np.isfinite(log)&(model.predict_proba(q)==0)))
     check(log);check(model.predict_log_proba(query));decision=int(hasattr(model,'decision_function'))
     if decision:check(model.decision_function(q));check(model.decision_function(query))
     check([model.score(q,labels[:7],sample_weight=w[:7]),model.score(query,labels[:7],sample_weight=w[:7])])
    else:
     check(model.predict(q));check(model.predict(query));check([model.score(q,y[:7],sample_weight=w[:7]),model.score(query,y[:7],sample_weight=w[:7])])
    fitted=get_bag(model);count=len(fitted.estimators_)
    if classifier:check(fitted.classes_)
    seeds=np.random.RandomState(seed).randint(2147483647,size=count);check(seeds)
    for n,child in enumerate(fitted.estimators_):
     cols,rows=_generate_bagging_indices(int(seeds[n]),fitted.bootstrap_features,fitted.bootstrap,5,24,fitted._max_features,fitted._max_samples)
     assert np.array_equal(cols,fitted.estimators_features_[n]);check(cols+1);check(rows+1)
   except ValueError as e:error=str(e)
   notes.update(type(v.message).__name__+': '+str(v.message) for v in caught)
  entry=io.StringIO();entry.write(' '.join(map(str,[kind,code,wrap,storage,weighted,seed,sampling,prefit,int(error is None),decision]))+'\n')
  for a in [x,y,labels,w,q]:emit(a,entry)
  if error:
   target=OUT/f'rejected_{number}.txt';target.write_text('1\n'+entry.getvalue());rejected.append(dict(case=number,path=str(target),sha256=sha(target),message=error))
  else:accepted.append(entry.getvalue()+response.getvalue())
  if number%300==0:print('Bagging composition source',number,'/',len(specs),flush=True)
 path.write_text(str(len(accepted))+'\n'+''.join(accepted))
 summary=dict(configurations=len(specs),accepted=len(accepted),rejected=rejected,accepted_searches=searches,warnings=sorted(notes),finite_log_zero_probability_values=logs_underflow,
  seed_history_adapter='Source warm properties retain latest draws only; history is reconstructed by its own index generator.',column_target_adapter='Native scalar response adapters flatten a one-column Source array.')
 (OUT/'source_summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary

def main():
 OUT.mkdir(exist_ok=True);summary=oracle(OUT/'reference.txt');profiles(summary)

def profiles(summary):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-bagging-composition-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_bagging_composition','test_bagging_responses','test_sparse_bagging','test_bagging','test_bagging_boosting','test_pipeline_mixed','test_target_csr','test_target_matrix_selection','test_target_joint_search','test_matrix_search','test_search']
 modules=['sklearn_bagging','sklearn_sparse_base_dispatch','sklearn_matrix_regression','sklearn_compose','sklearn_matrix_classification','sklearn_search_adapters','sklearn_matrix_models']
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,OUT/'reference.txt',ROOT/'validation/results/sparse_bagging/reference.txt',ROOT/'validation/results/bagging_responses/reference.txt',OUT/'source_summary.json',*[Path(v['path']) for v in summary['rejected']]]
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
 (consumer/'app/main.f90').write_text((ROOT/'test/test_bagging_composition.f90').read_text().replace('program test_bagging_composition','program test_bagging_composition\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="bagging-composition-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'bagging composition native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True);archives=list((consumer/'build').rglob('libbagging-composition-consumer.a'));assert len(archives)==1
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
    if test=='test_bagging_composition':commands += [[exe,OUT/'reference.txt'],[exe,'memory']]
    if test=='test_bagging_responses':commands += [[exe,ROOT/'validation/results/bagging_responses/reference.txt']]
    if test=='test_sparse_bagging':commands += [[exe,ROOT/'validation/results/sparse_bagging/reference.txt']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
    if test=='test_bagging_composition':
     for mode,message in [('nested_unallocated','Bagging estimator is unallocated'),('invalid_samples','max_samples count must be positive'),('matrix_targets','requires one output'),('reg_matrix','no joint multi-target fit'),('no_decision','has no decision_function'),('unsupported_sparse','no native CSR fit bridge')]:
      p=run([exe,mode],capture_output=True,text=True);r['guards'].append(dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode and message in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
   exe=folder/'test_bagging_composition.exe'
   for rejected in summary['rejected']:
    p=run([exe,rejected['path']],capture_output=True,text=True)
    r['guards'].append(dict(mode='Source rejection '+str(rejected['case']),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
    assert p.returncode and any(message in p.stdout for message in ['no better than random','no native weighted fit','at least two classes','retain at least two classes','training split is missing classes','OOB probability class shape mismatch','member decision shape mismatch','nu is infeasible','coefficients or intercepts are not finite','NuSVC nonfinite coefficients','NuSVC nonfinite margin normalization','NuSVC zero margin normalization','NuSVC unbounded margin normalization']) and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  r['status']='complete';save();print(name,'PASS',flush=True)
 assert frozen=={p:sha(p) for p in frozen},'frozen inputs changed'
 result['status']='complete';save();print('Bagging composition final PASS',flush=True)



if __name__=='__main__':main()
