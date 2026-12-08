"""Pinned sklearn AdaBoost sparse fitting, staged responses and composition."""
from pathlib import Path
import hashlib,itertools,json,os,shutil,subprocess,sys,tempfile,warnings
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.ensemble import AdaBoostRegressor,AdaBoostClassifier
from sklearn.tree import DecisionTreeRegressor,DecisionTreeClassifier

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'validation/results/sparse_adaboost'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def oracle(path):
 specs=[(1,*v) for v in itertools.product(range(3),range(4),range(2),[3,17],range(3),range(3),range(4))]
 specs += [(classes+1,*v) for classes in range(1,4) for v in itertools.product([0],range(3),range(2),[3,17],range(3),range(3),range(4))]
 rejected=[];accepted=0;single_class_staged=0
 with path.open('w') as f:
  def emit(a,stream=f):
   a=np.asarray(a).ravel(order='F');stream.write(' '.join(format(float(v),'.17g') for v in a)+'\n')
  def check(a):f.write(str(np.size(a))+'\n');emit(a)
  f.write('0000000000\n')
  for number,(kind,loss,criterion,splitter,seed,weighted,control,storage) in enumerate(specs,1):
   rng=np.random.RandomState(seed);x=rng.normal(size=(24,5));x[rng.uniform(size=x.shape)<.65]=0
   yr=2+abs(rng.normal(size=24));yc=(np.arange(24)%max(1,kind-1))*5-7
   if kind>1:x[:,0]=yc+.2*rng.normal(size=24)
   w=(1+np.arange(24)%3).astype(float) if weighted else np.ones(24)
   if weighted==2:w[::5]=0
   q=rng.normal(size=(9,5));q[rng.uniform(size=q.shape)<.5]=0;q[0]=0
   features=csr_matrix(x) if storage%2==0 else csc_matrix(x)
   if storage>=2:
    ptr=[0];idx=[];data=[]
    for j in range(len(features.indptr)-1):
     for k in range(features.indptr[j+1]-1,features.indptr[j]-1,-1):
      idx.extend([features.indices[k]]*2);data.extend([features.data[k]/2]*2)
     idx.append(0);data.append(0.);ptr.append(len(idx))
    features=type(features)((np.array(data),np.array(idx,dtype=np.int32),np.array(ptr,dtype=np.int32)),shape=x.shape)
   tree_params=dict(max_depth=2,random_state=42,splitter='random' if splitter else 'best')
   rate=.7
   if control==1:tree_params.update(min_samples_leaf=.08,min_samples_split=.2,max_features=.6,min_weight_fraction_leaf=.03)
   if control==2:tree_params.update(max_leaf_nodes=3,ccp_alpha=.003,max_features='sqrt');rate=1.3
   if kind==1:
    base=DecisionTreeRegressor(criterion=['squared_error','friedman_mse','absolute_error','poisson'][criterion],**tree_params)
    model=AdaBoostRegressor(estimator=base,n_estimators=6,learning_rate=rate,random_state=seed,loss=['linear','square','exponential'][loss])
   else:
    base=DecisionTreeClassifier(criterion=['gini','entropy','log_loss'][criterion],**tree_params)
    model=AdaBoostClassifier(estimator=base,n_estimators=6,learning_rate=rate,random_state=seed)
   def entry(stream,success):
    stream.write(' '.join(map(str,[kind,seed,loss,criterion,splitter,weighted,control,storage,success]))+'\n')
    for a in [yr,yc,w,q]:emit(a,stream)
    stream.write(str(features.nnz)+'\n')
    for a in [features.indptr+1,features.indices+1,features.data]:emit(a,stream)
   try:
    with warnings.catch_warnings():
     warnings.simplefilter('ignore');model.fit(features.copy(),yr if kind==1 else yc,sample_weight=w if weighted else None)
   except ValueError as e:
    assert 'worse than random' in str(e),str(e)
    reject=OUT/f'rejected_{number}.txt'
    with reject.open('w') as stream:stream.write('1\n');entry(stream,0)
    rejected.append(dict(case=number,path=str(reject),sha256=sha(reject),message=str(e)));continue
   entry(f,1);accepted+=1;query=csr_matrix(q)
   check([len(model.estimators_),model.n_features_in_]+([] if kind==1 else [model.n_classes_]))
   check(model.estimator_weights_);check(model.estimator_errors_);check(model.feature_importances_)
   if kind==1:
    check(model.predict(query));check(np.array(list(model.staged_predict(query))).T)
    check(list(model.staged_score(query,yr[:9],sample_weight=w[:9])));check([model.score(query,yr[:9],sample_weight=w[:9])])
   else:
    check(model.decision_function(query));check(model.predict_proba(query));check(model.predict_log_proba(query));check(model.predict(query))
    if model.n_classes_>1:
     staged=np.array(list(model.staged_decision_function(query)))
     if staged.ndim==2:staged=staged[:,:,None]
     check(staged.transpose(1,2,0));check(np.array(list(model.staged_predict_proba(query))).transpose(1,2,0));check(np.array(list(model.staged_predict(query))).T)
     check(list(model.staged_score(query,yc[:9],sample_weight=w[:9])))
    else:
     for method in ['staged_decision_function','staged_predict_proba','staged_predict']:
      try:list(getattr(model,method)(query))
      except ZeroDivisionError:single_class_staged+=1
      else:raise AssertionError('Expected pinned one-class staged ZeroDivisionError')
    check([model.score(query,yc[:9],sample_weight=w[:9])])
   for estimator in model.estimators_:
    t=estimator.tree_;check([t.node_count,t.max_depth,estimator.random_state])
    state=np.column_stack([t.children_left+1,t.children_right+1,np.where(t.children_left>=0,t.feature+1,-1),np.where(t.children_left>=0,t.threshold,0),t.impurity,t.weighted_n_node_samples,t.n_node_samples])
    if kind==1:state=np.column_stack([state,t.value[:,0,0]])
    check(state)
    if kind!=1:check(t.value[:,0,:])
   if number%200==0:print('Source AdaBoost oracle',number,'/',len(specs),flush=True)
  composition_oracle(f,emit,check)
  f.seek(0);f.write(f'{accepted:010d}\n')
 summary=dict(configurations=len(specs),accepted=accepted,rejected=rejected,composition_configurations=6,one_class_staged_exceptions=single_class_staged)
 (OUT/'source_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 return summary

def composition_oracle(f,emit,check):
 from sklearn.pipeline import Pipeline
 from sklearn.compose import TransformedTargetRegressor
 from sklearn.base import clone
 f.write('2\n')
 for seed in [5,19]:
  rng=np.random.RandomState(seed);x=rng.normal(size=(24,5));x[rng.uniform(size=x.shape)<.6]=0
  y=2+abs(rng.normal(size=24));cy=(np.arange(24)%3)*5-7;x[:,0]=cy+.2*rng.normal(size=24)
  q=rng.normal(size=(9,5));q[rng.uniform(size=q.shape)<.5]=0;w=(1+np.arange(24)%3).astype(float)
  features=csr_matrix(x);query=csr_matrix(q)
  f.write(str(seed)+'\n')
  for a in [x,y,cy,w,q]:emit(a)
  r=AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=2),n_estimators=4,random_state=seed)
  g=AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2),n_estimators=4,random_state=seed)
  pipe=Pipeline([('boost',clone(r))]).fit(features,y,boost__sample_weight=w);check(pipe.predict(query))
  pipe=Pipeline([('boost',clone(g))]).fit(features,cy,boost__sample_weight=w);check(pipe.predict(query));check(pipe.predict_proba(query));check(pipe.decision_function(query))
  target=TransformedTargetRegressor(regressor=clone(r)).fit(features,y,sample_weight=w);check(target.predict(query))

def main():
 OUT.mkdir(exist_ok=True);summary=oracle(OUT/'reference.txt');profiles(summary)

def profiles(summary):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-sparse-adaboost-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_sparse_adaboost','test_adaboost','test_adaboost_cart','test_adaboost_regression','test_adaboost_tree_controls','test_adaboost_composition','test_sparse_gradient_boosting']
 modules=['sklearn_adaboost','sklearn_adaboost_regression','sklearn_sparse_base_dispatch']
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,OUT/'reference.txt',ROOT/'validation/results/sparse_gradient_boosting/reference.txt',OUT/'source_summary.json',*[Path(v['path']) for v in summary['rejected']]]
 sources += [ROOT/p for p in subprocess.run(['git','ls-files','vendor'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()]
 frozen={str(p.resolve()):sha(p) for p in sources}
 official=[Path(sklearn.__file__).parent/p for p in ['ensemble/_weight_boosting.py','tree/_tree.pyx','tree/_classes.py','tree/_partitioner.pyx','tree/_splitter.pyx','tree/_criterion.pyx','multioutput.py','multiclass.py','pipeline.py']]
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
 (consumer/'app/main.f90').write_text((ROOT/'test/test_sparse_adaboost.f90').read_text().replace('program test_sparse_adaboost','program test_sparse_adaboost\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="sparse-adaboost-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'sparse AdaBoost native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True);archives=list((consumer/'build').rglob('libsparse-adaboost-consumer.a'));assert len(archives)==1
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
    if test=='test_sparse_adaboost':commands += [[exe,OUT/'reference.txt'],[exe,'memory']]
    if test=='test_sparse_gradient_boosting':commands += [[exe,ROOT/'validation/results/sparse_gradient_boosting/reference.txt']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
    if test=='test_sparse_adaboost':
     for mode,message in [('nan','finite after float32'),('infinity','finite after float32'),('overflow','finite after float32'),('empty','must be nonempty'),('weights','invalid sample weights'),('negative','invalid sample weights'),('width','feature count mismatch'),('unfitted','not fitted')]:
      p=run([exe,mode],capture_output=True,text=True);r['guards'].append(dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode and message in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
   exe=folder/'test_sparse_adaboost.exe'
   for rejected in summary['rejected']:
    p=run([exe,rejected['path']],capture_output=True,text=True)
    r['guards'].append(dict(mode='Source rejection '+str(rejected['case']),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
    assert p.returncode and 'no better than random' in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  r['status']='complete';save();print(name,'PASS',flush=True)
 assert frozen=={p:sha(p) for p in frozen},'frozen inputs changed'
 result['status']='complete';save();print('Sparse AdaBoost final PASS',flush=True)

if __name__=='__main__':main()
