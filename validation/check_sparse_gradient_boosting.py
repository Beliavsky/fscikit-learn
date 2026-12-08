"""Pinned sklearn sparse boosting oracle and fresh-package two-profile checks."""
from pathlib import Path
import hashlib,itertools,json,os,shutil,subprocess,sys,tempfile,warnings
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.ensemble import GradientBoostingRegressor,GradientBoostingClassifier

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'validation/results/sparse_gradient_boosting'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def oracle(path):
 cases=list(itertools.product(range(7),[3,17],range(3),range(5),range(4)))
 with path.open('w') as f:
  def emit(a):
   a=np.asarray(a).ravel(order='F');f.write(' '.join(format(float(v),'.17g') for v in a)+'\n')
  def check(a):
   f.write(str(np.size(a))+'\n');emit(a)
  f.write(str(len(cases))+'\n')
  for category,seed,weighted,setting,storage in cases:
   kind=1 if category<4 else (3 if category==6 else 2);loss=category if category<6 else 4
   rng=np.random.RandomState(seed);x=rng.normal(size=(24,5));x[rng.uniform(size=x.shape)<.65]=0
   # Distinct continuous responses reduce accidental impurity ties.
   yr=rng.normal(size=24)+x[:,0]-.3*x[:,4];yc=(np.arange(24)%(3 if kind==3 else 2))*5-7
   w=1+np.arange(24)%3 if weighted else np.ones(24)
   w=w.astype(float)
   if weighted==2:w[::5]=0
   q=rng.normal(size=(9,5));q[rng.uniform(size=q.shape)<.5]=0;q[0]=0
   features=csr_matrix(x) if storage%2==0 else csc_matrix(x)
   if storage>=2:
    # Unsorted duplicate entries plus explicit zeros; float64 -> float32
    # validation coalesces duplicates before fitting, as in sklearn/SciPy.
    ptr=[0];idx=[];data=[]
    for j in range(len(features.indptr)-1):
     for k in range(features.indptr[j+1]-1,features.indptr[j]-1,-1):
      idx.extend([features.indices[k]]*2);data.extend([features.data[k]/2]*2)
     idx.append(0);data.append(0.);ptr.append(len(idx))
    features=type(features)((np.array(data),np.array(idx,dtype=np.int32),np.array(ptr,dtype=np.int32)),shape=x.shape)
   params=dict(n_estimators=6,max_depth=2,learning_rate=.13,random_state=seed)
   if setting==1:params.update(subsample=.7,ccp_alpha=.003,max_features='sqrt',min_samples_leaf=.08,max_leaf_nodes=4)
   if setting in [2,4]:params.update(n_iter_no_change=2,validation_fraction=.25,tol=.02)
   if setting==2:params.update(init='zero',criterion='squared_error')
   if setting==2 and kind==1:params.update(alpha=.7)
   if setting>=3:params.update(warm_start=True,subsample=.7)
   model=GradientBoostingRegressor(loss=['squared_error','absolute_error','quantile','huber'][loss],**params) if kind==1 else GradientBoostingClassifier(loss='exponential' if loss==5 else 'log_loss',**params)
   stages=[3,6,6,8] if setting>=3 else [6]
   f.write(' '.join(map(str,[kind,seed,loss,weighted,setting,storage,len(stages)]))+'\n')
   emit(yr);emit(yc);emit(w);emit(q);f.write(str(features.nnz)+'\n');emit(features.indptr+1);emit(features.indices+1);emit(features.data)
   query=csr_matrix(q)
   for n in stages:
    f.write(str(n)+'\n');model.n_estimators=n
    with warnings.catch_warnings():
     warnings.simplefilter('ignore');model.fit(features.copy(),yr if kind==1 else yc,sample_weight=w if weighted else None)
    check([model.n_estimators_,model.n_features_in_,model.max_features_])
    if model.init_=='zero':initial=np.zeros(model.n_trees_per_iteration_)
    elif kind==1:initial=[model.init_.constant_[0,0]]
    else:
     from sklearn.ensemble._gb import _init_raw_predictions
     initial=_init_raw_predictions(query,model.init_,model._loss,True)[0]
    check(initial);check(model.train_score_);check(model.feature_importances_)
    if hasattr(model,'oob_scores_'):check(model.oob_scores_);check(model.oob_improvement_);check([model.oob_score_])
    if kind==1:
     check(model.predict(query));check(np.array(list(model.staged_predict(query))).T);check(model.apply(query)+1)
    else:
     check(model.decision_function(query));check(model.predict_proba(query));check(model.predict_log_proba(query));check(model.predict(query))
     staged=np.array(list(model.staged_decision_function(query)))
     if staged.ndim==2:staged=staged[:,:,None]
     check(staged.transpose(1,2,0));check(np.array(list(model.staged_predict_proba(query))).transpose(1,2,0));check(np.array(list(model.staged_predict(query))).T);check(model.apply(query)+1)
    for estimator in model.estimators_.ravel(order='F'):
     t=estimator.tree_;check([t.node_count,t.max_depth])
     state=np.column_stack([t.children_left+1,t.children_right+1,np.where(t.children_left>=0,t.feature+1,-1),np.where(t.children_left>=0,t.threshold,0),t.impurity,t.weighted_n_node_samples,t.n_node_samples,t.value[:,0,0]])
     check(state)
  composition_oracle(f,emit,check)
 return cases

def composition_oracle(f,emit,check):
 from sklearn.pipeline import Pipeline
 from sklearn.compose import TransformedTargetRegressor
 from sklearn.multioutput import MultiOutputRegressor,MultiOutputClassifier,RegressorChain,ClassifierChain
 from sklearn.multiclass import OneVsRestClassifier,OneVsOneClassifier,OutputCodeClassifier
 from sklearn.base import clone
 f.write('2\n')
 for seed in [5,19]:
  rng=np.random.RandomState(seed);x=rng.normal(size=(24,5));x[rng.uniform(size=x.shape)<.6]=0
  y=rng.normal(size=(24,2));cy=np.column_stack([(np.arange(24)%3)*5-7,np.arange(24)%2]);q=rng.normal(size=(9,5));q[rng.uniform(size=q.shape)<.5]=0
  w=(1+np.arange(24)%3).astype(float);features=csr_matrix(x);query=csr_matrix(q)
  f.write(str(seed)+'\n');emit(x);emit(y);emit(cy);emit(w);emit(q)
  r=GradientBoostingRegressor(n_estimators=4,max_depth=2,random_state=seed,subsample=.7)
  g=GradientBoostingClassifier(n_estimators=4,max_depth=2,random_state=seed,subsample=.7)
  pipe=Pipeline([('boost',clone(r))]).fit(features,y[:,0],boost__sample_weight=w);check(pipe.predict(query))
  pipe=Pipeline([('boost',clone(g))]).fit(features,cy[:,0],boost__sample_weight=w);check(pipe.predict(query));check(pipe.predict_proba(query));check(pipe.decision_function(query))
  target=TransformedTargetRegressor(regressor=clone(r)).fit(features,y[:,0],sample_weight=w);check(target.predict(query))
  mr=MultiOutputRegressor(clone(r)).fit(features,y,sample_weight=w);check(mr.predict(query))
  mc=MultiOutputClassifier(clone(g)).fit(features,cy,sample_weight=w);check(mc.predict(query))
  for prob in mc.predict_proba(query):check(prob)
  rc=RegressorChain(clone(r),order=[1,0]).fit(features,y,sample_weight=w);check(rc.predict(query))
  chain_targets=np.column_stack([(cy[:,0]>-7).astype(int),cy[:,1]])
  for method in ['predict','predict_proba','predict_log_proba','decision_function']:
   with sklearn.config_context(enable_metadata_routing=True):
    cc=ClassifierChain(clone(g).set_fit_request(sample_weight=True),order=[1,0],chain_method=method).fit(features,chain_targets,sample_weight=w)
   check(cc.predict(query));check(cc.predict_proba(query));check(cc.decision_function(query))
  ovr=OneVsRestClassifier(clone(g)).fit(features,cy[:,0]);check(ovr.predict(query));check(ovr.predict_proba(query));check(ovr.decision_function(query))
  ovo=OneVsOneClassifier(clone(g)).fit(features,cy[:,0]);check(ovo.predict(query));check(ovo.decision_function(query))
  code=OutputCodeClassifier(clone(g),random_state=seed).fit(features,cy[:,0]);check(code.predict(query))

def main():
 OUT.mkdir(exist_ok=True);cases=oracle(OUT/'reference.txt');profiles(cases)

def profiles(cases):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-sparse-boosting-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_sparse_gradient_boosting','test_gradient_boosting_subsample','test_gradient_boosting_early_stopping','test_gradient_boosting_warm_start','test_gradient_boosting_classifier','test_classic_boosting_losses','test_boosting_ensembles','test_multiclass_boosting','test_multioutput_boosting','test_sparse_tree_fit','test_sparse_forest_fit']
 modules=['sklearn_tree','sklearn_classic_gradient_boosting','sklearn_multiclass','sklearn_multioutput','sklearn_sparse_base_dispatch']
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,OUT/'reference.txt',ROOT/'validation/results/sparse_tree_fit/reference.txt',ROOT/'validation/results/sparse_forest_fit/reference.txt']
 sources += [ROOT/p for p in subprocess.run(['git','ls-files','vendor'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()]
 frozen={str(p.resolve()):sha(p) for p in sources}
 official=[Path(sklearn.__file__).parent/p for p in ['ensemble/_gb.py','ensemble/_gradient_boosting.pyx','tree/_tree.pyx','tree/_classes.py','tree/_partitioner.pyx','tree/_splitter.pyx','tree/_criterion.pyx','multioutput.py','multiclass.py','pipeline.py']]
 result=dict(status='running',workspace=str(work),inputs=frozen,official={str(p):sha(p) for p in official},versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),cases=len(cases),commands=[],binaries={},profiles={})
 report=OUT/'report.json'
 def save():report.write_text(json.dumps(result,indent=2)+'\n')
 def run(cmd,**kwargs):
  cmd=list(map(str,cmd));result['commands'].append(cmd);save();return subprocess.run(cmd,env=env,stdin=subprocess.DEVNULL,**kwargs)
 def compact(p):
  before=sha(p);subprocess.run(['compact.exe','/C','/I','/Q',str(p)],capture_output=True,check=True);assert sha(p)==before
 def record(p):
  compact(p);result['binaries'][str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size);save()
 consumer=work/'consumer';(consumer/'app').mkdir(parents=True,exist_ok=True)
 (consumer/'app/main.f90').write_text((ROOT/'test/test_sparse_gradient_boosting.f90').read_text().replace('program test_sparse_gradient_boosting','program test_sparse_gradient_boosting\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="sparse-boosting-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'sparse gradient boosting native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True);archives=list((consumer/'build').rglob('libsparse-boosting-consumer.a'));assert len(archives)==1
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
    if test=='test_sparse_gradient_boosting':commands += [[exe,OUT/'reference.txt'],[exe,'memory']]
    if test=='test_sparse_tree_fit':commands += [[exe,ROOT/'validation/results/sparse_tree_fit/reference.txt']]
    if test=='test_sparse_forest_fit':commands += [[exe,ROOT/'validation/results/sparse_forest_fit/reference.txt']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
    if test=='test_sparse_gradient_boosting':
     for mode,message in [('nan','finite after float32'),('infinity','finite after float32'),('overflow','finite after float32'),('empty','must be nonempty'),('weights','weights must be finite'),('width','query width mismatch'),('unfitted','not fitted')]:
      p=run([exe,mode],capture_output=True,text=True);r['guards'].append(dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode and message in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  r['status']='complete';save();print(name,'PASS',flush=True)
 assert frozen=={p:sha(p) for p in frozen},'frozen inputs changed'
 result['status']='complete';save();print('Sparse gradient boosting final PASS',flush=True)

if __name__=='__main__':main()
